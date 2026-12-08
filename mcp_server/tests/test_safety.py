"""第 5 项安全路径单元测试与 MCP 编排联调测试：严格不重发、分层补释放与无跨调用同 id 去重。

对照docs/design-v0.1.md 第 4.1–4.3 节：
1. ``SERIAL_TIMEOUT`` 或串口异常后，绝不自动重发 ``click`` / ``type`` / ``hotkey`` 等原指令，
   并向调用方明确提示先调用 ``screenshot`` 确认画面状态后再决策；
2. 单帧 ``PRESS_STATE_COMMANDS``（``click`` / ``type`` / ``hotkey`` / ``mouse_down``）超时或异常时，
   由传输层立即尽最大努力补发 ``release_all``（首次 + 最多 ``release_all_retries`` 次有限重试；
   全部失败则停止重试并报告释放可能未送达，交由固件看门狗兜底）；
3. ``mouse_drag`` 多步编排中途任一步失败（含 ``mouse_down`` 之后的步进 ``move``、末尾 ``mouse_up``
   以及固件返回 ``ok=false``）：传输层不会对 ``move`` / ``mouse_up`` 自动补释放，必须由 ``server.py``
   编排层立即补发 ``release_all``；而当 ``mouse_down`` 自身异常已由传输层尝试过 ``release_all`` 时，
   编排层不再二次叠加重试；
4. 严禁跨调用同 ``id`` 幂等去重：连续相同动作或超时后人工重做均分配严格递增的新 ``id``，并严格校验回执 ``id`` 防串包。
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterator
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

from fastmcp import Client
from fastmcp.exceptions import ToolError
import pytest
import serial

from ai_peripheral_mcp.capture.mock_cap import MockCapture
from ai_peripheral_mcp.config import Settings
from ai_peripheral_mcp.protocol import (
    MAX_JSONL_BYTES,
    ErrorCode,
    ProtocolError,
    TransportError,
    encode_jsonl,
)
from ai_peripheral_mcp.server import LOGGER_NAME, create_server
from ai_peripheral_mcp.transport.base import (
    PRESS_STATE_COMMANDS,
    RELEASE_ALL_UNCONFIRMED_HINT,
    SCREENSHOT_CONFIRM_HINT,
)
from ai_peripheral_mcp.transport.mock_tx import MockTransport
from ai_peripheral_mcp.transport.serial_tx import SerialPortLike, SerialTransport

ScriptStep = bytes | BaseException | Callable[[dict[str, Any]], bytes | BaseException]


@pytest.fixture(autouse=True)
def _isolate_safety_logger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """隔离测试期操作日志目录与全局 Handler，防止污染宿主机状态目录。"""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "_xdg_state"))
    logger = logging.getLogger(LOGGER_NAME)
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    yield
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass


class ScriptedSerialPort:
    """实现 ``SerialPortLike`` 的确定性内存串口桩，用于验证字节级 JSONL 收发与故障注入。"""

    def __init__(
        self,
        responder: Callable[[dict[str, Any]], bytes | BaseException] | None = None,
        *,
        is_open: bool = True,
        stale_rx_chunks: list[bytes] | None = None,
    ) -> None:
        self.is_open: bool = is_open
        self.timeout: float | None = 3.0
        self.write_timeout: float | None = 3.0
        self.raw_writes: list[bytes] = []
        self.sent_frames: list[dict[str, Any]] = []
        self.recorded_timeouts: list[float | None] = []
        self.flush_count: int = 0
        self.reset_input_count: int = 0
        self.close_count: int = 0

        self._stale_rx: deque[bytes] = deque(stale_rx_chunks or [])
        self._pending_reply: deque[bytes | BaseException] = deque()
        self._responder = responder or self._default_ok_responder

    @staticmethod
    def _default_ok_responder(frame: dict[str, Any]) -> bytes:
        req_id = frame["id"]
        if frame["cmd"] == "ping":
            return encode_jsonl(
                {
                    "id": req_id,
                    "ok": True,
                    "usb_mounted": True,
                    "uptime_ms": 1200,
                    "fw": "0.1.0",
                }
            )
        return encode_jsonl({"id": req_id, "ok": True})

    def reset_input_buffer(self) -> None:
        if not self.is_open:
            raise serial.SerialException("Port is closed during reset_input_buffer")
        self.reset_input_count += 1
        self._stale_rx.clear()
        self._pending_reply.clear()

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise serial.SerialException("Port is closed during write")
        self.raw_writes.append(bytes(data))
        self.recorded_timeouts.append(self.timeout)
        parsed = json.loads(data.decode("utf-8"))
        self.sent_frames.append(parsed)

        outcome = self._responder(parsed)
        if isinstance(outcome, BaseException):
            # 允许在 write 阶段直接注入写超时或串口断开异常（通过标记属性区分写阶段 vs 读阶段异常）
            if getattr(outcome, "_raise_on_write", False):
                raise outcome
        self._pending_reply.append(outcome)
        return len(data)

    def flush(self) -> None:
        if not self.is_open:
            raise serial.SerialException("Port is closed during flush")
        self.flush_count += 1

    def readline(self, size: int = -1) -> bytes:
        if not self.is_open:
            raise serial.SerialException("Port is closed during readline")
        if self._stale_rx:
            chunk = self._stale_rx.popleft()
            return chunk if size < 0 else chunk[:size]
        if not self._pending_reply:
            return b""
        item = self._pending_reply.popleft()
        if isinstance(item, BaseException):
            raise item
        return item if size < 0 else item[:size]

    def close(self) -> None:
        self.close_count += 1
        self.is_open = False


def _on_write(exc: BaseException) -> BaseException:
    """标记异常在底层 ``SerialPortLike.write()`` 阶段立即抛出。"""
    setattr(exc, "_raise_on_write", True)
    return exc


def test_timeout_never_retries_non_idempotent_command(tmp_path: Path) -> None:
    """验证 SERIAL_TIMEOUT 或串口异常后绝不重发 click/hotkey/type/move/scroll 等原指令，且提示先调用 screenshot。"""
    assert isinstance(ScriptedSerialPort(), SerialPortLike)

    # 1. 传输层直接调用验证：覆盖空读超时 b""、半截无换行超时、写阶段 SerialTimeoutException 及串口断连 SerialException
    non_idempotent_cases: list[tuple[str, dict[str, Any], ScriptStep, ErrorCode]] = [
        (
            "click",
            {"x": 16384, "y": 16384, "btn": "left", "clicks": 1},
            b"",
            ErrorCode.SERIAL_TIMEOUT,
        ),
        (
            "hotkey",
            {"keys": ["ctrl", "s"]},
            b'{"id":1,"ok":tr',  # 半截残帧未以 \n 结尾（<=512B 超时）
            ErrorCode.SERIAL_TIMEOUT,
        ),
        (
            "type",
            {"text": "rm -rf /tmp/demo"},
            _on_write(serial.SerialTimeoutException("UART TX timeout")),
            ErrorCode.SERIAL_TIMEOUT,
        ),
        (
            "click",
            {"x": 8000, "y": 9000, "btn": "right", "clicks": 2},
            serial.SerialException("USB-UART adapter unplugged"),
            ErrorCode.SERIAL_DISCONNECTED,
        ),
        (
            "move",
            {"x": 1000, "y": 2000},
            b"",
            ErrorCode.SERIAL_TIMEOUT,
        ),
        (
            "scroll",
            {"delta": -5},
            b"",
            ErrorCode.SERIAL_TIMEOUT,
        ),
    ]

    for cmd, params, fault_step, expected_code in non_idempotent_cases:
        def _responder(
            frame: dict[str, Any],
            target_cmd: str = cmd,
            injected: ScriptStep = fault_step,
        ) -> bytes | BaseException:
            if frame["cmd"] == target_cmd:
                return injected(frame) if callable(injected) else injected
            return encode_jsonl({"id": frame["id"], "ok": True})

        port = ScriptedSerialPort(_responder)
        tx = SerialTransport("/dev/ttyUSB0", serial_io=port, release_all_retries=2)

        with pytest.raises(TransportError) as exc_info:
            tx.send_command(cmd, params)

        err = exc_info.value
        assert err.code == expected_code
        assert err.may_have_taken_effect is True
        assert "screenshot" in err.message
        assert SCREENSHOT_CONFIRM_HINT in err.message

        # 核心不变量：原指令在底层串口上严格只写出 1 次，绝无自动重发
        target_writes = [f for f in port.sent_frames if f["cmd"] == cmd]
        assert len(target_writes) == 1

    # 2. MCP 工具层联调验证（mouse_click / key_press / type_text 多分片中途超时）：
    #    验证工具层同样绝不重发失败指令、type_text 绝不继续发后续分片，并向 AI 返回 screenshot 决策提示
    cap = MockCapture()
    cap.start()

    type_chunk_seen = 0

    def _mcp_serial_responder(frame: dict[str, Any]) -> bytes | BaseException:
        nonlocal type_chunk_seen
        cmd = frame["cmd"]
        if cmd in ("click", "hotkey"):
            return b""  # 模拟等待固件回执超时
        if cmd == "type":
            type_chunk_seen += 1
            if type_chunk_seen == 2:
                return b""  # 第 2 个分片超时
        return ScriptedSerialPort._default_ok_responder(frame)

    mcp_port = ScriptedSerialPort(_mcp_serial_responder)
    mcp_tx = SerialTransport(
        "/dev/ttyUSB0",
        default_timeout_s=3.0,
        release_all_retries=2,
        serial_io=mcp_port,
    )
    server = create_server(
        Settings(mode="mock", log_file=tmp_path / "safety_no_retry.log"),
        capture=cap,
        transport=mcp_tx,
    )

    async def _run_mcp_no_retry() -> None:
        async with Client(server) as client:
            # 2a. mouse_click 超时：只发 1 次 click + 1 次自动补发 release_all
            before_click = len(mcp_port.sent_frames)
            with pytest.raises(ToolError) as click_err:
                await client.call_tool("mouse_click", {"x": 500, "y": 500})
            assert SCREENSHOT_CONFIRM_HINT in str(click_err.value)
            assert [f["cmd"] for f in mcp_port.sent_frames[before_click:]] == [
                "click",
                "release_all",
            ]

            # 2b. key_press 超时：只发 1 次 hotkey + 1 次自动补发 release_all
            before_key = len(mcp_port.sent_frames)
            with pytest.raises(ToolError) as key_err:
                await client.call_tool("key_press", {"keys": ["enter"]})
            assert SCREENSHOT_CONFIRM_HINT in str(key_err.value)
            assert [f["cmd"] for f in mcp_port.sent_frames[before_key:]] == [
                "hotkey",
                "release_all",
            ]

            # 2c. type_text 300 字符（128 + 128 + 44 共 3 片）在第 2 片超时：
            #     第 1 片发 1 次成功，第 2 片发 1 次超时即停，立即补发 release_all，第 3 片绝不发送；
            #     同时验证 type 分片使用了动态放宽超时（> 3.0s），而补发 release_all 恢复基础超时 3.0s
            before_type = len(mcp_port.sent_frames)
            with pytest.raises(ToolError) as type_err:
                await client.call_tool("type_text", {"text": "A" * 300})
            err_text = str(type_err.value)
            assert "1/3" in err_text
            assert SCREENSHOT_CONFIRM_HINT in err_text
            assert [f["cmd"] for f in mcp_port.sent_frames[before_type:]] == [
                "type",
                "type",
                "release_all",
            ]
            slice_timeouts = mcp_port.recorded_timeouts[before_type:]
            assert slice_timeouts[0] is not None and slice_timeouts[0] > 3.0
            assert slice_timeouts[1] is not None and slice_timeouts[1] > 3.0
            assert slice_timeouts[2] == 3.0

    asyncio.run(_run_mcp_no_retry())
    mcp_tx.close()
    cap.close()


def test_press_state_failure_triggers_release_all() -> None:
    """验证 click/type/hotkey/mouse_down 超时或异常时立即补发 release_all（含有限次重试成功与全部失败停止报告）。"""
    assert PRESS_STATE_COMMANDS == frozenset({"click", "type", "hotkey", "mouse_down"})

    sample_params: dict[str, dict[str, Any]] = {
        "click": {"x": 16384, "y": 16384, "btn": "left", "clicks": 1},
        "type": {"text": "hello"},
        "hotkey": {"keys": ["ctrl", "c"]},
        "mouse_down": {"btn": "left"},
    }

    # 1. 遍历 PRESS_STATE_COMMANDS 全部 4 条指令：首次超时后，release_all 前 2 次失败、第 3 次（重试第 2 次）成功
    for cmd, params in sample_params.items():
        release_attempts = 0

        def _flaky_release_responder(
            frame: dict[str, Any],
            target: str = cmd,
        ) -> bytes | BaseException:
            nonlocal release_attempts
            if frame["cmd"] == target:
                return b""  # 原指令超时
            if frame["cmd"] == "release_all":
                release_attempts += 1
                if release_attempts <= 2:
                    # 第 1 次超时、第 2 次固件返回 ok=false，第 3 次成功
                    if release_attempts == 1:
                        return b""
                    return encode_jsonl(
                        {
                            "id": frame["id"],
                            "ok": False,
                            "err": ErrorCode.INVALID_JSON.value,
                            "msg": "garbled frame",
                        }
                    )
                return encode_jsonl({"id": frame["id"], "ok": True})
            return encode_jsonl({"id": frame["id"], "ok": True})

        port = ScriptedSerialPort(_flaky_release_responder)
        tx = SerialTransport("/dev/ttyUSB0", serial_io=port, release_all_retries=2)

        with pytest.raises(TransportError) as exc_info:
            tx.send_command(cmd, params)

        err = exc_info.value
        assert err.code == ErrorCode.SERIAL_TIMEOUT
        assert err.may_have_taken_effect is True
        assert err.release_all_attempted is True
        assert err.release_all_succeeded is True
        assert SCREENSHOT_CONFIRM_HINT in err.message
        # 释放已在第 3 次尝试确认送达，不应误报“未确认送达”
        assert RELEASE_ALL_UNCONFIRMED_HINT not in err.message
        assert [f["cmd"] for f in port.sent_frames] == [
            cmd,
            "release_all",
            "release_all",
            "release_all",
        ]

    # 2. 验证有限重试耗尽边界（release_all_retries 分别取 0、2、5）：
    #    当串口彻底死锁/断连导致 release_all 全部失败时，严格在 1 + retries 次后停止，并报告释放可能未送达
    for retries in (0, 2, 5):
        for cmd, params in sample_params.items():
            dead_port = ScriptedSerialPort(lambda _frame: b"")
            dead_tx = SerialTransport(
                "/dev/ttyUSB0",
                serial_io=dead_port,
                release_all_retries=retries,
            )

            with pytest.raises(TransportError) as dead_exc:
                dead_tx.send_command(cmd, params)

            err = dead_exc.value
            assert err.code == ErrorCode.SERIAL_TIMEOUT
            assert err.release_all_attempted is True
            assert err.release_all_succeeded is False
            assert SCREENSHOT_CONFIRM_HINT in err.message
            assert RELEASE_ALL_UNCONFIRMED_HINT in err.message
            assert [f["cmd"] for f in dead_port.sent_frames] == [cmd] + [
                "release_all"
            ] * (1 + retries)

    # 3. 验证传输层职责边界：非按下态单帧指令（move / mouse_up / scroll / ping）在传输层超时时
    #    不会触发传输层自动补发 release_all（拖拽中途 move / mouse_up 的释放由编排层负责）
    for non_press_cmd, non_press_params in (
        ("move", {"x": 100, "y": 200}),
        ("mouse_up", {"btn": "left"}),
        ("scroll", {"delta": 3}),
        ("ping", None),
    ):
        np_port = ScriptedSerialPort(lambda _frame: b"")
        np_tx = SerialTransport("/dev/ttyUSB0", serial_io=np_port, release_all_retries=2)
        with pytest.raises(TransportError) as np_exc:
            np_tx.send_command(non_press_cmd, non_press_params)
        assert np_exc.value.release_all_attempted is False
        assert np_exc.value.release_all_succeeded is None
        assert [f["cmd"] for f in np_port.sent_frames] == [non_press_cmd]

    # 4. 验证 MockTransport 故障注入同样具备完全一致的 PRESS_STATE_COMMANDS 自动补释放语义
    cap = MockCapture()
    cap.start()

    # 4a. mouse_down 超时但第 2 次 release_all 重试成功 -> 模拟按下态被清空
    mock_rel_count = 0

    def _mock_recovering_fault(frame: dict[str, Any]) -> BaseException | None:
        nonlocal mock_rel_count
        if frame["cmd"] == "mouse_down":
            return TimeoutError("simulated mouse_down timeout")
        if frame["cmd"] == "release_all":
            mock_rel_count += 1
            if mock_rel_count == 1:
                return TimeoutError("first release_all lost")
        return None

    mock_tx = MockTransport(
        cap,
        release_all_retries=2,
        fault_injector=_mock_recovering_fault,
    )
    mock_tx.connect()
    with pytest.raises(TransportError) as m_ok_exc:
        mock_tx.send_command("mouse_down", {"btn": "left"})
    assert m_ok_exc.value.release_all_attempted is True
    assert m_ok_exc.value.release_all_succeeded is True
    assert mock_tx.pressed_mouse_buttons == frozenset()
    assert [f["cmd"] for f in mock_tx.sent_frames] == [
        "mouse_down",
        "release_all",
        "release_all",
    ]

    # 4b. mouse_down 超时且全部 release_all 重试均超时 -> 模拟按下态残留，异常明确提示交由固件看门狗兜底
    mock_tx_dead = MockTransport(
        cap,
        release_all_retries=1,
        fault_injector=lambda _f: TimeoutError("total UART blackhole"),
    )
    mock_tx_dead.connect()
    with pytest.raises(TransportError) as m_dead_exc:
        mock_tx_dead.send_command("mouse_down", {"btn": "left"})
    assert m_dead_exc.value.release_all_attempted is True
    assert m_dead_exc.value.release_all_succeeded is False
    assert RELEASE_ALL_UNCONFIRMED_HINT in m_dead_exc.value.message
    assert mock_tx_dead.pressed_mouse_buttons == frozenset({"left"})
    assert [f["cmd"] for f in mock_tx_dead.sent_frames] == [
        "mouse_down",
        "release_all",
        "release_all",
    ]

    mock_tx.close()
    mock_tx_dead.close()
    cap.close()


def test_press_state_firmware_business_rejection_never_triggers_release_all(
    tmp_path: Path,
) -> None:
    """验证 click/type/hotkey/mouse_down 收到固件明确业务失败回执（USB_NOT_MOUNTED / INVALID_ARG）时，传输层与单帧工具 0 次补发 release_all。"""
    sample_params: dict[str, dict[str, Any]] = {
        "click": {"x": 16384, "y": 16384, "btn": "left", "clicks": 1},
        "type": {"text": "hello"},
        "hotkey": {"keys": ["ctrl", "c"]},
        "mouse_down": {"btn": "left"},
    }
    assert set(sample_params.keys()) == PRESS_STATE_COMMANDS

    # 1. SerialTransport：遍历全部 4 条 PRESS_STATE_COMMANDS × (USB_NOT_MOUNTED, INVALID_ARG)
    #    固件已明确返回匹配 id 的 ok=false 回执（未进入 HID 按下态），传输层严格只写出 1 帧原指令，0 次 release_all
    for err_code in (ErrorCode.USB_NOT_MOUNTED, ErrorCode.INVALID_ARG):
        for cmd, params in sample_params.items():
            reject_port = ScriptedSerialPort(
                lambda frame, code=err_code: encode_jsonl(
                    {
                        "id": frame["id"],
                        "ok": False,
                        "err": code.value,
                        "msg": f"firmware explicitly rejected with {code.value}",
                    }
                )
            )
            reject_tx = SerialTransport(
                "/dev/ttyUSB0", serial_io=reject_port, release_all_retries=2
            )
            resp = reject_tx.send_command(cmd, params)
            assert resp.ok is False
            assert resp.err == err_code
            assert [f["cmd"] for f in reject_port.sent_frames] == [cmd]
            assert [f for f in reject_port.sent_frames if f["cmd"] == "release_all"] == []

    # 2. MockTransport：模拟 usb_mounted=False（触发 USB_NOT_MOUNTED）及非法参数（触发 INVALID_ARG）
    mock_unmounted = MockTransport(usb_mounted=False, release_all_retries=2)
    mock_unmounted.connect()
    for cmd, params in sample_params.items():
        before = len(mock_unmounted.sent_frames)
        resp = mock_unmounted.send_command(cmd, params)
        assert resp.ok is False
        assert resp.err == ErrorCode.USB_NOT_MOUNTED
        assert [f["cmd"] for f in mock_unmounted.sent_frames[before:]] == [cmd]

    mock_invalid = MockTransport(usb_mounted=True, release_all_retries=2)
    mock_invalid.connect()
    invalid_mock_params: dict[str, dict[str, Any]] = {
        "click": {"x": 99999, "y": 0, "btn": "left", "clicks": 1},
        "type": {"text": "x" * 129},
        "hotkey": {"keys": ["NOT_A_KEY"]},
        "mouse_down": {"btn": "invalid_btn"},
    }
    for cmd, bad_params in invalid_mock_params.items():
        before = len(mock_invalid.sent_frames)
        resp = mock_invalid.send_command(cmd, bad_params)
        assert resp.ok is False
        assert resp.err == ErrorCode.INVALID_ARG
        assert [f["cmd"] for f in mock_invalid.sent_frames[before:]] == [cmd]

    mock_unmounted.close()
    mock_invalid.close()

    # 3. 单帧 MCP 工具层（mouse_click / type_text / key_press）接入 SerialTransport：
    #    当固件明确回 USB_NOT_MOUNTED 时，工具直接报错返回、0 次重发、0 次 release_all，且不误报“指令可能已生效”
    cap = MockCapture()
    cap.start()
    mcp_port = ScriptedSerialPort(
        lambda frame: (
            ScriptedSerialPort._default_ok_responder(frame)
            if frame["cmd"] in ("ping", "release_all")
            else encode_jsonl(
                {
                    "id": frame["id"],
                    "ok": False,
                    "err": ErrorCode.USB_NOT_MOUNTED.value,
                    "msg": "HID device not mounted",
                }
            )
        )
    )
    mcp_tx = SerialTransport("/dev/ttyUSB0", serial_io=mcp_port, release_all_retries=2)
    server = create_server(
        Settings(mode="mock", log_file=tmp_path / "biz_reject.log"),
        capture=cap,
        transport=mcp_tx,
    )

    async def _run_mcp_single_frame_reject() -> None:
        async with Client(server) as client:
            for tool_name, args, expected_cmd in (
                ("mouse_click", {"x": 300, "y": 400}, "click"),
                ("type_text", {"text": "hello"}, "type"),
                ("key_press", {"keys": ["ctrl", "c"]}, "hotkey"),
            ):
                before_idx = len(mcp_port.sent_frames)
                with pytest.raises(ToolError) as tool_exc:
                    await client.call_tool(tool_name, args)
                msg = str(tool_exc.value)
                assert "USB_NOT_MOUNTED" in msg
                assert SCREENSHOT_CONFIRM_HINT not in msg
                assert [f["cmd"] for f in mcp_port.sent_frames[before_idx:]] == [
                    expected_cmd
                ]

    asyncio.run(_run_mcp_single_frame_reject())
    mcp_tx.close()
    cap.close()


def test_mouse_drag_orchestration_layer_release_and_no_double_stacking(
    tmp_path: Path,
) -> None:
    """验证 mouse_drag 各阶段失败的分层补释放责任（重点覆盖 mouse_down 之后的步进 move 失败与防重试叠加）。"""
    cap = MockCapture()
    cap.start()

    # 场景 A：mouse_down 之后的第 2 次步进 move 超时（传输层不自动释放 move，必须由 server.py 编排层补发 release_all）
    move_count = 0
    rel_attempt_a = 0

    def _mid_drag_move_timeout(frame: dict[str, Any]) -> bytes:
        nonlocal move_count, rel_attempt_a
        if frame["cmd"] == "move":
            move_count += 1
            # 第 1 次为起点 move(x1,y1)，第 2 次为步进 #1，第 3 次为步进 #2 -> 注入超时
            if move_count == 3:
                return b""
        if frame["cmd"] == "release_all" and move_count >= 3:
            rel_attempt_a += 1
            if rel_attempt_a == 1:
                return b""  # 编排层调用 release_all_best_effort 时第 1 次失败、第 2 次成功
        return ScriptedSerialPort._default_ok_responder(frame)

    port_a = ScriptedSerialPort(_mid_drag_move_timeout)
    tx_a = SerialTransport("/dev/ttyUSB0", serial_io=port_a, release_all_retries=2)
    server_a = create_server(
        Settings(mode="mock", log_file=tmp_path / "drag_mid_move.log"),
        capture=cap,
        transport=tx_a,
    )

    async def _run_mid_move_timeout() -> None:
        async with Client(server_a) as client:
            before = len(port_a.sent_frames)
            with pytest.raises(ToolError) as exc_info:
                await client.call_tool(
                    "mouse_drag",
                    {"x1": 100, "y1": 200, "x2": 700, "y2": 200, "button": "left"},
                )
            msg = str(exc_info.value)
            assert "SERIAL_TIMEOUT" in msg
            assert SCREENSHOT_CONFIRM_HINT in msg
            assert RELEASE_ALL_UNCONFIRMED_HINT not in msg

            # 精确核对帧序列：起点 move -> mouse_down -> 步进 move #1 -> 步进 move #2(超时，不重发，后续步进与 mouse_up 终止)
            # -> 编排层补发 release_all(第 1 次超时 + 第 2 次成功)
            drag_cmds = [f["cmd"] for f in port_a.sent_frames[before:]]
            assert drag_cmds == [
                "move",
                "mouse_down",
                "move",
                "move",
                "release_all",
                "release_all",
            ]

    asyncio.run(_run_mid_move_timeout())

    # 场景 B：mouse_down 之后的步进 move 超时，且串口彻底中断导致编排层补发的 release_all 全部失败
    move_count_b = 0

    def _mid_drag_total_blackout(frame: dict[str, Any]) -> bytes | BaseException:
        nonlocal move_count_b
        if frame["cmd"] == "move":
            move_count_b += 1
            if move_count_b == 2:  # mouse_down 后的第 1 次步进 move 串口断开
                return serial.SerialException("UART cable disconnected mid-drag")
        if move_count_b >= 2 and frame["cmd"] == "release_all":
            return serial.SerialException("UART cable still disconnected")
        return ScriptedSerialPort._default_ok_responder(frame)

    port_b = ScriptedSerialPort(_mid_drag_total_blackout)
    tx_b = SerialTransport("/dev/ttyUSB0", serial_io=port_b, release_all_retries=2)
    server_b = create_server(
        Settings(mode="mock", log_file=tmp_path / "drag_blackout.log"),
        capture=cap,
        transport=tx_b,
    )

    async def _run_mid_move_blackout() -> None:
        async with Client(server_b) as client:
            before = len(port_b.sent_frames)
            with pytest.raises(ToolError) as exc_info:
                await client.call_tool(
                    "mouse_drag",
                    {"x1": 100, "y1": 100, "x2": 500, "y2": 500},
                )
            msg = str(exc_info.value)
            assert "SERIAL_DISCONNECTED" in msg
            assert SCREENSHOT_CONFIRM_HINT in msg
            assert RELEASE_ALL_UNCONFIRMED_HINT in msg
            # 1 次起点 move + 1 次 mouse_down + 1 次步进 move(失败) + 编排层 3 次 release_all (1 + retries=2)
            assert [f["cmd"] for f in port_b.sent_frames[before:]] == [
                "move",
                "mouse_down",
                "move",
                "release_all",
                "release_all",
                "release_all",
            ]

    asyncio.run(_run_mid_move_blackout())

    # 场景 C：mouse_drag 中的 mouse_down 自身超时且串口死锁：
    #         传输层已完成 1 + retries=2 共 3 次 release_all 尝试并置 release_all_attempted=True，
    #         server.py 编排层绝不能再叠加第二轮（避免变成 6 次阻塞重试）
    in_drag_c = False

    def _mouse_down_timeout_blackout(frame: dict[str, Any]) -> bytes:
        nonlocal in_drag_c
        if frame["cmd"] == "mouse_down":
            in_drag_c = True
            return b""
        if in_drag_c and frame["cmd"] == "release_all":
            return b""
        return ScriptedSerialPort._default_ok_responder(frame)

    port_c = ScriptedSerialPort(_mouse_down_timeout_blackout)
    tx_c = SerialTransport("/dev/ttyUSB0", serial_io=port_c, release_all_retries=2)
    server_c = create_server(
        Settings(mode="mock", log_file=tmp_path / "drag_no_double.log"),
        capture=cap,
        transport=tx_c,
    )

    async def _run_mouse_down_no_double_stack() -> None:
        nonlocal in_drag_c
        async with Client(server_c) as client:
            before = len(port_c.sent_frames)
            with pytest.raises(ToolError) as exc_info:
                await client.call_tool(
                    "mouse_drag",
                    {"x1": 200, "y1": 200, "x2": 600, "y2": 600},
                )
            in_drag_c = False
            msg = str(exc_info.value)
            assert SCREENSHOT_CONFIRM_HINT in msg
            assert RELEASE_ALL_UNCONFIRMED_HINT in msg
            # 严格只有 3 次 release_all（仅传输层一轮 1 + 2），绝无编排层重复叠加的额外 3 次
            assert [f["cmd"] for f in port_c.sent_frames[before:]] == [
                "move",
                "mouse_down",
                "release_all",
                "release_all",
                "release_all",
            ]

    asyncio.run(_run_mouse_down_no_double_stack())

    # 场景 D：mouse_down 之后的步进 move 收到固件显式错误回执 ok=false (如 OTG 线中途松脱 USB_NOT_MOUNTED)，
    #         传输层正常返回 TransportResponse(ok=False)，编排层检测到失败立即补发 release_all 并附带 screenshot 提示
    move_count_d = 0

    def _mid_drag_unmounted(frame: dict[str, Any]) -> bytes:
        nonlocal move_count_d
        if frame["cmd"] == "move":
            move_count_d += 1
            if move_count_d == 2:
                return encode_jsonl(
                    {
                        "id": frame["id"],
                        "ok": False,
                        "err": ErrorCode.USB_NOT_MOUNTED.value,
                        "msg": "Target USB unplugged during drag",
                    }
                )
        return ScriptedSerialPort._default_ok_responder(frame)

    port_d = ScriptedSerialPort(_mid_drag_unmounted)
    tx_d = SerialTransport("/dev/ttyUSB0", serial_io=port_d, release_all_retries=2)
    server_d = create_server(
        Settings(mode="mock", log_file=tmp_path / "drag_unmounted.log"),
        capture=cap,
        transport=tx_d,
    )

    async def _run_mid_move_ok_false() -> None:
        async with Client(server_d) as client:
            before = len(port_d.sent_frames)
            with pytest.raises(ToolError) as exc_info:
                await client.call_tool(
                    "mouse_drag",
                    {"x1": 150, "y1": 150, "x2": 450, "y2": 150},
                )
            msg = str(exc_info.value)
            assert "USB_NOT_MOUNTED" in msg
            assert SCREENSHOT_CONFIRM_HINT in msg
            assert [f["cmd"] for f in port_d.sent_frames[before:]] == [
                "move",
                "mouse_down",
                "move",
                "release_all",
            ]

    asyncio.run(_run_mid_move_ok_false())
    cap.close()


def test_mouse_drag_mid_unmounted_includes_controlled_recovery_hint(
    tmp_path: Path,
) -> None:
    """验证 mouse_drag 中途（已 mouse_down）收到 USB_NOT_MOUNTED 时附带受控恢复提示与统一 release_all 口径。"""
    cap = MockCapture()
    cap.start()

    move_count = 0

    def _responder(frame: dict[str, Any]) -> bytes:
        nonlocal move_count
        if frame["cmd"] == "move":
            move_count += 1
            if move_count == 2:
                return encode_jsonl(
                    {
                        "id": frame["id"],
                        "ok": False,
                        "err": ErrorCode.USB_NOT_MOUNTED.value,
                        "msg": "HID device not mounted on target PC",
                    }
                )
        return ScriptedSerialPort._default_ok_responder(frame)

    port = ScriptedSerialPort(_responder)
    tx = SerialTransport("/dev/ttyUSB0", serial_io=port, release_all_retries=2)
    server = create_server(
        Settings(mode="mock", log_file=tmp_path / "drag_mid_unmounted_hint.log"),
        capture=cap,
        transport=tx,
    )

    async def _run() -> None:
        async with Client(server) as client:
            before = len(port.sent_frames)
            with pytest.raises(ToolError) as exc_info:
                await client.call_tool(
                    "mouse_drag",
                    {"x1": 150, "y1": 150, "x2": 450, "y2": 150},
                )
            msg = str(exc_info.value)
            assert "USB_NOT_MOUNTED" in msg
            assert "拖拽中途" in msg
            assert "按当时挂载状态完成本地清理及/或释放报告发送" in msg
            assert "不证明目标机已释放按键或拖拽捕获" in msg
            assert "device_status" in msg
            assert "screenshot" in msg
            assert "切勿重发原拖拽" in msg
            assert "受控点击" in msg
            assert SCREENSHOT_CONFIRM_HINT in msg
            assert [f["cmd"] for f in port.sent_frames[before:]] == [
                "move",
                "mouse_down",
                "move",
                "release_all",
            ]

    asyncio.run(_run())
    cap.close()


def test_mouse_drag_initial_move_unmounted_omits_mid_drag_hint(
    tmp_path: Path,
) -> None:
    """验证 mouse_drag 起始 move 就收到 USB_NOT_MOUNTED（尚未进入按下态）时不误报「拖拽中途」提示。"""
    cap = MockCapture()
    cap.start()

    def _responder(frame: dict[str, Any]) -> bytes:
        if frame["cmd"] == "move":
            return encode_jsonl(
                {
                    "id": frame["id"],
                    "ok": False,
                    "err": ErrorCode.USB_NOT_MOUNTED.value,
                    "msg": "HID device not mounted on target PC",
                }
            )
        return ScriptedSerialPort._default_ok_responder(frame)

    port = ScriptedSerialPort(_responder)
    tx = SerialTransport("/dev/ttyUSB0", serial_io=port, release_all_retries=2)
    server = create_server(
        Settings(mode="mock", log_file=tmp_path / "drag_init_unmounted.log"),
        capture=cap,
        transport=tx,
    )

    async def _run() -> None:
        async with Client(server) as client:
            before = len(port.sent_frames)
            with pytest.raises(ToolError) as exc_info:
                await client.call_tool(
                    "mouse_drag",
                    {"x1": 150, "y1": 150, "x2": 450, "y2": 150},
                )
            msg = str(exc_info.value)
            assert "USB_NOT_MOUNTED" in msg
            assert "拖拽中途" not in msg
            assert "受控点击" not in msg
            assert [f["cmd"] for f in port.sent_frames[before:]] == [
                "move",
                "release_all",
            ]

    asyncio.run(_run())
    cap.close()


def test_no_cross_call_same_id_deduplication_and_mismatched_id_protection(
    tmp_path: Path,
) -> None:
    """验证严禁跨调用同 id 幂等去重、每次发送严格递增新 id，以及错位回执 id 防串包与旧缓冲清理。"""
    cap = MockCapture()
    cap.start()

    fail_first_click_only = True

    def _responder(frame: dict[str, Any]) -> bytes:
        nonlocal fail_first_click_only
        if frame["cmd"] == "click" and fail_first_click_only:
            fail_first_click_only = False
            return b""  # 第 1 次点击超时
        return ScriptedSerialPort._default_ok_responder(frame)

    # 预置一条上次遗留在串口 RX 缓冲里的脏帧，验证发送前 reset_input_buffer 会将其清除
    port = ScriptedSerialPort(
        _responder,
        stale_rx_chunks=[b'{"id":999,"ok":true}\n'],
    )
    tx = SerialTransport("/dev/ttyUSB0", serial_io=port, release_all_retries=2)
    server = create_server(
        Settings(mode="mock", log_file=tmp_path / "no_dedup.log"),
        capture=cap,
        transport=tx,
    )

    async def _run_reinvocation_flow() -> None:
        async with Client(server) as client:
            # 1. 第 1 次点击 (500, 500) 超时：下发 id=2(click) -> 超时 -> 自动补发 id=3(release_all)
            with pytest.raises(ToolError, match="SERIAL_TIMEOUT"):
                await client.call_tool("mouse_click", {"x": 500, "y": 500})

            # 2. 调用方按提示先调用 screenshot，随后决定重新点击同一坐标 (500, 500)，并紧接着再有意点击一次 (500, 500)
            await client.call_tool("screenshot", {})
            res_retry = json.loads(
                (await client.call_tool("mouse_click", {"x": 500, "y": 500})).content[0].text
            )
            res_second = json.loads(
                (await client.call_tool("mouse_click", {"x": 500, "y": 500})).content[0].text
            )
            assert res_retry["ok"] is True
            assert res_second["ok"] is True

    asyncio.run(_run_reinvocation_flow())

    # 校验全程每条物理串口帧 id 严格连续递增 (1..N)，绝不重用超时帧 id，也绝不因参数相同而去重拦截第二次点击
    all_ids = [f["id"] for f in port.sent_frames]
    assert all_ids == list(range(1, len(port.sent_frames) + 1))
    click_frames = [f for f in port.sent_frames if f["cmd"] == "click"]
    assert [f["id"] for f in click_frames] == [2, 4, 5]
    assert port.reset_input_count == len(port.sent_frames)

    # 3. 验证防串包：若固件迟到的旧回执（id=1）在补发 release_all（id=2）期间才到达串口：
    #    SerialTransport 必须拒绝错位 id=1（绝不把 click 的迟到回执误判为 release_all 成功），
    #    并继续下一轮重试（id=3）直到收到真正匹配 id=3 的 release_all 回执
    def _late_reply_mixup_responder(frame: dict[str, Any]) -> bytes:
        req_id = frame["id"]
        if frame["cmd"] == "hotkey":
            return b""  # id=1 超时
        if frame["cmd"] == "release_all" and req_id == 2:
            # 模拟 id=1 的迟到回执串入 id=2 的读取窗口
            return encode_jsonl({"id": 1, "ok": True})
        return encode_jsonl({"id": req_id, "ok": True})

    mixup_port = ScriptedSerialPort(_late_reply_mixup_responder)
    mixup_tx = SerialTransport(
        "/dev/ttyUSB0", serial_io=mixup_port, release_all_retries=2
    )
    with pytest.raises(TransportError) as mixup_exc:
        mixup_tx.send_command("hotkey", {"keys": ["alt", "f4"]})
    assert mixup_exc.value.code == ErrorCode.SERIAL_TIMEOUT
    assert mixup_exc.value.release_all_attempted is True
    assert mixup_exc.value.release_all_succeeded is True
    assert [(f["id"], f["cmd"]) for f in mixup_port.sent_frames] == [
        (1, "hotkey"),
        (2, "release_all"),  # 收到错位 id=1 被判无效，继续重试
        (3, "release_all"),  # 收到匹配 id=3 真正确认释放
    ]

    # 3b. 验证真实串口竞态恢复：当迟到的旧回执（id=1）与当前 release_all（id=2）的真实回执背靠背排队在 RX 缓冲中时，
    #     SerialTransport 会滤除 id < req_id 的迟到回执并在同一轮内成功读到匹配的 id=2 回执，不产生后续一拍错位
    class _BackToBackLateReplyPort(ScriptedSerialPort):
        def write(self, data: bytes) -> int:
            parsed = json.loads(data.decode("utf-8"))
            self.raw_writes.append(bytes(data))
            self.recorded_timeouts.append(self.timeout)
            self.sent_frames.append(parsed)
            if parsed["cmd"] == "click":
                self._pending_reply.append(b"")
            elif parsed["cmd"] == "release_all":
                # 同一读窗口内先到达迟到的 id=1，紧跟当前匹配的 id=2
                self._pending_reply.append(encode_jsonl({"id": 1, "ok": True}))
                self._pending_reply.append(
                    encode_jsonl({"id": parsed["id"], "ok": True})
                )
            return len(data)

    btb_port = _BackToBackLateReplyPort()
    btb_tx = SerialTransport("/dev/ttyUSB0", serial_io=btb_port, release_all_retries=2)
    with pytest.raises(TransportError) as btb_exc:
        btb_tx.send_command("click", {"x": 50, "y": 60, "btn": "left", "clicks": 1})
    assert btb_exc.value.release_all_attempted is True
    assert btb_exc.value.release_all_succeeded is True
    assert [(f["id"], f["cmd"]) for f in btb_port.sent_frames] == [
        (1, "click"),
        (2, "release_all"),
    ]

    # 4. 验证原指令直接收到错位 id、损坏 JSON 或超 512B 脏帧时：报 INVALID_JSON、绝不重发原指令、立即补发 release_all
    for bad_wire in (
        encode_jsonl({"id": 999, "ok": True}),
        b'{"ok":true}\n',  # 缺失 id (id=None != req_id)
        b"not-valid-json\n",
        b"x" * (MAX_JSONL_BYTES + 5) + b"\n",
    ):
        corrupt_port = ScriptedSerialPort(
            lambda frame, raw=bad_wire: (
                raw
                if frame["cmd"] == "click"
                else encode_jsonl({"id": frame["id"], "ok": True})
            )
        )
        corrupt_tx = SerialTransport("/dev/ttyUSB0", serial_io=corrupt_port)
        with pytest.raises(TransportError) as c_exc:
            corrupt_tx.send_command(
                "click", {"x": 100, "y": 100, "btn": "left", "clicks": 1}
            )
        assert c_exc.value.code == ErrorCode.INVALID_JSON
        assert c_exc.value.may_have_taken_effect is True
        assert c_exc.value.release_all_attempted is True
        assert c_exc.value.release_all_succeeded is True
        assert SCREENSHOT_CONFIRM_HINT in c_exc.value.message
        assert [f["cmd"] for f in corrupt_port.sent_frames] == ["click", "release_all"]

    cap.close()


def test_serial_transport_boundaries_fault_hook_concurrency_and_deferred_connect() -> None:
    """验证 SerialTransport 参数/未连接失败路径、fault_injector 钩子、status/close 及并发互斥锁串行化。"""
    # 1. 构造参数严格校验失败路径
    with pytest.raises(ValueError, match="port"):
        SerialTransport("/dev/ttyUSB0\x00")
    with pytest.raises(ValueError, match="port"):
        SerialTransport(123)  # type: ignore[arg-type]

    for bad_baud in (0, -115200, True, 115200.0):
        with pytest.raises(ValueError, match="baud_rate"):
            SerialTransport("/dev/ttyUSB0", baud_rate=bad_baud)  # type: ignore[arg-type]

    for bad_timeout in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="default_timeout_s"):
            SerialTransport("/dev/ttyUSB0", default_timeout_s=bad_timeout)  # type: ignore[arg-type]

    for bad_retries in (-1, 6, True, 2.0, "2"):
        with pytest.raises(ValueError, match="release_all_retries"):
            SerialTransport("/dev/ttyUSB0", release_all_retries=bad_retries)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="release_all_retries"):
            MockTransport(release_all_retries=bad_retries)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="fault_injector"):
        SerialTransport("/dev/ttyUSB0", fault_injector="not_callable")  # type: ignore[arg-type]

    # 2. 未注入 serial_io 且设备不存在时：connect() 打开失败报 SERIAL_DISCONNECTED；未连接发送同样报 SERIAL_DISCONNECTED 且 0 字节写出
    unconnected_tx = SerialTransport("/dev/nonexistent_ai_peripheral_tty0")
    assert unconnected_tx.connected is False
    assert unconnected_tx.status().connected is False
    assert unconnected_tx.release_all_best_effort() is None
    unconnected_tx.close()  # 未连接 close 安全无副作用

    with pytest.raises(TransportError) as open_exc:
        unconnected_tx.connect()
    assert open_exc.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert open_exc.value.may_have_taken_effect is False
    assert unconnected_tx.connected is False

    with pytest.raises(TransportError) as disc_exc:
        unconnected_tx.send_command(
            "click", {"x": 0, "y": 0, "btn": "left", "clicks": 1}
        )
    assert disc_exc.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert disc_exc.value.may_have_taken_effect is False
    assert disc_exc.value.release_all_attempted is False
    assert SCREENSHOT_CONFIRM_HINT not in disc_exc.value.message

    # 3. 本地协议参数与 >512B 帧拦截：connect() 后先补发 1 次 release_all，此后非法请求不得写出任何额外字节或消耗递增 id
    port = ScriptedSerialPort()
    tx = SerialTransport("/dev/ttyUSB0", serial_io=port)
    tx.connect()  # 已打开的注入流 connect() 正常通过并补发初始 release_all
    assert [f["cmd"] for f in port.sent_frames] == ["release_all"]
    baseline_next_id = tx.next_id

    for bad_call in (
        ("", None),
        ("   ", None),
        ("ping", {"id": 99}),
        ("ping", {"cmd": "move"}),
        ("type", {"text": "z" * 600}),
    ):
        with pytest.raises(ProtocolError):
            tx.send_command(bad_call[0], bad_call[1])
    assert [f["cmd"] for f in port.sent_frames] == ["release_all"]
    assert tx.next_id == baseline_next_id

    # 4. 验证 set_fault_injector 动态注入与清除，以及 status() / close() 退出前自动补发 release_all
    st_ok = tx.status()
    assert st_ok.connected is True
    assert st_ok.backend == "serial"
    assert st_ok.usb_mounted is True
    assert st_ok.fw_version == "0.1.0"

    tx.set_fault_injector(
        lambda f: TimeoutError("injected hook timeout") if f["cmd"] == "click" else None
    )
    with pytest.raises(TransportError) as hook_exc:
        tx.send_command("click", {"x": 10, "y": 20, "btn": "left", "clicks": 1})
    assert hook_exc.value.code == ErrorCode.SERIAL_TIMEOUT
    assert hook_exc.value.release_all_attempted is True
    assert hook_exc.value.release_all_succeeded is True

    tx.set_fault_injector(None)
    assert tx.send_command("move", {"x": 100, "y": 200}).ok is True

    tx.close()
    assert tx.connected is False
    assert port.close_count == 1
    assert port.sent_frames[-1]["cmd"] == "release_all"

    # 5. 验证多线程并发调用受 threading.Lock 严格串行化保护（绝不发生 write/readline 交错串包）
    active_in_wire = 0
    overlap_detected = False

    class _SlowSerialPort(ScriptedSerialPort):
        def write(self, data: bytes) -> int:
            nonlocal active_in_wire, overlap_detected
            active_in_wire += 1
            if active_in_wire > 1:
                overlap_detected = True
            return super().write(data)

        def readline(self, size: int = -1) -> bytes:
            nonlocal active_in_wire, overlap_detected
            time.sleep(0.01)
            if active_in_wire != 1:
                overlap_detected = True
            active_in_wire -= 1
            return super().readline(size)

    slow_port = _SlowSerialPort()
    concurrent_tx = SerialTransport("/dev/ttyUSB0", serial_io=slow_port)
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            for step in range(3):
                resp = concurrent_tx.send_command(
                    "move", {"x": idx * 100 + step, "y": 500}
                )
                assert resp.ok is True
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert errors == []
    assert overlap_detected is False
    assert [f["id"] for f in slow_port.sent_frames] == list(range(1, 13))


def test_screenshot_confirm_hint_wording_forbids_resend_and_scopes_release_all() -> None:
    """回归断言：超时/异常提示文案禁止诱导重做、明确受控恢复路径，且不宣称 release_all 已解除目标机按键。"""
    assert "原动作可能已生效" in SCREENSHOT_CONFIRM_HINT
    assert "禁止重发原指令" in SCREENSHOT_CONFIRM_HINT
    assert "screenshot" in SCREENSHOT_CONFIRM_HINT
    assert "受控恢复" in SCREENSHOT_CONFIRM_HINT
    assert "release_all" in SCREENSHOT_CONFIRM_HINT
    assert "清理固件态" in SCREENSHOT_CONFIRM_HINT
    assert "受控点击" in SCREENSHOT_CONFIRM_HINT
    assert "交人工处理" in SCREENSHOT_CONFIRM_HINT
    assert "重做" not in SCREENSHOT_CONFIRM_HINT
    assert "已释放目标机" not in SCREENSHOT_CONFIRM_HINT

    port = ScriptedSerialPort(lambda _frame: b"")
    tx = SerialTransport("/dev/ttyUSB0", serial_io=port, release_all_retries=0)
    with pytest.raises(TransportError) as exc_info:
        tx.send_command("hotkey", {"keys": ["enter"]})
    msg = exc_info.value.message
    assert "禁止重发原指令" in msg
    assert "受控恢复" in msg
    assert "release_all" in msg
    assert "受控点击" in msg
    assert "重做" not in msg
