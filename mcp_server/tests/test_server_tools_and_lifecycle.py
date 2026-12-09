"""第 4 项单元测试与 stdio 进程级联调测试：9 个 MCP 工具、文件日志与启动/退出生命周期。"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Iterator
import io
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from fastmcp import Client
from fastmcp.exceptions import ToolError
from PIL import Image, JpegImagePlugin
import pytest

from ai_peripheral_mcp.capture.mock_cap import MARKER_RED, MockCapture
from ai_peripheral_mcp.config import ConfigError, Settings
from ai_peripheral_mcp.protocol import (
    HID_ABS_COORD_MAX,
    ErrorCode,
    TransportError,
    TransportResponse,
    norm_to_hid,
    norm_to_pixel,
)
from ai_peripheral_mcp.server import (
    LOGGER_NAME,
    TOOL_NAMES,
    configure_logging,
    create_server,
)
from ai_peripheral_mcp.transport.base import TransportStatus
from ai_peripheral_mcp.transport.mock_tx import MockTransport


@pytest.fixture(autouse=True)
def _isolate_operation_logger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """隔离默认用户状态目录并清理全局操作日志 Handler，防止跨用例残留或污染宿主机家目录。"""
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


def _parse_log_events(log_file: Path) -> list[dict[str, Any]]:
    """解析本地操作日志文件中的每行结构化 JSON 事件。"""
    assert log_file.exists(), f"Expected log file to exist: {log_file}"
    events: list[dict[str, Any]] = []
    for raw_line in log_file.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.split(" | ", 2)
        assert len(parts) == 3, f"Unexpected log line format: {raw_line!r}"
        events.append(json.loads(parts[2]))
    return events


def test_all_nine_tools_complete_invocation_in_mock_mode(tmp_path: Path) -> None:
    """验收 1：9 个工具在 Mock 模式下均可完整调用，参数换算、分片、动态超时与回执正确。"""
    log_path = tmp_path / "all_tools.log"
    cap = MockCapture()
    cap.start()

    recorded_timeouts: list[tuple[str, float | None]] = []

    class _TrackingMockTransport(MockTransport):
        def send_command(
            self,
            cmd: str,
            params: dict[str, Any] | None = None,
            *,
            timeout_s: float | None = None,
        ) -> TransportResponse:
            recorded_timeouts.append((cmd, timeout_s))
            return super().send_command(cmd, params, timeout_s=timeout_s)

    tx = _TrackingMockTransport(cap)
    tx.connect()
    settings = Settings(mode="mock", command_timeout_s=3.0, log_file=log_path)
    server = create_server(settings, capture=cap, transport=tx)

    async def _run() -> None:
        async with Client(server) as client:
            tools = await client.list_tools()
            assert [t.name for t in tools] == list(TOOL_NAMES)

            screenshot_tool = next(t for t in tools if t.name == "screenshot")
            screenshot_description = screenshot_tool.description or ""
            assert "region" in screenshot_description and "output=" in screenshot_description

            # 1. device_status
            st = json.loads((await client.call_tool("device_status", {})).content[0].text)
            assert st["ready"] is True
            assert st["mode"] == "mock"

            # 2. mouse_move（含越界 clamp 验证）
            mv_center = json.loads(
                (await client.call_tool("mouse_move", {"x": 500, "y": 500})).content[0].text
            )
            assert mv_center == {
                "ok": True,
                "x": 500,
                "y": 500,
                "hid_x": 16384,
                "hid_y": 16384,
            }
            mv_clamp = json.loads(
                (await client.call_tool("mouse_move", {"x": -50, "y": 1200})).content[0].text
            )
            assert mv_clamp == {
                "ok": True,
                "x": 0,
                "y": 1000,
                "hid_x": 0,
                "hid_y": HID_ABS_COORD_MAX,
            }

            # 3. mouse_click（右键双击）
            clk = json.loads(
                (
                    await client.call_tool(
                        "mouse_click",
                        {"x": 200, "y": 300, "button": "right", "clicks": 2},
                    )
                ).content[0].text
            )
            assert clk["ok"] is True
            assert clk["button"] == "right" and clk["clicks"] == 2
            assert (clk["hid_x"], clk["hid_y"]) == norm_to_hid(200, 300)

            # 4. mouse_drag（同点拖拽 steps=1 与跨区右键拖拽）
            zero_drag = json.loads(
                (
                    await client.call_tool(
                        "mouse_drag",
                        {"x1": 400, "y1": 400, "x2": 400, "y2": 400, "button": "right"},
                    )
                ).content[0].text
            )
            assert zero_drag["ok"] is True and zero_drag["steps"] == 1

            # 5. mouse_scroll（原地滚动 + 先移动再滚动，覆盖极值 -127 / 127）
            scr_in_place = json.loads(
                (await client.call_tool("mouse_scroll", {"delta": -127})).content[0].text
            )
            assert scr_in_place == {"ok": True, "delta": -127, "moved": False}

            scr_with_move = json.loads(
                (
                    await client.call_tool(
                        "mouse_scroll", {"delta": 127, "x": 600, "y": 700}
                    )
                ).content[0].text
            )
            assert scr_with_move["ok"] is True
            assert scr_with_move["moved"] is True
            assert (scr_with_move["hid_x"], scr_with_move["hid_y"]) == norm_to_hid(
                600, 700
            )

            # 6. type_text（含引号/反斜杠转义字符及 >128 字符自动分片 + 动态超时放宽）
            long_text = ('Hello "MCP" \\ world! ' * 15)[:300]
            assert len(long_text) == 300
            tp = json.loads(
                (await client.call_tool("type_text", {"text": long_text})).content[0].text
            )
            assert tp == {"ok": True, "length": 300, "chunks": 3}

            # 7. key_press（单键与 6 键上限组合）
            kp1 = json.loads(
                (await client.call_tool("key_press", {"keys": ["enter"]})).content[0].text
            )
            assert kp1 == {"ok": True, "keys": ["enter"]}

            kp6 = json.loads(
                (
                    await client.call_tool(
                        "key_press",
                        {"keys": ["ctrl", "alt", "shift", "meta", "f12", "space"]},
                    )
                ).content[0].text
            )
            assert kp6 == {
                "ok": True,
                "keys": ["ctrl", "alt", "shift", "meta", "f12", "space"],
            }

            # 8. screenshot（全屏 + region 裁剪，验证之前 mouse_move/click 的视觉落点）
            full_shot = await client.call_tool("screenshot", {})
            assert len(full_shot.content) == 2
            crop_shot = await client.call_tool(
                "screenshot", {"region": [480, 480, 520, 520]}
            )
            assert len(crop_shot.content) == 2

            # 9. release_all（先人工制造按下态，验证工具调用清空按下态）
            tx.send_command("mouse_down", {"btn": "left"})
            assert tx.pressed_mouse_buttons == frozenset({"left"})
            rel = json.loads(
                (await client.call_tool("release_all", {})).content[0].text
            )
            assert rel == {"ok": True}
            assert tx.pressed_mouse_buttons == frozenset()

    asyncio.run(_run())

    # 验证长文本 3 个分片拼回完全一致，且单分片动态超时均大于基础超时 3.0s
    typed_frames = [f["text"] for f in tx.sent_frames if f["cmd"] == "type"]
    assert [len(chunk) for chunk in typed_frames] == [128, 128, 44]
    type_timeouts = [t for cmd, t in recorded_timeouts if cmd == "type"]
    assert len(type_timeouts) == 3
    assert all(t is not None and t > 3.0 for t in type_timeouts)
    assert type_timeouts[0] == type_timeouts[1] > type_timeouts[2]  # type: ignore[operator]

    # 验证 mouse_move(500,500) 落点已在底图中心渲染纯红标记
    rendered = cap.get_latest_frame()
    cx, cy = norm_to_pixel(500, 500, 1920, 1080)
    assert rendered.getpixel((cx, cy)) == MARKER_RED

    tx.close()
    cap.close()


def test_tools_failure_paths_validation_no_retry_and_drag_contract(
    tmp_path: Path,
) -> None:
    """失败路径：严格参数拒绝、超时不重发、type_text 分片中断、mouse_drag 编排层防叠加释放契约。"""
    cap = MockCapture()
    cap.start()
    tx = MockTransport(cap)
    tx.connect()
    server = create_server(
        Settings(mode="mock", log_file=tmp_path / "failures.log"),
        capture=cap,
        transport=tx,
    )

    async def _run_validation_failures() -> None:
        async with Client(server) as client:
            baseline = len(tx.sent_frames)

            # 1. 严格输入校验：禁止 bool / float / str 静默强转为整数坐标
            for bad_move in (
                {"x": True, "y": 100},
                {"x": 100, "y": False},
                {"x": 12.5, "y": 100},
                {"x": "100", "y": 100},
            ):
                with pytest.raises(ToolError):
                    await client.call_tool("mouse_move", bad_move)

            # 2. mouse_click / mouse_drag 非法按键或点击次数
            for bad_click in (
                {"x": 100, "y": 100, "button": "side"},
                {"x": 100, "y": 100, "clicks": 0},
                {"x": 100, "y": 100, "clicks": 3},
                {"x": 100, "y": 100, "clicks": True},
            ):
                with pytest.raises(ToolError):
                    await client.call_tool("mouse_click", bad_click)

            # mouse_drag 仅允许 left / right，不允许 middle
            with pytest.raises(ToolError):
                await client.call_tool(
                    "mouse_drag",
                    {"x1": 0, "y1": 0, "x2": 100, "y2": 100, "button": "middle"},
                )

            # 3. mouse_scroll 越界 delta 与半边坐标 (x/y 只传其一)
            for bad_scroll in (
                {"delta": -128},
                {"delta": 128},
                {"delta": True},
                {"delta": -3, "x": 200},
                {"delta": -3, "y": 200},
            ):
                with pytest.raises(ToolError):
                    await client.call_tool("mouse_scroll", bad_scroll)

            # 4. type_text 空串、中文、换行控制字符（含在第二个分片末尾混入中文，必须整串原子拦截、0 帧发出）
            for bad_text in ("", "你好世界", "hello\nworld", "a" * 200 + "中"):
                with pytest.raises(ToolError, match="ASCII|empty"):
                    await client.call_tool("type_text", {"text": bad_text})

            # 5. key_press 空列表、超 6 键、大写键名、未知键名
            for bad_keys in (
                [],
                ["a", "b", "c", "d", "e", "f", "g"],
                ["CTRL", "c"],
                ["win", "r"],
            ):
                with pytest.raises(ToolError):
                    await client.call_tool("key_press", {"keys": bad_keys})

            # 以上所有本地校验错误均不得向串口发出任何一帧
            assert len(tx.sent_frames) == baseline

    asyncio.run(_run_validation_failures())
    tx.close()

    # 6. 验证 mouse_drag 编排层防叠加契约：
    # 当 mouse_down 超时且传输层已标记 release_all_attempted=True 时，编排层不得二次调用 release_all_best_effort
    class _MouseDownAlreadyReleasedTransport(MockTransport):
        def __init__(self) -> None:
            super().__init__()
            self.release_calls = 0

        def release_all_best_effort(self) -> TransportResponse | None:
            self.release_calls += 1
            return super().release_all_best_effort()

        def send_command(
            self,
            cmd: str,
            params: dict[str, Any] | None = None,
            *,
            timeout_s: float | None = None,
        ) -> TransportResponse:
            if cmd == "mouse_down":
                # 模拟传输层内部已完成一次有限重试释放但全部失败
                self.release_calls += 1
                raise TransportError(
                    ErrorCode.SERIAL_TIMEOUT,
                    "mouse_down timed out on UART",
                    may_have_taken_effect=True,
                    release_all_attempted=True,
                    release_all_succeeded=False,
                )
            return super().send_command(cmd, params, timeout_s=timeout_s)

    dedup_tx = _MouseDownAlreadyReleasedTransport()
    dedup_tx.connect()
    dedup_server = create_server(
        Settings(mode="mock", log_file=tmp_path / "dedup.log"),
        capture=cap,
        transport=dedup_tx,
    )

    async def _run_dedup_drag() -> None:
        async with Client(dedup_server) as client:
            calls_after_startup = dedup_tx.release_calls
            assert calls_after_startup == 1  # lifespan startup

            with pytest.raises(ToolError) as exc_info:
                await client.call_tool(
                    "mouse_drag", {"x1": 100, "y1": 100, "x2": 400, "y2": 400}
                )
            msg = str(exc_info.value)
            assert "screenshot" in msg
            assert "固件看门狗" in msg
            # 仅传输层计入的 1 次尝试，编排层未重复叠加调用 release_all_best_effort
            assert dedup_tx.release_calls == calls_after_startup + 1

    asyncio.run(_run_dedup_drag())
    dedup_tx.close()

    # 6b. 验证 mouse_drag 最后一步 mouse_up 失败时，编排层同样立即补发 release_all 清理按下态
    class _FailMouseUpTransport(MockTransport):
        def send_command(
            self,
            cmd: str,
            params: dict[str, Any] | None = None,
            *,
            timeout_s: float | None = None,
        ) -> TransportResponse:
            if cmd == "mouse_up":
                raise TransportError(
                    ErrorCode.SERIAL_TIMEOUT,
                    "mouse_up timed out on UART",
                    may_have_taken_effect=True,
                )
            return super().send_command(cmd, params, timeout_s=timeout_s)

    up_fail_tx = _FailMouseUpTransport(cap)
    up_fail_tx.connect()
    up_fail_server = create_server(
        Settings(mode="mock", log_file=tmp_path / "up_fail.log"),
        capture=cap,
        transport=up_fail_tx,
    )

    async def _run_up_fail_drag() -> None:
        async with Client(up_fail_server) as client:
            before_drag = len(up_fail_tx.sent_frames)
            with pytest.raises(ToolError, match="mouse_up timed out"):
                await client.call_tool(
                    "mouse_drag", {"x1": 200, "y1": 200, "x2": 200, "y2": 200}
                )
            tail = [f["cmd"] for f in up_fail_tx.sent_frames[before_drag:]]
            assert tail == ["move", "mouse_down", "move", "release_all"]
            assert up_fail_tx.pressed_mouse_buttons == frozenset()

    asyncio.run(_run_up_fail_drag())
    up_fail_tx.close()

    # 7. 验证 type_text 多分片中途超时：绝不重发失败分片、绝不继续发后续分片，并提示已完成分片数与 screenshot
    class _FailSecondTypeChunkTransport(MockTransport):
        def __init__(self) -> None:
            super().__init__()
            self.type_attempts = 0

        def send_command(
            self,
            cmd: str,
            params: dict[str, Any] | None = None,
            *,
            timeout_s: float | None = None,
        ) -> TransportResponse:
            if cmd == "type":
                self.type_attempts += 1
                if self.type_attempts == 2:
                    raise TransportError(
                        ErrorCode.SERIAL_TIMEOUT,
                        "UART timeout on chunk 2",
                        may_have_taken_effect=True,
                    )
            return super().send_command(cmd, params, timeout_s=timeout_s)

    chunk_tx = _FailSecondTypeChunkTransport()
    chunk_tx.connect()
    chunk_server = create_server(
        Settings(mode="mock", log_file=tmp_path / "chunk_fail.log"),
        capture=cap,
        transport=chunk_tx,
    )

    async def _run_chunk_fail() -> None:
        async with Client(chunk_server) as client:
            with pytest.raises(ToolError) as exc_info:
                await client.call_tool("type_text", {"text": "x" * 300})
            msg = str(exc_info.value)
            assert "1/3" in msg
            assert "screenshot" in msg
            # 第 1 片成功 + 第 2 片尝试 1 次即停，第 3 片绝不发送
            assert chunk_tx.type_attempts == 2

    asyncio.run(_run_chunk_fail())
    chunk_tx.close()

    # 8. 验证 release_all 工具在串口完全失联时明确报错（不伪造 ok=True），以及 ping 异常时 device_status.ready=False
    disconnected_tx = MockTransport()  # 故意不 connect()

    class _UnknownMountTransport(MockTransport):
        def status(self) -> TransportStatus:
            return TransportStatus(
                connected=True,
                backend="mock",
                usb_mounted=None,
                detail="ping returned malformed state",
            )

    unknown_tx = _UnknownMountTransport()
    unknown_tx.connect()

    disc_server = create_server(
        Settings(mode="mock", log_file=tmp_path / "disc.log"),
        capture=cap,
        transport=disconnected_tx,
    )
    unknown_server = create_server(
        Settings(mode="mock", log_file=tmp_path / "unknown.log"),
        capture=cap,
        transport=unknown_tx,
    )

    async def _run_disconnect_and_unknown_status() -> None:
        # 即使启动/退出期 release_all 返回 None，服务生命周期自身仍可正常启停（尽最大努力）
        async with Client(disc_server) as client:
            with pytest.raises(ToolError, match="SERIAL_DISCONNECTED"):
                await client.call_tool("release_all", {})

        async with Client(unknown_server) as client:
            st = json.loads(
                (await client.call_tool("device_status", {})).content[0].text
            )
            assert st["ready"] is False
            assert st["transport"]["usb_mounted"] is None

    asyncio.run(_run_disconnect_and_unknown_status())
    unknown_tx.close()
    cap.close()


def test_lifecycle_startup_shutdown_release_all_and_error_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验收 3：启动时与退出前自动尽最大努力 release_all，且启动中途失败不泄漏已打开的采集源。"""
    # 1. 验证连接建立失败时，已先启动的自有采集源在 finally 中被正确 close()
    closed_flags: list[bool] = []

    class _TrackedCapture(MockCapture):
        def close(self) -> None:
            closed_flags.append(True)
            super().close()

    monkeypatch.setattr("ai_peripheral_mcp.server.MockCapture", _TrackedCapture)

    class _ConnectFailingTransport(MockTransport):
        def connect(self) -> None:
            raise RuntimeError("Simulated serial port open failure")

    monkeypatch.setattr(
        "ai_peripheral_mcp.server.MockTransport",
        lambda *_args, **_kwargs: _ConnectFailingTransport(),
    )

    bad_server = create_server(
        Settings(mode="mock", log_file=tmp_path / "startup_fail.log"),
    )

    with pytest.raises(RuntimeError, match="Simulated serial port open failure"):

        async def _enter_bad() -> None:
            async with Client(bad_server):
                pass

        asyncio.run(_enter_bad())

    assert closed_flags == [True]

    # 2. 验证 release_all_best_effort 自身抛异常时，启动与退出仍尽最大努力不崩溃
    class _ExplodingReleaseTransport(MockTransport):
        def release_all_best_effort(self) -> TransportResponse | None:
            raise OSError("Unexpected I/O error during release_all")

    tracked_cap = _TrackedCapture()
    tracked_cap.start()
    exploding_tx = _ExplodingReleaseTransport(tracked_cap)
    exploding_tx.connect()
    resilient_server = create_server(
        Settings(mode="mock", log_file=tmp_path / "resilient.log"),
        capture=tracked_cap,
        transport=exploding_tx,
    )

    async def _run_resilient() -> None:
        async with Client(resilient_server) as client:
            res = json.loads(
                (await client.call_tool("mouse_move", {"x": 100, "y": 200})).content[0].text
            )
            assert res["ok"] is True

    asyncio.run(_run_resilient())
    events = _parse_log_events(tmp_path / "resilient.log")
    rel_events = [e for e in events if e.get("event") == "release_all_best_effort"]
    assert [(e["phase"], e["ok"]) for e in rel_events] == [
        ("startup", False),
        ("shutdown", False),
    ]
    exploding_tx.close()
    tracked_cap.close()


def test_operation_logging_file_only_never_pollutes_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验收 4：操作日志记录时间、参数、耗时与结果/错误，只写本地文件，绝不污染 stdout。"""
    # 1. configure_logging 非法路径失败路径（非 Path、空路径、目录指代、已存在目录）
    for bad_arg in ("not_a_path", None, 123):
        with pytest.raises(ConfigError):
            configure_logging(bad_arg)  # type: ignore[arg-type]

    for bad_path in (Path(""), Path("."), Path(".."), Path("bad\x00.log"), tmp_path):
        with pytest.raises(ConfigError):
            configure_logging(bad_path)

    # 2. 在 root logger 上故意挂载 stdout StreamHandler 设下陷阱，验证 propagate=False 完全隔离；
    #    同时验证：即使当前工作目录只读，默认相对路径 logs/ai_peripheral_mcp.log 仍锚定到用户状态目录成功落盘
    readonly_cwd = tmp_path / "readonly_cwd"
    readonly_cwd.mkdir()
    state_root = tmp_path / "user_state_root"
    monkeypatch.setenv("XDG_STATE_HOME", str(state_root))

    root_logger = logging.getLogger()
    stdout_trap = logging.StreamHandler(sys.stdout)
    root_logger.addHandler(stdout_trap)
    try:
        readonly_cwd.chmod(0o555)
        monkeypatch.chdir(readonly_cwd)
        expected_state_log = (
            state_root / "ai-peripheral-mcp" / "logs" / "ai_peripheral_mcp.log"
        )
        configure_logging(Path("logs/ai_peripheral_mcp.log"))

        server = create_server()

        async def _exercise() -> None:
            async with Client(server) as client:
                await client.call_tool("mouse_move", {"x": 300, "y": 400})
                await client.call_tool("screenshot", {})
                with pytest.raises(ToolError):
                    await client.call_tool("key_press", {"keys": ["INVALID"]})

        asyncio.run(_exercise())

        captured_io = capsys.readouterr()
        assert captured_io.out == "", f"stdout was polluted: {captured_io.out!r}"
        assert not (readonly_cwd / "logs").exists()

        events = _parse_log_events(expected_state_log)
        tool_events = [e for e in events if e.get("event") == "tool_call"]
        assert [e["tool"] for e in tool_events] == [
            "mouse_move",
            "screenshot",
            "key_press",
        ]

        move_ev, shot_ev, err_ev = tool_events
        assert move_ev["ok"] is True
        assert move_ev["params"] == {"x": 300, "y": 400}
        assert isinstance(move_ev["duration_ms"], (int, float)) and move_ev["duration_ms"] >= 0
        assert isinstance(move_ev["timestamp"], str) and "T" in move_ev["timestamp"]
        assert move_ev["result"]["ok"] is True

        # screenshot 日志仅记录图像摘要，绝不把大块 base64 原文塞进日志文件
        assert shot_ev["ok"] is True
        assert shot_ev["result"][0]["type"] == "image"
        assert shot_ev["result"][0]["mime_type"] == "image/jpeg"
        assert shot_ev["result"][0]["base64_chars"] > 100
        assert "data" not in shot_ev["result"][0]

        # 失败调用同样完整落盘
        assert err_ev["ok"] is False
        assert err_ev["params"] == {"keys": ["INVALID"]}
        assert err_ev["error_code"] == "INVALID_ARG"

        # 3. 验证用户显式传入自定义相对路径时，按用户指定路径（相对当前可写工作目录）落盘
        writable_cwd = tmp_path / "writable_cwd"
        writable_cwd.mkdir()
        monkeypatch.chdir(writable_cwd)
        configure_logging(Path("custom_logs/my_ops.log"))
        custom_server = create_server()

        async def _exercise_custom() -> None:
            async with Client(custom_server) as client:
                await client.call_tool("release_all", {})

        asyncio.run(_exercise_custom())
        custom_events = _parse_log_events(writable_cwd / "custom_logs" / "my_ops.log")
        assert any(
            e.get("event") == "tool_call" and e.get("tool") == "release_all"
            for e in custom_events
        )
    finally:
        readonly_cwd.chmod(0o755)
        root_logger.removeHandler(stdout_trap)


def test_cli_stdio_startup_invocation_and_clean_shutdown(tmp_path: Path) -> None:
    """验收 5：PERIPHERAL_MODE=mock 下通过 `uv run ai-peripheral-mcp` 启动真实子进程走通 MCP stdio 与 SIGTERM 退出。"""
    mcp_server_dir = Path(__file__).resolve().parents[1]
    stdio_log = tmp_path / "stdio_subprocess.log"

    env = dict(os.environ)
    for k in list(env):
        if k.startswith("PERIPHERAL_"):
            del env[k]
    env["PERIPHERAL_MODE"] = "mock"
    env["PERIPHERAL_LOG_FILE"] = str(stdio_log)

    # 1. 启动 `uv run ai-peripheral-mcp` 子进程，手工走原生 JSON-RPC stdio 协议，
    #    直接断言 stdout 每一行都是纯正 JSON-RPC（零横幅、零日志污染），并验证 EOF 优雅退出
    proc = subprocess.Popen(
        ["uv", "run", "ai-peripheral-mcp"],
        cwd=mcp_server_dir,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def _send_rpc(msg: dict[str, Any]) -> None:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    def _recv_rpc() -> dict[str, Any]:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        assert line.endswith("\n"), f"Expected JSON-RPC line on stdout, got {line!r}"
        return json.loads(line)

    try:
        _send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-stdio", "version": "0.1.0"},
                },
            }
        )
        init_resp = _recv_rpc()
        assert init_resp["id"] == 1
        assert init_resp["result"]["serverInfo"]["name"] == "ai-peripheral-mcp"
        assert init_resp["result"]["serverInfo"]["version"] == "0.1.0"

        _send_rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})

        _send_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        list_resp = _recv_rpc()
        listed_names = [t["name"] for t in list_resp["result"]["tools"]]
        assert set(listed_names) == set(TOOL_NAMES) and len(listed_names) == len(TOOL_NAMES)

        _send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "mouse_move",
                    "arguments": {"x": 250, "y": 750},
                },
            }
        )
        call_resp = _recv_rpc()
        assert call_resp["id"] == 3
        assert call_resp["result"].get("isError", False) is False
        move_data = json.loads(call_resp["result"]["content"][0]["text"])
        assert move_data["ok"] is True and move_data["x"] == 250

        # 在 stdio 会话中触发一次参数错误调用，验证报错与日志记录同样绝不污染 stdout JSON-RPC 流
        _send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "key_press",
                    "arguments": {"keys": ["NOT_A_VALID_KEY"]},
                },
            }
        )
        err_call_resp = _recv_rpc()
        assert err_call_resp["id"] == 4
        assert err_call_resp["result"]["isError"] is True

        # 关闭 stdin 触发 EOF 正常退出，确认无任何多余非 JSON 输出残留
        proc.stdin.close()
        remaining_stdout = proc.stdout.read()
        assert remaining_stdout == ""
        exit_code = proc.wait(timeout=10.0)
        assert exit_code == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    stdio_events = _parse_log_events(stdio_log)
    event_types = [
        (e.get("event"), e.get("phase") or e.get("tool"))
        for e in stdio_events
    ]
    assert ("release_all_best_effort", "startup") in event_types
    assert ("server_startup", None) in event_types
    assert ("tool_call", "mouse_move") in event_types
    assert ("release_all_best_effort", "shutdown") in event_types
    assert ("server_shutdown", None) in event_types

    # 2. 真实复现客户端已建立连接、完成调用且保持 stdin 不关闭（子进程正阻塞在读下一行 JSON-RPC）时收到 SIGTERM：
    #    必须在有限时间内走完 lifespan finally，完成退出前 release_all 与 server_shutdown 落盘，绝不挂死；
    #    同时复用本 mock stdio 会话验证 PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING=444 端到端透传
    sigterm_log = tmp_path / "sigterm_subprocess.log"
    sigterm_env = dict(env)
    sigterm_env["PERIPHERAL_LOG_FILE"] = str(sigterm_log)
    sigterm_env["PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"] = "444"

    entry_script = Path(sys.executable).with_name("ai-peripheral-mcp")
    term_cmd = (
        [str(entry_script)]
        if entry_script.exists()
        else ["uv", "run", "ai-peripheral-mcp"]
    )
    term_proc = subprocess.Popen(
        term_cmd,
        cwd=mcp_server_dir,
        env=sigterm_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert term_proc.stdin is not None and term_proc.stdout is not None
    try:
        term_proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest-sigterm", "version": "0.1.0"},
                    },
                }
            )
            + "\n"
        )
        term_proc.stdin.flush()
        term_init = json.loads(term_proc.stdout.readline())
        assert term_init["id"] == 1

        term_proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        term_proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "mouse_move", "arguments": {"x": 500, "y": 500}},
                }
            )
            + "\n"
        )
        term_proc.stdin.flush()
        term_call = json.loads(term_proc.stdout.readline())
        assert term_call["id"] == 2
        assert term_call["result"].get("isError", False) is False

        term_proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "screenshot", "arguments": {}},
                }
            )
            + "\n"
        )
        term_proc.stdin.flush()
        shot_call = json.loads(term_proc.stdout.readline())
        assert shot_call["id"] == 3
        assert shot_call["result"].get("isError", False) is False
        shot_img_block = shot_call["result"]["content"][0]
        assert shot_img_block["mimeType"] == "image/jpeg"
        raw_jpeg = base64.b64decode(shot_img_block["data"])
        with Image.open(io.BytesIO(raw_jpeg)) as opened_shot:
            assert JpegImagePlugin.get_sampling(opened_shot) == 0

        # 刻意等待 150ms 且不关闭 stdin，确保服务端 100% 已回到阻塞式等待下一条输入的状态
        time.sleep(0.15)
        assert term_proc.poll() is None

        t_kill = time.monotonic()
        term_proc.terminate()
        term_code = term_proc.wait(timeout=3.0)
        elapsed_stop = time.monotonic() - t_kill
        assert term_code == 0
        assert elapsed_stop < 3.0
        assert term_proc.stdout.read() == ""
    finally:
        if term_proc.poll() is None:
            term_proc.kill()
            term_proc.wait(timeout=5.0)
        if term_proc.stdin is not None and not term_proc.stdin.closed:
            term_proc.stdin.close()

    term_events = _parse_log_events(sigterm_log)
    term_phases = [
        (e.get("event"), e.get("phase"), e.get("ok", e.get("release_all_ok")))
        for e in term_events
    ]
    assert ("release_all_best_effort", "startup", True) in term_phases
    assert any(
        e.get("event") == "tool_call" and e.get("tool") == "mouse_move"
        for e in term_events
    )
    assert ("release_all_best_effort", "shutdown", True) in term_phases
    assert any(e.get("event") == "server_shutdown" for e in term_events)

    # 3. 失败路径：PERIPHERAL_MODE=real 且缺失串口号 / 非法 JPEG 色度采样时 CLI 必须非零退出报错
    bad_env = dict(env)
    bad_env["PERIPHERAL_MODE"] = "real"
    bad_env.pop("PERIPHERAL_SERIAL_PORT", None)
    bad_res = subprocess.run(
        ["uv", "run", "ai-peripheral-mcp"],
        cwd=mcp_server_dir,
        env=bad_env,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert bad_res.returncode != 0
    assert "PERIPHERAL_SERIAL_PORT" in bad_res.stderr
    assert bad_res.stdout == ""

    bad_sub_env = dict(env)
    bad_sub_env["PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"] = "4:4:4"
    bad_sub_res = subprocess.run(
        ["uv", "run", "ai-peripheral-mcp"],
        cwd=mcp_server_dir,
        env=bad_sub_env,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert bad_sub_res.returncode != 0
    assert "PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING" in bad_sub_res.stderr
    assert bad_sub_res.stdout == ""
