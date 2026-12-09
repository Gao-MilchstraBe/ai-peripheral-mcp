"""第 6 项真实串口与采集卡驱动单元测试、PTY 内核串口联调、阻塞 grab 防挂死测试与 real 模式 9 工具闭环测试。

对照docs/design-v0.1.md 第 4.1–4.3、5、6、8.6 节：
1. ``SerialTransport`` 打开物理串口前先实例化未打开的 ``Serial()`` 并设 ``exclusive=True``：POSIX 上显式设 ``dtr=True``、``rts=True`` 再 ``open()``，打开后立即施加内核 ``TIOCEXCL`` 并清除 ``HUPCL``（任一步失败均关闭句柄并报错；已上板验证 Linux ``cdc_acm`` + CH343 反复开关、非 root 抢开及烧录后首开均不复位，物理拔插重枚举首开待另测）；非 POSIX（Windows，本轮未实测）保留 ``open()`` 前设 ``dtr=False``、``rts=False``；
   ``threading.Lock`` 严格一问一答，单调递增 ``id`` 并严格校验回执防串包；
2. 连上后、断线重连成功后均立即尽最大努力补发 ``release_all``；关闭退出前尽最大努力释放；
   断线异常绝不重发已发出的非幂等原指令；
3. ``OpenCVCapture`` 启动独立守护线程持续 ``cap.grab()`` 消费缓冲防陈旧帧，仅在 ``screenshot`` / ``get_latest_frame``
   时调用 ``cap.retrieve()`` 解码最新一帧；当底层 ``cap.grab()`` 断流长时间阻塞不返回时，``status()`` 非阻塞返回
   ``ready=False``，``screenshot`` 按有界超时报错（不挂起、不返回冻结旧帧），``close()`` 不依赖 ``io_lock`` 立即置位停止并按时返回；
4. ``region`` 从采集卡**当前实际输出的未缩放原帧**裁剪（覆盖 720p、2K 及运行期动态切换分辨率，不假定 1080p）；
5. ``PERIPHERAL_MODE=real`` 完整覆盖全部 9 个 MCP 工具，且默认 ``mock`` 模式路径完好无损。

无真实 ESP32-S3 / UVC 硬件时的人工上板联调步骤（硬件到货后执行）：
1. 接入 ESP32-S3 UART 口（如 ``/dev/ttyACM0`` 或 ``/dev/ttyUSB0``）与 UVC 采集卡（如 ``/dev/video0``）；
2. 上板串口验证统一通过 ``SerialTransport``（不要另行手写 ``dtr=False, rts=False`` 裸开串口），发送 ``ping`` 确认回执与 ``uptime_ms`` 连续；
3. 启动真实模式服务：
   ``PERIPHERAL_MODE=real PERIPHERAL_SERIAL_PORT=/dev/ttyUSB0 PERIPHERAL_CAPTURE_INDEX=0 uv run ai-peripheral-mcp``
4. 依次调用 ``device_status`` -> ``screenshot`` -> ``mouse_click`` -> ``screenshot(region=...)`` 核验实时画面与实际输出分辨率。
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from collections.abc import Callable, Iterator
import errno
import io
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
from fastmcp import Client
import mcp.types as mcp_types
import numpy as np
from PIL import Image
import pytest
import serial

from ai_peripheral_mcp.capture import opencv_cap as opencv_cap_mod
from ai_peripheral_mcp.capture.opencv_cap import (
    UNRELEASED_SESSION_HINT,
    OpenCVCapture,
    VideoCaptureLike,
)
from ai_peripheral_mcp.config import Settings
from ai_peripheral_mcp.protocol import (
    ErrorCode,
    TransportError,
    encode_jsonl,
    norm_to_hid,
    norm_to_pixel,
    region_to_pixel_box,
)
from ai_peripheral_mcp.server import CORE_TOOL_NAMES, LOGGER_NAME, TOOL_NAMES, create_server
from ai_peripheral_mcp.transport.base import (
    RELEASE_ALL_UNCONFIRMED_HINT,
    SCREENSHOT_CONFIRM_HINT,
)
from ai_peripheral_mcp.transport import serial_tx as serial_tx_mod
from ai_peripheral_mcp.transport.serial_tx import SerialTransport


@pytest.fixture(autouse=True)
def _isolate_real_driver_logger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """隔离测试期间的操作日志目录与全局 Handler。"""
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


class SpyPySerialPort:
    """精确模拟 ``pyserial.Serial()`` 未打开构造、DTR/RTS 时序、``exclusive``、open() 与收发行为的受控串口桩。"""

    def __init__(
        self,
        *,
        open_error: BaseException | None = None,
        pre_opened: bool = False,
        expected_dtr_rts: tuple[bool, bool] | None = None,
        responder: Callable[[dict[str, Any], SpyPySerialPort], bytes | BaseException]
        | None = None,
    ) -> None:
        self.events: list[tuple[Any, ...]] = []
        self._is_open = pre_opened
        # 用 None 表示尚未在 open() 前显式写入，强制验证驱动层必显式赋值
        self._dtr: bool | None = None
        self._rts: bool | None = None
        self._expected_dtr_rts = (
            expected_dtr_rts
            if expected_dtr_rts is not None
            else ((True, True) if serial_tx_mod._is_posix_platform() else (False, False))
        )
        self.port: str | None = None
        self.baudrate: int = 9600
        self.bytesize: int = serial.EIGHTBITS
        self.parity: str = serial.PARITY_NONE
        self.stopbits: float = serial.STOPBITS_ONE
        self.xonxoff: bool = False
        self.rtscts: bool = False
        self.dsrdtr: bool = False
        self.exclusive: bool | None = None
        self.timeout: float | None = None
        self.write_timeout: float | None = None

        self._open_error = open_error
        self._responder = responder or self._default_responder
        self._rx_queue: deque[bytes | BaseException] = deque()
        self.sent_frames: list[dict[str, Any]] = []
        self.fail_next_reset_input: BaseException | None = None

    @staticmethod
    def _default_responder(
        frame: dict[str, Any],
        _port: SpyPySerialPort,
    ) -> bytes:
        req_id = frame["id"]
        if frame["cmd"] == "ping":
            return encode_jsonl(
                {
                    "id": req_id,
                    "ok": True,
                    "usb_mounted": True,
                    "uptime_ms": 4560,
                    "fw": "0.1.0",
                }
            )
        return encode_jsonl({"id": req_id, "ok": True})

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def dtr(self) -> bool | None:
        return self._dtr

    @dtr.setter
    def dtr(self, value: bool) -> None:
        self._dtr = bool(value)
        self.events.append(("set_dtr", self._dtr, self._is_open))

    @property
    def rts(self) -> bool | None:
        return self._rts

    @rts.setter
    def rts(self, value: bool) -> None:
        self._rts = bool(value)
        self.events.append(("set_rts", self._rts, self._is_open))

    def open(self) -> None:
        self.events.append(
            (
                "open",
                self.port,
                self.baudrate,
                self._dtr,
                self._rts,
                self.bytesize,
                self.parity,
                self.stopbits,
                self.xonxoff,
                self.rtscts,
                self.dsrdtr,
                self.exclusive,
            )
        )
        if self._open_error is not None:
            raise self._open_error
        if (self._dtr, self._rts) != self._expected_dtr_rts:
            raise AssertionError(
                f"Anti-reset invariant violated: open() called with dtr={self._dtr}, rts={self._rts}, "
                f"expected {self._expected_dtr_rts}"
            )
        if self.exclusive is not True:
            raise AssertionError(
                f"Exclusive invariant violated: open() called with exclusive={self.exclusive!r}"
            )
        self._is_open = True

    def reset_input_buffer(self) -> None:
        if not self._is_open:
            raise serial.SerialException("Port closed during reset_input_buffer")
        if self.fail_next_reset_input is not None:
            err = self.fail_next_reset_input
            self.fail_next_reset_input = None
            raise err
        self._rx_queue.clear()

    def write(self, data: bytes) -> int:
        if not self._is_open:
            raise serial.SerialException("Port closed during write")
        parsed = json.loads(data.decode("utf-8"))
        self.sent_frames.append(parsed)
        self.events.append(("write", parsed["cmd"], parsed["id"]))
        outcome = self._responder(parsed, self)
        if isinstance(outcome, BaseException) and getattr(
            outcome, "_raise_on_write", False
        ):
            raise outcome
        self._rx_queue.append(outcome)
        return len(data)

    def flush(self) -> None:
        if not self._is_open:
            raise serial.SerialException("Port closed during flush")

    def readline(self, size: int = -1) -> bytes:
        if not self._is_open:
            raise serial.SerialException("Port closed during readline")
        if not self._rx_queue:
            return b""
        item = self._rx_queue.popleft()
        if isinstance(item, BaseException):
            raise item
        return item if size < 0 else item[:size]

    def close(self) -> None:
        self.events.append(("close", self._is_open))
        self._is_open = False


class RollingUVCCaptureStub:
    """模拟真实 UVC 采集卡缓冲队列与实时帧推进的测试桩。"""

    def __init__(
        self,
        *,
        width: int = 1920,
        height: int = 1080,
        opened: bool = True,
        fail_initial_grab: bool = False,
        report_props: bool = True,
        buffered_stale_seqs: list[int] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._opened = opened
        self._fail_initial_grab = fail_initial_grab
        self._report_props = report_props
        self._queued_stale: deque[int] = deque(buffered_stale_seqs or [])
        self._next_live_seq = (
            (max(buffered_stale_seqs) + 1) if buffered_stale_seqs else 1
        )
        self.freeze_live_seq = False

        self.width = width
        self.height = height
        self.grab_calls = 0
        self.retrieve_calls = 0
        self.release_calls = 0
        self.current_seq = 0
        self.retrieved_seqs: list[int] = []
        self.grab_failure: BaseException | bool | None = None
        self.retrieve_failure: BaseException | bool | None = None
        self.custom_frame_builder: Callable[[int, int, int], np.ndarray] | None = None

    def set_resolution(self, width: int, height: int) -> None:
        with self._lock:
            self.width = width
            self.height = height

    def isOpened(self) -> bool:
        with self._lock:
            return self._opened

    def get(self, prop_id: int) -> float:
        with self._lock:
            if not self._report_props:
                return 0.0
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                return float(self.width)
            if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(self.height)
            return 0.0

    def grab(self) -> bool:
        with self._lock:
            if not self._opened:
                return False
            self.grab_calls += 1
            if self._fail_initial_grab and self.grab_calls == 1:
                return False
            if isinstance(self.grab_failure, BaseException):
                raise self.grab_failure
            if self.grab_failure is True:
                return False
            if self._queued_stale:
                self.current_seq = self._queued_stale.popleft()
            elif not self.freeze_live_seq or self.current_seq == 0:
                self.current_seq = self._next_live_seq
                self._next_live_seq += 1
            return True

    def retrieve(self) -> tuple[bool, Any]:
        with self._lock:
            if not self._opened or self.current_seq <= 0:
                return (False, None)
            self.retrieve_calls += 1
            if isinstance(self.retrieve_failure, BaseException):
                raise self.retrieve_failure
            if self.retrieve_failure is True:
                return (False, None)
            seq = self.current_seq
            self.retrieved_seqs.append(seq)
            w, h = self.width, self.height
            builder = self.custom_frame_builder

        if builder is not None:
            return (True, builder(seq, w, h))

        # 将当前帧序号精确编码进 BGR 像素：B=seq%251, G=64, R=32 -> RGB=(32, 64, seq%251)
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (seq % 251, 64, 32)
        return (True, frame)

    def release(self) -> None:
        with self._lock:
            self.release_calls += 1
            self._opened = False


def test_serial_open_sets_dtr_rts_and_exclusive_before_open_and_lifecycle_release_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验收 1 & 2：验证默认 serial.Serial 路径按平台设置 DTR/RTS 与 exclusive=True 再 open()，且连接后与关闭前自动补发 release_all。"""
    created_ports: list[SpyPySerialPort] = []
    expected_dtr, expected_rts = (
        (True, True) if serial_tx_mod._is_posix_platform() else (False, False)
    )

    def _fake_serial_cls(*args: Any, **kwargs: Any) -> SpyPySerialPort:
        # 严禁向 Serial(...) 直接传 port 参数（否则 pyserial 会在 __init__ 内提前 open）
        assert args == () and kwargs == {}
        inst = SpyPySerialPort(expected_dtr_rts=(expected_dtr, expected_rts))
        created_ports.append(inst)
        return inst

    monkeypatch.setattr(serial, "Serial", _fake_serial_cls)

    tx = SerialTransport(
        "  /dev/ttyACM0  ",
        baud_rate=921600,
        default_timeout_s=2.5,
        release_all_retries=2,
    )
    assert tx.connected is False
    assert created_ports == []

    tx.connect()
    assert tx.connected is True
    assert len(created_ports) == 1
    spy = created_ports[0]

    # 核验事件严格先后顺序：set_dtr & set_rts (is_open=False) -> open(...) -> write(release_all)
    dtr_idx = spy.events.index(("set_dtr", expected_dtr, False))
    rts_idx = spy.events.index(("set_rts", expected_rts, False))
    open_idx = next(i for i, ev in enumerate(spy.events) if ev[0] == "open")
    write_idx = next(i for i, ev in enumerate(spy.events) if ev[0] == "write")

    assert dtr_idx < open_idx
    assert rts_idx < open_idx
    assert open_idx < write_idx

    open_event = spy.events[open_idx]
    assert open_event == (
        "open",
        "/dev/ttyACM0",
        921600,
        expected_dtr,
        expected_rts,
        serial.EIGHTBITS,
        serial.PARITY_NONE,
        serial.STOPBITS_ONE,
        False,  # xonxoff
        False,  # rtscts
        False,  # dsrdtr
        True,  # exclusive
    )
    assert spy.sent_frames == [{"id": 1, "cmd": "release_all"}]

    # 已处于活动打开状态时重复 connect() 幂等无副作用（不重复打开、不多发帧）
    tx.connect()
    assert len(created_ports) == 1
    assert len(spy.sent_frames) == 1

    # 正常状态查询与指令交互严格递增 id
    st = tx.status()
    assert st.connected is True
    assert st.usb_mounted is True
    assert st.fw_version == "0.1.0"
    assert tx.send_command("move", {"x": 16384, "y": 16384}).ok is True

    # close() 必须在真正关闭底层句柄之前先尽最大努力发送 release_all
    tx.close()
    assert tx.connected is False
    assert [f["cmd"] for f in spy.sent_frames] == [
        "release_all",
        "ping",
        "move",
        "release_all",
    ]
    assert [f["id"] for f in spy.sent_frames] == [1, 2, 3, 4]
    assert spy.events[-2] == ("write", "release_all", 4)
    assert spy.events[-1] == ("close", True)


def test_serial_non_posix_path_keeps_dtr_rts_false_before_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """非 POSIX（Windows，本轮未实测）路径仍保留 open() 前设 dtr=False, rts=False 与 exclusive=True。"""
    monkeypatch.setattr(serial_tx_mod, "_is_posix_platform", lambda: False)
    spy = SpyPySerialPort(expected_dtr_rts=(False, False))
    tx = SerialTransport("COM3", serial_factory=lambda: spy)
    tx.connect()
    try:
        open_ev = next(ev for ev in spy.events if ev[0] == "open")
        assert open_ev[3] is False
        assert open_ev[4] is False
        assert open_ev[11] is True
    finally:
        tx.close()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX TIOCEXCL / HUPCL post-open hardening applies to POSIX only",
)
def test_serial_posix_post_open_tiocexcl_or_hupcl_failure_closes_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POSIX open() 后 TIOCEXCL 或清除 HUPCL 任一步失败，必须关闭句柄并抛出 SERIAL_DISCONNECTED，不得静默放行。"""

    class _FdSpyPort(SpyPySerialPort):
        def fileno(self) -> int:
            return 42

    def _fail_tiocexcl(fd: int, req: int, *args: Any) -> int:
        raise OSError(errno.ENOTTY, f"TIOCEXCL failed on fd {fd} req {req}")

    spy1 = _FdSpyPort()
    monkeypatch.setattr(serial_tx_mod.fcntl, "ioctl", _fail_tiocexcl)
    tx1 = SerialTransport("/dev/ttyACM0", serial_factory=lambda: spy1)
    with pytest.raises(TransportError) as exc1:
        tx1.connect()
    assert exc1.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert exc1.value.may_have_taken_effect is False
    assert tx1.connected is False
    assert spy1.is_open is False
    assert ("close", True) in spy1.events

    ioctl_calls: list[tuple[int, int]] = []

    def _record_ioctl(fd: int, req: int, *args: Any) -> int:
        ioctl_calls.append((fd, req))
        return 0

    def _fail_tcgetattr(fd: int) -> list[Any]:
        raise serial_tx_mod.termios.error(errno.EIO, f"tcgetattr failed on fd {fd}")

    spy2 = _FdSpyPort()
    monkeypatch.setattr(serial_tx_mod.fcntl, "ioctl", _record_ioctl)
    monkeypatch.setattr(serial_tx_mod.termios, "tcgetattr", _fail_tcgetattr)
    tx2 = SerialTransport("/dev/ttyACM0", serial_factory=lambda: spy2)
    with pytest.raises(TransportError) as exc2:
        tx2.connect()
    assert exc2.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert exc2.value.may_have_taken_effect is False
    assert tx2.connected is False
    assert spy2.is_open is False
    assert ("close", True) in spy2.events
    assert (42, serial_tx_mod.termios.TIOCEXCL) in ioctl_calls
    assert (42, serial_tx_mod.termios.TIOCNXCL) in ioctl_calls


def test_serial_open_and_connect_failure_paths() -> None:
    """失败路径：构造冲突参数、空串口号、open 权限/不存在异常、预打开工厂违规及连接期断连/超时区分。"""
    with pytest.raises(ValueError, match="both serial_io and serial_factory"):
        SerialTransport(
            "/dev/ttyUSB0",
            serial_io=SpyPySerialPort(pre_opened=True),
            serial_factory=SpyPySerialPort,
        )
    with pytest.raises(ValueError, match="serial_factory"):
        SerialTransport("/dev/ttyUSB0", serial_factory="not_callable")  # type: ignore[arg-type]

    blank_tx = SerialTransport("   ", serial_factory=SpyPySerialPort)
    with pytest.raises(TransportError) as blank_exc:
        blank_tx.connect()
    assert blank_exc.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert blank_exc.value.may_have_taken_effect is False

    pre_opened_spy = SpyPySerialPort(pre_opened=True)
    bad_factory_tx = SerialTransport(
        "/dev/ttyUSB0", serial_factory=lambda: pre_opened_spy
    )
    with pytest.raises(TransportError) as pre_exc:
        bad_factory_tx.connect()
    assert pre_exc.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert pre_opened_spy.is_open is False

    perm_spy = SpyPySerialPort(
        open_error=PermissionError(errno.EACCES, "Permission denied")
    )
    perm_tx = SerialTransport("/dev/ttyUSB0", serial_factory=lambda: perm_spy)
    with pytest.raises(TransportError) as perm_exc:
        perm_tx.connect()
    assert perm_exc.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert perm_tx.connected is False

    silent_on_init = True

    def _timeout_init_responder(
        frame: dict[str, Any], _p: SpyPySerialPort
    ) -> bytes:
        if silent_on_init and frame["cmd"] == "release_all":
            return b""
        return SpyPySerialPort._default_responder(frame, _p)

    init_timeout_spy = SpyPySerialPort(responder=_timeout_init_responder)
    init_timeout_tx = SerialTransport(
        "/dev/ttyUSB0",
        release_all_retries=1,
        serial_factory=lambda: init_timeout_spy,
    )
    init_timeout_tx.connect()
    assert init_timeout_tx.connected is True
    assert [f["cmd"] for f in init_timeout_spy.sent_frames] == [
        "release_all",
        "release_all",
    ]
    silent_on_init = False
    assert init_timeout_tx.send_command("ping").ok is True
    init_timeout_tx.close()

    def _dead_wire_responder(
        _frame: dict[str, Any], _p: SpyPySerialPort
    ) -> BaseException:
        return serial.SerialException("USB-UART vanished during initial release_all")

    attempts = 0

    def _flaky_factory() -> SpyPySerialPort:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return SpyPySerialPort(responder=_dead_wire_responder)
        return SpyPySerialPort(
            open_error=serial.SerialException("Device node gone")
        )

    dead_connect_tx = SerialTransport(
        "/dev/ttyUSB0",
        release_all_retries=1,
        serial_factory=_flaky_factory,
    )
    with pytest.raises(TransportError) as dead_conn_exc:
        dead_connect_tx.connect()
    assert dead_conn_exc.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert dead_connect_tx.connected is False
    assert attempts == 2
    assert dead_connect_tx.status().connected is False
    assert attempts == 2


def test_serial_disconnect_and_reconnect_sends_release_all_without_resending_command() -> None:
    """验收 2 核心闭环：验证中途断连不重发原指令、重连失败报错、重连成功后立即补发 release_all（含前置拉低 DTR/RTS）。"""
    cable_plugged = True
    fail_first_move_midflight = True
    opened_instances: list[SpyPySerialPort] = []

    def _responder(
        frame: dict[str, Any], _port_inst: SpyPySerialPort
    ) -> bytes | BaseException:
        nonlocal cable_plugged, fail_first_move_midflight
        if frame["cmd"] == "move" and fail_first_move_midflight:
            fail_first_move_midflight = False
            cable_plugged = False
            return serial.SerialException("UART cable yanked mid-move")
        return SpyPySerialPort._default_responder(frame, _port_inst)

    def _factory() -> SpyPySerialPort:
        if not cable_plugged:
            return SpyPySerialPort(
                open_error=FileNotFoundError(
                    errno.ENOENT, "No such device /dev/ttyUSB0"
                )
            )
        inst = SpyPySerialPort(responder=_responder)
        opened_instances.append(inst)
        return inst

    tx = SerialTransport(
        "/dev/ttyUSB0",
        release_all_retries=1,
        serial_factory=_factory,
    )
    tx.connect()
    assert len(opened_instances) == 1
    first_port = opened_instances[0]
    assert [f["cmd"] for f in first_port.sent_frames] == ["release_all"]

    with pytest.raises(TransportError) as move_exc:
        tx.send_command("move", {"x": 5000, "y": 6000})
    assert move_exc.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert move_exc.value.may_have_taken_effect is True
    assert SCREENSHOT_CONFIRM_HINT in move_exc.value.message
    assert first_port.is_open is False
    assert [f["cmd"] for f in first_port.sent_frames] == ["release_all", "move"]

    st_down = tx.status()
    assert st_down.connected is False
    assert "SERIAL_DISCONNECTED" in st_down.detail

    with pytest.raises(TransportError) as down_cmd_exc:
        tx.send_command("scroll", {"delta": -3})
    assert down_cmd_exc.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert down_cmd_exc.value.may_have_taken_effect is False
    assert SCREENSHOT_CONFIRM_HINT not in down_cmd_exc.value.message

    cable_plugged = True
    st_up = tx.status()
    assert st_up.connected is True
    assert st_up.usb_mounted is True
    assert len(opened_instances) == 2
    second_port = opened_instances[1]
    assert [f["cmd"] for f in second_port.sent_frames] == ["release_all", "ping"]
    open_ev_2 = next(ev for ev in second_port.events if ev[0] == "open")
    expected_dtr, expected_rts = (
        (True, True) if serial_tx_mod._is_posix_platform() else (False, False)
    )
    assert open_ev_2[3] is expected_dtr and open_ev_2[4] is expected_rts
    assert open_ev_2[11] is True

    second_port.fail_next_reset_input = OSError(
        errno.EIO, "Input/output error on stale tty fd"
    )
    mv_resp = tx.send_command("move", {"x": 12000, "y": 13000})
    assert mv_resp.ok is True
    assert second_port.is_open is False
    assert len(opened_instances) == 3
    third_port = opened_instances[2]
    assert [f["cmd"] for f in third_port.sent_frames] == ["release_all", "move"]

    glitch_click_once = True

    def _click_glitch_responder(
        frame: dict[str, Any], p: SpyPySerialPort
    ) -> bytes | BaseException:
        nonlocal glitch_click_once
        if frame["cmd"] == "click" and glitch_click_once:
            glitch_click_once = False
            return serial.SerialException("Transient EMI disconnect during click reply")
        return SpyPySerialPort._default_responder(frame, p)

    third_port._responder = _click_glitch_responder
    with pytest.raises(TransportError) as clk_exc:
        tx.send_command("click", {"x": 1000, "y": 2000, "btn": "left", "clicks": 1})
    assert clk_exc.value.code == ErrorCode.SERIAL_DISCONNECTED
    assert clk_exc.value.may_have_taken_effect is True
    assert clk_exc.value.release_all_attempted is True
    assert clk_exc.value.release_all_succeeded is True
    assert SCREENSHOT_CONFIRM_HINT in clk_exc.value.message
    assert RELEASE_ALL_UNCONFIRMED_HINT not in clk_exc.value.message

    assert [f["cmd"] for f in third_port.sent_frames] == [
        "release_all",
        "move",
        "click",
    ]
    assert len(opened_instances) == 4
    fourth_port = opened_instances[3]
    assert [f["cmd"] for f in fourth_port.sent_frames] == ["release_all"]

    all_sent_ids = [
        f["id"]
        for inst in opened_instances
        for f in inst.sent_frames
    ]
    assert all_sent_ids == list(range(1, len(all_sent_ids) + 1))

    tx.close()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX pseudo-terminal integration test uses pty.openpty()",
)
def test_serial_real_pyserial_over_posix_pty_strict_lock_and_id_matching() -> None:
    """使用真实 pyserial.Serial + Linux/macOS 内核伪终端 (pty) 验证真实串口打开、并发互斥锁与错位旧帧滤除。"""
    import pty

    master_fd, slave_fd = pty.openpty()
    slave_name = os.ttyname(slave_fd)
    stop_emulation = threading.Event()
    received_by_fw: list[dict[str, Any]] = []
    fw_lock = threading.Lock()
    inject_stale_before_id: int | None = None

    def _firmware_uart_loop() -> None:
        buf = b""
        while not stop_emulation.is_set():
            try:
                chunk = os.read(master_fd, 512)
            except BlockingIOError:
                time.sleep(0.002)
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                raw_line, buf = buf.split(b"\n", 1)
                if not raw_line.strip():
                    continue
                req = json.loads(raw_line.decode("utf-8"))
                with fw_lock:
                    received_by_fw.append(req)
                req_id = req["id"]
                if inject_stale_before_id == req_id and req_id > 1:
                    os.write(master_fd, encode_jsonl({"id": 1, "ok": True}))
                if req["cmd"] == "ping":
                    reply = encode_jsonl(
                        {
                            "id": req_id,
                            "ok": True,
                            "usb_mounted": True,
                            "uptime_ms": 9876,
                            "fw": "0.1.0",
                        }
                    )
                else:
                    reply = encode_jsonl({"id": req_id, "ok": True})
                os.write(master_fd, reply)

    os.set_blocking(master_fd, False)
    fw_thread = threading.Thread(target=_firmware_uart_loop, daemon=True)
    fw_thread.start()

    tx = SerialTransport(slave_name, baud_rate=115200, default_timeout_s=2.0)
    try:
        tx.connect()
        assert tx.connected is True

        # 验证 POSIX 下 HUPCL 已清除、exclusive=True 且 TIOCEXCL 拦截非 flock 二次打开
        import termios as _termios

        raw_ser = tx._serial
        assert raw_ser is not None
        assert getattr(raw_ser, "exclusive", None) is True
        assert getattr(raw_ser, "dtr", None) is True
        assert getattr(raw_ser, "rts", None) is True
        ser_fd = raw_ser.fileno()
        assert (_termios.tcgetattr(ser_fd)[2] & _termios.HUPCL) == 0

        if os.geteuid() != 0:
            with pytest.raises(OSError) as raw_busy_exc:
                os.open(slave_name, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            assert raw_busy_exc.value.errno == errno.EBUSY

            contender = SerialTransport(slave_name, baud_rate=115200, default_timeout_s=0.5)
            with pytest.raises(TransportError) as contender_exc:
                contender.connect()
            assert contender_exc.value.code == ErrorCode.SERIAL_DISCONNECTED

        st = tx.status()
        assert st.connected is True
        assert st.usb_mounted is True
        assert st.uptime_ms == 9876

        inject_stale_before_id = tx.next_id
        assert tx.send_command("move", {"x": 1000, "y": 2000}).ok is True
        inject_stale_before_id = None

        worker_errors: list[BaseException] = []

        def _worker(tid: int) -> None:
            try:
                for step in range(4):
                    r = tx.send_command("move", {"x": tid * 100 + step, "y": 300})
                    assert r.ok is True
            except BaseException as exc:
                worker_errors.append(exc)

        workers = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=5.0)
        assert worker_errors == []

        tx.close()
        assert tx.connected is False

        with fw_lock:
            cmds = [f["cmd"] for f in received_by_fw]
            ids = [f["id"] for f in received_by_fw]
        assert cmds[0] == "release_all"
        assert cmds[-1] == "release_all"
        assert ids == list(range(1, len(ids) + 1))
    finally:
        stop_emulation.set()
        tx.close()
        for fd in (slave_fd, master_fd):
            try:
                os.close(fd)
            except OSError:
                pass
        fw_thread.join(timeout=2.0)


def test_opencv_capture_daemon_grab_drains_stale_frames_and_retrieves_exact_latest() -> None:
    """验收 3：预置 5 帧陈旧缓冲队列，验证后台持续 grab() 全部排空（0 次 retrieve），screenshot 精确拿到最新一帧。"""
    stale_queue = [1, 2, 3, 4, 5]
    stub = RollingUVCCaptureStub(
        width=1920,
        height=1080,
        buffered_stale_seqs=stale_queue,
    )
    assert isinstance(stub, VideoCaptureLike)

    cap = OpenCVCapture(device_index=0, capture_factory=lambda _idx: stub)
    assert cap.status().ready is False
    assert cap.status().detail == "not started"

    cap.start()
    try:
        st = cap.status()
        assert st.ready is True
        assert st.backend == "opencv"
        assert (st.frame_width, st.frame_height) == (1920, 1080)

        # 等待后台守护线程将预置的 5 帧陈旧缓冲全部排空并继续推进到实时帧 (seq >= 10)
        deadline = time.monotonic() + 2.0
        while stub.current_seq < 10 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert stub.current_seq >= 10
        assert len(stub._queued_stale) == 0

        # 冻结新帧号递增以便精确比对：未调用 screenshot 前后台绝不执行 retrieve()
        stub.freeze_live_seq = True
        # 等待可能正在执行的当次 grab 收敛，锁死精确目标帧号
        time.sleep(0.005)
        expected_latest_seq = stub.current_seq
        assert expected_latest_seq not in stale_queue
        assert stub.retrieve_calls == 0
        assert stub.retrieved_seqs == []

        shot = cap.capture_screenshot(region=(0, 0, 100, 100))
        assert stub.retrieve_calls == 1
        assert stub.retrieved_seqs == [expected_latest_seq]
        assert shot.mime_type == "image/png"

        with Image.open(io.BytesIO(shot.data)) as img:
            r, g, b = img.convert("RGB").getpixel((0, 0))
        assert (r, g, b) == (32, 64, expected_latest_seq % 251)

        # 重复 start() 幂等，不重复创建采集句柄或泄漏线程
        cap.start()
        assert stub.release_calls == 0
    finally:
        cap.close()

    assert stub.release_calls == 1
    assert cap.status().ready is False
    assert cap.status().detail == "closed"


def test_opencv_capture_blocking_grab_does_not_hang_close_screenshot_or_status() -> None:
    """复审必修验证：当底层 cap.grab() 断流长时间阻塞不返回时，status/screenshot/close 均不被锁死挂起。"""
    entered_blocking_grab = threading.Event()
    unblock_grab = threading.Event()
    release_lock = threading.Lock()
    release_count = 0

    class _BlockingGrabCaptureStub:
        def __init__(self) -> None:
            self._opened = True
            self._grab_idx = 0

        def isOpened(self) -> bool:
            return self._opened

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                return 1280.0
            if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                return 720.0
            return 0.0

        def grab(self) -> bool:
            self._grab_idx += 1
            if self._grab_idx == 1:
                # start() 首帧快速通过，进入运行态
                return True
            # 第 2 次（后台守护线程首轮循环）模拟真实 UVC 断流卡死在内核 ioctl 中 3s+ 不返回
            entered_blocking_grab.set()
            unblock_grab.wait(timeout=5.0)
            return False

        def retrieve(self) -> tuple[bool, Any]:
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            return (True, frame)

        def release(self) -> None:
            nonlocal release_count
            with release_lock:
                release_count += 1
                self._opened = False

    stub = _BlockingGrabCaptureStub()
    cap = OpenCVCapture(
        device_index=0,
        capture_factory=lambda _i: stub,
        io_timeout_s=0.08,
        close_timeout_s=0.08,
    )

    cap.start()
    try:
        assert entered_blocking_grab.wait(timeout=1.0), "Background thread did not enter grab()"

        # 1. grab() 持续阻塞期间，screenshot() 必须在 io_timeout_s 附近快速抛 RuntimeError，绝不挂起也不返回旧帧
        t_shot = time.monotonic()
        with pytest.raises(RuntimeError, match="no live frame|Timed out"):
            cap.capture_screenshot()
        shot_elapsed = time.monotonic() - t_shot
        assert shot_elapsed < 0.5, f"capture_screenshot() hung for {shot_elapsed:.3f}s"

        # 2. grab() 持续阻塞期间，status() 必须非阻塞立即返回 ready=False（耗时远小于超时阈值）
        t_status = time.monotonic()
        st = cap.status()
        status_elapsed = time.monotonic() - t_status
        assert status_elapsed < 0.05, f"status() blocked for {status_elapsed:.3f}s"
        assert st.ready is False
        assert "stalled" in st.detail or "Timed out" in st.detail

        # 3. grab() 仍然卡死未返回时调用 close()：无需拿到 io_lock 即可置位停止并在 close_timeout_s 附近返回，绝不等满 5s
        t_close = time.monotonic()
        cap.close()
        close_elapsed = time.monotonic() - t_close
        assert close_elapsed < 0.5, f"close() hung for {close_elapsed:.3f}s while grab() blocked"
        assert cap.status().ready is False
        assert cap.status().detail == f"closed ({UNRELEASED_SESSION_HINT})"

        # 此时阻塞中的 grab() 尚未退出，不应并发调用 cap.release()（防 C++ VideoCapture 并发析构崩溃）
        with release_lock:
            assert release_count == 0

        # 4. 解除底层阻塞后，被移交释放责任的守护线程在 finally 中安全完成唯一一次 cap.release() 并退出
        unblock_grab.set()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            with release_lock:
                if release_count == 1:
                    break
            time.sleep(0.005)
        with release_lock:
            assert release_count == 1
    finally:
        unblock_grab.set()
        cap.close()


def test_opencv_capture_foreground_retrieve_not_starved_by_frame_period_grab() -> None:
    """模拟真实 UVC grab() 每次阻塞约一个帧周期持锁：前景连续截图不得因非公平锁饥饿而超时。"""
    stub = RollingUVCCaptureStub(width=640, height=360)
    original_grab = stub.grab

    def _frame_period_grab() -> bool:
        time.sleep(0.03)  # ~33fps 帧周期内阻塞等待下一帧
        return original_grab()

    stub.grab = _frame_period_grab  # type: ignore[method-assign]
    cap = OpenCVCapture(
        device_index=0,
        capture_factory=lambda _i: stub,
        io_timeout_s=0.3,
    )
    cap.start()
    try:
        for _ in range(15):
            t0 = time.monotonic()
            shot = cap.capture_screenshot(region=(0, 0, 500, 500))
            assert shot.mime_type == "image/png"
            # 最坏只需等待当前一次 grab 结束（约 30ms）加解码开销。阈值必须严于无让路时
            # 可能出现的 ~0.17s（约 5–6 个帧周期），去掉让路修复后本断言应失败。
            assert time.monotonic() - t0 < 0.08
        assert cap.status().ready is True
    finally:
        cap.close()


def test_opencv_capture_background_grab_not_starved_by_continuous_foreground() -> None:
    """三个线程连续 get_latest_frame 时，后台每轮只让一次，带帧周期的 grab 须接近满速。"""
    stub = RollingUVCCaptureStub(width=64, height=36)
    original_grab = stub.grab
    frame_period_s = 0.03  # ~33fps，与真实 UVC 一帧周期相当
    window_s = 2.0

    def _frame_period_grab() -> bool:
        time.sleep(frame_period_s)
        return original_grab()

    stub.grab = _frame_period_grab  # type: ignore[method-assign]
    cap = OpenCVCapture(
        device_index=0,
        capture_factory=lambda _i: stub,
        io_timeout_s=1.0,
    )
    cap.start()
    stop = threading.Event()
    errors: list[BaseException] = []

    def _worker() -> None:
        while not stop.is_set():
            try:
                cap.get_latest_frame()
            except BaseException as exc:
                if not stop.is_set():
                    errors.append(exc)

    workers = [threading.Thread(target=_worker) for _ in range(3)]
    try:
        for worker in workers:
            worker.start()
        deadline = time.monotonic() + 1.0
        while stub.retrieve_calls < 3 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert stub.retrieve_calls >= 3, "foreground workers did not start retrieving"

        start_grabs = cap.grab_count
        start_seq = stub.current_seq
        start_n = len(stub.retrieved_seqs)
        time.sleep(window_s)
        grabbed = cap.grab_count - start_grabs
        advanced = stub.current_seq - start_seq
        window_seqs = stub.retrieved_seqs[start_n:]
        unique_in_window = len(set(window_seqs))
        # 满速约 2s / 0.03s ≈ 66。空转 3 线程会放大不公平锁抖动，当前实现实测会低于满速
        # 但仍远高于旧实现（有人等就让满 io_timeout_s=1.0s 时约 1–2 次）。
        # 阈值须稳定低于当前实现最低值，且远高于旧实现最高值；解码去重看整个采样窗口。
        min_close_to_full = 25
        assert grabbed >= min_close_to_full, (
            f"background grab starved: only {grabbed} grabs in {window_s:.1f}s "
            f"(expected close to full speed ~{window_s / frame_period_s:.0f})"
        )
        assert advanced >= min_close_to_full, (
            f"live frame seq only advanced by {advanced} in {window_s:.1f}s"
        )
        assert unique_in_window >= min_close_to_full, (
            f"retrieved seqs in the sample window were not advancing: "
            f"unique={unique_in_window} count={len(window_seqs)}"
        )
    finally:
        stop.set()
        for worker in workers:
            worker.join(timeout=1.0)
        cap.close()
    assert errors == []


def test_opencv_capture_status_does_not_report_grab_stall_while_waiting_for_io_lock() -> None:
    """拿锁后再记 grab 开始时间：前景 retrieve 持锁超过 io_timeout 时，status 不得误报 grab 卡住。"""
    retrieve_started = threading.Event()
    release_retrieve = threading.Event()

    class _SlowRetrieveStub(RollingUVCCaptureStub):
        def retrieve(self) -> tuple[bool, Any]:
            retrieve_started.set()
            assert release_retrieve.wait(timeout=2.0)
            return super().retrieve()

    stub = _SlowRetrieveStub(width=64, height=36)
    cap = OpenCVCapture(
        device_index=0,
        capture_factory=lambda _i: stub,
        io_timeout_s=0.08,
    )
    cap.start()
    try:
        worker_errors: list[BaseException] = []

        def _retrieve() -> None:
            try:
                cap.get_latest_frame()
            except BaseException as exc:
                worker_errors.append(exc)

        worker = threading.Thread(target=_retrieve)
        worker.start()
        assert retrieve_started.wait(timeout=1.0), "foreground retrieve did not start"
        # 超过 io_timeout_s 后，旧实现会把后台等锁误报成 cap.grab() stalled
        time.sleep(0.16)
        st = cap.status()
        assert "stalled" not in st.detail, st.detail
        assert st.ready is True
        release_retrieve.set()
        worker.join(timeout=1.0)
        assert worker.is_alive() is False
        assert worker_errors == []
    finally:
        release_retrieve.set()
        cap.close()


def test_opencv_capture_start_after_close_timeout_reports_unreleased_previous_session(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """close 超时后 start() 不得干等旧句柄，须用新对象打开并在日志与 status 中明确提示旧会话未释放。"""
    caplog.set_level(logging.WARNING, logger="ai_peripheral_mcp.capture.opencv_cap")
    created: list[_UnreleasedRestartStub] = []

    class _UnreleasedRestartStub:
        def __init__(self, *, block_after_initial: bool) -> None:
            self._opened = True
            self._grab_idx = 0
            self._block_after_initial = block_after_initial
            self.release_count = 0
            self.entered_blocking_grab = threading.Event()
            self.unblock_grab = threading.Event()

        def isOpened(self) -> bool:
            return self._opened

        def get(self, _prop_id: int) -> float:
            return 0.0

        def grab(self) -> bool:
            self._grab_idx += 1
            if self._grab_idx == 1 or not self._block_after_initial:
                return True
            self.entered_blocking_grab.set()
            self.unblock_grab.wait(timeout=5.0)
            return False

        def retrieve(self) -> tuple[bool, Any]:
            return (True, np.zeros((32, 32, 3), dtype=np.uint8))

        def release(self) -> None:
            self.release_count += 1
            self._opened = False

    def _factory(_idx: int) -> _UnreleasedRestartStub:
        stub = _UnreleasedRestartStub(block_after_initial=not created)
        created.append(stub)
        return stub

    cap = OpenCVCapture(
        device_index=0,
        capture_factory=_factory,
        io_timeout_s=0.08,
        close_timeout_s=0.08,
    )
    cap.start()
    try:
        assert len(created) == 1
        assert created[0].entered_blocking_grab.wait(timeout=1.0)

        cap.close()
        closed_status = cap.status()
        assert closed_status.ready is False
        assert closed_status.detail == f"closed ({UNRELEASED_SESSION_HINT})"
        assert created[0].release_count == 0

        t0 = time.monotonic()
        cap.start()
        start_elapsed = time.monotonic() - t0
        assert start_elapsed < 0.3, f"start() waited on the old handle for {start_elapsed:.3f}s"
        assert len(created) == 2
        assert created[0] is not created[1]
        assert created[0].release_count == 0

        st = cap.status()
        assert st.ready is True
        assert UNRELEASED_SESSION_HINT in st.detail
        assert "abandoned after close timeout" in caplog.text
        assert "will not wait for the old one" in caplog.text

        created[0].unblock_grab.set()
        deadline = time.monotonic() + 1.0
        while created[0].release_count == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert created[0].release_count == 1

        deadline = time.monotonic() + 1.0
        while UNRELEASED_SESSION_HINT in cap.status().detail and time.monotonic() < deadline:
            time.sleep(0.005)
        assert UNRELEASED_SESSION_HINT not in cap.status().detail
    finally:
        for stub in created:
            stub.unblock_grab.set()
        cap.close()


def test_opencv_capture_region_crops_actual_unscaled_frame_without_1080p_assumption() -> None:
    """验收 4：region 从采集卡当前实际输出的未缩放原帧裁剪（覆盖 720p 降采样原帧、2K 原帧与运行期动态切换分辨率）。"""
    stub = RollingUVCCaptureStub(width=1280, height=720, report_props=False)

    def _build_precise_pattern(_seq: int, w: int, h: int) -> np.ndarray:
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        tx_px, ty_px = norm_to_pixel(250, 400, w, h)
        frame[ty_px, tx_px] = (10, 220, 250)
        return frame

    stub.custom_frame_builder = _build_precise_pattern
    cap = OpenCVCapture(
        device_index=1, capture_factory=lambda idx: stub if idx == 1 else stub
    )
    cap.start()
    try:
        crop_720 = cap.capture_screenshot(region=(200, 350, 300, 450))
        assert crop_720.mime_type == "image/png"
        assert (crop_720.source_width, crop_720.source_height) == (1280, 720)
        left_720, top_720, right_720, bottom_720 = region_to_pixel_box(
            (200, 350, 300, 450), 1280, 720
        )
        assert (crop_720.width, crop_720.height) == (
            right_720 - left_720,
            bottom_720 - top_720,
        )
        px_720, py_720 = norm_to_pixel(250, 400, 1280, 720)
        with Image.open(io.BytesIO(crop_720.data)) as img_720:
            assert img_720.convert("RGB").getpixel(
                (px_720 - left_720, py_720 - top_720)
            ) == (250, 220, 10)

        assert (cap.status().frame_width, cap.status().frame_height) == (1280, 720)

        stub.set_resolution(2560, 1600)
        full_2k = cap.capture_screenshot()
        assert full_2k.mime_type == "image/jpeg"
        assert (full_2k.source_width, full_2k.source_height) == (2560, 1600)
        assert (full_2k.width, full_2k.height) == (1920, 1200)

        crop_2k = cap.capture_screenshot(region=(200, 350, 300, 450))
        assert (crop_2k.source_width, crop_2k.source_height) == (2560, 1600)
        left_2k, top_2k, right_2k, bottom_2k = region_to_pixel_box(
            (200, 350, 300, 450), 2560, 1600
        )
        assert (crop_2k.width, crop_2k.height) == (
            right_2k - left_2k,
            bottom_2k - top_2k,
        )
        assert crop_2k.width > crop_720.width and crop_2k.height > crop_720.height
        px_2k, py_2k = norm_to_pixel(250, 400, 2560, 1600)
        with Image.open(io.BytesIO(crop_2k.data)) as img_2k:
            assert img_2k.convert("RGB").getpixel(
                (px_2k - left_2k, py_2k - top_2k)
            ) == (250, 220, 10)
        assert (cap.status().frame_width, cap.status().frame_height) == (2560, 1600)
    finally:
        cap.close()


def test_opencv_capture_failure_paths_and_disconnect_blocks_stale_frame() -> None:
    """失败路径：非法构造参数、设备无法打开、首帧无信号、运行中断流拒绝返回冻结陈旧帧及恢复。"""
    for bad_idx in (-1, True, False, 1.5, "0", None):
        with pytest.raises(ValueError, match="device_index"):
            OpenCVCapture(device_index=bad_idx)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="capture_factory"):
        OpenCVCapture(device_index=0, capture_factory="bad")  # type: ignore[arg-type]
    for bad_timeout in (0, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="io_timeout_s"):
            OpenCVCapture(device_index=0, io_timeout_s=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="close_timeout_s"):
            OpenCVCapture(device_index=0, close_timeout_s=bad_timeout)  # type: ignore[arg-type]

    unstarted = OpenCVCapture(0, capture_factory=lambda _i: RollingUVCCaptureStub())
    with pytest.raises(RuntimeError, match="not started"):
        unstarted.get_latest_frame()
    with pytest.raises(RuntimeError, match="not started"):
        unstarted.capture_screenshot()

    unopened_stub = RollingUVCCaptureStub(opened=False)
    cap_unopened = OpenCVCapture(0, capture_factory=lambda _i: unopened_stub)
    with pytest.raises(RuntimeError, match="Failed to open"):
        cap_unopened.start()
    assert unopened_stub.release_calls == 1
    assert cap_unopened.status().ready is False

    no_signal_stub = RollingUVCCaptureStub(opened=True, fail_initial_grab=True)
    cap_no_signal = OpenCVCapture(0, capture_factory=lambda _i: no_signal_stub)
    with pytest.raises(RuntimeError, match="initial grab\\(\\) failed"):
        cap_no_signal.start()
    assert no_signal_stub.release_calls == 1
    assert cap_no_signal.status().ready is False

    live_stub = RollingUVCCaptureStub(width=1280, height=720)
    cap_live = OpenCVCapture(0, capture_factory=lambda _i: live_stub)
    cap_live.start()
    try:
        shot_before = cap_live.capture_screenshot()
        assert (shot_before.width, shot_before.height) == (1280, 720)

        live_stub.grab_failure = True
        deadline = time.monotonic() + 2.0
        while cap_live.status().ready and time.monotonic() < deadline:
            time.sleep(0.005)
        assert cap_live.status().ready is False
        with pytest.raises(RuntimeError, match="no live frame"):
            cap_live.capture_screenshot()

        live_stub.grab_failure = None
        deadline = time.monotonic() + 2.0
        while not cap_live.status().ready and time.monotonic() < deadline:
            time.sleep(0.005)
        assert cap_live.status().ready is True
        shot_after = cap_live.capture_screenshot()
        assert (shot_after.width, shot_after.height) == (1280, 720)

        live_stub.retrieve_failure = True
        with pytest.raises(RuntimeError, match="Failed to retrieve"):
            cap_live.capture_screenshot()
        assert cap_live.status().ready is False
    finally:
        cap_live.close()


def test_real_mode_mcp_server_all_nine_tools_and_mock_default_unbroken(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验收 5：验证 PERIPHERAL_MODE=real 下 create_server 全部 9 个工具与启停生命周期，同时确保默认 Mock 路径完好。"""
    uvc_stub = RollingUVCCaptureStub(width=1600, height=900)
    serial_spies: list[SpyPySerialPort] = []
    capture_init_args: list[tuple[int, int | None, int | None, str | None]] = []

    def _make_real_capture(
        device_index: int,
        *,
        capture_width: int | None = None,
        capture_height: int | None = None,
        capture_fourcc: str | None = None,
    ) -> OpenCVCapture:
        capture_init_args.append(
            (device_index, capture_width, capture_height, capture_fourcc)
        )
        return OpenCVCapture(
            device_index=device_index,
            capture_factory=lambda _idx: uvc_stub,
        )

    def _make_real_transport(
        port: str,
        *,
        baud_rate: int,
        default_timeout_s: float,
        release_all_retries: int,
    ) -> SerialTransport:
        def _factory() -> SpyPySerialPort:
            spy = SpyPySerialPort()
            serial_spies.append(spy)
            return spy

        return SerialTransport(
            port,
            baud_rate=baud_rate,
            default_timeout_s=default_timeout_s,
            release_all_retries=release_all_retries,
            serial_factory=_factory,
        )

    monkeypatch.setattr("ai_peripheral_mcp.server.OpenCVCapture", _make_real_capture)
    monkeypatch.setattr(
        "ai_peripheral_mcp.server.SerialTransport", _make_real_transport
    )

    real_settings = Settings(
        mode="real",
        serial_port="/dev/ttyUSB0",
        baud_rate=115200,
        capture_device_index=2,
        log_file=tmp_path / "real_mode_e2e.log",
    )
    real_server = create_server(real_settings)
    invoked_tools: set[str] = set()

    async def _run_real_e2e() -> None:
        async with Client(real_server) as client:
            # 1. device_status
            st = json.loads(
                (await client.call_tool("device_status", {})).content[0].text
            )
            invoked_tools.add("device_status")
            assert st["mode"] == "real"
            assert st["ready"] is True
            assert st["capture"]["backend"] == "opencv"
            assert (
                st["capture"]["frame_width"],
                st["capture"]["frame_height"],
            ) == (1600, 900)
            assert st["transport"]["backend"] == "serial"
            assert st["transport"]["connected"] is True
            assert st["transport"]["usb_mounted"] is True

            # 2. screenshot（全屏 + region 裁剪）
            full_res = await client.call_tool("screenshot", {})
            invoked_tools.add("screenshot")
            full_img_block = full_res.content[0]
            assert isinstance(full_img_block, mcp_types.ImageContent)
            assert full_img_block.mime_type == "image/jpeg"
            with Image.open(
                io.BytesIO(base64.b64decode(full_img_block.data))
            ) as full_img:
                assert full_img.size == (1600, 900)

            crop_res = await client.call_tool(
                "screenshot", {"region": [0, 0, 500, 500]}
            )
            crop_img_block = crop_res.content[0]
            assert isinstance(crop_img_block, mcp_types.ImageContent)
            assert crop_img_block.mime_type == "image/png"
            l_px, t_px, r_px, b_px = region_to_pixel_box((0, 0, 500, 500), 1600, 900)
            with Image.open(
                io.BytesIO(base64.b64decode(crop_img_block.data))
            ) as crop_img:
                assert crop_img.size == (r_px - l_px, b_px - t_px)

            # 3. mouse_move
            mv = json.loads(
                (await client.call_tool("mouse_move", {"x": 250, "y": 250})).content[
                    0
                ].text
            )
            invoked_tools.add("mouse_move")
            assert mv["ok"] is True

            # 4. mouse_click
            clk = json.loads(
                (
                    await client.call_tool(
                        "mouse_click",
                        {"x": 500, "y": 500, "button": "left", "clicks": 1},
                    )
                ).content[0].text
            )
            invoked_tools.add("mouse_click")
            assert clk["ok"] is True
            assert (clk["hid_x"], clk["hid_y"]) == norm_to_hid(500, 500)

            # 5. mouse_drag
            drg = json.loads(
                (
                    await client.call_tool(
                        "mouse_drag",
                        {"x1": 200, "y1": 200, "x2": 600, "y2": 200, "button": "left"},
                    )
                ).content[0].text
            )
            invoked_tools.add("mouse_drag")
            assert drg["ok"] is True and drg["steps"] >= 4

            # 6. mouse_scroll
            scr = json.loads(
                (
                    await client.call_tool(
                        "mouse_scroll", {"delta": -5, "x": 400, "y": 400}
                    )
                ).content[0].text
            )
            invoked_tools.add("mouse_scroll")
            assert scr["ok"] is True and scr["moved"] is True

            # 7. type_text
            tp = json.loads(
                (await client.call_tool("type_text", {"text": "echo ok"})).content[
                    0
                ].text
            )
            invoked_tools.add("type_text")
            assert tp == {"ok": True, "length": 7, "chunks": 1}

            # 8. key_press
            kp = json.loads(
                (await client.call_tool("key_press", {"keys": ["enter"]})).content[
                    0
                ].text
            )
            invoked_tools.add("key_press")
            assert kp == {"ok": True, "keys": ["enter"]}

            # 9. release_all
            rel = json.loads(
                (await client.call_tool("release_all", {})).content[0].text
            )
            invoked_tools.add("release_all")
            assert rel == {"ok": True}

    asyncio.run(_run_real_e2e())
    assert invoked_tools == set(CORE_TOOL_NAMES)

    assert len(serial_spies) == 1
    assert capture_init_args == [(2, 1920, 1080, "MJPG")]
    spy = serial_spies[0]
    assert spy.is_open is False
    assert uvc_stub.release_calls == 1
    sent_cmds = [f["cmd"] for f in spy.sent_frames]
    assert sent_cmds[0] == "release_all"
    assert {"ping", "move", "click", "mouse_down", "mouse_up", "scroll", "type", "hotkey", "release_all"} <= set(sent_cmds)
    assert sent_cmds[-1] == "release_all"

    # 同时确认无参数默认 Mock 模式路径完全不受影响
    mock_server = create_server(
        Settings(mode="mock", log_file=tmp_path / "mock_still_works.log")
    )

    async def _run_mock_sanity() -> None:
        async with Client(mock_server) as client:
            st = json.loads(
                (await client.call_tool("device_status", {})).content[0].text
            )
            assert st["mode"] == "mock"
            assert st["ready"] is True

    asyncio.run(_run_mock_sanity())


class _NegotiableUVCCaptureStub(RollingUVCCaptureStub):
    """支持 cap.set()/get(CAP_PROP_FOURCC) 的可控采集桩，用于验证协商顺序、读回不符、设参异常与真帧优先。"""

    def __init__(
        self,
        *,
        frame_width: int = 1920,
        frame_height: int = 1080,
        initial_prop_width: int = 640,
        initial_prop_height: int = 480,
        initial_fourcc: str | None = "YUYV",
        accept_sets: bool = True,
        readback_fourcc_override: str | None = None,
        readback_fourcc_zero: bool = False,
        set_exception: BaseException | None = None,
        sync_frame_size_with_props: bool = True,
    ) -> None:
        super().__init__(width=frame_width, height=frame_height)
        self.prop_width = initial_prop_width
        self.prop_height = initial_prop_height
        self.prop_fourcc = initial_fourcc
        self._accept_sets = accept_sets
        self._readback_fourcc_override = readback_fourcc_override
        self._readback_fourcc_zero = readback_fourcc_zero
        self._set_exception = set_exception
        self._sync_frame_size_with_props = sync_frame_size_with_props
        self.events: list[tuple[Any, ...]] = []

    def set(self, prop_id: int, value: float) -> bool:
        with self._lock:
            self.events.append(("set", prop_id, value))
            if self._set_exception is not None:
                raise self._set_exception
            if not self._accept_sets:
                return False
            if prop_id == cv2.CAP_PROP_FOURCC:
                code = int(round(value))
                self.prop_fourcc = "".join(
                    chr((code >> (8 * i)) & 0xFF) for i in range(4)
                )
            elif prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                self.prop_width = int(round(value))
                if self._sync_frame_size_with_props:
                    self.width = self.prop_width
            elif prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                self.prop_height = int(round(value))
                if self._sync_frame_size_with_props:
                    self.height = self.prop_height
            return True

    def get(self, prop_id: int) -> float:
        with self._lock:
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                return float(self.prop_width)
            if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(self.prop_height)
            if prop_id == cv2.CAP_PROP_FOURCC:
                if self._readback_fourcc_zero:
                    return 0.0
                fourcc = (
                    self._readback_fourcc_override
                    if self._readback_fourcc_override is not None
                    else self.prop_fourcc
                )
                if fourcc is None:
                    return 0.0
                return float(cv2.VideoWriter_fourcc(*fourcc))
            return 0.0

    def grab(self) -> bool:
        with self._lock:
            self.events.append(("grab",))
        return super().grab()


def test_opencv_capture_default_factory_selects_v4l2_on_linux_and_default_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证默认 capture_factory 在 Linux 下显式使用 cv2.CAP_V4L2，非 Linux 沿用单参 cv2.VideoCapture。"""
    recorded_calls: list[tuple[Any, ...]] = []

    def _fake_video_capture(*args: Any) -> RollingUVCCaptureStub:
        recorded_calls.append(args)
        return RollingUVCCaptureStub(width=1920, height=1080)

    monkeypatch.setattr(cv2, "VideoCapture", _fake_video_capture)

    monkeypatch.setattr(opencv_cap_mod.sys, "platform", "linux")
    cap_linux = OpenCVCapture(device_index=4)
    cap_linux.start()
    cap_linux.close()
    assert recorded_calls[-1] == (4, cv2.CAP_V4L2)

    monkeypatch.setattr(opencv_cap_mod.sys, "platform", "darwin")
    cap_mac = OpenCVCapture(device_index=2)
    cap_mac.start()
    cap_mac.close()
    assert recorded_calls[-1] == (2,)


def test_opencv_capture_format_negotiation_order_readback_restart_and_region_bounds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证 FOURCC->宽->高设参顺序、fourcc_config/fourcc_readback 口径、961x541 闭区间裁剪及 close->start 重启协商。"""
    caplog.set_level(logging.WARNING, logger="ai_peripheral_mcp.capture.opencv_cap")
    created: list[_NegotiableUVCCaptureStub] = []

    def _factory(_idx: int) -> _NegotiableUVCCaptureStub:
        stub = _NegotiableUVCCaptureStub(
            frame_width=640,
            frame_height=480,
            initial_prop_width=640,
            initial_prop_height=480,
            initial_fourcc="YUYV",
            accept_sets=True,
            sync_frame_size_with_props=True,
        )
        created.append(stub)
        return stub

    cap = OpenCVCapture(
        device_index=4,
        capture_factory=_factory,
        capture_width=1920,
        capture_height=1080,
        capture_fourcc="MJPG",
    )

    for round_idx in range(2):
        cap.start()
        try:
            stub = created[round_idx]
            first_grab_idx = stub.events.index(("grab",))
            set_props_before_grab = [
                ev[1] for ev in stub.events[:first_grab_idx] if ev[0] == "set"
            ]
            assert set_props_before_grab == [
                cv2.CAP_PROP_FOURCC,
                cv2.CAP_PROP_FRAME_WIDTH,
                cv2.CAP_PROP_FRAME_HEIGHT,
            ]

            st = cap.status()
            assert st.ready is True
            assert (st.frame_width, st.frame_height) == (1920, 1080)
            assert "resolution=1920x1080" in st.detail
            assert "fourcc_config=MJPG fourcc_readback=MJPG" in st.detail
            assert "已协商为 MJPG" not in st.detail
            assert "negotiation_mismatch" not in st.detail
            assert "negotiation_error" not in st.detail

            if round_idx == 0:
                crop = cap.capture_screenshot(region=(0, 0, 500, 500))
                assert (crop.source_width, crop.source_height) == (1920, 1080)
                # 闭区间端点 +1：round(500*1919/1000)+1=961, round(500*1079/1000)+1=541
                assert (crop.width, crop.height) == (961, 541)
        finally:
            cap.close()
        assert cap.status().detail == "closed"

    assert len(created) == 2
    assert created[0].release_calls == 1
    assert created[1].release_calls == 1
    assert caplog.records == []


def test_opencv_capture_negotiation_mismatch_degrades_and_screenshot_reports_actual_frame_size(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证读回不符/不可读时降级继续并写明 fourcc_config/fourcc_readback，且 screenshot 始终以真实帧尺寸为准。"""
    caplog.set_level(logging.WARNING, logger="ai_peripheral_mcp.capture.opencv_cap")

    # 1. 读回与请求不符（请求 1920x1080/MJPG，实际读回 1280x720/YUYV）：降级继续、记 WARNING 与 status detail
    mismatch_stub = _NegotiableUVCCaptureStub(
        frame_width=1280,
        frame_height=720,
        initial_prop_width=1280,
        initial_prop_height=720,
        initial_fourcc="YUYV",
        accept_sets=False,
    )
    cap_mismatch = OpenCVCapture(
        device_index=4,
        capture_factory=lambda _i: mismatch_stub,
        capture_width=1920,
        capture_height=1080,
        capture_fourcc="MJPG",
    )
    cap_mismatch.start()
    try:
        st = cap_mismatch.status()
        assert st.ready is True
        assert (st.frame_width, st.frame_height) == (1280, 720)
        assert "resolution=1280x720" in st.detail
        assert "fourcc_config=MJPG fourcc_readback=YUYV" in st.detail
        assert "negotiation_mismatch" in st.detail
        assert "已协商为 MJPG" not in st.detail
        assert "fourcc_config=MJPG fourcc_readback=YUYV" in caplog.text
        shot = cap_mismatch.capture_screenshot()
        assert (shot.source_width, shot.source_height) == (1280, 720)
    finally:
        cap_mismatch.close()

    # 2. CAP_PROP_FOURCC 读回不到时明确写 fourcc_readback=unknown
    unknown_fourcc_stub = _NegotiableUVCCaptureStub(
        frame_width=1920,
        frame_height=1080,
        initial_prop_width=1920,
        initial_prop_height=1080,
        accept_sets=True,
        readback_fourcc_zero=True,
    )
    cap_unknown = OpenCVCapture(
        device_index=4,
        capture_factory=lambda _i: unknown_fourcc_stub,
        capture_width=1920,
        capture_height=1080,
        capture_fourcc="MJPG",
    )
    cap_unknown.start()
    try:
        st_u = cap_unknown.status()
        assert st_u.ready is True
        assert "fourcc_config=MJPG fourcc_readback=unknown" in st_u.detail
        assert "negotiation_mismatch" in st_u.detail
    finally:
        cap_unknown.close()

    # 3. CAP_PROP 属性虚报 1920x1080，但实际 retrieve() 解码帧为 640x480：
    #    MCP screenshot 元数据 source= 与 status() 必须以真实帧尺寸 640x480 为准
    lying_prop_stub = _NegotiableUVCCaptureStub(
        frame_width=640,
        frame_height=480,
        initial_prop_width=1920,
        initial_prop_height=1080,
        initial_fourcc="MJPG",
        accept_sets=True,
        sync_frame_size_with_props=False,
    )
    cap_lying = OpenCVCapture(
        device_index=4,
        capture_factory=lambda _i: lying_prop_stub,
        capture_width=1920,
        capture_height=1080,
        capture_fourcc="MJPG",
    )
    cap_lying.start()
    try:
        # start() 阶段未解码，仅拿到属性提示 1920x1080
        assert (cap_lying.status().frame_width, cap_lying.status().frame_height) == (
            1920,
            1080,
        )
        server = create_server(
            Settings(mode="mock", log_file=tmp_path / "real_source_size.log"),
            capture=cap_lying,
        )

        async def _verify_mcp_screenshot() -> None:
            async with Client(server) as client:
                full_res = await client.call_tool("screenshot", {})
                full_meta = full_res.content[1].text
                assert "source=640x480" in full_meta
                assert "source=1920x1080" not in full_meta

                crop_res = await client.call_tool(
                    "screenshot", {"region": [0, 0, 500, 500]}
                )
                crop_meta = crop_res.content[1].text
                assert "source=640x480" in crop_meta
                assert "output=321x241" in crop_meta

        asyncio.run(_verify_mcp_screenshot())
        # 解码后 status() 也必须刷新为真实帧尺寸
        st_after = cap_lying.status()
        assert (st_after.frame_width, st_after.frame_height) == (640, 480)
        assert "resolution=640x480" in st_after.detail
    finally:
        cap_lying.close()


def test_opencv_capture_set_exception_no_set_stub_and_invalid_negotiation_args(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证设参抛异常降级、无 set() 桩默认零告警与显式协商降级，以及非法协商参数拒绝。"""
    caplog.set_level(logging.WARNING, logger="ai_peripheral_mcp.capture.opencv_cap")

    # 1. 无 set() 桩 + 默认构造（不协商）：零告警、不污染 status detail
    no_set_stub = RollingUVCCaptureStub(width=1280, height=720)
    assert not hasattr(no_set_stub, "set")
    cap_default = OpenCVCapture(device_index=0, capture_factory=lambda _i: no_set_stub)
    cap_default.start()
    try:
        st_def = cap_default.status()
        assert st_def.ready is True
        assert (st_def.frame_width, st_def.frame_height) == (1280, 720)
        assert "fourcc_config" not in st_def.detail
        assert "negotiation_" not in st_def.detail
    finally:
        cap_default.close()
    assert caplog.records == []

    # 2. 无 set() 桩 + 显式要求协商：不抛 AttributeError，记 WARNING 并降级继续
    no_set_stub2 = RollingUVCCaptureStub(width=1280, height=720)
    cap_explicit_no_set = OpenCVCapture(
        device_index=0,
        capture_factory=lambda _i: no_set_stub2,
        capture_width=1920,
        capture_height=1080,
        capture_fourcc="MJPG",
    )
    cap_explicit_no_set.start()
    try:
        st_ns = cap_explicit_no_set.status()
        assert st_ns.ready is True
        assert "set() unavailable" in st_ns.detail
        assert "fourcc_config=MJPG fourcc_readback=unknown" in st_ns.detail
        shot = cap_explicit_no_set.capture_screenshot()
        assert (shot.source_width, shot.source_height) == (1280, 720)
    finally:
        cap_explicit_no_set.close()
    assert "set() unavailable" in caplog.text

    # 3. cap.set() 抛异常：不阻断 start()，降级继续并记录 negotiation_error
    caplog.clear()
    err_stub = _NegotiableUVCCaptureStub(
        frame_width=640,
        frame_height=480,
        initial_prop_width=640,
        initial_prop_height=480,
        initial_fourcc="YUYV",
        set_exception=RuntimeError("V4L2 VIDIOC_S_FMT failed"),
    )
    cap_err = OpenCVCapture(
        device_index=4,
        capture_factory=lambda _i: err_stub,
        capture_width=1920,
        capture_height=1080,
        capture_fourcc="MJPG",
    )
    cap_err.start()
    try:
        st_err = cap_err.status()
        assert st_err.ready is True
        assert "negotiation_error" in st_err.detail
        assert "VIDIOC_S_FMT failed" in st_err.detail
        assert "fourcc_config=MJPG fourcc_readback=YUYV" in st_err.detail
        shot = cap_err.capture_screenshot()
        assert (shot.source_width, shot.source_height) == (640, 480)
    finally:
        cap_err.close()
    assert "VIDIOC_S_FMT failed" in caplog.text

    # 4. 非法构造参数校验
    with pytest.raises(ValueError, match="capture_width and capture_height"):
        OpenCVCapture(device_index=0, capture_width=1920)
    with pytest.raises(ValueError, match="capture_width and capture_height"):
        OpenCVCapture(device_index=0, capture_height=1080)
    for bad_dim in (0, -1, True, False, 1920.0, "1920"):
        with pytest.raises(ValueError, match="capture_width"):
            OpenCVCapture(
                device_index=0,
                capture_width=bad_dim,  # type: ignore[arg-type]
                capture_height=1080,
            )
        with pytest.raises(ValueError, match="capture_height"):
            OpenCVCapture(
                device_index=0,
                capture_width=1920,
                capture_height=bad_dim,  # type: ignore[arg-type]
            )
    for bad_fourcc in ("", "mjpg", "MJ", "MJPG2", "MJ P", 123, True):
        with pytest.raises(ValueError, match="capture_fourcc"):
            OpenCVCapture(
                device_index=0,
                capture_fourcc=bad_fourcc,  # type: ignore[arg-type]
            )
