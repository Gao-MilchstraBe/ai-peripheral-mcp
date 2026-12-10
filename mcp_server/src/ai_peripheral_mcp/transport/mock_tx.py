"""无硬件联调 Mock 传输驱动（含第 4.1 节安全路径与失败注入支持）。

详见docs/design-v0.1.md 第 4 节与第 6 节：
- 通过 encode_jsonl / decode_jsonl 完成协议帧校验与回执构造，记录所有已发帧；
- 收到 move / click / mouse_down / mouse_up 时联动 MockCapture 标注红点、准星、拖拽轨迹与序号；
- 支持可选 ``fault_injector`` 故障注入：与 ``SerialTransport`` 对齐严格不重发及单帧
  ``PRESS_STATE_COMMANDS`` 异常后立即有限次补发 ``release_all`` 的安全语义。
"""

from __future__ import annotations

from collections.abc import Callable
import json
import threading
import time
from typing import TYPE_CHECKING, Any

import serial

from ai_peripheral_mcp.config import DEFAULT_RELEASE_ALL_RETRIES
from ai_peripheral_mcp.protocol import (
    HID_ABS_COORD_MAX,
    HID_ABS_COORD_MIN,
    MAX_JSONL_BYTES,
    MAX_TYPE_CHUNK_LEN,
    SCROLL_DELTA_MAX,
    SCROLL_DELTA_MIN,
    ErrorCode,
    ProtocolError,
    TransportError,
    TransportResponse,
    chunk_ascii_text,
    decode_jsonl,
    encode_jsonl,
    validate_hotkey,
)

from .base import (
    FaultInjector,
    HidTransport,
    TransportStatus,
    format_safety_transport_error,
    should_auto_release_on_error,
    validate_command_envelope,
    validate_release_all_retries,
)

if TYPE_CHECKING:
    from ai_peripheral_mcp.capture.mock_cap import MockCapture

KNOWN_COMMANDS: frozenset[str] = frozenset(
    {
        "ping",
        "move",
        "click",
        "mouse_down",
        "mouse_up",
        "scroll",
        "type",
        "hotkey",
        "release_all",
    }
)
VALID_MOUSE_BUTTONS: frozenset[str] = frozenset({"left", "right", "middle"})


def _is_strict_int(value: Any) -> bool:
    """判断是否为严格整数（排除 bool 子类）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_hid_coord(value: Any) -> bool:
    """判断是否为 0..32767 范围内的合法 HID 绝对坐标整数。"""
    return (
        _is_strict_int(value)
        and HID_ABS_COORD_MIN <= value <= HID_ABS_COORD_MAX
    )


class MockTransport(HidTransport):
    """Mock 串口驱动，供无硬件开发、故障注入与端到端闭环验证使用。"""

    supports_pre_write_check: bool = True

    def __init__(
        self,
        mock_capture: MockCapture | None = None,
        *,
        usb_mounted: bool = True,
        fw_version: str = "0.1.0",
        release_all_retries: int = DEFAULT_RELEASE_ALL_RETRIES,
        fault_injector: FaultInjector | None = None,
    ) -> None:
        if not isinstance(usb_mounted, bool):
            raise ValueError(f"usb_mounted must be a bool, got {usb_mounted!r}")
        if not isinstance(fw_version, str) or not fw_version.strip():
            raise ValueError(
                f"fw_version must be a non-empty string, got {fw_version!r}"
            )
        validated_retries = validate_release_all_retries(release_all_retries)
        if fault_injector is not None and not callable(fault_injector):
            raise ValueError("fault_injector must be callable or None")

        self._mock_capture = mock_capture
        self.sent_frames: list[dict[str, Any]] = []
        self.raw_frames: list[bytes] = []

        self._lock = threading.RLock()
        self._connected = False
        self._next_id = 1
        self._started_monotonic: float | None = None
        self._cursor_x = 0
        self._cursor_y = 0
        self._pressed_mouse_buttons: set[str] = set()
        self._usb_mounted = usb_mounted
        self._fw_version = fw_version.strip()
        self._release_all_retries = validated_retries
        self._fault_injector: FaultInjector | None = fault_injector

    @property
    def connected(self) -> bool:
        """当前 Mock 串口是否处于已连接状态。"""
        with self._lock:
            return self._connected

    @property
    def usb_mounted(self) -> bool:
        """模拟 ESP32-S3 OTG 口是否已枚举挂载到目标机。"""
        with self._lock:
            return self._usb_mounted

    @usb_mounted.setter
    def usb_mounted(self, mounted: bool) -> None:
        if not isinstance(mounted, bool):
            raise ValueError(f"usb_mounted must be a bool, got {mounted!r}")
        with self._lock:
            self._usb_mounted = mounted

    @property
    def cursor_position(self) -> tuple[int, int]:
        """当前模拟 HID 绝对光标位置 (0..32767)。"""
        with self._lock:
            return (self._cursor_x, self._cursor_y)

    @property
    def pressed_mouse_buttons(self) -> frozenset[str]:
        """当前处于按下态的模拟鼠标按键集合。"""
        with self._lock:
            return frozenset(self._pressed_mouse_buttons)

    def set_fault_injector(self, injector: FaultInjector | None) -> None:
        """设置或清除 Mock 故障注入钩子（传入 ``None`` 恢复正常模拟执行）。"""
        if injector is not None and not callable(injector):
            raise ValueError("fault_injector must be callable or None")
        with self._lock:
            self._fault_injector = injector

    def connect(self) -> None:
        """标记 Mock 传输已连接，初始化模拟计时与按键态。"""
        with self._lock:
            self._connected = True
            self._started_monotonic = time.monotonic()
            self._pressed_mouse_buttons.clear()

    def close(self) -> None:
        """清空模拟按键状态并断开连接。"""
        with self._lock:
            self._pressed_mouse_buttons.clear()
            if self._mock_capture is not None:
                self._mock_capture.reset_press_state()
            self._connected = False
            self._started_monotonic = None

    def _convert_injected_fault(
        self,
        exc: BaseException,
        *,
        cmd: str,
        req_id: int,
    ) -> TransportError:
        if isinstance(exc, TransportError):
            return TransportError(
                exc.code,
                exc.message,
                may_have_taken_effect=True,
                release_all_attempted=exc.release_all_attempted,
                release_all_succeeded=exc.release_all_succeeded,
            )
        if isinstance(exc, (TimeoutError, serial.SerialTimeoutException)):
            return TransportError(
                ErrorCode.SERIAL_TIMEOUT,
                f"[SERIAL_TIMEOUT] Simulated timeout on {cmd!r} (id={req_id}): {exc}",
                may_have_taken_effect=True,
            )
        if isinstance(exc, (serial.SerialException, OSError)):
            return TransportError(
                ErrorCode.SERIAL_DISCONNECTED,
                f"[SERIAL_DISCONNECTED] Simulated serial error on {cmd!r} (id={req_id}): {exc}",
                may_have_taken_effect=True,
            )
        raise exc

    def _parse_injected_raw_bytes(
        self,
        raw_bytes: bytes,
        *,
        cmd: str,
        req_id: int,
    ) -> TransportResponse:
        if len(raw_bytes) == 0:
            raise TransportError(
                ErrorCode.SERIAL_TIMEOUT,
                f"[SERIAL_TIMEOUT] Simulated empty read timeout on {cmd!r} (id={req_id})",
                may_have_taken_effect=True,
            )
        if not raw_bytes.endswith(b"\n") and len(raw_bytes) <= MAX_JSONL_BYTES:
            raise TransportError(
                ErrorCode.SERIAL_TIMEOUT,
                f"[SERIAL_TIMEOUT] Simulated partial JSONL timeout on {cmd!r} (id={req_id})",
                may_have_taken_effect=True,
            )
        try:
            resp = decode_jsonl(raw_bytes)
        except ProtocolError as proto_exc:
            raise TransportError(
                proto_exc.code,
                f"[{proto_exc.code.value}] Simulated malformed response on {cmd!r} "
                f"(id={req_id}): {proto_exc.message}",
                may_have_taken_effect=True,
            ) from proto_exc
        if resp.id != req_id:
            raise TransportError(
                ErrorCode.INVALID_JSON,
                f"[INVALID_JSON] Mismatched response id on {cmd!r}: "
                f"expected id={req_id}, got id={resp.id!r}",
                may_have_taken_effect=True,
            )
        return resp

    def send_command(
        self,
        cmd: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        pre_write_check: Callable[[], None] | None = None,
        deadline_monotonic: float | None = None,
        final_write_guard: Callable[[], None] | None = None,
    ) -> TransportResponse:
        """编码校验单条 JSONL 指令、记录已发帧、联动 MockCapture 并返回标准回执。"""
        validate_command_envelope(cmd, params, timeout_s)

        with self._lock:
            if not self._connected:
                raise TransportError(
                    ErrorCode.SERIAL_DISCONNECTED,
                    "MockTransport is not connected; call connect() first",
                    write_started=False,
                )

            req_id = self._next_id
            payload: dict[str, Any] = {"id": req_id, "cmd": cmd}
            if params is not None:
                payload.update(params)

            # 强制走协议层 encode_jsonl，确保以 '\n' 结尾且线长 <= 512B
            raw_frame = encode_jsonl(payload)
            recorded_frame: dict[str, Any] = json.loads(raw_frame.decode("utf-8"))

            if pre_write_check is not None:
                try:
                    pre_write_check()
                except TransportError as check_exc:
                    raise TransportError(
                        check_exc.code,
                        check_exc.message,
                        may_have_taken_effect=False,
                        release_all_attempted=check_exc.release_all_attempted,
                        release_all_succeeded=check_exc.release_all_succeeded,
                        write_started=False,
                    ) from check_exc

            if deadline_monotonic is not None:
                remaining = deadline_monotonic - time.monotonic() - 0.05 - 1e-9
                if remaining <= 0.0:
                    raise TransportError(
                        ErrorCode.SERIAL_TIMEOUT,
                        f"[SEQUENCE_TIMEOUT] Deadline exceeded before sending {cmd!r}",
                        may_have_taken_effect=False,
                        write_started=False,
                    )

            if final_write_guard is not None:
                try:
                    final_write_guard()
                except TransportError as guard_exc:
                    raise TransportError(
                        guard_exc.code,
                        guard_exc.message,
                        may_have_taken_effect=False,
                        release_all_attempted=guard_exc.release_all_attempted,
                        release_all_succeeded=guard_exc.release_all_succeeded,
                        write_started=False,
                    ) from guard_exc

            self._next_id += 1
            self.raw_frames.append(raw_frame)
            self.sent_frames.append(recorded_frame)

            try:
                if self._fault_injector is not None:
                    # 若 mouse_down 在固件端已按下后回执丢失/超时，保留模拟按下态以真实检验后续补释放效果
                    if (
                        cmd == "mouse_down"
                        and self._usb_mounted
                        and isinstance(recorded_frame.get("btn"), str)
                        and recorded_frame["btn"] in VALID_MOUSE_BUTTONS
                    ):
                        btn_pre = recorded_frame["btn"]
                        try:
                            injected = self._fault_injector(dict(recorded_frame))
                        except BaseException as fault_exc:
                            self._pressed_mouse_buttons.add(btn_pre)
                            if self._mock_capture is not None:
                                self._mock_capture.record_pointer_action(
                                    "mouse_down",
                                    self._cursor_x,
                                    self._cursor_y,
                                    button=btn_pre,
                                )
                            raise self._convert_injected_fault(
                                fault_exc, cmd=cmd, req_id=req_id
                            ) from fault_exc
                        if injected is not None:
                            self._pressed_mouse_buttons.add(btn_pre)
                            if self._mock_capture is not None:
                                self._mock_capture.record_pointer_action(
                                    "mouse_down",
                                    self._cursor_x,
                                    self._cursor_y,
                                    button=btn_pre,
                                )
                            if isinstance(injected, BaseException):
                                raise self._convert_injected_fault(
                                    injected, cmd=cmd, req_id=req_id
                                )
                            return self._parse_injected_raw_bytes(
                                bytes(injected), cmd=cmd, req_id=req_id
                            )
                    else:
                        try:
                            injected = self._fault_injector(dict(recorded_frame))
                        except BaseException as fault_exc:
                            raise self._convert_injected_fault(
                                fault_exc, cmd=cmd, req_id=req_id
                            ) from fault_exc
                        if isinstance(injected, BaseException):
                            raise self._convert_injected_fault(
                                injected, cmd=cmd, req_id=req_id
                            )
                        if isinstance(injected, bytes):
                            return self._parse_injected_raw_bytes(
                                injected, cmd=cmd, req_id=req_id
                            )

                raw_response_dict = self._simulate_firmware(
                    req_id, cmd, recorded_frame
                )
                return decode_jsonl(encode_jsonl(raw_response_dict))
            except TransportError as exc:
                if (
                    exc.may_have_taken_effect
                    and should_auto_release_on_error(cmd)
                    and not exc.release_all_attempted
                ):
                    rel_resp = self.release_all_best_effort()
                    exc = TransportError(
                        exc.code,
                        exc.message,
                        may_have_taken_effect=True,
                        release_all_attempted=True,
                        release_all_succeeded=bool(
                            rel_resp is not None and rel_resp.ok
                        ),
                    )
                raise format_safety_transport_error(exc) from exc

    def _simulate_firmware(
        self,
        req_id: int,
        cmd: str,
        frame: dict[str, Any],
    ) -> dict[str, Any]:
        """按第 4.2 / 4.3 节模拟 ESP32-S3 指令分发、参数校验与回执。"""
        if cmd not in KNOWN_COMMANDS:
            return {
                "id": req_id,
                "ok": False,
                "err": ErrorCode.UNKNOWN_CMD.value,
                "msg": f"Unknown command: {cmd}",
            }

        if cmd == "ping":
            if set(frame.keys()) != {"id", "cmd"}:
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": "ping does not accept extra arguments",
                }
            elapsed_ms = 0
            if self._started_monotonic is not None:
                elapsed_ms = max(
                    0, int((time.monotonic() - self._started_monotonic) * 1000)
                )
            return {
                "id": req_id,
                "ok": True,
                "usb_mounted": self._usb_mounted,
                "uptime_ms": elapsed_ms,
                "fw": self._fw_version,
            }

        if cmd == "release_all":
            if set(frame.keys()) != {"id", "cmd"}:
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": "release_all does not accept extra arguments",
                }
            self._pressed_mouse_buttons.clear()
            if self._mock_capture is not None:
                self._mock_capture.reset_press_state()
            return {"id": req_id, "ok": True}

        if not self._usb_mounted:
            return {
                "id": req_id,
                "ok": False,
                "err": ErrorCode.USB_NOT_MOUNTED.value,
                "msg": "HID device not mounted on target PC",
            }

        if cmd == "move":
            if set(frame.keys()) != {"id", "cmd", "x", "y"}:
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": "move requires exact integer arguments 'x' and 'y'",
                }
            x = frame["x"]
            y = frame["y"]
            if not (_is_valid_hid_coord(x) and _is_valid_hid_coord(y)):
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": f"move coordinates out of range 0..{HID_ABS_COORD_MAX}",
                }
            self._cursor_x = x
            self._cursor_y = y
            active_btn = (
                sorted(self._pressed_mouse_buttons)[0]
                if self._pressed_mouse_buttons
                else None
            )
            if self._mock_capture is not None:
                self._mock_capture.record_pointer_action(
                    "move", x, y, button=active_btn
                )
            return {"id": req_id, "ok": True}

        if cmd == "click":
            allowed_keys = {"id", "cmd", "x", "y", "btn", "clicks"}
            if not {"x", "y"}.issubset(frame.keys()) or not set(frame.keys()).issubset(
                allowed_keys
            ):
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": "click requires 'x', 'y' and optional 'btn', 'clicks'",
                }
            x = frame["x"]
            y = frame["y"]
            btn = frame.get("btn", "left")
            clicks = frame.get("clicks", 1)
            if (
                not _is_valid_hid_coord(x)
                or not _is_valid_hid_coord(y)
                or not isinstance(btn, str)
                or btn not in VALID_MOUSE_BUTTONS
                or not _is_strict_int(clicks)
                or clicks not in (1, 2)
            ):
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": "Invalid click arguments",
                }
            self._cursor_x = x
            self._cursor_y = y
            if self._mock_capture is not None:
                self._mock_capture.record_pointer_action("click", x, y, button=btn)
            return {"id": req_id, "ok": True}

        if cmd in ("mouse_down", "mouse_up"):
            if set(frame.keys()) != {"id", "cmd", "btn"}:
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": f"{cmd} requires 'btn'",
                }
            btn = frame["btn"]
            if not isinstance(btn, str) or btn not in VALID_MOUSE_BUTTONS:
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": f"Invalid mouse button for {cmd}: {btn!r}",
                }
            if cmd == "mouse_down":
                self._pressed_mouse_buttons.add(btn)
            else:
                self._pressed_mouse_buttons.discard(btn)
            if self._mock_capture is not None:
                self._mock_capture.record_pointer_action(
                    cmd, self._cursor_x, self._cursor_y, button=btn
                )
            return {"id": req_id, "ok": True}

        if cmd == "scroll":
            if set(frame.keys()) != {"id", "cmd", "delta"}:
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": "scroll requires integer 'delta'",
                }
            delta = frame["delta"]
            if (
                not _is_strict_int(delta)
                or delta < SCROLL_DELTA_MIN
                or delta > SCROLL_DELTA_MAX
            ):
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": f"scroll delta out of range {SCROLL_DELTA_MIN}..{SCROLL_DELTA_MAX}",
                }
            return {"id": req_id, "ok": True}

        if cmd == "type":
            if set(frame.keys()) != {"id", "cmd", "text"}:
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": "type requires 'text'",
                }
            text = frame["text"]
            if not isinstance(text, str) or len(text) > MAX_TYPE_CHUNK_LEN:
                return {
                    "id": req_id,
                    "ok": False,
                    "err": ErrorCode.INVALID_ARG.value,
                    "msg": f"type text must be a 1..{MAX_TYPE_CHUNK_LEN} ASCII string",
                }
            try:
                chunk_ascii_text(text, max_len=MAX_TYPE_CHUNK_LEN)
            except ProtocolError as exc:
                return {
                    "id": req_id,
                    "ok": False,
                    "err": exc.code.value,
                    "msg": exc.message,
                }
            return {"id": req_id, "ok": True}

        # cmd == "hotkey"
        if set(frame.keys()) != {"id", "cmd", "keys"}:
            return {
                "id": req_id,
                "ok": False,
                "err": ErrorCode.INVALID_ARG.value,
                "msg": "hotkey requires 'keys'",
            }
        try:
            validate_hotkey(frame["keys"])
        except ProtocolError as exc:
            return {
                "id": req_id,
                "ok": False,
                "err": exc.code.value,
                "msg": exc.message,
            }
        return {"id": req_id, "ok": True}

    def release_all_best_effort(self) -> TransportResponse | None:
        """尽最大努力下发 ``release_all``（最多 ``1 + release_all_retries`` 次尝试）；未连接或全部失败返回 ``None``。"""
        with self._lock:
            if not self._connected:
                self._pressed_mouse_buttons.clear()
                if self._mock_capture is not None:
                    self._mock_capture.reset_press_state()
                return None

            max_attempts = 1 + self._release_all_retries
            for _ in range(max_attempts):
                if not self._connected:
                    return None
                try:
                    resp = self.send_command("release_all")
                except (TransportError, ProtocolError):
                    continue
                if resp.ok:
                    return resp
            return None

    def status(self) -> TransportStatus:
        """返回 Mock 连接状态，并在已连接时通过 ping 获取 usb_mounted / uptime_ms / fw。"""
        with self._lock:
            if not self._connected:
                return TransportStatus(
                    connected=False,
                    backend="mock",
                    usb_mounted=None,
                    uptime_ms=None,
                    fw_version=None,
                    detail="disconnected",
                )
            try:
                ping_resp = self.send_command("ping")
            except (TransportError, ProtocolError) as exc:
                return TransportStatus(
                    connected=False,
                    backend="mock",
                    detail=f"ping failed: {exc}",
                )
            if not ping_resp.ok:
                return TransportStatus(
                    connected=True,
                    backend="mock",
                    detail=ping_resp.msg or "ping returned error",
                )
            return TransportStatus(
                connected=True,
                backend="mock",
                usb_mounted=ping_resp.extra.get("usb_mounted"),
                uptime_ms=ping_resp.extra.get("uptime_ms"),
                fw_version=ping_resp.extra.get("fw"),
                detail="ok",
            )
