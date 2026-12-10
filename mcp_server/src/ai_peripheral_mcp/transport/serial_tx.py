"""ESP32-S3 UART0 JSONL 同步串口传输驱动（POSIX 防复位与独占锁、自动重连、严格一问一答与安全路径）。

详见docs/design-v0.1.md 第 4.1–4.3、5 节：
- 打开物理串口前先实例化未打开的 ``serial.Serial()`` 并配置 8N1 / 无流控 / ``exclusive = True``：
  - POSIX 平台（Linux 等）：在 ``open()`` 前显式设置 ``dtr = True; rts = True``（避免 ``pyserial`` 在内核抬高
    ``(DTR=1, RTS=1)`` 后拆步执行 ``TIOCMBIC(DTR)`` → ``TIOCMBIC(RTS)`` 踩中 ESP32 自动下载电路的
    ``(DTR=0, RTS=1)`` 复位态）；``open()`` 之后立即施加内核 ``TIOCEXCL`` 并清除 ``termios.HUPCL``
    （因 ``pyserial`` 在 ``open()`` 内部配置 ``termios`` 时可能保留/恢复 ``HUPCL``），任一步失败均关闭句柄并报错；
  - 非 POSIX 平台（Windows，本轮未实机验证）：保留 ``open()`` 前显式置 ``dtr = False; rts = False``；
- 使用 ``threading.Lock`` 严格串行化一问一答；
- 每次物理发送单调递增分配整数 ``id`` 并严格校验回执 ``id``，防串包，**严禁跨调用同 id 幂等去重**；
- 连上后与断线重连成功后立即尽最大努力补发 ``release_all``；关闭退出前尽最大努力释放；
- 发生 ``SERIAL_TIMEOUT``、串口断开或协议残帧/错包异常时，**绝不自动重发原指令**，并附带先 ``screenshot`` 确认提示；
- 当 ``cmd`` 属于 ``PRESS_STATE_COMMANDS``（``click`` / ``type`` / ``hotkey`` / ``mouse_down``）且在写出阶段或等待回执阶段异常时，
  立即在同一互斥锁内尽最大努力补发 ``release_all``（首次 + 最多 ``release_all_retries`` 次重试，断线时含重连尝试），
  仍未确认送达则停止重试并在异常中明确报告交由固件看门狗兜底；
- 支持通过 ``serial_io``（预注入流）、``serial_factory``（串口实例工厂，默认 ``serial.Serial``）与 ``fault_injector`` 进行无硬件确定性测试。
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
import math
import os
import threading
import time
from typing import Any, Protocol, runtime_checkable

if os.name == "posix":
    import fcntl
    import termios
else:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
    termios = None  # type: ignore[assignment]

import serial

from ai_peripheral_mcp.config import (
    DEFAULT_BAUD_RATE,
    DEFAULT_COMMAND_TIMEOUT_S,
    DEFAULT_RELEASE_ALL_RETRIES,
)
from ai_peripheral_mcp.protocol import (
    MAX_JSONL_BYTES,
    ErrorCode,
    ProtocolError,
    TransportError,
    TransportResponse,
    decode_jsonl,
    encode_jsonl,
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


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_posix_platform() -> bool:
    """判断当前运行环境是否启用 POSIX 防复位（A1）与内核 TIOCEXCL 独占路径。"""
    return os.name == "posix" and fcntl is not None and termios is not None


def _extract_serial_fd(ser: Any) -> int | None:
    """若串口对象提供真实 POSIX 文件描述符则返回整数 fd，无 ``fileno`` 的纯内存测试桩返回 ``None``。"""
    fileno_fn = getattr(ser, "fileno", None)
    if not callable(fileno_fn):
        return None
    fd = fileno_fn()
    if not _is_strict_int(fd) or fd < 0:
        raise serial.SerialException(
            f"Invalid POSIX serial file descriptor returned by fileno(): {fd!r}"
        )
    return fd


def _configure_posix_tty_after_open(fd: int) -> None:
    """在 POSIX 串口 ``open()`` 之后强制施加内核 ``TIOCEXCL`` 并清除 ``HUPCL``。

    任一步失败都必须抛异常，交由调用方关闭句柄并向上报错，绝不静默返回已打开状态。
    """
    assert fcntl is not None and termios is not None
    tioc_excl = getattr(termios, "TIOCEXCL", None)
    if tioc_excl is None:
        raise serial.SerialException(
            "termios.TIOCEXCL is unavailable on this POSIX platform"
        )
    try:
        fcntl.ioctl(fd, tioc_excl)
    except OSError as exc:
        raise serial.SerialException(
            f"Failed to set TIOCEXCL on serial fd {fd}: {exc}"
        ) from exc

    try:
        attrs = termios.tcgetattr(fd)
        attrs[2] &= ~termios.HUPCL
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
    except (OSError, termios.error) as exc:
        tioc_nxcl = getattr(termios, "TIOCNXCL", None)
        if tioc_nxcl is not None:
            with suppress(Exception):
                fcntl.ioctl(fd, tioc_nxcl)
        raise serial.SerialException(
            f"Failed to clear HUPCL on serial fd {fd}: {exc}"
        ) from exc


def _release_posix_tiocexcl_best_effort(serial_obj: Any) -> None:
    """在关闭 POSIX 串口句柄前尽最大努力释放 ``TIOCEXCL``。"""
    if not _is_posix_platform() or not getattr(serial_obj, "is_open", False):
        return
    assert fcntl is not None and termios is not None
    tioc_nxcl = getattr(termios, "TIOCNXCL", None)
    if tioc_nxcl is None:
        return
    with suppress(Exception):
        fd = _extract_serial_fd(serial_obj)
        if fd is not None:
            fcntl.ioctl(fd, tioc_nxcl)


def _is_disconnect_io_error(exc: BaseException) -> bool:
    """判断底层异常是否属于串口物理断连/句柄失效（排除单纯读写超时）。"""
    return isinstance(exc, (serial.SerialException, OSError)) and not isinstance(
        exc, (TimeoutError, serial.SerialTimeoutException)
    )


@runtime_checkable
class SerialPortLike(Protocol):
    """与 ``pyserial.Serial`` 兼容的最小同步字节流接口（供单测注入与真实串口共用）。"""

    is_open: bool
    timeout: float | None

    def write(self, data: bytes) -> int | None:
        """向串口写入原始字节。"""

    def flush(self) -> None:
        """刷新串口写缓冲。"""

    def readline(self, size: int = -1) -> bytes:
        """读取至 ``\\n``、达到 ``size`` 上限或超时返回。"""

    def close(self) -> None:
        """关闭底层串口流。"""


_SERIAL_CLEANUP_RESERVE_S = 0.05
_SERIAL_DEADLINE_EPSILON_S = 1e-9


class SerialTransport(HidTransport):
    """ESP32-S3 UART0 JSONL 同步串口驱动。"""

    supports_pre_write_check: bool = True

    def __init__(
        self,
        port: str,
        *,
        baud_rate: int = DEFAULT_BAUD_RATE,
        default_timeout_s: float = DEFAULT_COMMAND_TIMEOUT_S,
        release_all_retries: int = DEFAULT_RELEASE_ALL_RETRIES,
        serial_io: SerialPortLike | None = None,
        serial_factory: Callable[[], Any] | None = None,
        fault_injector: FaultInjector | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(port, str) or "\x00" in port:
            raise ValueError(
                f"port must be a string without NUL bytes, got {port!r}"
            )
        if not _is_strict_int(baud_rate) or baud_rate <= 0:
            raise ValueError(
                f"baud_rate must be a positive integer, got {baud_rate!r}"
            )
        if (
            isinstance(default_timeout_s, bool)
            or not isinstance(default_timeout_s, (int, float))
            or not math.isfinite(default_timeout_s)
            or default_timeout_s <= 0.0
        ):
            raise ValueError(
                f"default_timeout_s must be a finite positive number, got {default_timeout_s!r}"
            )
        validated_retries = validate_release_all_retries(release_all_retries)
        if serial_io is not None and serial_factory is not None:
            raise ValueError("Cannot specify both serial_io and serial_factory")
        if serial_factory is not None and not callable(serial_factory):
            raise ValueError("serial_factory must be callable or None")
        if fault_injector is not None and not callable(fault_injector):
            raise ValueError("fault_injector must be callable or None")

        self._port = port.strip()
        self._baud_rate = baud_rate
        self._default_timeout_s = float(default_timeout_s)
        self._release_all_retries = validated_retries
        self._lock = threading.Lock()
        self._next_id = 1
        self._owns_serial = serial_io is None
        self._serial_factory: Callable[[], Any] = (
            serial_factory if serial_factory is not None else serial.Serial
        )
        self._serial: SerialPortLike | None = serial_io
        self._active_session = False
        self._fault_injector: FaultInjector | None = fault_injector
        self._clock: Callable[[], float] = clock

    @property
    def connected(self) -> bool:
        """当前串口流是否处于已打开可用状态。"""
        with self._lock:
            return bool(self._serial is not None and self._serial.is_open)

    @property
    def next_id(self) -> int:
        """下一条待分配的递增请求 ``id``（只读观测属性）。"""
        with self._lock:
            return self._next_id

    def set_fault_injector(self, injector: FaultInjector | None) -> None:
        """设置或清除可测失败注入钩子（传入 ``None`` 恢复正常收发）。"""
        if injector is not None and not callable(injector):
            raise ValueError("fault_injector must be callable or None")
        with self._lock:
            self._fault_injector = injector

    def _close_serial_handle_locked(self) -> None:
        """在已持有 ``self._lock`` 时安全关闭并解绑当前底层串口句柄。"""
        serial_obj = self._serial
        self._serial = None
        if serial_obj is not None:
            _release_posix_tiocexcl_best_effort(serial_obj)
            with suppress(Exception):
                serial_obj.close()

    def _open_serial_locked(self) -> None:
        """在已持有 ``self._lock`` 时按防复位与独占规范创建并打开串口。

        严格顺序：无参构造未打开实例 -> 配置 8N1/无流控/超时/端口/波特率/``exclusive=True`` ->
        按平台设置 DTR/RTS（POSIX 为 ``dtr=True, rts=True``；非 POSIX 为 ``dtr=False, rts=False``）->
        调用 ``open()`` -> POSIX 上施加内核 ``TIOCEXCL`` 并清除 ``HUPCL``（任一步失败均关句柄并报错）。
        """
        if not self._port:
            raise TransportError(
                ErrorCode.SERIAL_DISCONNECTED,
                "[SERIAL_DISCONNECTED] Serial port path is empty",
                may_have_taken_effect=False,
            )

        is_posix = _is_posix_platform()
        ser: Any = None
        try:
            ser = self._serial_factory()
            if getattr(ser, "is_open", False):
                with suppress(Exception):
                    ser.close()
                raise TransportError(
                    ErrorCode.SERIAL_DISCONNECTED,
                    f"[SERIAL_DISCONNECTED] serial_factory returned an already-open instance for "
                    f"{self._port!r}; serial settings and DTR/RTS must be configured before open()",
                    may_have_taken_effect=False,
                )

            ser.port = self._port
            ser.baudrate = self._baud_rate
            if hasattr(ser, "bytesize"):
                ser.bytesize = serial.EIGHTBITS
            if hasattr(ser, "parity"):
                ser.parity = serial.PARITY_NONE
            if hasattr(ser, "stopbits"):
                ser.stopbits = serial.STOPBITS_ONE
            if hasattr(ser, "xonxoff"):
                ser.xonxoff = False
            if hasattr(ser, "rtscts"):
                ser.rtscts = False
            if hasattr(ser, "dsrdtr"):
                ser.dsrdtr = False
            if hasattr(ser, "exclusive"):
                ser.exclusive = True
            ser.timeout = self._default_timeout_s
            if hasattr(ser, "write_timeout"):
                ser.write_timeout = self._default_timeout_s

            # 防复位硬约束：必须在 open() 之前显式配置 DTR / RTS
            if is_posix:
                # POSIX（Linux cdc_acm + CH343 实测候选 A1）：内核 open() 同步抬高 (1,1)，
                # 此处保持 dtr=True/rts=True，避免 pyserial 拆步 TIOCMBIC(DTR)->TIOCMBIC(RTS) 踩中 (0,1) 复位态
                ser.dtr = True
                ser.rts = True
            else:
                # 非 POSIX（Windows，本轮未实机验证）：保持原 open() 前拉低约定
                ser.dtr = False
                ser.rts = False
            ser.open()

            if not getattr(ser, "is_open", False):
                raise serial.SerialException(
                    f"Serial port {self._port!r} did not report is_open=True after open()"
                )

            if is_posix:
                fd = _extract_serial_fd(ser)
                if fd is not None:
                    _configure_posix_tty_after_open(fd)
        except TransportError:
            raise
        except (serial.SerialException, OSError, ValueError) as exc:
            if ser is not None:
                _release_posix_tiocexcl_best_effort(ser)
                with suppress(Exception):
                    ser.close()
            raise TransportError(
                ErrorCode.SERIAL_DISCONNECTED,
                f"[SERIAL_DISCONNECTED] Failed to open serial port {self._port!r}: {exc}",
                may_have_taken_effect=False,
                write_started=False,
            ) from exc
        except BaseException:
            if ser is not None:
                _release_posix_tiocexcl_best_effort(ser)
                with suppress(Exception):
                    ser.close()
            raise

        self._serial = ser

    def _reconnect_locked(self) -> TransportResponse | None:
        """在活动会话内尝试重连真实串口，并在重连成功后立即尽最大努力补发 ``release_all``。"""
        self._close_serial_handle_locked()
        try:
            self._open_serial_locked()
        except TransportError as exc:
            raise TransportError(
                ErrorCode.SERIAL_DISCONNECTED,
                f"[SERIAL_DISCONNECTED] Serial port {self._port!r} disconnected and reconnect failed: "
                f"{exc.message}",
                may_have_taken_effect=False,
                write_started=False,
            ) from exc

        rel_resp = self._release_all_locked()
        if self._serial is None or not self._serial.is_open:
            raise TransportError(
                ErrorCode.SERIAL_DISCONNECTED,
                f"[SERIAL_DISCONNECTED] Serial port {self._port!r} disconnected immediately after reconnect",
                may_have_taken_effect=False,
                write_started=False,
            )
        return rel_resp

    def connect(self) -> None:
        """建立串口连接，并在连接成功后立即尽最大努力补发 ``release_all``。"""
        with self._lock:
            if self._owns_serial:
                if (
                    self._active_session
                    and self._serial is not None
                    and self._serial.is_open
                ):
                    return

                self._close_serial_handle_locked()
                self._open_serial_locked()
                self._active_session = True
                self._release_all_locked()
                if self._serial is None or not self._serial.is_open:
                    self._active_session = False
                    raise TransportError(
                        ErrorCode.SERIAL_DISCONNECTED,
                        f"[SERIAL_DISCONNECTED] Serial port {self._port!r} disconnected during initial release_all",
                        may_have_taken_effect=False,
                        write_started=False,
                    )
                return

            if self._serial is None or not self._serial.is_open:
                raise TransportError(
                    ErrorCode.SERIAL_DISCONNECTED,
                    f"[SERIAL_DISCONNECTED] Injected serial_io for {self._port or '<memory>'} is not open",
                    may_have_taken_effect=False,
                )
            if not self._active_session:
                self._active_session = True
                self._release_all_locked()

    def close(self) -> None:
        """退出前尽最大努力补发 ``release_all`` 并关闭已挂载的串口流。"""
        with self._lock:
            self._active_session = False
            if self._serial is None:
                return
            if self._serial.is_open:
                with suppress(Exception):
                    self._release_all_locked()
            self._close_serial_handle_locked()

    def _classify_io_exception(
        self,
        exc: BaseException,
        *,
        cmd: str,
        req_id: int,
        may_have_taken_effect: bool,
    ) -> TransportError:
        """将底层超时/串口异常精确映射为标准 ``TransportError``。

        注意：``serial.SerialTimeoutException`` 与 Python ``TimeoutError`` 均继承自 ``OSError``，
        必须先于 ``(serial.SerialException, OSError)`` 捕获，避免把超时误判为断连。
        """
        if isinstance(exc, TransportError):
            resolved_write_started = (
                exc.write_started
                if exc.write_started is not None
                else may_have_taken_effect
            )
            return TransportError(
                exc.code,
                exc.message,
                may_have_taken_effect=exc.may_have_taken_effect or may_have_taken_effect,
                release_all_attempted=exc.release_all_attempted,
                release_all_succeeded=exc.release_all_succeeded,
                write_started=resolved_write_started,
            )
        if isinstance(exc, (TimeoutError, serial.SerialTimeoutException)):
            return TransportError(
                ErrorCode.SERIAL_TIMEOUT,
                f"[SERIAL_TIMEOUT] Command {cmd!r} (id={req_id}) timed out: {exc}",
                may_have_taken_effect=may_have_taken_effect,
                write_started=may_have_taken_effect,
            )
        if isinstance(exc, (serial.SerialException, OSError)):
            return TransportError(
                ErrorCode.SERIAL_DISCONNECTED,
                f"[SERIAL_DISCONNECTED] Serial I/O error on command {cmd!r} (id={req_id}): {exc}",
                may_have_taken_effect=may_have_taken_effect,
                write_started=may_have_taken_effect,
            )
        raise exc

    def _prepare_serial_before_write_locked(self, effective_timeout: float) -> None:
        """在写出新请求前配置超时并清理接收缓冲区残留脏字节。"""
        assert self._serial is not None
        self._serial.timeout = effective_timeout
        if hasattr(self._serial, "write_timeout"):
            self._serial.write_timeout = effective_timeout
        if hasattr(self._serial, "reset_input_buffer"):
            self._serial.reset_input_buffer()

    def _exchange_once_locked(
        self,
        cmd: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        allow_pre_write_reconnect: bool = True,
        pre_write_check: Callable[[], None] | None = None,
        deadline_monotonic: float | None = None,
        final_write_guard: Callable[[], None] | None = None,
    ) -> TransportResponse:
        """在已持有 ``self._lock`` 的前提下执行严格单次 JSONL 请求—回执交互（绝不重发已写出指令）。"""
        # 预校验 JSONL 可序列化性与 512B 帧长限制，避免非法负载消耗 _next_id 或触发无谓重连
        preview_payload: dict[str, Any] = {"id": self._next_id, "cmd": cmd}
        if params is not None:
            preview_payload.update(params)
        encode_jsonl(preview_payload)

        if self._serial is None or not self._serial.is_open:
            if allow_pre_write_reconnect and self._owns_serial and self._active_session:
                self._reconnect_locked()
            else:
                raise TransportError(
                    ErrorCode.SERIAL_DISCONNECTED,
                    "[SERIAL_DISCONNECTED] Serial port is not connected",
                    may_have_taken_effect=False,
                    write_started=False,
                )

        effective_timeout = (
            self._default_timeout_s if timeout_s is None else float(timeout_s)
        )

        # 阶段 1：写入前设置超时并清空可能滞留的旧回执残余字节（此时尚未写出本条指令，0 字节已发）
        try:
            self._prepare_serial_before_write_locked(effective_timeout)
        except BaseException as pre_exc:
            if _is_disconnect_io_error(pre_exc) and self._owns_serial:
                self._close_serial_handle_locked()
                if allow_pre_write_reconnect and self._active_session:
                    # 空闲期拔插串口导致旧 fd 失效：因本条指令尚未写出，安全重连并补发 release_all 后继续本次发送
                    self._reconnect_locked()
                    try:
                        self._prepare_serial_before_write_locked(effective_timeout)
                    except BaseException as retry_pre_exc:
                        if _is_disconnect_io_error(retry_pre_exc):
                            self._close_serial_handle_locked()
                        raise self._classify_io_exception(
                            retry_pre_exc,
                            cmd=cmd,
                            req_id=self._next_id,
                            may_have_taken_effect=False,
                        ) from retry_pre_exc
                else:
                    raise self._classify_io_exception(
                        pre_exc,
                        cmd=cmd,
                        req_id=self._next_id,
                        may_have_taken_effect=False,
                    ) from pre_exc
            else:
                raise self._classify_io_exception(
                    pre_exc,
                    cmd=cmd,
                    req_id=self._next_id,
                    may_have_taken_effect=False,
                ) from pre_exc

        req_id = self._next_id
        payload: dict[str, Any] = {"id": req_id, "cmd": cmd}
        if params is not None:
            payload.update(params)

        # 最终编码校验先于递增 _next_id 与串口写入（兼容重连补发 release_all 后 id 位数增长的极端边界）
        raw_frame = encode_jsonl(payload)

        # 写前线性化点：在所有写前准备/自动重连/清缓冲完成之后、真正写出任何字节之前调用 pre_write_check；
        # 若检查失败，必须保持 write_started=False 并零字节写出。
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

        # P1-2：若传入绝对 deadline，在 pre_write_check 完成后、最后一次配置串口超时前按剩余预算收紧
        assert self._serial is not None
        if deadline_monotonic is not None:
            remaining = (
                deadline_monotonic
                - self._clock()
                - _SERIAL_CLEANUP_RESERVE_S
                - _SERIAL_DEADLINE_EPSILON_S
            )
            if remaining <= 0.0:
                raise TransportError(
                    ErrorCode.SERIAL_TIMEOUT,
                    f"[SEQUENCE_TIMEOUT] Deadline exceeded before writing {cmd!r}",
                    may_have_taken_effect=False,
                    write_started=False,
                )
            effective_timeout = min(effective_timeout, remaining)
            try:
                self._serial.timeout = effective_timeout
                self._serial.write_timeout = effective_timeout
            except BaseException as cfg_exc:
                if _is_disconnect_io_error(cfg_exc) and self._owns_serial:
                    self._close_serial_handle_locked()
                raise self._classify_io_exception(
                    cfg_exc,
                    cmd=cmd,
                    req_id=req_id,
                    may_have_taken_effect=False,
                ) from cfg_exc

        # P0-1：最终轻量写前守卫——位于最后一次可阻塞串口超时配置之后、write() 之前，
        # 仅复检 stop/代次/绝对截止/粘性 abort，失败必须保持 write_started=False 且零字节写出。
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

        # 阶段 2：写出 JSONL 帧并读取匹配 req_id 的单行回执；一旦进入 write()，指令即可能已送达固件生效，严禁重发
        now_stage2 = self._clock()
        if deadline_monotonic is not None:
            deadline = min(
                now_stage2 + effective_timeout,
                deadline_monotonic - _SERIAL_CLEANUP_RESERVE_S,
            )
        else:
            deadline = now_stage2 + effective_timeout
        max_stale_frames = 8
        stale_discarded = 0

        try:
            self._serial.write(raw_frame)
            # P1-1：write() 完成后立即按绝对读取截止收紧 flush() 与首次 readline() 超时
            if deadline_monotonic is not None:
                rem_after_write = deadline - self._clock()
                if rem_after_write <= _SERIAL_DEADLINE_EPSILON_S:
                    raise TransportError(
                        ErrorCode.SERIAL_TIMEOUT,
                        f"[SERIAL_TIMEOUT] Deadline exceeded after writing {cmd!r} (id={req_id})",
                        may_have_taken_effect=True,
                        write_started=True,
                    )
                bounded_rem = min(effective_timeout, rem_after_write)
                self._serial.write_timeout = bounded_rem
                self._serial.timeout = bounded_rem
            self._serial.flush()

            injected_raw_line: bytes | None = None
            if self._fault_injector is not None:
                injected = self._fault_injector(dict(payload))
                if isinstance(injected, BaseException):
                    raise injected
                if isinstance(injected, bytes):
                    injected_raw_line = injected
        except BaseException as io_exc:
            if _is_disconnect_io_error(io_exc) and self._owns_serial:
                self._close_serial_handle_locked()
            raise self._classify_io_exception(
                io_exc,
                cmd=cmd,
                req_id=req_id,
                may_have_taken_effect=True,
            ) from io_exc

        while True:
            if injected_raw_line is not None:
                raw_line: Any = injected_raw_line
                injected_raw_line = None
            else:
                if deadline_monotonic is not None:
                    rem_for_read = deadline - self._clock()
                    if rem_for_read <= _SERIAL_DEADLINE_EPSILON_S:
                        raise TransportError(
                            ErrorCode.SERIAL_TIMEOUT,
                            f"[SERIAL_TIMEOUT] Deadline exceeded before reading response "
                            f"to {cmd!r} (id={req_id})",
                            may_have_taken_effect=True,
                            write_started=True,
                        )
                    try:
                        self._serial.timeout = min(effective_timeout, rem_for_read)
                    except BaseException as read_cfg_exc:
                        if _is_disconnect_io_error(read_cfg_exc) and self._owns_serial:
                            self._close_serial_handle_locked()
                        raise self._classify_io_exception(
                            read_cfg_exc,
                            cmd=cmd,
                            req_id=req_id,
                            may_have_taken_effect=True,
                        ) from read_cfg_exc
                try:
                    raw_line = self._serial.readline(MAX_JSONL_BYTES + 1)
                except BaseException as read_exc:
                    if _is_disconnect_io_error(read_exc) and self._owns_serial:
                        self._close_serial_handle_locked()
                    raise self._classify_io_exception(
                        read_exc,
                        cmd=cmd,
                        req_id=req_id,
                        may_have_taken_effect=True,
                    ) from read_exc

            if not isinstance(raw_line, (bytes, bytearray)):
                raise TransportError(
                    ErrorCode.INVALID_JSON,
                    f"[INVALID_JSON] Expected bytes from serial readline for {cmd!r} (id={req_id}), "
                    f"got {type(raw_line).__name__}",
                    may_have_taken_effect=True,
                    write_started=True,
                )

            raw_bytes = bytes(raw_line)
            if len(raw_bytes) == 0:
                raise TransportError(
                    ErrorCode.SERIAL_TIMEOUT,
                    f"[SERIAL_TIMEOUT] Waiting for response to {cmd!r} (id={req_id}) "
                    f"timed out after {effective_timeout:.3f}s",
                    may_have_taken_effect=True,
                    write_started=True,
                )

            # PySerial readline(MAX_JSONL_BYTES + 1) 在未超过长度上限却未读到 '\n' 时，表示半帧超时
            if not raw_bytes.endswith(b"\n") and len(raw_bytes) <= MAX_JSONL_BYTES:
                raise TransportError(
                    ErrorCode.SERIAL_TIMEOUT,
                    f"[SERIAL_TIMEOUT] Incomplete JSONL line before timeout for {cmd!r} "
                    f"(id={req_id}, {len(raw_bytes)} partial bytes)",
                    may_have_taken_effect=True,
                    write_started=True,
                )

            try:
                resp = decode_jsonl(raw_bytes)
            except ProtocolError as proto_exc:
                raise TransportError(
                    proto_exc.code,
                    f"[{proto_exc.code.value}] Invalid response frame for {cmd!r} "
                    f"(id={req_id}): {proto_exc.message}",
                    may_have_taken_effect=True,
                    write_started=True,
                ) from proto_exc

            if resp.id == req_id:
                return resp

            # 若读到早先已超时指令迟到抵达的旧回执（0 < resp.id < req_id），绝不误判为当前指令成功；
            # 在剩余超时预算内继续滤除该迟到帧并读取当前 req_id 的真实回执，防止后续会话永久错位一拍
            if (
                resp.id is not None
                and 0 < resp.id < req_id
                and stale_discarded < max_stale_frames
            ):
                stale_discarded += 1
                remaining = deadline - self._clock()
                if remaining <= 0.0:
                    raise TransportError(
                        ErrorCode.SERIAL_TIMEOUT,
                        f"[SERIAL_TIMEOUT] Timed out waiting for {cmd!r} (id={req_id}) "
                        f"after discarding stale response id={resp.id}",
                        may_have_taken_effect=True,
                        write_started=True,
                    )
                try:
                    self._serial.timeout = remaining
                except BaseException as timeout_set_exc:
                    if _is_disconnect_io_error(timeout_set_exc) and self._owns_serial:
                        self._close_serial_handle_locked()
                    raise self._classify_io_exception(
                        timeout_set_exc,
                        cmd=cmd,
                        req_id=req_id,
                        may_have_taken_effect=True,
                    ) from timeout_set_exc
                continue

            raise TransportError(
                ErrorCode.INVALID_JSON,
                f"[INVALID_JSON] Mismatched response id for {cmd!r}: "
                f"expected id={req_id}, got id={resp.id!r}",
                may_have_taken_effect=True,
                write_started=True,
            )

    def _release_all_locked(self) -> TransportResponse | None:
        """在已持有 ``self._lock`` 的前提下尽最大努力发送 ``release_all``（首次 + 最多 ``release_all_retries`` 次重试）。

        若处于已建立的自管真实串口会话且底层句柄已断开，每次尝试前会自动执行防复位重连再补发 ``release_all``。
        """
        max_attempts = 1 + self._release_all_retries
        for _ in range(max_attempts):
            if self._serial is None or not self._serial.is_open:
                if not (self._owns_serial and self._active_session):
                    return None
                try:
                    self._open_serial_locked()
                except TransportError:
                    continue

            try:
                resp = self._exchange_once_locked(
                    "release_all",
                    None,
                    timeout_s=self._default_timeout_s,
                    allow_pre_write_reconnect=False,
                )
            except (TransportError, ProtocolError):
                continue
            if resp.ok:
                return resp
        return None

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
        """发送单条 JSONL 指令并同步等待匹配 ``id`` 的回执。

        失败安全语义（第 4.1 节）：
        - 绝不在超时、串口异常、残帧或 ``id`` 错位后自动重发原指令；
        - 若 ``cmd`` 属于 ``PRESS_STATE_COMMANDS`` 且指令可能已发出（或写出阶段异常），
          立即在同一锁内执行有限次 ``release_all`` 补发（含断线自动重连释放），并将结果记入 ``TransportError``。
        """
        validate_command_envelope(cmd, params, timeout_s)

        with self._lock:
            try:
                return self._exchange_once_locked(
                    cmd,
                    params,
                    timeout_s=timeout_s,
                    allow_pre_write_reconnect=True,
                    pre_write_check=pre_write_check,
                    deadline_monotonic=deadline_monotonic,
                    final_write_guard=final_write_guard,
                )
            except TransportError as exc:
                if exc.may_have_taken_effect and should_auto_release_on_error(cmd):
                    rel_resp = self._release_all_locked()
                    exc = TransportError(
                        exc.code,
                        exc.message,
                        may_have_taken_effect=True,
                        release_all_attempted=True,
                        release_all_succeeded=bool(
                            rel_resp is not None and rel_resp.ok
                        ),
                        write_started=exc.write_started,
                    )
                raise format_safety_transport_error(exc) from exc

    def release_all_best_effort(self) -> TransportResponse | None:
        """尽最大努力发送 ``release_all``（最多 ``1 + release_all_retries`` 次尝试，含断线重连），全部失败返回 ``None``。"""
        with self._lock:
            return self._release_all_locked()

    def status(self) -> TransportStatus:
        """检查串口连接状态，并在已连接（或活动会话可自动重连）时通过单次 ``ping`` 查询固件状态。"""
        with self._lock:
            can_attempt = (
                (self._serial is not None and self._serial.is_open)
                or (self._owns_serial and self._active_session)
            )
        if not can_attempt:
            return TransportStatus(
                connected=False,
                backend="serial",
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
                backend="serial",
                usb_mounted=None,
                uptime_ms=None,
                fw_version=None,
                detail=f"ping failed: {exc}",
            )
        if not ping_resp.ok:
            return TransportStatus(
                connected=True,
                backend="serial",
                usb_mounted=None,
                uptime_ms=None,
                fw_version=None,
                detail=ping_resp.msg or "ping returned error",
            )

        raw_mounted = ping_resp.extra.get("usb_mounted")
        raw_uptime = ping_resp.extra.get("uptime_ms")
        raw_fw = ping_resp.extra.get("fw")
        return TransportStatus(
            connected=True,
            backend="serial",
            usb_mounted=raw_mounted if isinstance(raw_mounted, bool) else None,
            uptime_ms=raw_uptime if _is_strict_int(raw_uptime) else None,
            fw_version=raw_fw if isinstance(raw_fw, str) else None,
            detail="ok",
        )
