"""基于 OpenCV 的真实 UVC 视频采集卡驱动（独立守护线程防陈旧帧 + 阻塞隔离开锁 + 原帧实际分辨率直出）。

详见docs/design-v0.1.md 第 5 节“关键防坑实现：防陈旧帧”：
- ``start()`` 打开采集卡后先执行首帧 ``grab()`` 验证视频流有效，随即启动独立守护线程持续调用
  ``cap.grab()`` 消费底层 V4L2 / DirectShow / MSMF 缓冲区中的陈旧帧，后台线程本身绝不解码图像；
- 仅在前景调用 ``get_latest_frame()`` / ``capture_screenshot()`` 时才调用 ``cap.retrieve()``
  解码最新一帧，保证 AI 看到的始终是实时画面；
- **防底层驱动阻塞挂死设计**：
  - 纯内存状态锁 ``_state_lock`` 绝不跨 ``cap.grab()`` / ``cap.retrieve()`` / ``cap.release()`` / ``thread.join()`` 持有；
  - ``close()`` 无需获取 ``session.io_lock`` 即可立即置位 ``stop_event`` 并清理活动状态，等待线程退出受
    ``close_timeout_s`` 严格限界；若底层 ``cap.grab()`` 卡死未返回，``close()`` 按时返回并将 ``cap.release()``
    安全移交守护线程在最终退出时执行（避免并发 ``grab`` + ``release`` 触发 C++ 崩溃，同时杜绝 ``close()`` 永久卡死）；
  - ``get_latest_frame()`` 获取 ``session.io_lock`` 受 ``io_timeout_s`` 严格限界，若 ``cap.grab()`` 断流卡死超时，
    立即标记不健康并抛 ``RuntimeError``（绝不挂起，也绝不返回断流前的冻结旧帧）；``status()`` 全程非阻塞；
  - 后台 ``grab`` 循环与前景 ``retrieve`` 采用双向轮转：前景等待 ``io_lock`` 时后台**每轮只让路一次**（1ms），
    随后置位 ``grab_waiting`` 获取 ``io_lock``；前景在拿锁前与拿锁后复检 ``grab_waiting``，若后台在等锁则立刻
    放锁并在 ``turn_cond`` 上按同一 ``io_timeout_s`` 截止时间退让，既避免前景被帧周期饿死，也避免连续前景插队
    把后台抓帧饿死、反复解码同一张旧帧；
  - ``_grab_started_monotonic`` 仅在已持有 ``session.io_lock`` 后记录，``status()`` 不得把「在等锁」误报成 ``grab`` 卡住；
    将 ``_healthy=False`` 写回时必须仍持有 ``io_lock``，避免断流后仍被 ``retrieve()`` 到旧帧；
  - ``capture_factory``（若提供）**必须在每次调用时返回新的采集句柄**，不得复用上一次 ``start()`` / ``close()`` 的同一对象；
  - ``close()`` 超时后旧会话可能尚未释放：``start()`` 不会干等旧句柄（以免把已修好的挂起再引进来），新会话仍用自己的句柄打开，
    并在日志与 ``status()`` 中明确提示旧会话仍未释放。真机 ``EBUSY`` 重试不在本层处理；
- 严格保留采集卡**当前实际输出的未缩放原帧**尺寸（不假定 1080p，亦不在采集层预缩放），由基类
  ``ScreenCapture.capture_screenshot`` 统一完成全屏 JPEG（最大宽 ``1920px``、只缩小不放大）或 ``region`` 原帧无损 PNG 裁剪。
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
import logging
import math
import sys
import threading
import time
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

from .base import CapturedFrame, CaptureStatus, ScreenCapture

DEFAULT_CAPTURE_IO_TIMEOUT_S = 1.0
DEFAULT_CAPTURE_CLOSE_TIMEOUT_S = 0.5

logger = logging.getLogger(__name__)
UNRELEASED_SESSION_HINT = "previous session still releasing"
_ASCII_UPPER_ALNUM: frozenset[str] = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def _is_strict_int(value: Any) -> bool:
    """判断是否为严格整数（排除 bool 子类）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_positive_timeout(value: Any, name: str) -> float:
    """校验超时参数为有限正数（排除 bool）。"""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(
            f"{name} must be a finite positive number, got {value!r}"
        )
    return float(value)


def _validate_positive_dim(value: Any, name: str) -> int:
    """校验协商目标宽/高为严格正整数（排除 bool）。"""
    if not _is_strict_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_fourcc(value: Any, name: str) -> str:
    """校验 4 位大写 ASCII 字母/数字 FourCC（如 'MJPG'、'YUYV'）。"""
    if (
        not isinstance(value, str)
        or len(value) != 4
        or not value.isascii()
        or any(ch not in _ASCII_UPPER_ALNUM for ch in value)
    ):
        raise ValueError(
            f"{name} must be a 4-character uppercase ASCII FourCC "
            f"(e.g. 'MJPG', 'YUYV'), got {value!r}"
        )
    return value


def _default_capture_factory(device_index: int) -> VideoCaptureLike:
    """默认采集卡打开工厂：Linux 优先显式使用 V4L2 后端，其余平台沿用 OpenCV 默认后端。"""
    if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
        return cv2.VideoCapture(device_index, cv2.CAP_V4L2)
    return cv2.VideoCapture(device_index)


def _probe_capture_dimensions(cap: Any) -> tuple[int | None, int | None]:
    """尝试从采集句柄读取初始输出宽高提示（仅在两个维度均为有效正数时采用）。"""
    if not hasattr(cap, "get"):
        return (None, None)
    try:
        raw_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        raw_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    except Exception:
        return (None, None)

    if (
        isinstance(raw_w, bool)
        or isinstance(raw_h, bool)
        or not isinstance(raw_w, (int, float))
        or not isinstance(raw_h, (int, float))
        or not math.isfinite(raw_w)
        or not math.isfinite(raw_h)
    ):
        return (None, None)

    width = int(round(raw_w))
    height = int(round(raw_h))
    if width <= 0 or height <= 0:
        return (None, None)
    return (width, height)


def _probe_capture_fourcc(cap: Any) -> str | None:
    """读取 CAP_PROP_FOURCC 属性读回值（仅表示属性回显，不证明解码帧必然来自该编码）。"""
    if not hasattr(cap, "get"):
        return None
    try:
        raw = cap.get(cv2.CAP_PROP_FOURCC)
    except Exception:
        return None

    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not math.isfinite(raw)
    ):
        return None

    code = int(round(raw))
    if code <= 0:
        return None

    raw_bytes = [(code >> (8 * idx)) & 0xFF for idx in range(4)]
    if not all(0x20 <= b <= 0x7E for b in raw_bytes):
        return None
    fourcc = "".join(chr(b) for b in raw_bytes)
    return fourcc if fourcc.strip() == fourcc else None


def _negotiate_capture_format(
    cap: Any,
    *,
    width: int | None,
    height: int | None,
    fourcc: str | None,
) -> tuple[bool, bool, tuple[str, ...]]:
    """按 FOURCC -> FRAME_WIDTH -> FRAME_HEIGHT 顺序尝试配置采集参数。

    返回值：``(negotiation_requested, set_supported, set_errors)``。
    V4L2 下先切 FOURCC 再设宽高可避免切格式重置尺寸或被旧格式带宽钳位；
    本函数仅负责发出配置请求，不把 ``cap.set()`` 返回值当成最终生效证明，
    实际结果须在首帧 ``grab()`` 后读回属性并在 ``retrieve()`` 时以真实帧尺寸为准。
    """
    if width is None and height is None and fourcc is None:
        return (False, True, ())

    setter = getattr(cap, "set", None)
    if not callable(setter):
        return (True, False, ())

    steps: list[tuple[str, int, float]] = []
    if fourcc is not None:
        steps.append(
            ("fourcc", cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*fourcc)))
        )
    if width is not None:
        steps.append(("width", cv2.CAP_PROP_FRAME_WIDTH, float(width)))
    if height is not None:
        steps.append(("height", cv2.CAP_PROP_FRAME_HEIGHT, float(height)))

    errors: list[str] = []
    for label, prop_id, value in steps:
        try:
            setter(prop_id, value)
        except Exception as exc:
            errors.append(f"{label}:{type(exc).__name__}({exc})")
    return (True, True, tuple(errors))


@runtime_checkable
class VideoCaptureLike(Protocol):
    """与 ``cv2.VideoCapture`` 兼容的最小视频流接口（供测试桩与真实采集卡共用）。"""

    def isOpened(self) -> bool:
        """返回底层采集设备是否处于已打开状态。"""

    def grab(self) -> bool:
        """抓取下一帧到底层缓冲（不执行图像解码）。"""

    def retrieve(self) -> tuple[bool, Any]:
        """解码并返回最近一次 ``grab()`` 抓取的原始帧。"""

    def release(self) -> None:
        """关闭并释放底层采集设备资源。"""


class _CaptureSession:
    """单次采集会话上下文，隔离跨次 ``start()`` / ``close()`` 的底层句柄、I/O 互斥锁与停止信号。"""

    def __init__(self, cap: VideoCaptureLike) -> None:
        self.cap = cap
        self.io_lock = threading.Lock()
        self.meta_lock = threading.Lock()
        # 复用纯内存叶锁 meta_lock 协调后台 grab 与连续前景的轮转，不改变现有锁层次
        self.turn_cond = threading.Condition(self.meta_lock)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.abandoned = False
        self.thread_exited = False
        self.released = False
        # 前景 retrieve() 等待者计数：非零时后台每轮只让路一次，然后必须去 grab()
        self.pending_foreground = 0
        # 后台 1ms 让路结束后、等待获取 io_lock 期间置位，防止连续前景在非公平锁上插队饿死 grab()
        self.grab_waiting = False
        # 绑定到本会话的会话代次、抓帧序号与最近一次成功 grab 时间戳（在 _state_lock 下更新/读取）
        self.session_gen = 0
        self.grab_seq = 0
        self.last_grab_monotonic: float | None = None


class OpenCVCapture(ScreenCapture):
    """UVC 采集卡驱动：独立守护线程持续 ``grab()`` 消费缓冲，按需 ``retrieve()`` 解码最新帧。"""

    def __init__(
        self,
        device_index: int = 0,
        *,
        capture_factory: Callable[[int], VideoCaptureLike] | None = None,
        io_timeout_s: float = DEFAULT_CAPTURE_IO_TIMEOUT_S,
        close_timeout_s: float = DEFAULT_CAPTURE_CLOSE_TIMEOUT_S,
        capture_width: int | None = None,
        capture_height: int | None = None,
        capture_fourcc: str | None = None,
    ) -> None:
        """构造采集驱动。

        ``capture_factory`` 在每次 ``start()`` 打开设备时调用，**必须每次返回一个新的采集句柄对象**，
        不得复用上一次 ``start()`` / ``close()`` 的同一实例。``close()`` 若因底层 ``grab()`` 卡死而超时，
        旧句柄可能尚未 ``release()``；随后 ``start()`` 不会等待旧句柄释放完毕，而是用工厂给出的新句柄
        打开新会话，并在日志与 ``status()`` 中明确提示旧会话仍未释放。

        ``capture_width`` / ``capture_height`` / ``capture_fourcc`` 默认均为 ``None``（不主动下发
        ``cap.set()`` 协商），确保注入测试桩与无参数构造保持零副作用；服务端默认采集路径由
        ``server.py`` 显式传入配置值。
        """
        if not _is_strict_int(device_index) or device_index < 0:
            raise ValueError(
                f"device_index must be a non-negative integer, got {device_index!r}"
            )
        if capture_factory is not None and not callable(capture_factory):
            raise ValueError("capture_factory must be callable or None")
        validated_io_timeout = _validate_positive_timeout(
            io_timeout_s, "io_timeout_s"
        )
        validated_close_timeout = _validate_positive_timeout(
            close_timeout_s, "close_timeout_s"
        )
        if (capture_width is None) != (capture_height is None):
            raise ValueError(
                "capture_width and capture_height must be provided together or both None, "
                f"got capture_width={capture_width!r}, capture_height={capture_height!r}"
            )
        validated_width = (
            _validate_positive_dim(capture_width, "capture_width")
            if capture_width is not None
            else None
        )
        validated_height = (
            _validate_positive_dim(capture_height, "capture_height")
            if capture_height is not None
            else None
        )
        validated_fourcc = (
            _validate_fourcc(capture_fourcc, "capture_fourcc")
            if capture_fourcc is not None
            else None
        )

        self._device_index = device_index
        self._capture_factory: Callable[[int], VideoCaptureLike] = (
            capture_factory
            if capture_factory is not None
            else _default_capture_factory
        )
        self._io_timeout_s = validated_io_timeout
        self._close_timeout_s = validated_close_timeout
        self._requested_width = validated_width
        self._requested_height = validated_height
        self._requested_fourcc = validated_fourcc

        # 严格单向锁层次：_lifecycle_lock -> session.io_lock -> _state_lock / session.meta_lock（纯内存叶锁）
        self._lifecycle_lock = threading.Lock()
        self._state_lock = threading.Lock()

        self._session: _CaptureSession | None = None
        self._started = False
        self._closed = False
        self._healthy = False
        self._session_gen = 0
        self._grab_count = 0
        self._last_grab_monotonic: float | None = None
        self._frame_width: int | None = None
        self._frame_height: int | None = None
        self._frame_fourcc_readback: str | None = None
        self._negotiation_note: str = ""
        self._last_error: str = ""
        self._grab_started_monotonic: float | None = None
        # close() 超时后被放弃、release() 可能仍未完成的旧会话（供 start()/status() 提示，绝不因此干等）
        self._unreleased_sessions: list[_CaptureSession] = []

    @property
    def device_index(self) -> int:
        """采集卡设备索引。"""
        return self._device_index

    @property
    def grab_count(self) -> int:
        """当前会话累计成功 ``grab()`` 的帧数（只读观测属性，非阻塞）。"""
        with self._state_lock:
            return self._grab_count

    def _is_grab_stalled_unlocked(self, now: float) -> bool:
        return (
            self._grab_started_monotonic is not None
            and (now - self._grab_started_monotonic) > self._io_timeout_s
        )

    def _remember_unreleased_session(self, session: _CaptureSession) -> None:
        """记录 close 超时后仍可能占着旧句柄的会话，并写警告日志。不在此处等待释放。"""
        with self._state_lock:
            if session not in self._unreleased_sessions:
                self._unreleased_sessions.append(session)
        logger.warning(
            "UVC session on device %s was abandoned after close timeout; "
            "the previous capture handle may still be unreleased",
            self._device_index,
        )

    def _unreleased_session_count(self) -> int:
        """非阻塞统计尚未 release 完成的被放弃旧会话数（不 join、不获取 io_lock）。"""
        with self._state_lock:
            sessions = list(self._unreleased_sessions)
        count = 0
        still: list[_CaptureSession] = []
        for session in sessions:
            with session.meta_lock:
                if not session.released:
                    count += 1
                    still.append(session)
        with self._state_lock:
            # 保留本轮仍未释放的，并并入期间新登记的会话
            newly = [s for s in self._unreleased_sessions if s not in sessions]
            self._unreleased_sessions = still + newly
        return count

    def _unreleased_status_suffix(self, unreleased_count: int | None = None) -> str:
        count = (
            self._unreleased_session_count()
            if unreleased_count is None
            else unreleased_count
        )
        if count <= 0:
            return ""
        return f" ({UNRELEASED_SESSION_HINT})"

    def _stop_and_release_unlocked(self, *, mark_closed: bool = False) -> None:
        """在已持有 ``self._lifecycle_lock`` 的前提下停止当前采集会话（绝不因阻塞 ``grab()`` 永久挂起）。"""
        with self._state_lock:
            session = self._session
            self._session = None
            self._started = False
            self._healthy = False
            self._grab_count = 0
            self._last_grab_monotonic = None
            self._frame_width = None
            self._frame_height = None
            self._frame_fourcc_readback = None
            self._negotiation_note = ""
            self._grab_started_monotonic = None
            if mark_closed:
                self._closed = True
                self._last_error = ""

        if session is None:
            return

        # 关键保证：不依赖 session.io_lock，立即置位停止事件并唤醒在 turn_cond 上等待轮转的前景线程
        session.stop_event.set()
        with session.turn_cond:
            session.grab_waiting = False
            session.turn_cond.notify_all()

        thread = session.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=self._close_timeout_s)

        # 若后台 grab() 未阻塞，此处立即拿到 io_lock 并在当前线程释放 VideoCapture；
        # 若后台 grab() 卡死在底层驱动未返回，则在短暂探测后立即交由守护线程退出时释放，保证 close() 按时返回
        if session.io_lock.acquire(timeout=0.02):
            try:
                should_release = False
                with session.meta_lock:
                    if not session.released:
                        session.released = True
                        should_release = True
                if should_release:
                    with suppress(Exception):
                        session.cap.release()
            finally:
                session.io_lock.release()
            return

        # 处理 join 超时后守护线程恰好刚退出的极窄竞态窗口：通过 meta_lock 原子移交释放责任
        release_in_caller = False
        abandoned = False
        with session.meta_lock:
            if session.thread_exited and not session.released:
                session.released = True
                release_in_caller = True
            else:
                session.abandoned = True
                abandoned = True

        if abandoned:
            self._remember_unreleased_session(session)

        if release_in_caller:
            with session.io_lock:
                with suppress(Exception):
                    session.cap.release()

    def _evaluate_negotiation(
        self,
        negotiation_requested: bool,
        set_supported: bool,
        set_errors: tuple[str, ...],
        readback_w: int | None,
        readback_h: int | None,
        readback_fourcc: str | None,
    ) -> str:
        """比对配置目标与属性读回值；不符或设参异常时打 WARNING 并返回简明标注（降级继续）。"""
        if not negotiation_requested:
            return ""

        res_rb_text = (
            f"{readback_w}x{readback_h}"
            if (readback_w is not None and readback_h is not None)
            else "unknown"
        )
        fourcc_rb_text = readback_fourcc if readback_fourcc is not None else "unknown"

        notes: list[str] = []
        if not set_supported:
            notes.append("negotiation_error(set() unavailable on capture handle)")
        if set_errors:
            notes.append(f"negotiation_error({'; '.join(set_errors)})")

        mismatches: list[str] = []
        if self._requested_width is not None and self._requested_height is not None:
            if (
                readback_w != self._requested_width
                or readback_h != self._requested_height
            ):
                mismatches.append(
                    f"resolution requested={self._requested_width}x{self._requested_height} "
                    f"readback={res_rb_text}"
                )
        if self._requested_fourcc is not None and readback_fourcc != self._requested_fourcc:
            mismatches.append(
                f"fourcc_config={self._requested_fourcc} fourcc_readback={fourcc_rb_text}"
            )
        if mismatches:
            notes.append(f"negotiation_mismatch({'; '.join(mismatches)})")

        if notes:
            logger.warning(
                "UVC capture format negotiation degraded on device %s: %s "
                "(continuing with actual capture stream output)",
                self._device_index,
                "; ".join(notes),
            )
        return ", ".join(notes)

    def start(self) -> None:
        """打开采集卡，按需协商格式，校验首帧 ``grab()`` 可用（不提前 ``retrieve()``），并启动后台持续 ``grab()`` 守护线程。"""
        with self._lifecycle_lock:
            now = time.monotonic()
            with self._state_lock:
                if (
                    self._started
                    and self._healthy
                    and not self._is_grab_stalled_unlocked(now)
                    and self._session is not None
                    and self._session.thread is not None
                    and self._session.thread.is_alive()
                ):
                    return

            self._stop_and_release_unlocked(mark_closed=False)

            leftover = self._unreleased_session_count()
            if leftover:
                logger.warning(
                    "Opening a new UVC capture handle for device %s while %d previous "
                    "session(s) have not finished releasing after close timeout; "
                    "the new session will use its own handle and will not wait for the old one",
                    self._device_index,
                    leftover,
                )

            cap: VideoCaptureLike | None = None
            try:
                cap = self._capture_factory(self._device_index)
                if cap is None or not cap.isOpened():
                    raise RuntimeError(
                        f"Failed to open UVC capture device at index {self._device_index}"
                    )
                negotiation_requested, set_supported, set_errors = (
                    _negotiate_capture_format(
                        cap,
                        width=self._requested_width,
                        height=self._requested_height,
                        fourcc=self._requested_fourcc,
                    )
                )
                if not cap.grab():
                    raise RuntimeError(
                        f"UVC capture device at index {self._device_index} opened "
                        "but initial grab() failed (no video signal or non-capture V4L2 node)"
                    )
                init_grab_monotonic = time.monotonic()
                init_w, init_h = _probe_capture_dimensions(cap)
                init_fourcc = _probe_capture_fourcc(cap)
                negotiation_note = self._evaluate_negotiation(
                    negotiation_requested,
                    set_supported,
                    set_errors,
                    init_w,
                    init_h,
                    init_fourcc,
                )
            except BaseException as exc:
                if cap is not None:
                    with suppress(Exception):
                        cap.release()
                with self._state_lock:
                    self._started = False
                    self._healthy = False
                    self._last_error = str(exc)
                if isinstance(exc, RuntimeError):
                    raise
                raise RuntimeError(
                    f"Error starting UVC capture device at index {self._device_index}: {exc}"
                ) from exc

            session = _CaptureSession(cap)
            thread = threading.Thread(
                target=self._grab_loop,
                args=(session,),
                name=f"ai-peripheral-uvc-grab-{self._device_index}",
                daemon=True,
            )
            session.thread = thread

            with self._state_lock:
                self._session = session
                self._started = True
                self._closed = False
                self._healthy = True
                self._session_gen += 1
                self._grab_count = 1
                self._last_grab_monotonic = init_grab_monotonic
                session.session_gen = self._session_gen
                session.grab_seq = 1
                session.last_grab_monotonic = init_grab_monotonic
                self._frame_width = init_w
                self._frame_height = init_h
                self._frame_fourcc_readback = init_fourcc
                self._negotiation_note = negotiation_note
                self._last_error = ""
                self._grab_started_monotonic = None

            thread.start()

    def _grab_loop(self, session: _CaptureSession) -> None:
        """后台守护线程主循环：持续调用 ``cap.grab()`` 消费缓冲帧，绝不在此处解码。"""
        try:
            while not session.stop_event.is_set():
                # 公平让步：前景 retrieve() 正在等待时本轮只让一次（1ms），然后必须去 grab()。
                # threading.Lock 非公平，真实 UVC grab() 每次持锁约一个帧周期，完全不让路会使前景
                # 反复落空直至超时；但若「只要有人等就一直让」直到 io_timeout_s，或前景无限插队重抢
                # io_lock，连续前景会把后台 grab 饿死，截图反复解码同一张旧帧。
                with session.turn_cond:
                    should_yield = session.pending_foreground > 0
                if should_yield and not session.stop_event.is_set():
                    session.stop_event.wait(0.001)
                if session.stop_event.is_set():
                    return

                grab_ok = False
                err_msg = ""
                t0 = time.monotonic()
                now = t0
                # 1ms 让路结束后才置位 grab_waiting，先释放 meta_lock 再拿 io_lock（严守 io_lock -> meta_lock 层次）
                with session.turn_cond:
                    if session.stop_event.is_set():
                        return
                    session.grab_waiting = True
                try:
                    with session.io_lock:
                        with session.turn_cond:
                            session.grab_waiting = False
                            session.turn_cond.notify_all()
                        if session.stop_event.is_set():
                            return
                        # 拿锁后再记 grab 开始时间：等锁耗时不得被 status() 误报成 cap.grab() 卡住
                        t0 = time.monotonic()
                        with self._state_lock:
                            if session.stop_event.is_set() or self._session is not session:
                                return
                            self._grab_started_monotonic = t0
                        try:
                            grab_ok = bool(session.cap.grab())
                            if not grab_ok:
                                err_msg = (
                                    f"cap.grab() returned False on device {self._device_index}"
                                )
                        except Exception as exc:
                            grab_ok = False
                            err_msg = f"cap.grab() raised {type(exc).__name__}: {exc}"

                        now = time.monotonic()
                        # 健康状态必须在仍持有 io_lock 时写回，避免断流后仍 retrieve 到旧帧
                        with self._state_lock:
                            if self._session is session:
                                self._grab_started_monotonic = None
                            if session.stop_event.is_set() or self._session is not session:
                                return
                            if grab_ok:
                                self._grab_count += 1
                                self._last_grab_monotonic = now
                                session.grab_seq = self._grab_count
                                session.last_grab_monotonic = now
                                self._healthy = True
                                self._last_error = ""
                            else:
                                self._healthy = False
                                self._last_error = err_msg
                finally:
                    with session.turn_cond:
                        if session.grab_waiting:
                            session.grab_waiting = False
                            session.turn_cond.notify_all()

                if not grab_ok:
                    # 采集卡断流或无信号时退避等待，防止空转占满 CPU；若后续恢复信号可自动置回 healthy
                    session.stop_event.wait(0.02)
                    continue

                elapsed = now - t0
                if elapsed < 0.001:
                    # 缓冲排队帧或内存桩瞬时返回时让出 1ms（仍高达 ~1000 grabs/s），防止饿死前景 retrieve()/close()
                    session.stop_event.wait(0.001)
                else:
                    time.sleep(0)
        finally:
            with self._state_lock:
                if self._session is session:
                    self._grab_started_monotonic = None

            should_release = False
            with session.meta_lock:
                session.thread_exited = True
                if session.abandoned and not session.released:
                    session.released = True
                    should_release = True

            if should_release:
                with session.io_lock:
                    with suppress(Exception):
                        session.cap.release()

    def close(self) -> None:
        """停止后台抓帧守护线程并释放 ``VideoCapture`` 资源（幂等安全，受 ``close_timeout_s`` 限界不挂死）。"""
        with self._lifecycle_lock:
            self._stop_and_release_unlocked(mark_closed=True)

    def status(self) -> CaptureStatus:
        """非阻塞返回采集卡打开状态、抓帧健康状态与当前实际输出分辨率。"""
        now = time.monotonic()
        with self._state_lock:
            started = self._started
            closed = self._closed
            healthy = self._healthy
            session = self._session
            grab_count = self._grab_count
            frame_w = self._frame_width
            frame_h = self._frame_height
            frame_fourcc_rb = self._frame_fourcc_readback
            negotiation_note = self._negotiation_note
            last_error = self._last_error
            grab_started = self._grab_started_monotonic

        unreleased_suffix = self._unreleased_status_suffix()

        if not started or session is None:
            if last_error and not closed:
                detail = f"start failed: {last_error}"
            else:
                detail = "closed" if closed else "not started"
            return CaptureStatus(
                ready=False,
                backend="opencv",
                frame_width=None,
                frame_height=None,
                detail=detail + unreleased_suffix,
            )

        thread_alive = session.thread is not None and session.thread.is_alive()
        stalled_s = (
            (now - grab_started)
            if (grab_started is not None and (now - grab_started) > self._io_timeout_s)
            else None
        )

        # 非阻塞探测底层句柄打开态：若当前正处于正常短耗时 grab() 中则跳过底层调用，绝不阻塞 status()
        cap_open = True
        if session.io_lock.acquire(blocking=False):
            try:
                cap_open = False
                with suppress(Exception):
                    cap_open = bool(session.cap.isOpened())
            finally:
                session.io_lock.release()

        if not cap_open or not thread_alive or not healthy or stalled_s is not None:
            reasons: list[str] = []
            if not cap_open:
                reasons.append("device closed")
            if not thread_alive:
                reasons.append("grab thread stopped")
            if stalled_s is not None:
                reasons.append(
                    f"cap.grab() stalled for {stalled_s:.3f}s (>{self._io_timeout_s:.3f}s)"
                )
            elif last_error:
                reasons.append(last_error)
            detail = ", ".join(reasons) if reasons else "unhealthy"
            return CaptureStatus(
                ready=False,
                backend="opencv",
                frame_width=frame_w,
                frame_height=frame_h,
                detail=detail + unreleased_suffix,
            )

        res_desc = (
            f"{frame_w}x{frame_h}"
            if (frame_w is not None and frame_h is not None)
            else "unknown"
        )
        detail_parts = [
            f"device={self._device_index}",
            f"resolution={res_desc}",
        ]
        if self._requested_fourcc is not None:
            detail_parts.append(
                f"fourcc_config={self._requested_fourcc} "
                f"fourcc_readback={frame_fourcc_rb or 'unknown'}"
            )
        elif frame_fourcc_rb is not None:
            detail_parts.append(f"fourcc_readback={frame_fourcc_rb}")
        detail_parts.append(f"grabs={grab_count}")
        if negotiation_note:
            detail_parts.append(negotiation_note)
        return CaptureStatus(
            ready=True,
            backend="opencv",
            frame_width=frame_w,
            frame_height=frame_h,
            detail=", ".join(detail_parts) + unreleased_suffix,
        )

    def get_latest_frame(self) -> Any:
        """在有界超时互斥锁保护下调用 ``cap.retrieve()`` 解码并返回当前实际输出的未缩放最新原帧。"""
        return self.get_latest_frame_meta().frame

    def get_latest_frame_meta(self) -> CapturedFrame:
        """在有界超时互斥锁保护下调用 ``cap.retrieve()`` 解码最新原帧并返回会话代次与 grab 序号。"""
        with self._state_lock:
            if not self._started or self._session is None:
                raise RuntimeError(
                    "OpenCVCapture is not started; call start() first"
                )
            if not self._healthy:
                detail = self._last_error or "capture stream is unhealthy"
                raise RuntimeError(
                    f"UVC capture device {self._device_index} has no live frame ({detail})"
                )
            session = self._session

        # 等条件变量与等 io_lock 共用同一个 io_timeout_s 截止时间，绝不叠加超时
        deadline = time.monotonic() + self._io_timeout_s
        acquired = False
        with session.turn_cond:
            session.pending_foreground += 1
        try:
            while True:
                with session.turn_cond:
                    while session.grab_waiting and not session.stop_event.is_set():
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            break
                        session.turn_cond.wait(timeout=remaining)
                    if session.grab_waiting and not session.stop_event.is_set():
                        break

                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                if not session.io_lock.acquire(timeout=remaining):
                    break

                # 拿到 io_lock 后在 meta_lock 下复检：若后台仍在等锁，先放 io_lock（仍握 meta_lock）
                # 再在 while 中 wait()，杜绝双释放窗口丢唤醒与紧循环重抢；finally 兜底防异常漏锁
                holds_io_lock = True
                try:
                    with session.turn_cond:
                        if not (session.grab_waiting and not session.stop_event.is_set()):
                            acquired = True
                            break
                        session.io_lock.release()
                        holds_io_lock = False
                        while session.grab_waiting and not session.stop_event.is_set():
                            remaining = deadline - time.monotonic()
                            if remaining <= 0.0:
                                break
                            session.turn_cond.wait(timeout=remaining)
                        if session.grab_waiting and not session.stop_event.is_set():
                            break
                finally:
                    if holds_io_lock and not acquired:
                        session.io_lock.release()
        finally:
            with session.meta_lock:
                session.pending_foreground -= 1

        if not acquired:
            err_msg = (
                f"Timed out after {self._io_timeout_s:.3f}s waiting for UVC grab() "
                f"on device {self._device_index} (capture stream stalled or disconnected)"
            )
            with self._state_lock:
                if self._session is session:
                    self._healthy = False
                    self._last_error = err_msg
            raise RuntimeError(
                f"UVC capture device {self._device_index} has no live frame ({err_msg})"
            )

        try:
            with self._state_lock:
                if (
                    not self._started
                    or self._session is not session
                    or session.stop_event.is_set()
                ):
                    raise RuntimeError(
                        "OpenCVCapture is not started; call start() first"
                    )
                if not self._healthy:
                    detail = self._last_error or "capture stream is unhealthy"
                    raise RuntimeError(
                        f"UVC capture device {self._device_index} has no live frame ({detail})"
                    )

            try:
                ok, frame = session.cap.retrieve()
            except Exception as exc:
                err_msg = f"cap.retrieve() raised {type(exc).__name__}: {exc}"
                with self._state_lock:
                    if self._session is session:
                        self._healthy = False
                        self._last_error = err_msg
                raise RuntimeError(
                    f"Failed to retrieve latest frame from UVC device {self._device_index}: {exc}"
                ) from exc

            if not ok or frame is None:
                err_msg = (
                    f"cap.retrieve() returned ok={ok!r} on device {self._device_index}"
                )
                with self._state_lock:
                    if self._session is session:
                        self._healthy = False
                        self._last_error = err_msg
                raise RuntimeError(
                    f"Failed to retrieve latest frame from UVC device {self._device_index}: "
                    f"retrieve() returned ok={ok!r}"
                )

            if isinstance(frame, np.ndarray):
                if frame.size == 0 or frame.ndim not in (2, 3):
                    raise RuntimeError(
                        f"UVC device {self._device_index} returned invalid ndarray shape={frame.shape!r}"
                    )
                height, width = int(frame.shape[0]), int(frame.shape[1])
                if width <= 0 or height <= 0:
                    raise RuntimeError(
                        f"UVC device {self._device_index} returned non-positive dimensions {width}x{height}"
                    )
                frame_copy = frame.copy()
                with self._state_lock:
                    if (
                        self._session is not session
                        or not self._started
                        or not self._healthy
                        or session.stop_event.is_set()
                    ):
                        raise RuntimeError(
                            f"UVC capture session for device {self._device_index} "
                            "was restarted or stopped during retrieve()"
                        )
                    self._frame_width = width
                    self._frame_height = height
                    session_gen = session.session_gen
                    grab_seq = session.grab_seq
                    captured_monotonic = session.last_grab_monotonic
                    if captured_monotonic is None:
                        raise RuntimeError(
                            f"UVC capture session for device {self._device_index} "
                            "has no completed grab timestamp"
                        )
                return CapturedFrame(
                    frame=frame_copy,
                    session_gen=session_gen,
                    grab_seq=grab_seq,
                    captured_monotonic=captured_monotonic,
                )

            width_hint: int | None = None
            height_hint: int | None = None
            if hasattr(frame, "size"):
                size = getattr(frame, "size")
                if (
                    isinstance(size, tuple)
                    and len(size) == 2
                    and _is_strict_int(size[0])
                    and _is_strict_int(size[1])
                    and size[0] > 0
                    and size[1] > 0
                ):
                    width_hint, height_hint = size[0], size[1]
            copied = frame.copy() if hasattr(frame, "copy") else frame
            with self._state_lock:
                if (
                    self._session is not session
                    or not self._started
                    or not self._healthy
                    or session.stop_event.is_set()
                ):
                    raise RuntimeError(
                        f"UVC capture session for device {self._device_index} "
                        "was restarted or stopped during retrieve()"
                    )
                if width_hint is not None and height_hint is not None:
                    self._frame_width = width_hint
                    self._frame_height = height_hint
                session_gen = session.session_gen
                grab_seq = session.grab_seq
                captured_monotonic = session.last_grab_monotonic
                if captured_monotonic is None:
                    raise RuntimeError(
                        f"UVC capture session for device {self._device_index} "
                        "has no completed grab timestamp"
                    )
            return CapturedFrame(
                frame=copied,
                session_gen=session_gen,
                grab_seq=grab_seq,
                captured_monotonic=captured_monotonic,
            )
        finally:
            session.io_lock.release()
