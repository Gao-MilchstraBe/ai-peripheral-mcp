"""受护栏视觉等待与短序列执行器（Phase 1）。

详见 docs/design-control-map.md：
- ``run_wait_for_condition``：基于 ``grab_seq`` 帧新鲜度轮询 ``screen_stable`` / ``region_changed`` /
  ``template_present`` / ``template_absent``，不持有串口锁，支持单调截止时间与外部取消；
- ``validate_sequence_steps``：对整条微宏步骤做无副作用预校验（严格坐标、白名单动作、
  模板预加载校验、总指令/字符/时长预算上限），P0 阶段不开放跨步 ``mouse_down`` / ``mouse_drag``；
- ``execute_sequence``：在编排级 HID 锁内执行已预校验步骤，支持 ``locate_and_click`` 与动作前后
  ``verify`` 绑定；任何 ``TransportError`` / ``USB_NOT_MOUNTED`` / 取消 / 超时 / 验证失败均立即
  中止并绝不自动重发，按需补发 ``release_all_best_effort`` 并返回结构化诊断结果。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Literal
import uuid

from ai_peripheral_mcp.capture.base import CapturedFrame, ScreenCapture
from ai_peripheral_mcp.config import (
    DEFAULT_MAX_SEQUENCE_DURATION_S,
    DEFAULT_MAX_SEQUENCE_STEPS,
)
from ai_peripheral_mcp.protocol import (
    NORM_COORD_MAX,
    NORM_COORD_MIN,
    SCROLL_DELTA_MAX,
    SCROLL_DELTA_MIN,
    ErrorCode,
    ProtocolError,
    TransportError,
    TransportResponse,
    chunk_ascii_text,
    norm_to_hid,
    validate_hotkey,
    validate_region,
)
from ai_peripheral_mcp.transport.base import HidTransport
from ai_peripheral_mcp.vision import (
    DEFAULT_AMBIGUITY_MARGIN,
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_PIXEL_DIFF_THRESHOLD,
    LoadedTemplate,
    RegionDiffResult,
    TemplateMatchResult,
    TemplateProvider,
    VisionResolutionError,
    compute_region_diff,
    match_template,
    pixel_to_norm,
)

WAIT_MODES: frozenset[str] = frozenset(
    {"screen_stable", "region_changed", "template_present", "template_absent"}
)
SEQUENCE_ACTIONS: frozenset[str] = frozenset(
    {
        "move",
        "click",
        "scroll",
        "type",
        "key_press",
        "sleep",
        "wait_for_condition",
        "locate_and_click",
    }
)
HID_ACTIONS: frozenset[str] = frozenset(
    {"move", "click", "scroll", "type", "key_press", "locate_and_click"}
)
_CLICK_BUTTONS: frozenset[str] = frozenset({"left", "right", "middle"})

HARD_MAX_HID_COMMANDS = 60
HARD_MAX_TOTAL_CHARS = 2048
HARD_MAX_SLEEP_MS = 10000
MIN_WAIT_TIMEOUT_MS = 50
HARD_MAX_WAIT_TIMEOUT_MS = 30000
MIN_POLL_MS = 10
HARD_MAX_POLL_MS = 2000
HARD_MAX_SETTLE_MS = 10000
DEFAULT_WAIT_TIMEOUT_MS = 5000
DEFAULT_VERIFY_TIMEOUT_MS = 3000
# 真机标定（2026-12-09，UVC MJPG 1920x1080）：click 回执到变更帧到达约 130.1–144.1 ms
DEFAULT_VERIFY_SETTLE_MS = 150
DEFAULT_WAIT_POLL_MS = 80
DEFAULT_STABLE_FRAMES = 3
DEFAULT_STABLE_MS = 300
DEFAULT_MIN_CHANGED_RATIO = 0.01
DEFAULT_MAX_CHANGED_RATIO = 0.005
DEFAULT_MAX_FRAME_AGE_S = 1.0
# 真机标定（2026-12-09，hover 退色与指针移出）：≤40 ms 全读到悬停旧帧，60 ms 起稳定恢复，取 80 ms 留余量
DEFAULT_PARK_SETTLE_MS = 80
_TYPE_PER_CHAR_TIMEOUT_S = 0.04
_CLEANUP_RESERVE_S = 0.05

_COMMON_WAIT_KEYS: frozenset[str] = frozenset(
    {
        "mode",
        "region",
        "search_region",
        "template_id",
        "timeout_ms",
        "poll_ms",
        "settle_delay_ms",
        "threshold",
        "ambiguity_margin",
        "pixel_diff_threshold",
        "min_changed_ratio",
        "max_changed_ratio",
        "stable_frames",
        "stable_ms",
        "require_initial_change",
    }
)
_STEP_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "move": frozenset({"action", "x", "y", "verify"}),
    "click": frozenset({"action", "x", "y", "button", "clicks", "verify"}),
    "scroll": frozenset({"action", "delta", "x", "y", "verify"}),
    "type": frozenset({"action", "text", "verify"}),
    "key_press": frozenset({"action", "keys", "verify"}),
    "sleep": frozenset({"action", "ms"}),
    "wait_for_condition": frozenset({"action"}) | _COMMON_WAIT_KEYS,
    "locate_and_click": frozenset(
        {
            "action",
            "template_id",
            "search_region",
            "threshold",
            "ambiguity_margin",
            "offset_px_x",
            "offset_px_y",
            "button",
            "clicks",
            "park_cursor",
            "park_settle_ms",
            "verify",
        }
    ),
}


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_strict_norm_coord(x: Any, y: Any, context: str) -> tuple[int, int]:
    """严格校验归一化坐标为 0..1000 整数，禁止序列内静默 clamp。"""
    if not _is_strict_int(x) or not _is_strict_int(y):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{context}: coordinates x and y must be integers, got x={x!r}, y={y!r}",
        )
    if (
        x < NORM_COORD_MIN
        or x > NORM_COORD_MAX
        or y < NORM_COORD_MIN
        or y > NORM_COORD_MAX
    ):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{context}: coordinates ({x}, {y}) out of strict bounds "
            f"({NORM_COORD_MIN}..{NORM_COORD_MAX}); silent clamping is disabled in run_sequence",
        )
    return (x, y)


def _validate_int_range(
    value: Any,
    name: str,
    min_val: int,
    max_val: int,
    *,
    context: str,
) -> int:
    if not _is_strict_int(value) or value < min_val or value > max_val:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{context}: {name} must be an integer in {min_val}..{max_val}, got {value!r}",
        )
    return value


def _validate_float_range(
    value: Any,
    name: str,
    min_val: float,
    max_val: float,
    *,
    min_inclusive: bool = True,
    context: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{context}: {name} must be a finite number, got {value!r}",
        )
    fval = float(value)
    too_low = fval < min_val if min_inclusive else fval <= min_val
    if too_low or fval > max_val:
        op = ">=" if min_inclusive else ">"
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{context}: {name} must satisfy {op} {min_val} and <= {max_val}, got {fval!r}",
        )
    return fval


def _sleep_interruptibly(
    duration_s: float,
    stop_event: threading.Event | None,
    sleep_fn: Callable[[float], None] | None,
) -> bool:
    """可中断休眠；若休眠期间收到取消信号返回 True。"""
    if duration_s <= 0.0:
        return bool(stop_event is not None and stop_event.is_set())
    if sleep_fn is not None:
        sleep_fn(duration_s)
        return bool(stop_event is not None and stop_event.is_set())
    if stop_event is not None:
        return stop_event.wait(duration_s)
    time.sleep(duration_s)
    return False


def _step_budget(action: str, params: dict[str, Any]) -> tuple[int, int]:
    """返回单步展开后的 ``(HID 指令数, ASCII 字符数)``。

    与 ``validate_sequence_steps`` 内部累计使用同一规则；地图跨边预算也复用本函数，
    避免 Phase 1 与 Phase 2 各写一份计数逻辑。
    """
    if action in {"move", "click", "key_press"}:
        return (1, 0)
    if action == "scroll":
        return (2 if "x" in params else 1, 0)
    if action == "type":
        chunks = params.get("chunks")
        text = params.get("text")
        if not isinstance(chunks, list) or not isinstance(text, str):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                "Internal type step budget requires 'text' and 'chunks'",
            )
        return (len(chunks), len(text))
    if action == "locate_and_click":
        return (1 + (1 if params.get("park_cursor") is not None else 0), 0)
    return (0, 0)


@dataclass(frozen=True)
class WaitSpec:
    """已校验的等待/验证条件规格。"""

    mode: str
    region: tuple[int, int, int, int] | None = None
    template_id: str | None = None
    loaded_template: LoadedTemplate | None = None
    timeout_ms: int = DEFAULT_WAIT_TIMEOUT_MS
    poll_ms: int = DEFAULT_WAIT_POLL_MS
    settle_delay_ms: int = 0
    threshold: float = DEFAULT_MATCH_THRESHOLD
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN
    pixel_diff_threshold: int = DEFAULT_PIXEL_DIFF_THRESHOLD
    min_changed_ratio: float = DEFAULT_MIN_CHANGED_RATIO
    max_changed_ratio: float = DEFAULT_MAX_CHANGED_RATIO
    stable_frames: int = DEFAULT_STABLE_FRAMES
    stable_ms: int = DEFAULT_STABLE_MS
    require_initial_change: bool = False


@dataclass(frozen=True)
class WaitResult:
    """视觉条件等待结果。"""

    ok: bool
    status: Literal["satisfied", "timeout", "cancelled", "error"]
    mode: str
    elapsed_ms: float
    samples: int
    detail: str
    error_code: str | None = None
    match: TemplateMatchResult | None = None
    diff: RegionDiffResult | None = None
    last_frame: CapturedFrame | None = None

    def to_public_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "status": self.status,
            "mode": self.mode,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "samples": self.samples,
            "detail": self.detail,
        }
        if self.error_code is not None:
            payload["error_code"] = self.error_code
        if self.match is not None:
            payload["match"] = {
                "status": self.match.status,
                "score": round(self.match.score, 5),
                "second_best_score": (
                    round(self.match.second_best_score, 5)
                    if self.match.second_best_score is not None
                    else None
                ),
                "center_norm": (
                    list(self.match.center_norm)
                    if self.match.center_norm is not None
                    else None
                ),
                "center_pixel": (
                    list(self.match.center_pixel)
                    if self.match.center_pixel is not None
                    else None
                ),
                "bbox_pixel": (
                    list(self.match.bbox_pixel)
                    if self.match.bbox_pixel is not None
                    else None
                ),
                "frame_size": [self.match.frame_width, self.match.frame_height],
            }
        if self.diff is not None:
            payload["diff"] = {
                "changed_pixels": self.diff.changed_pixels,
                "total_pixels": self.diff.total_pixels,
                "changed_ratio": round(self.diff.changed_ratio, 6),
                "mean_abs_diff": round(self.diff.mean_abs_diff, 3),
                "frame_size": [self.diff.frame_width, self.diff.frame_height],
                "region": list(self.diff.region) if self.diff.region is not None else None,
            }
        if self.last_frame is not None:
            payload["frame_meta"] = {
                "session_gen": self.last_frame.session_gen,
                "grab_seq": self.last_frame.grab_seq,
                "captured_monotonic": round(self.last_frame.captured_monotonic, 6),
            }
        return payload


def parse_wait_spec(
    raw: dict[str, Any],
    *,
    template_store: TemplateProvider | None = None,
    default_timeout_ms: int = DEFAULT_WAIT_TIMEOUT_MS,
    default_settle_ms: int = 0,
    context: str = "wait_for_condition",
) -> WaitSpec:
    """校验并构建 ``WaitSpec``，如涉及模板则同步预加载与校验模板内容。"""
    if not isinstance(raw, dict):
        raise ProtocolError(ErrorCode.INVALID_ARG, f"{context} must be an object/dict")
    unknown = set(raw.keys()) - _COMMON_WAIT_KEYS
    if unknown:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{context}: unsupported parameter(s): {sorted(unknown)}",
        )

    mode = raw.get("mode")
    if not isinstance(mode, str) or mode not in WAIT_MODES:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{context}: mode must be one of {sorted(WAIT_MODES)}, got {mode!r}",
        )

    raw_region = raw.get("region")
    raw_search_region = raw.get("search_region")
    if raw_region is not None and raw_search_region is not None:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{context}: provide either 'region' or 'search_region', not both",
        )
    chosen_region = raw_region if raw_region is not None else raw_search_region
    region = (
        validate_region(tuple(chosen_region))  # type: ignore[arg-type]
        if chosen_region is not None
        else None
    )

    timeout_ms = _validate_int_range(
        raw.get("timeout_ms", default_timeout_ms),
        "timeout_ms",
        MIN_WAIT_TIMEOUT_MS,
        HARD_MAX_WAIT_TIMEOUT_MS,
        context=context,
    )
    poll_ms = _validate_int_range(
        raw.get("poll_ms", DEFAULT_WAIT_POLL_MS),
        "poll_ms",
        MIN_POLL_MS,
        HARD_MAX_POLL_MS,
        context=context,
    )
    settle_delay_ms = _validate_int_range(
        raw.get("settle_delay_ms", default_settle_ms),
        "settle_delay_ms",
        0,
        HARD_MAX_SETTLE_MS,
        context=context,
    )
    threshold = _validate_float_range(
        raw.get("threshold", DEFAULT_MATCH_THRESHOLD),
        "threshold",
        0.0,
        1.0,
        min_inclusive=False,
        context=context,
    )
    ambiguity_margin = _validate_float_range(
        raw.get("ambiguity_margin", DEFAULT_AMBIGUITY_MARGIN),
        "ambiguity_margin",
        0.0,
        1.0,
        min_inclusive=True,
        context=context,
    )
    pixel_diff_threshold = _validate_int_range(
        raw.get("pixel_diff_threshold", DEFAULT_PIXEL_DIFF_THRESHOLD),
        "pixel_diff_threshold",
        0,
        254,
        context=context,
    )
    min_changed_ratio = _validate_float_range(
        raw.get("min_changed_ratio", DEFAULT_MIN_CHANGED_RATIO),
        "min_changed_ratio",
        0.0,
        1.0,
        min_inclusive=False,
        context=context,
    )
    max_changed_ratio = _validate_float_range(
        raw.get("max_changed_ratio", DEFAULT_MAX_CHANGED_RATIO),
        "max_changed_ratio",
        0.0,
        1.0,
        min_inclusive=True,
        context=context,
    )
    stable_frames = _validate_int_range(
        raw.get("stable_frames", DEFAULT_STABLE_FRAMES),
        "stable_frames",
        2,
        20,
        context=context,
    )
    stable_ms = _validate_int_range(
        raw.get("stable_ms", DEFAULT_STABLE_MS),
        "stable_ms",
        0,
        HARD_MAX_WAIT_TIMEOUT_MS,
        context=context,
    )
    require_initial_change = raw.get("require_initial_change", False)
    if not isinstance(require_initial_change, bool):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{context}: require_initial_change must be a bool, got {require_initial_change!r}",
        )

    template_id: str | None = raw.get("template_id")
    loaded_template: LoadedTemplate | None = None
    if mode in {"template_present", "template_absent"}:
        if template_store is None:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"{context}: template_store is required for mode={mode!r}",
            )
        if not isinstance(template_id, str) or not template_id:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"{context}: template_id is required for mode={mode!r}",
            )
        loaded_template = template_store.load_template(template_id)
        template_id = loaded_template.template_id
    elif template_id is not None:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{context}: template_id is only valid for template_present/template_absent",
        )

    return WaitSpec(
        mode=mode,
        region=region,
        template_id=template_id,
        loaded_template=loaded_template,
        timeout_ms=timeout_ms,
        poll_ms=poll_ms,
        settle_delay_ms=settle_delay_ms,
        threshold=threshold,
        ambiguity_margin=ambiguity_margin,
        pixel_diff_threshold=pixel_diff_threshold,
        min_changed_ratio=min_changed_ratio,
        max_changed_ratio=max_changed_ratio,
        stable_frames=stable_frames,
        stable_ms=stable_ms,
        require_initial_change=require_initial_change,
    )


def run_wait_for_condition(
    capture: ScreenCapture,
    spec: WaitSpec,
    *,
    baseline_frame: CapturedFrame | None = None,
    require_newer_than_seq: tuple[int, int] | None = None,
    deadline_monotonic: float | None = None,
    stop_event: threading.Event | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] | None = None,
    max_frame_age_s: float | None = None,
    strict_monotonic: bool = False,
    stop_check: Callable[[], bool] | None = None,
) -> WaitResult:
    """在单调截止时间与取消标志约束下轮询采集帧并验证视觉条件。"""
    t_start = clock()
    local_deadline = t_start + (spec.timeout_ms / 1000.0)
    effective_deadline = (
        min(local_deadline, deadline_monotonic)
        if deadline_monotonic is not None
        else local_deadline
    )

    strict_map_mode = (
        max_frame_age_s is not None or strict_monotonic or stop_check is not None
    )

    def _is_cancelled() -> bool:
        return (stop_event is not None and stop_event.is_set()) or (
            stop_check is not None and stop_check()
        )

    if _is_cancelled():
        return WaitResult(
            ok=False,
            status="cancelled",
            mode=spec.mode,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=0,
            detail="Wait cancelled before start",
            error_code="CANCELLED",
        )

    if spec.settle_delay_ms > 0:
        settle_s = min(
            spec.settle_delay_ms / 1000.0,
            max(0.0, effective_deadline - clock()),
        )
        if _sleep_interruptibly(settle_s, stop_event, sleep_fn) or _is_cancelled():
            return WaitResult(
                ok=False,
                status="cancelled",
                mode=spec.mode,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=0,
                detail="Wait cancelled during settle delay",
                error_code="CANCELLED",
            )

    active_baseline = baseline_frame
    min_seq_guard = require_newer_than_seq
    if active_baseline is not None and min_seq_guard is None:
        min_seq_guard = (active_baseline.session_gen, active_baseline.grab_seq)

    last_seen_seq: tuple[int, int] | None = None
    prev_stable_frame: CapturedFrame | None = None
    stable_count = 0
    stable_since: float | None = None
    saw_initial_change = not spec.require_initial_change
    samples = 0
    last_frame: CapturedFrame | None = None
    last_match: TemplateMatchResult | None = None
    last_diff: RegionDiffResult | None = None
    saw_stale_frame = False
    last_stale_age_s: float | None = None

    def _cancelled_wait(detail: str, frame: CapturedFrame | None = None) -> WaitResult:
        return WaitResult(
            ok=False,
            status="cancelled",
            mode=spec.mode,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=detail,
            error_code="CANCELLED",
            match=last_match,
            diff=last_diff,
            last_frame=frame if frame is not None else last_frame,
        )

    def _can_accept_match(frame: CapturedFrame) -> bool:
        nonlocal saw_stale_frame, last_stale_age_s
        if max_frame_age_s is None:
            return True
        now_post = clock()
        age_post = now_post - frame.captured_monotonic
        if age_post > max_frame_age_s:
            saw_stale_frame = True
            last_stale_age_s = age_post
            return False
        # effective_deadline 已在调用方扣减清理预留（或等于 local_deadline），此处绝不再重复扣减
        if now_post >= effective_deadline - 1e-9:
            return False
        return True

    while True:
        if _is_cancelled():
            return _cancelled_wait("Wait cancelled")

        now = clock()
        if now >= effective_deadline and (samples > 0 or max_frame_age_s is not None):
            break

        try:
            current = capture.get_latest_frame_meta()
        except Exception as exc:
            if strict_map_mode and _is_cancelled():
                return _cancelled_wait("Wait cancelled during capture")
            return WaitResult(
                ok=False,
                status="error",
                mode=spec.mode,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=samples,
                detail=f"Capture error while polling {spec.mode}: {exc}",
                error_code="CAPTURE_ERROR",
                match=last_match,
                diff=last_diff,
                last_frame=last_frame,
            )

        if strict_map_mode and _is_cancelled():
            return _cancelled_wait("Wait cancelled after capture", frame=current)

        if max_frame_age_s is not None:
            pre_age = clock() - current.captured_monotonic
            if pre_age > max_frame_age_s:
                saw_stale_frame = True
                last_stale_age_s = pre_age
                last_frame = current
                remaining_s = effective_deadline - clock()
                if remaining_s <= 0.0:
                    break
                sleep_dt = min(spec.poll_ms / 1000.0, remaining_s)
                if _sleep_interruptibly(sleep_dt, stop_event, sleep_fn) or _is_cancelled():
                    return _cancelled_wait("Wait cancelled during polling")
                continue

        seq_token = (current.session_gen, current.grab_seq)
        if strict_monotonic:
            floor_seq = min_seq_guard
            if last_seen_seq is not None and (
                floor_seq is None or last_seen_seq > floor_seq
            ):
                floor_seq = last_seen_seq
            is_repeated_seq = floor_seq is not None and seq_token <= floor_seq
        else:
            is_repeated_seq = (last_seen_seq is not None and seq_token == last_seen_seq) or (
                min_seq_guard is not None and seq_token == min_seq_guard
            )

        if is_repeated_seq:
            last_frame = current
        else:
            last_seen_seq = seq_token
            last_frame = current
            samples += 1

            try:
                if spec.mode == "region_changed":
                    if active_baseline is None:
                        active_baseline = current
                    else:
                        last_diff = compute_region_diff(
                            active_baseline.frame,
                            current.frame,
                            region=spec.region,
                            pixel_diff_threshold=spec.pixel_diff_threshold,
                        )
                        if last_diff.changed_ratio >= spec.min_changed_ratio:
                            if strict_map_mode and _is_cancelled():
                                return _cancelled_wait(
                                    "Wait cancelled after evaluation", frame=current
                                )
                            if _can_accept_match(current):
                                return WaitResult(
                                    ok=True,
                                    status="satisfied",
                                    mode=spec.mode,
                                    elapsed_ms=(clock() - t_start) * 1000.0,
                                    samples=samples,
                                    detail=(
                                        f"Region changed ratio={last_diff.changed_ratio:.4f} "
                                        f">= {spec.min_changed_ratio:.4f}"
                                    ),
                                    diff=last_diff,
                                    last_frame=current,
                                )

                elif spec.mode == "screen_stable":
                    if active_baseline is None:
                        active_baseline = current
                    if not saw_initial_change:
                        init_diff = compute_region_diff(
                            active_baseline.frame,
                            current.frame,
                            region=spec.region,
                            pixel_diff_threshold=spec.pixel_diff_threshold,
                        )
                        last_diff = init_diff
                        if init_diff.changed_ratio >= spec.min_changed_ratio:
                            saw_initial_change = True
                            prev_stable_frame = current
                            stable_count = 1
                            stable_since = current.captured_monotonic
                    elif prev_stable_frame is None:
                        prev_stable_frame = current
                        stable_count = 1
                        stable_since = current.captured_monotonic
                    else:
                        step_diff = compute_region_diff(
                            prev_stable_frame.frame,
                            current.frame,
                            region=spec.region,
                            pixel_diff_threshold=spec.pixel_diff_threshold,
                        )
                        last_diff = step_diff
                        prev_stable_frame = current
                        if step_diff.changed_ratio <= spec.max_changed_ratio:
                            stable_count += 1
                            if stable_since is None:
                                stable_since = current.captured_monotonic
                            stable_elapsed_ms = (
                                current.captured_monotonic - stable_since
                            ) * 1000.0
                            if (
                                stable_count >= spec.stable_frames
                                and stable_elapsed_ms >= spec.stable_ms
                            ):
                                if strict_map_mode and _is_cancelled():
                                    return _cancelled_wait(
                                        "Wait cancelled after evaluation", frame=current
                                    )
                                if _can_accept_match(current):
                                    return WaitResult(
                                        ok=True,
                                        status="satisfied",
                                        mode=spec.mode,
                                        elapsed_ms=(clock() - t_start) * 1000.0,
                                        samples=samples,
                                        detail=(
                                            f"Screen stable for {stable_count} distinct frames "
                                            f"({stable_elapsed_ms:.1f}ms)"
                                        ),
                                        diff=last_diff,
                                        last_frame=current,
                                    )
                        else:
                            stable_count = 1
                            stable_since = current.captured_monotonic

                elif spec.mode in {"template_present", "template_absent"}:
                    assert spec.loaded_template is not None
                    last_match = match_template(
                        current.frame,
                        spec.loaded_template.image_bgr,
                        search_region=spec.region,
                        threshold=spec.threshold,
                        ambiguity_margin=spec.ambiguity_margin,
                    )
                    if (
                        spec.mode == "template_present"
                        and last_match.status == "found"
                    ):
                        if strict_map_mode and _is_cancelled():
                            return _cancelled_wait(
                                "Wait cancelled after evaluation", frame=current
                            )
                        if _can_accept_match(current):
                            return WaitResult(
                                ok=True,
                                status="satisfied",
                                mode=spec.mode,
                                elapsed_ms=(clock() - t_start) * 1000.0,
                                samples=samples,
                                detail=(
                                    f"Template {spec.template_id!r} found with score="
                                    f"{last_match.score:.4f}"
                                ),
                                match=last_match,
                                last_frame=current,
                            )
                    if (
                        spec.mode == "template_absent"
                        and last_match.status == "not_found"
                    ):
                        if strict_map_mode and _is_cancelled():
                            return _cancelled_wait(
                                "Wait cancelled after evaluation", frame=current
                            )
                        if _can_accept_match(current):
                            return WaitResult(
                                ok=True,
                                status="satisfied",
                                mode=spec.mode,
                                elapsed_ms=(clock() - t_start) * 1000.0,
                                samples=samples,
                                detail=(
                                    f"Template {spec.template_id!r} absent "
                                    f"(best score={last_match.score:.4f} < {spec.threshold:.4f})"
                                ),
                                match=last_match,
                                last_frame=current,
                            )

            except VisionResolutionError as exc:
                return WaitResult(
                    ok=False,
                    status="error",
                    mode=spec.mode,
                    elapsed_ms=(clock() - t_start) * 1000.0,
                    samples=samples,
                    detail=str(exc),
                    error_code="RESOLUTION_CHANGED",
                    match=last_match,
                    diff=last_diff,
                    last_frame=current,
                )
            except ProtocolError as exc:
                return WaitResult(
                    ok=False,
                    status="error",
                    mode=spec.mode,
                    elapsed_ms=(clock() - t_start) * 1000.0,
                    samples=samples,
                    detail=exc.message,
                    error_code=exc.code.value,
                    match=last_match,
                    diff=last_diff,
                    last_frame=current,
                )

        if strict_map_mode and _is_cancelled():
            return _cancelled_wait("Wait cancelled after evaluation")

        remaining_s = effective_deadline - clock()
        if remaining_s <= 0.0:
            break
        sleep_dt = min(spec.poll_ms / 1000.0, remaining_s)
        if _sleep_interruptibly(sleep_dt, stop_event, sleep_fn) or (
            strict_map_mode and _is_cancelled()
        ):
            return _cancelled_wait("Wait cancelled during polling")

    if strict_map_mode and _is_cancelled():
        return _cancelled_wait("Wait cancelled at deadline")

    if max_frame_age_s is not None and saw_stale_frame:
        age_txt = (
            f"{last_stale_age_s:.3f}s"
            if last_stale_age_s is not None
            else f">{max_frame_age_s:.3f}s"
        )
        return WaitResult(
            ok=False,
            status="error",
            mode=spec.mode,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Matched/polled frame age {age_txt} exceeded limit "
                f"{max_frame_age_s:.3f}s while waiting for {spec.mode}"
            ),
            error_code="STALE_MATCH_FRAME",
            match=last_match,
            diff=last_diff,
            last_frame=last_frame,
        )

    if last_match is not None and last_match.status == "ambiguous":
        err_code = "TEMPLATE_AMBIGUOUS"
        detail = (
            f"Timed out waiting for template {spec.template_id!r}; match remained ambiguous "
            f"(score={last_match.score:.4f}, second={last_match.second_best_score})"
        )
    else:
        err_code = "WAIT_TIMEOUT"
        detail = f"Timed out after {(clock() - t_start) * 1000.0:.1f}ms waiting for {spec.mode}"
    return WaitResult(
        ok=False,
        status="timeout",
        mode=spec.mode,
        elapsed_ms=(clock() - t_start) * 1000.0,
        samples=samples,
        detail=detail,
        error_code=err_code,
        match=last_match,
        diff=last_diff,
        last_frame=last_frame,
    )


@dataclass(frozen=True)
class ValidatedStep:
    """无副作用预校验通过的单步执行描述符。"""

    index: int
    action: str
    params: dict[str, Any]
    verify: WaitSpec | None = None
    loaded_template: LoadedTemplate | None = None


def count_validated_steps_budget(
    steps: Sequence[ValidatedStep],
) -> tuple[int, int, int]:
    """统计已校验步骤的 ``(步数, HID 指令数, ASCII 字符数)``，供地图跨边合计限额。"""
    total_hid = 0
    total_chars = 0
    for step in steps:
        hid_delta, char_delta = _step_budget(step.action, step.params)
        total_hid += hid_delta
        total_chars += char_delta
    return (len(steps), total_hid, total_chars)


@dataclass
class SequenceOutcome:
    """序列执行结果（成功或结构化失败）。"""

    ok: bool
    status: Literal["completed", "error", "timeout", "cancelled", "verify_failed"]
    run_id: str
    completed_steps: int
    total_steps: int
    elapsed_ms: float
    step_results: list[dict[str, Any]] = field(default_factory=list)
    failed_step_index: int | None = None
    may_have_taken_effect: bool = False
    error_code: str | None = None
    message: str | None = None
    release_all_attempted: bool = False
    release_all_succeeded: bool | None = None
    last_frame: CapturedFrame | None = None
    entry_failure: bool = False

    def to_public_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "status": self.status,
            "run_id": self.run_id,
            "completed_steps": self.completed_steps,
            "total_steps": self.total_steps,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "step_results": self.step_results,
        }
        if not self.ok:
            payload["failed_step_index"] = self.failed_step_index
            payload["may_have_taken_effect"] = self.may_have_taken_effect
            payload["error_code"] = self.error_code
            payload["message"] = self.message
            payload["release_all_attempted"] = self.release_all_attempted
            payload["release_all_succeeded"] = self.release_all_succeeded
        if self.last_frame is not None:
            payload["frame_meta"] = {
                "session_gen": self.last_frame.session_gen,
                "grab_seq": self.last_frame.grab_seq,
                "captured_monotonic": round(self.last_frame.captured_monotonic, 6),
            }
        return payload


def validate_sequence_steps(
    steps: Any,
    *,
    template_store: TemplateProvider,
    max_steps: int = DEFAULT_MAX_SEQUENCE_STEPS,
) -> list[ValidatedStep]:
    """对整条序列做无副作用预校验（白名单动作、严格坐标、模板预加载与资源上限）。"""
    if not isinstance(steps, list) or not steps:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            "steps must be a non-empty list of step objects",
        )
    if len(steps) > max_steps:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"steps count {len(steps)} exceeds configured maximum {max_steps}",
        )

    validated: list[ValidatedStep] = []
    total_hid_cmds = 0
    total_chars = 0

    for idx, raw_step in enumerate(steps):
        ctx = f"steps[{idx}]"
        if not isinstance(raw_step, dict):
            raise ProtocolError(ErrorCode.INVALID_ARG, f"{ctx} must be an object/dict")
        action = raw_step.get("action")
        if not isinstance(action, str) or action not in SEQUENCE_ACTIONS:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"{ctx}: action must be one of {sorted(SEQUENCE_ACTIONS)}, got {action!r}",
            )
        unknown = set(raw_step.keys()) - _STEP_ALLOWED_KEYS[action]
        if unknown:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"{ctx} ({action}): unsupported field(s): {sorted(unknown)}",
            )

        verify_spec: WaitSpec | None = None
        if "verify" in raw_step and raw_step["verify"] is not None:
            verify_spec = parse_wait_spec(
                raw_step["verify"],
                template_store=template_store,
                default_timeout_ms=DEFAULT_VERIFY_TIMEOUT_MS,
                default_settle_ms=DEFAULT_VERIFY_SETTLE_MS,
                context=f"{ctx}.verify",
            )

        loaded_tpl: LoadedTemplate | None = None
        clean_params: dict[str, Any] = {}

        if action == "move":
            x, y = _validate_strict_norm_coord(raw_step.get("x"), raw_step.get("y"), ctx)
            clean_params = {"x": x, "y": y}

        elif action == "click":
            x, y = _validate_strict_norm_coord(raw_step.get("x"), raw_step.get("y"), ctx)
            button = raw_step.get("button", "left")
            if not isinstance(button, str) or button not in _CLICK_BUTTONS:
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"{ctx}: button must be 'left', 'right', or 'middle', got {button!r}",
                )
            clicks = raw_step.get("clicks", 1)
            if not _is_strict_int(clicks) or clicks not in (1, 2):
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"{ctx}: clicks must be 1 or 2, got {clicks!r}",
                )
            clean_params = {"x": x, "y": y, "button": button, "clicks": clicks}

        elif action == "scroll":
            delta = _validate_int_range(
                raw_step.get("delta"),
                "delta",
                SCROLL_DELTA_MIN,
                SCROLL_DELTA_MAX,
                context=ctx,
            )
            rx = raw_step.get("x")
            ry = raw_step.get("y")
            if (rx is None) != (ry is None):
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"{ctx}: x and y must be provided together or both omitted",
                )
            if rx is not None and ry is not None:
                vx, vy = _validate_strict_norm_coord(rx, ry, ctx)
                clean_params = {"delta": delta, "x": vx, "y": vy}
            else:
                clean_params = {"delta": delta}

        elif action == "type":
            raw_text = raw_step.get("text")
            chunks = chunk_ascii_text(raw_text)
            clean_params = {"text": raw_text, "chunks": chunks}

        elif action == "key_press":
            keys = validate_hotkey(raw_step.get("keys"))  # type: ignore[arg-type]
            clean_params = {"keys": keys}

        elif action == "sleep":
            ms = _validate_int_range(
                raw_step.get("ms"), "ms", 1, HARD_MAX_SLEEP_MS, context=ctx
            )
            clean_params = {"ms": ms}

        elif action == "wait_for_condition":
            wait_payload = {k: v for k, v in raw_step.items() if k != "action"}
            wait_spec = parse_wait_spec(
                wait_payload,
                template_store=template_store,
                default_timeout_ms=DEFAULT_WAIT_TIMEOUT_MS,
                default_settle_ms=0,
                context=ctx,
            )
            clean_params = {"wait_spec": wait_spec}

        elif action == "locate_and_click":
            tpl_id = raw_step.get("template_id")
            if not isinstance(tpl_id, str) or not tpl_id:
                raise ProtocolError(
                    ErrorCode.INVALID_ARG, f"{ctx}: template_id is required"
                )
            loaded_tpl = template_store.load_template(tpl_id)
            search_region_raw = raw_step.get("search_region")
            search_region = (
                validate_region(tuple(search_region_raw))  # type: ignore[arg-type]
                if search_region_raw is not None
                else None
            )
            threshold = _validate_float_range(
                raw_step.get("threshold", DEFAULT_MATCH_THRESHOLD),
                "threshold",
                0.0,
                1.0,
                min_inclusive=False,
                context=ctx,
            )
            ambiguity_margin = _validate_float_range(
                raw_step.get("ambiguity_margin", DEFAULT_AMBIGUITY_MARGIN),
                "ambiguity_margin",
                0.0,
                1.0,
                min_inclusive=True,
                context=ctx,
            )
            offset_px_x = _validate_int_range(
                raw_step.get("offset_px_x", 0), "offset_px_x", -4096, 4096, context=ctx
            )
            offset_px_y = _validate_int_range(
                raw_step.get("offset_px_y", 0), "offset_px_y", -4096, 4096, context=ctx
            )
            button = raw_step.get("button", "left")
            if not isinstance(button, str) or button not in _CLICK_BUTTONS:
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"{ctx}: button must be 'left', 'right', or 'middle', got {button!r}",
                )
            clicks = raw_step.get("clicks", 1)
            if not _is_strict_int(clicks) or clicks not in (1, 2):
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"{ctx}: clicks must be 1 or 2, got {clicks!r}",
                )
            park_raw = raw_step.get("park_cursor")
            park_cursor: tuple[int, int] | None = None
            if park_raw is not None:
                if not isinstance(park_raw, (list, tuple)) or len(park_raw) != 2:
                    raise ProtocolError(
                        ErrorCode.INVALID_ARG,
                        f"{ctx}: park_cursor must be [x, y] in 0..1000",
                    )
                park_cursor = _validate_strict_norm_coord(
                    park_raw[0], park_raw[1], f"{ctx}.park_cursor"
                )
            park_settle_ms = _validate_int_range(
                raw_step.get("park_settle_ms", DEFAULT_PARK_SETTLE_MS),
                "park_settle_ms",
                0,
                HARD_MAX_SETTLE_MS,
                context=ctx,
            )
            clean_params = {
                "template_id": loaded_tpl.template_id,
                "search_region": search_region,
                "threshold": threshold,
                "ambiguity_margin": ambiguity_margin,
                "offset_px_x": offset_px_x,
                "offset_px_y": offset_px_y,
                "button": button,
                "clicks": clicks,
                "park_cursor": park_cursor,
                "park_settle_ms": park_settle_ms,
            }

        hid_delta, char_delta = _step_budget(action, clean_params)
        total_hid_cmds += hid_delta
        total_chars += char_delta
        if total_chars > HARD_MAX_TOTAL_CHARS:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Total typed ASCII characters {total_chars} exceeds limit {HARD_MAX_TOTAL_CHARS}",
            )
        if total_hid_cmds > HARD_MAX_HID_COMMANDS:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Expanded HID command count {total_hid_cmds} exceeds limit {HARD_MAX_HID_COMMANDS}",
            )

        validated.append(
            ValidatedStep(
                index=idx,
                action=action,
                params=clean_params,
                verify=verify_spec,
                loaded_template=loaded_tpl,
            )
        )

    return validated


def _send_checked_hid(
    transport: HidTransport,
    cmd: str,
    params: dict[str, Any] | None,
    *,
    timeout_s: float,
) -> TransportResponse:
    """发送单条串口指令并在 ok=false 时保守传递 may_have_taken_effect。"""
    resp = transport.send_command(cmd, params, timeout_s=timeout_s)
    if not resp.ok:
        code = resp.err or ErrorCode.INVALID_ARG
        base_msg = resp.msg or f"Device rejected command {cmd!r}"
        # USB_NOT_MOUNTED 既可能是执行前拒绝也可能是 HID 途中断开，保守标记可能生效
        may_affect = code == ErrorCode.USB_NOT_MOUNTED
        raise TransportError(
            code,
            f"[{code.value}] {base_msg}",
            may_have_taken_effect=may_affect,
            write_started=True,
        )
    return resp


def execute_sequence(
    steps: list[ValidatedStep],
    *,
    capture: ScreenCapture,
    transport: HidTransport,
    command_timeout_s: float,
    max_duration_s: float = DEFAULT_MAX_SEQUENCE_DURATION_S,
    expected_resolution: tuple[int, int] | None = None,
    max_frame_age_s: float = DEFAULT_MAX_FRAME_AGE_S,
    stop_event: threading.Event | None = None,
    release_all_fn: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] | None = None,
    started_monotonic: float | None = None,
    pre_click_validator: Callable[
        [CapturedFrame, TemplateMatchResult, ValidatedStep],
        tuple[str, str] | None,
    ]
    | None = None,
    verify_max_frame_age_s: float | None = None,
    frame_floor_getter: Callable[[], tuple[int, int] | None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> SequenceOutcome:
    """在单调截止时间与防重发语义下顺序执行预校验步骤。"""
    strict_map_mode = (
        verify_max_frame_age_s is not None
        or frame_floor_getter is not None
        or stop_check is not None
    )
    t0 = started_monotonic if started_monotonic is not None else clock()
    deadline = t0 + max_duration_s
    run_id = uuid.uuid4().hex[:12]
    step_results: list[dict[str, Any]] = []
    completed = 0
    last_frame: CapturedFrame | None = None
    locked_resolution: tuple[int, int] | None = expected_resolution

    def _do_release_if_needed(exc: TransportError | None) -> tuple[bool, bool | None]:
        if exc is not None and exc.release_all_attempted:
            return (True, exc.release_all_succeeded)
        if release_all_fn is not None:
            return (True, release_all_fn())
        try:
            resp = transport.release_all_best_effort()
            return (True, bool(resp is not None and resp.ok))
        except Exception:
            return (True, False)

    def _fail(
        *,
        status: Literal["error", "timeout", "cancelled", "verify_failed"],
        step_idx: int,
        error_code: str,
        message: str,
        may_have_taken_effect: bool = False,
        exc: TransportError | None = None,
        need_release: bool = False,
        frame: CapturedFrame | None = None,
        entry_failure: bool = False,
    ) -> SequenceOutcome:
        rel_attempted = False
        rel_succeeded: bool | None = None
        if need_release or exc is not None:
            rel_attempted, rel_succeeded = _do_release_if_needed(exc)
        diag_frame = frame if frame is not None else last_frame
        if diag_frame is None:
            try:
                diag_frame = capture.get_latest_frame_meta()
            except Exception:
                diag_frame = None
        return SequenceOutcome(
            ok=False,
            status=status,
            run_id=run_id,
            completed_steps=completed,
            total_steps=len(steps),
            elapsed_ms=(clock() - t0) * 1000.0,
            step_results=step_results,
            failed_step_index=step_idx,
            may_have_taken_effect=may_have_taken_effect,
            error_code=error_code,
            message=message,
            release_all_attempted=rel_attempted,
            release_all_succeeded=rel_succeeded,
            last_frame=diag_frame,
            entry_failure=entry_failure,
        )

    def _check_dispatch_gate(
        step_idx: int, *, entry_failure: bool = False
    ) -> tuple[bool, SequenceOutcome | None]:
        if (stop_event is not None and stop_event.is_set()) or (
            stop_check is not None and stop_check()
        ):
            return (
                False,
                _fail(
                    status="cancelled",
                    step_idx=step_idx,
                    error_code="CANCELLED",
                    message="Sequence cancelled before dispatching step",
                    need_release=False,
                    entry_failure=entry_failure,
                ),
            )
        remaining = deadline - clock()
        if remaining <= _CLEANUP_RESERVE_S:
            return (
                False,
                _fail(
                    status="timeout",
                    step_idx=step_idx,
                    error_code="SEQUENCE_TIMEOUT",
                    message=f"Sequence exceeded time budget ({max_duration_s:.2f}s)",
                    need_release=False,
                    entry_failure=entry_failure,
                ),
            )
        return (True, None)

    # 入口前置环境检查（若包含任何 HID 动作则校验 usb_mounted，若包含分辨率敏感动作则锁定分辨率）
    has_hid = any(s.action in HID_ACTIONS for s in steps)
    if has_hid:
        ok_gate, gate_err = _check_dispatch_gate(0, entry_failure=True)
        if not ok_gate:
            assert gate_err is not None
            return gate_err
        tx_status = transport.status()
        if not tx_status.connected or tx_status.usb_mounted is not True:
            return _fail(
                status="error",
                step_idx=0,
                error_code=ErrorCode.USB_NOT_MOUNTED.value,
                message=(
                    "Target HID device is not mounted or serial is disconnected "
                    f"(connected={tx_status.connected}, usb_mounted={tx_status.usb_mounted})"
                ),
                may_have_taken_effect=False,
                entry_failure=True,
            )

    if locked_resolution is not None:
        try:
            init_frame = capture.get_latest_frame_meta()
            last_frame = init_frame
            from ai_peripheral_mcp.capture.base import frame_to_bgr_array

            bgr = frame_to_bgr_array(init_frame.frame)
            actual_res = (int(bgr.shape[1]), int(bgr.shape[0]))
            if actual_res != locked_resolution:
                return _fail(
                    status="error",
                    step_idx=0,
                    error_code="RESOLUTION_MISMATCH",
                    message=(
                        f"Capture resolution {actual_res[0]}x{actual_res[1]} does not match "
                        f"expected {locked_resolution[0]}x{locked_resolution[1]}"
                    ),
                    frame=init_frame,
                    entry_failure=True,
                )
        except Exception as exc:
            return _fail(
                status="error",
                step_idx=0,
                error_code="CAPTURE_ERROR",
                message=f"Failed to probe initial capture frame: {exc}",
                entry_failure=True,
            )

    for step in steps:
        ok_gate, gate_err = _check_dispatch_gate(step.index)
        if not ok_gate:
            assert gate_err is not None
            return gate_err

        pre_action_baseline: CapturedFrame | None = None
        if step.verify is not None and step.action in HID_ACTIONS:
            try:
                pre_action_baseline = capture.get_latest_frame_meta()
                last_frame = pre_action_baseline
            except Exception as exc:
                return _fail(
                    status="error",
                    step_idx=step.index,
                    error_code="CAPTURE_ERROR",
                    message=f"Failed to capture pre-action baseline for step {step.index}: {exc}",
                )

        step_info: dict[str, Any] = {"index": step.index, "action": step.action, "ok": True}

        if step.action == "sleep":
            ms = step.params["ms"]
            sleep_s = min(ms / 1000.0, max(0.0, deadline - clock() - _CLEANUP_RESERVE_S))
            interrupted = _sleep_interruptibly(sleep_s, stop_event, sleep_fn)
            if interrupted or (stop_check is not None and stop_check()):
                return _fail(
                    status="cancelled",
                    step_idx=step.index,
                    error_code="CANCELLED",
                    message=f"Sequence cancelled during sleep at step {step.index}",
                )
            if (deadline - clock()) <= _CLEANUP_RESERVE_S and (ms / 1000.0) > sleep_s:
                return _fail(
                    status="timeout",
                    step_idx=step.index,
                    error_code="SEQUENCE_TIMEOUT",
                    message=f"Sequence deadline reached during sleep at step {step.index}",
                )

        elif step.action == "wait_for_condition":
            wait_spec: WaitSpec = step.params["wait_spec"]
            wres = run_wait_for_condition(
                capture,
                wait_spec,
                deadline_monotonic=deadline - _CLEANUP_RESERVE_S,
                stop_event=stop_event,
                clock=clock,
                sleep_fn=sleep_fn,
                max_frame_age_s=verify_max_frame_age_s,
                strict_monotonic=(
                    frame_floor_getter is not None or verify_max_frame_age_s is not None
                ),
                stop_check=stop_check,
            )
            if wres.last_frame is not None:
                last_frame = wres.last_frame
            step_info["wait"] = wres.to_public_dict()
            if not wres.ok:
                status_map: dict[str, Literal["error", "timeout", "cancelled", "verify_failed"]] = {
                    "cancelled": "cancelled",
                    "timeout": "verify_failed",
                    "error": "error",
                }
                return _fail(
                    status=status_map.get(wres.status, "verify_failed"),
                    step_idx=step.index,
                    error_code=wres.error_code or "WAIT_FAILED",
                    message=wres.detail,
                    frame=wres.last_frame,
                )

        elif step.action in {"move", "click", "scroll", "type", "key_press"}:
            try:
                if step.action == "move":
                    hx, hy = norm_to_hid(step.params["x"], step.params["y"])
                    rem = max(0.05, deadline - clock() - _CLEANUP_RESERVE_S)
                    _send_checked_hid(
                        transport,
                        "move",
                        {"x": hx, "y": hy},
                        timeout_s=min(command_timeout_s, rem),
                    )

                elif step.action == "click":
                    hx, hy = norm_to_hid(step.params["x"], step.params["y"])
                    rem = max(0.05, deadline - clock() - _CLEANUP_RESERVE_S)
                    _send_checked_hid(
                        transport,
                        "click",
                        {
                            "x": hx,
                            "y": hy,
                            "btn": step.params["button"],
                            "clicks": step.params["clicks"],
                        },
                        timeout_s=min(command_timeout_s, rem),
                    )

                elif step.action == "scroll":
                    if "x" in step.params:
                        hx, hy = norm_to_hid(step.params["x"], step.params["y"])
                        rem = max(0.05, deadline - clock() - _CLEANUP_RESERVE_S)
                        _send_checked_hid(
                            transport,
                            "move",
                            {"x": hx, "y": hy},
                            timeout_s=min(command_timeout_s, rem),
                        )
                        ok_gate2, gate_err2 = _check_dispatch_gate(step.index)
                        if not ok_gate2:
                            assert gate_err2 is not None
                            return gate_err2
                    rem = max(0.05, deadline - clock() - _CLEANUP_RESERVE_S)
                    _send_checked_hid(
                        transport,
                        "scroll",
                        {"delta": step.params["delta"]},
                        timeout_s=min(command_timeout_s, rem),
                    )

                elif step.action == "type":
                    chunks: list[str] = step.params["chunks"]
                    sent_chunks = 0
                    for chunk in chunks:
                        ok_c, gate_c = _check_dispatch_gate(step.index)
                        if not ok_c:
                            assert gate_c is not None
                            if sent_chunks > 0:
                                if strict_map_mode:
                                    rel_att, rel_ok = _do_release_if_needed(None)
                                    gate_c.release_all_attempted = rel_att
                                    gate_c.release_all_succeeded = rel_ok
                                gate_c.may_have_taken_effect = True
                                gate_c.message = (
                                    f"{gate_c.message} (sent {sent_chunks}/{len(chunks)} chunks)"
                                )
                            return gate_c
                        rem = max(0.05, deadline - clock() - _CLEANUP_RESERVE_S)
                        chunk_timeout = min(
                            command_timeout_s + len(chunk) * _TYPE_PER_CHAR_TIMEOUT_S,
                            rem,
                        )
                        try:
                            _send_checked_hid(
                                transport,
                                "type",
                                {"text": chunk},
                                timeout_s=chunk_timeout,
                            )
                        except TransportError as exc:
                            if sent_chunks > 0:
                                exc = TransportError(
                                    exc.code,
                                    f"{exc.message} (sent {sent_chunks}/{len(chunks)} chunks)",
                                    may_have_taken_effect=True,
                                    release_all_attempted=exc.release_all_attempted,
                                    release_all_succeeded=exc.release_all_succeeded,
                                    write_started=exc.write_started,
                                )
                            raise exc
                        sent_chunks += 1

                elif step.action == "key_press":
                    rem = max(0.05, deadline - clock() - _CLEANUP_RESERVE_S)
                    _send_checked_hid(
                        transport,
                        "hotkey",
                        {"keys": step.params["keys"]},
                        timeout_s=min(command_timeout_s, rem),
                    )
            except TransportError as exc:
                may_effect = bool(
                    exc.may_have_taken_effect
                    or exc.code in {ErrorCode.SERIAL_TIMEOUT, ErrorCode.USB_NOT_MOUNTED}
                )
                return _fail(
                    status="error",
                    step_idx=step.index,
                    error_code=exc.code.value,
                    message=exc.message,
                    may_have_taken_effect=may_effect,
                    exc=exc,
                    need_release=True,
                )

        elif step.action == "locate_and_click":
            park_cursor: tuple[int, int] | None = step.params["park_cursor"]
            pre_park_seq: tuple[int, int] | None = None
            if park_cursor is not None:
                try:
                    pre_park = capture.get_latest_frame_meta()
                    pre_park_seq = (pre_park.session_gen, pre_park.grab_seq)
                except Exception:
                    pre_park_seq = None
                try:
                    phx, phy = norm_to_hid(park_cursor[0], park_cursor[1])
                    rem = max(0.05, deadline - clock() - _CLEANUP_RESERVE_S)
                    _send_checked_hid(
                        transport,
                        "move",
                        {"x": phx, "y": phy},
                        timeout_s=min(command_timeout_s, rem),
                    )
                except TransportError as exc:
                    return _fail(
                        status="error",
                        step_idx=step.index,
                        error_code=exc.code.value,
                        message=f"park_cursor failed: {exc.message}",
                        may_have_taken_effect=bool(
                            exc.may_have_taken_effect
                            or exc.code in {ErrorCode.SERIAL_TIMEOUT, ErrorCode.USB_NOT_MOUNTED}
                        ),
                        exc=exc,
                        need_release=True,
                    )
                park_wait = min(
                    step.params["park_settle_ms"] / 1000.0,
                    max(0.0, deadline - clock() - _CLEANUP_RESERVE_S),
                )
                if _sleep_interruptibly(park_wait, stop_event, sleep_fn) or (
                    stop_check is not None and stop_check()
                ):
                    return _fail(
                        status="cancelled",
                        step_idx=step.index,
                        error_code="CANCELLED",
                        message="Cancelled after park_cursor",
                    )

            try:
                match_frame = capture.get_latest_frame_meta()
                if pre_park_seq is not None and (
                    match_frame.session_gen,
                    match_frame.grab_seq,
                ) == pre_park_seq:
                    # 仅等待一小次轮询看能否拿到停泊后的更新帧
                    wait_new = min(0.05, max(0.0, deadline - clock() - _CLEANUP_RESERVE_S))
                    if wait_new > 0:
                        _sleep_interruptibly(wait_new, stop_event, sleep_fn)
                        match_frame = capture.get_latest_frame_meta()
            except Exception as exc:
                return _fail(
                    status="error",
                    step_idx=step.index,
                    error_code="CAPTURE_ERROR",
                    message=f"Failed to capture frame for locate_and_click: {exc}",
                )

            last_frame = match_frame
            assert step.loaded_template is not None
            try:
                mres = match_template(
                    match_frame.frame,
                    step.loaded_template.image_bgr,
                    search_region=step.params["search_region"],
                    threshold=step.params["threshold"],
                    ambiguity_margin=step.params["ambiguity_margin"],
                )
            except ProtocolError as exc:
                return _fail(
                    status="error",
                    step_idx=step.index,
                    error_code=exc.code.value,
                    message=exc.message,
                    frame=match_frame,
                )

            if locked_resolution is not None and (
                mres.frame_width,
                mres.frame_height,
            ) != locked_resolution:
                return _fail(
                    status="error",
                    step_idx=step.index,
                    error_code="RESOLUTION_CHANGED",
                    message=(
                        f"Frame resolution changed to {mres.frame_width}x{mres.frame_height} "
                        f"before click"
                    ),
                    frame=match_frame,
                )

            if mres.status != "found" or mres.center_pixel is None:
                code = (
                    "TEMPLATE_AMBIGUOUS"
                    if mres.status == "ambiguous"
                    else "TEMPLATE_NOT_FOUND"
                )
                return _fail(
                    status="verify_failed",
                    step_idx=step.index,
                    error_code=code,
                    message=(
                        f"Template {step.params['template_id']!r} match status={mres.status!r} "
                        f"(score={mres.score:.4f}, second={mres.second_best_score})"
                    ),
                    frame=match_frame,
                )

            target_px = mres.center_pixel[0] + step.params["offset_px_x"]
            target_py = mres.center_pixel[1] + step.params["offset_px_y"]
            if (
                target_px < 0
                or target_px >= mres.frame_width
                or target_py < 0
                or target_py >= mres.frame_height
            ):
                return _fail(
                    status="error",
                    step_idx=step.index,
                    error_code=ErrorCode.INVALID_ARG.value,
                    message=(
                        f"Target pixel ({target_px}, {target_py}) with offset "
                        f"({step.params['offset_px_x']}, {step.params['offset_px_y']}) "
                        f"falls outside frame {mres.frame_width}x{mres.frame_height}"
                    ),
                    frame=match_frame,
                )

            tx, ty = pixel_to_norm(
                target_px, target_py, mres.frame_width, mres.frame_height
            )

            # 写出前复检取消、截止时间与帧新鲜度
            ok_gate_click, gate_err_click = _check_dispatch_gate(step.index)
            if not ok_gate_click:
                assert gate_err_click is not None
                return gate_err_click
            frame_age = clock() - match_frame.captured_monotonic
            if frame_age > max_frame_age_s:
                return _fail(
                    status="error",
                    step_idx=step.index,
                    error_code="STALE_MATCH_FRAME",
                    message=(
                        f"Matched frame age {frame_age:.3f}s exceeds limit {max_frame_age_s:.3f}s"
                    ),
                    frame=match_frame,
                )

            if pre_click_validator is not None:
                try:
                    validation_err = pre_click_validator(match_frame, mres, step)
                except Exception as exc:
                    return _fail(
                        status="error",
                        step_idx=step.index,
                        error_code="IRREVERSIBLE_GATE_BLOCKED",
                        message=f"Pre-click validation raised an error: {exc}",
                        frame=match_frame,
                    )
                if validation_err is not None:
                    if (
                        isinstance(validation_err, tuple)
                        and len(validation_err) == 2
                        and isinstance(validation_err[0], str)
                        and isinstance(validation_err[1], str)
                    ):
                        val_code, val_msg = validation_err
                    else:
                        val_code = "IRREVERSIBLE_GATE_BLOCKED"
                        val_msg = f"Pre-click validation rejected click: {validation_err!r}"
                    return _fail(
                        status="error",
                        step_idx=step.index,
                        error_code=val_code,
                        message=val_msg,
                        frame=match_frame,
                    )
                post_val_age = clock() - match_frame.captured_monotonic
                if post_val_age > max_frame_age_s:
                    return _fail(
                        status="error",
                        step_idx=step.index,
                        error_code="STALE_MATCH_FRAME",
                        message=(
                            f"Matched frame age {post_val_age:.3f}s exceeds limit "
                            f"{max_frame_age_s:.3f}s after pre-click validation"
                        ),
                        frame=match_frame,
                    )

            # 若动作带 verify 且刚发生过停泊/匹配，将最新基线更新为紧邻点击前的状态
            if step.verify is not None:
                pre_action_baseline = match_frame

            hx, hy = norm_to_hid(tx, ty)
            try:
                rem = max(0.05, deadline - clock() - _CLEANUP_RESERVE_S)
                _send_checked_hid(
                    transport,
                    "click",
                    {
                        "x": hx,
                        "y": hy,
                        "btn": step.params["button"],
                        "clicks": step.params["clicks"],
                    },
                    timeout_s=min(command_timeout_s, rem),
                )
            except TransportError as exc:
                return _fail(
                    status="error",
                    step_idx=step.index,
                    error_code=exc.code.value,
                    message=exc.message,
                    may_have_taken_effect=bool(
                        exc.may_have_taken_effect
                        or exc.code in {ErrorCode.SERIAL_TIMEOUT, ErrorCode.USB_NOT_MOUNTED}
                    ),
                    exc=exc,
                    need_release=True,
                    frame=match_frame,
                )

            step_info["target_norm"] = [tx, ty]
            step_info["score"] = round(mres.score, 5)

        if step.verify is not None:
            assert pre_action_baseline is not None
            verify_min_seq: tuple[int, int] = (
                pre_action_baseline.session_gen,
                pre_action_baseline.grab_seq,
            )
            if frame_floor_getter is not None:
                floor_seq = frame_floor_getter()
                if floor_seq is not None and floor_seq > verify_min_seq:
                    verify_min_seq = floor_seq
            vres = run_wait_for_condition(
                capture,
                step.verify,
                baseline_frame=pre_action_baseline,
                require_newer_than_seq=verify_min_seq,
                deadline_monotonic=deadline - _CLEANUP_RESERVE_S,
                stop_event=stop_event,
                clock=clock,
                sleep_fn=sleep_fn,
                max_frame_age_s=verify_max_frame_age_s,
                strict_monotonic=(frame_floor_getter is not None),
                stop_check=stop_check,
            )
            if vres.last_frame is not None:
                last_frame = vres.last_frame
            step_info["verify"] = vres.to_public_dict()
            if not vres.ok:
                status_map2: dict[str, Literal["error", "timeout", "cancelled", "verify_failed"]] = {
                    "cancelled": "cancelled",
                    "timeout": "verify_failed",
                    "error": "error",
                }
                return _fail(
                    status=status_map2.get(vres.status, "verify_failed"),
                    step_idx=step.index,
                    error_code=vres.error_code or "VERIFY_FAILED",
                    message=f"Post-action verify failed at step {step.index}: {vres.detail}",
                    may_have_taken_effect=True,
                    frame=vres.last_frame,
                )

        step_results.append(step_info)
        completed += 1

    return SequenceOutcome(
        ok=True,
        status="completed",
        run_id=run_id,
        completed_steps=completed,
        total_steps=len(steps),
        elapsed_ms=(clock() - t0) * 1000.0,
        step_results=step_results,
        last_frame=last_frame,
    )
