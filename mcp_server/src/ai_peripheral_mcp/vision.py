"""本地 OpenCV 视觉原语与受控模板存储（Phase 1）。

提供：
- 帧格式归一化（复用 ``capture.base.frame_to_bgr_array``）与像素/归一化坐标互转；
- 区域像素差异检测 ``compute_region_diff``（过滤轻度压缩噪点并拦截分辨率变化）；
- 基于 ``cv2.TM_CCOEFF_NORMED`` 的模板匹配 ``match_template``（拦截低方差常量模板、
  超尺寸模板、非有限值，并做主峰邻域抑制后的次佳峰值歧义检测）；
- 受控根目录内的 ``TemplateStore``（严格校验 ``template_id``、拦截路径穿越与符号链接逃逸、
  限制文件字节数与解码后像素上限）。
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import re
from typing import Any, Literal, Protocol

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from ai_peripheral_mcp.capture.base import frame_to_bgr_array
from ai_peripheral_mcp.protocol import (
    NORM_COORD_MAX,
    NORM_COORD_MIN,
    ErrorCode,
    ProtocolError,
    region_to_pixel_box,
    validate_region,
)

MIN_TEMPLATE_SIDE_PX = 4
MIN_TEMPLATE_STD = 2.0
DEFAULT_MAX_TEMPLATE_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_TEMPLATE_PIXELS = 1920 * 1080
DEFAULT_PIXEL_DIFF_THRESHOLD = 12
DEFAULT_MATCH_THRESHOLD = 0.85
DEFAULT_AMBIGUITY_MARGIN = 0.05
MAX_TEMPLATE_ID_LEN = 128
MAX_TEMPLATE_DEPTH = 4

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

MatchStatus = Literal["found", "not_found", "ambiguous"]


class VisionResolutionError(RuntimeError):
    """连续帧比对或视觉检测期间画面分辨率发生变化的错误。"""


@dataclass(frozen=True)
class RegionDiffResult:
    """两帧之间局部区域或全帧的差异统计。"""

    changed_pixels: int
    total_pixels: int
    changed_ratio: float
    mean_abs_diff: float
    frame_width: int
    frame_height: int
    region: tuple[int, int, int, int] | None


@dataclass(frozen=True)
class TemplateMatchResult:
    """模板匹配结构化结果。"""

    status: MatchStatus
    score: float
    second_best_score: float | None
    center_norm: tuple[int, int] | None
    center_pixel: tuple[int, int] | None
    bbox_pixel: tuple[int, int, int, int] | None
    frame_width: int
    frame_height: int
    template_width: int
    template_height: int


@dataclass(frozen=True)
class LoadedTemplate:
    """从受控模板库加载并完成校验的模板数据。"""

    template_id: str
    path: Path
    image_bgr: np.ndarray
    width: int
    height: int
    std: float


@dataclass(frozen=True)
class SavedTemplateInfo:
    """裁剪并保存模板后的元信息。"""

    template_id: str
    path: Path
    width: int
    height: int
    frame_width: int
    frame_height: int
    region: tuple[int, int, int, int]
    std: float


class TemplateProvider(Protocol):
    """只读模板提供者接口（``TemplateStore`` 与地图内存快照均可实现）。"""

    def load_template(self, template_id: str) -> LoadedTemplate: ...


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float,
    max_value: float,
    min_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{name} must be a finite number, got {value!r}",
        )
    fval = float(value)
    too_low = fval < min_value if min_inclusive else fval <= min_value
    if too_low or fval > max_value:
        op = ">=" if min_inclusive else ">"
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"{name} must satisfy {op} {min_value} and <= {max_value}, got {fval!r}",
        )
    return fval


def pixel_to_norm(px: int, py: int, width: int, height: int) -> tuple[int, int]:
    """将像素坐标 (px, py) 映射回全局 0..1000 归一化整数坐标。"""
    if (
        not _is_strict_int(width)
        or not _is_strict_int(height)
        or width <= 0
        or height <= 0
    ):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Frame dimensions width and height must be positive integers, got {width!r}x{height!r}",
        )
    if not _is_strict_int(px) or not _is_strict_int(py):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Pixel coordinates must be integers, got ({px!r}, {py!r})",
        )
    cx = min(max(px, 0), width - 1)
    cy = min(max(py, 0), height - 1)
    nx = NORM_COORD_MIN if width == 1 else round((cx / (width - 1)) * NORM_COORD_MAX)
    ny = NORM_COORD_MIN if height == 1 else round((cy / (height - 1)) * NORM_COORD_MAX)
    return (
        min(max(nx, NORM_COORD_MIN), NORM_COORD_MAX),
        min(max(ny, NORM_COORD_MIN), NORM_COORD_MAX),
    )


def validate_template_id(template_id: Any) -> str:
    """严格校验受控模板 ID（禁止绝对路径、反斜杠、空段、隐藏段与 ``..`` 穿越）。"""
    if not isinstance(template_id, str) or not template_id:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"template_id must be a non-empty string, got {template_id!r}",
        )
    if "\x00" in template_id or template_id != template_id.strip():
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"template_id must not contain NUL bytes or leading/trailing whitespace: {template_id!r}",
        )
    if len(template_id) > MAX_TEMPLATE_ID_LEN:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"template_id length exceeds {MAX_TEMPLATE_ID_LEN}: {len(template_id)}",
        )
    if template_id.startswith("/") or "\\" in template_id or ":" in template_id:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"template_id must be a clean relative identifier, got {template_id!r}",
        )
    parts = template_id.split("/")
    if len(parts) > MAX_TEMPLATE_DEPTH:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"template_id path depth exceeds {MAX_TEMPLATE_DEPTH}: {template_id!r}",
        )
    for part in parts:
        if not part or part in {".", ".."} or not _SEGMENT_RE.match(part):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Invalid segment {part!r} in template_id {template_id!r}",
            )
    return template_id


def validate_template_bgr(
    template_bgr: np.ndarray,
    *,
    min_std: float = MIN_TEMPLATE_STD,
    max_pixels: int = DEFAULT_MAX_TEMPLATE_PIXELS,
) -> tuple[int, int, float]:
    """校验模板尺寸、像素预算与灰度/色彩标准差，拦截常量纯色模板。"""
    if not isinstance(template_bgr, np.ndarray) or template_bgr.ndim not in (2, 3):
        raise ProtocolError(ErrorCode.INVALID_ARG, "Template image must be a valid ndarray")
    h, w = int(template_bgr.shape[0]), int(template_bgr.shape[1])
    if w < MIN_TEMPLATE_SIDE_PX or h < MIN_TEMPLATE_SIDE_PX:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Template dimensions {w}x{h} are too small (minimum {MIN_TEMPLATE_SIDE_PX}x{MIN_TEMPLATE_SIDE_PX})",
        )
    if w * h > max_pixels:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Template pixel count {w * h} exceeds limit {max_pixels}",
        )
    gray = (
        template_bgr
        if template_bgr.ndim == 2
        else cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    )
    std = float(np.std(gray.astype(np.float32)))
    if not math.isfinite(std) or std < min_std:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Template variance/contrast too low (std={std:.3f} < {min_std:.3f}); "
            "solid or near-constant regions cause false 1.0 template matches",
        )
    return (w, h, std)


def encode_template_png(
    template_bgr: Any,
    *,
    max_file_bytes: int = DEFAULT_MAX_TEMPLATE_BYTES,
    max_pixels: int = DEFAULT_MAX_TEMPLATE_PIXELS,
    min_std: float = MIN_TEMPLATE_STD,
) -> tuple[bytes, int, int, float]:
    """校验 BGR 模板并无损编码为 PNG，返回 ``(png_bytes, width, height, std)``。

    地图锚点在保存时使用本函数生成**最终写入磁盘的同一份字节**，哈希与解码都基于该字节，
    避免“先写一份、再读一份”造成的内容漂移。
    """
    if not _is_strict_int(max_file_bytes) or max_file_bytes <= 0:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"max_file_bytes must be a positive integer, got {max_file_bytes!r}",
        )
    if not _is_strict_int(max_pixels) or max_pixels <= 0:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"max_pixels must be a positive integer, got {max_pixels!r}",
        )
    bgr = frame_to_bgr_array(template_bgr)
    width, height, std = validate_template_bgr(
        bgr, min_std=min_std, max_pixels=max_pixels
    )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buffer = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buffer, format="PNG")
    png_bytes = buffer.getvalue()
    if len(png_bytes) > max_file_bytes:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Encoded template PNG exceeds byte limit {max_file_bytes}: {len(png_bytes)}",
        )
    return png_bytes, width, height, std


def decode_template_bytes(
    template_id: str,
    raw_bytes: bytes,
    *,
    path: Path | None = None,
    max_file_bytes: int = DEFAULT_MAX_TEMPLATE_BYTES,
    max_pixels: int = DEFAULT_MAX_TEMPLATE_PIXELS,
    min_std: float = MIN_TEMPLATE_STD,
) -> LoadedTemplate:
    """从内存字节解码并校验受控模板（与 ``TemplateStore.load_template`` 共用守卫）。"""
    clean_id = validate_template_id(template_id)
    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Template bytes must be bytes, got {type(raw_bytes).__name__}",
        )
    if len(raw_bytes) <= 0 or len(raw_bytes) > max_file_bytes:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Template {clean_id!r} byte length {len(raw_bytes)} is outside "
            f"allowed range (1..{max_file_bytes})",
        )
    try:
        with Image.open(io.BytesIO(bytes(raw_bytes))) as img:
            width, height = img.size
            if width < MIN_TEMPLATE_SIDE_PX or height < MIN_TEMPLATE_SIDE_PX:
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"Template {clean_id!r} dimensions {width}x{height} are below "
                    f"minimum {MIN_TEMPLATE_SIDE_PX}x{MIN_TEMPLATE_SIDE_PX}",
                )
            if width * height > max_pixels:
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"Template {clean_id!r} pixel count {width * height} exceeds "
                    f"limit {max_pixels}",
                )
            rgb = img.convert("RGB")
            rgb_arr = np.asarray(rgb, dtype=np.uint8)
    except ProtocolError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Failed to decode template {clean_id!r}: {exc}",
        ) from exc

    bgr = np.ascontiguousarray(cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR))
    valid_width, valid_height, std = validate_template_bgr(
        bgr, min_std=min_std, max_pixels=max_pixels
    )
    return LoadedTemplate(
        template_id=clean_id,
        path=path if path is not None else Path(f"{clean_id}.png"),
        image_bgr=bgr,
        width=valid_width,
        height=valid_height,
        std=std,
    )


def compute_region_diff(
    baseline_frame: Any,
    current_frame: Any,
    *,
    region: tuple[int, int, int, int] | list[int] | None = None,
    pixel_diff_threshold: int = DEFAULT_PIXEL_DIFF_THRESHOLD,
) -> RegionDiffResult:
    """计算基线帧与当前帧在全屏或指定归一化 ROI 内的像素差异统计。"""
    if not _is_strict_int(pixel_diff_threshold) or pixel_diff_threshold < 0 or pixel_diff_threshold > 254:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"pixel_diff_threshold must be an integer in 0..254, got {pixel_diff_threshold!r}",
        )
    validated_region = (
        validate_region(tuple(region)) if region is not None else None  # type: ignore[arg-type]
    )

    base_bgr = frame_to_bgr_array(baseline_frame)
    curr_bgr = frame_to_bgr_array(current_frame)
    bh, bw = int(base_bgr.shape[0]), int(base_bgr.shape[1])
    ch, cw = int(curr_bgr.shape[0]), int(curr_bgr.shape[1])
    if (bw, bh) != (cw, ch):
        raise VisionResolutionError(
            f"Frame dimensions changed during comparison: baseline={bw}x{bh}, current={cw}x{ch}"
        )

    if validated_region is not None:
        left, top, right, bottom = region_to_pixel_box(validated_region, bw, bh)
        roi_a = base_bgr[top:bottom, left:right]
        roi_b = curr_bgr[top:bottom, left:right]
    else:
        roi_a = base_bgr
        roi_b = curr_bgr

    abs_diff = cv2.absdiff(roi_a, roi_b)
    max_channel_diff = np.max(abs_diff, axis=2)
    total_pixels = int(max_channel_diff.size)
    changed_pixels = int(np.count_nonzero(max_channel_diff > pixel_diff_threshold))
    changed_ratio = changed_pixels / total_pixels if total_pixels > 0 else 0.0
    mean_abs_diff = float(np.mean(abs_diff))
    return RegionDiffResult(
        changed_pixels=changed_pixels,
        total_pixels=total_pixels,
        changed_ratio=changed_ratio,
        mean_abs_diff=mean_abs_diff,
        frame_width=bw,
        frame_height=bh,
        region=validated_region,
    )


def match_template(
    frame: Any,
    template: Any,
    *,
    search_region: tuple[int, int, int, int] | list[int] | None = None,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
    min_template_std: float = MIN_TEMPLATE_STD,
    max_template_pixels: int = DEFAULT_MAX_TEMPLATE_PIXELS,
) -> TemplateMatchResult:
    """在全屏或局部搜索 ROI 中执行归一化相关系数模板匹配与歧义检测。"""
    valid_threshold = _validate_finite_float(
        threshold, "threshold", min_value=0.0, max_value=1.0, min_inclusive=False
    )
    valid_margin = _validate_finite_float(
        ambiguity_margin, "ambiguity_margin", min_value=0.0, max_value=1.0, min_inclusive=True
    )
    validated_region = (
        validate_region(tuple(search_region)) if search_region is not None else None  # type: ignore[arg-type]
    )

    frame_bgr = frame_to_bgr_array(frame)
    tpl_bgr = frame_to_bgr_array(template)
    tpl_w, tpl_h, _ = validate_template_bgr(
        tpl_bgr,
        min_std=min_template_std,
        max_pixels=max_template_pixels,
    )

    frame_h, frame_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if validated_region is not None:
        left, top, right, bottom = region_to_pixel_box(validated_region, frame_w, frame_h)
        roi_bgr = frame_bgr[top:bottom, left:right]
    else:
        left, top, right, bottom = 0, 0, frame_w, frame_h
        roi_bgr = frame_bgr

    roi_h, roi_w = int(roi_bgr.shape[0]), int(roi_bgr.shape[1])
    if tpl_w > roi_w or tpl_h > roi_h:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Template size {tpl_w}x{tpl_h} exceeds search region size {roi_w}x{roi_h}",
        )

    response = cv2.matchTemplate(roi_bgr, tpl_bgr, cv2.TM_CCOEFF_NORMED)
    finite_mask = np.isfinite(response)
    if not np.any(finite_mask):
        return TemplateMatchResult(
            status="not_found",
            score=0.0,
            second_best_score=None,
            center_norm=None,
            center_pixel=None,
            bbox_pixel=None,
            frame_width=frame_w,
            frame_height=frame_h,
            template_width=tpl_w,
            template_height=tpl_h,
        )

    safe_resp = np.where(finite_mask, response, -1.0)
    flat_idx = int(np.argmax(safe_resp))
    iy, ix = np.unravel_index(flat_idx, safe_resp.shape)
    best_score = float(safe_resp[int(iy), int(ix)])

    # 在主峰半模板邻域内执行非极大抑制，获取独立次佳峰值用于歧义检测
    sup_y = max(1, tpl_h // 2)
    sup_x = max(1, tpl_w // 2)
    y0 = max(0, int(iy) - sup_y)
    y1 = min(safe_resp.shape[0], int(iy) + sup_y + 1)
    x0 = max(0, int(ix) - sup_x)
    x1 = min(safe_resp.shape[1], int(ix) + sup_x + 1)

    suppressed_mask = finite_mask.copy()
    suppressed_mask[y0:y1, x0:x1] = False
    second_best: float | None = None
    if np.any(suppressed_mask):
        second_best = float(np.max(safe_resp[suppressed_mask]))

    if best_score < valid_threshold:
        return TemplateMatchResult(
            status="not_found",
            score=best_score,
            second_best_score=second_best,
            center_norm=None,
            center_pixel=None,
            bbox_pixel=None,
            frame_width=frame_w,
            frame_height=frame_h,
            template_width=tpl_w,
            template_height=tpl_h,
        )

    box_left = left + int(ix)
    box_top = top + int(iy)
    box_right = box_left + tpl_w
    box_bottom = box_top + tpl_h
    center_px = box_left + (tpl_w // 2)
    center_py = box_top + (tpl_h // 2)
    center_norm = pixel_to_norm(center_px, center_py, frame_w, frame_h)

    if (
        second_best is not None
        and second_best >= valid_threshold
        and (best_score - second_best) < valid_margin
    ):
        status: MatchStatus = "ambiguous"
    else:
        status = "found"

    return TemplateMatchResult(
        status=status,
        score=best_score,
        second_best_score=second_best,
        center_norm=center_norm,
        center_pixel=(center_px, center_py),
        bbox_pixel=(box_left, box_top, box_right, box_bottom),
        frame_width=frame_w,
        frame_height=frame_h,
        template_width=tpl_w,
        template_height=tpl_h,
    )


class TemplateStore:
    """受控根目录模板存储：防路径穿越、防符号链接逃逸、限制字节数与像素规模。"""

    def __init__(
        self,
        root_dir: Path,
        *,
        max_file_bytes: int = DEFAULT_MAX_TEMPLATE_BYTES,
        max_pixels: int = DEFAULT_MAX_TEMPLATE_PIXELS,
        min_template_std: float = MIN_TEMPLATE_STD,
    ) -> None:
        if not isinstance(root_dir, Path):
            raise ValueError(f"root_dir must be a pathlib.Path, got {root_dir!r}")
        if not _is_strict_int(max_file_bytes) or max_file_bytes <= 0:
            raise ValueError(f"max_file_bytes must be positive int, got {max_file_bytes!r}")
        if not _is_strict_int(max_pixels) or max_pixels <= 0:
            raise ValueError(f"max_pixels must be positive int, got {max_pixels!r}")
        self._root_dir = root_dir
        self._root_resolved = Path(os.path.abspath(root_dir.expanduser())).resolve()
        self._max_file_bytes = max_file_bytes
        self._max_pixels = max_pixels
        self._min_template_std = min_template_std

    @property
    def root_dir(self) -> Path:
        return self._root_resolved

    def _resolve_target(self, template_id: str, *, for_write: bool) -> Path:
        clean_id = validate_template_id(template_id)
        if clean_id.lower().endswith(".png"):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"template_id must not include '.png' suffix: {template_id!r}",
            )
        parts = clean_id.split("/")
        rel_parts = [*parts[:-1], f"{parts[-1]}.png"]

        if self._root_resolved.exists() and self._root_resolved.is_symlink():
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Templates root directory must not be a symlink: {self._root_resolved}",
            )

        cursor = self._root_resolved
        for idx, segment in enumerate(rel_parts):
            cursor = cursor / segment
            if cursor.is_symlink():
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"Symlink escape is not allowed in template path: {clean_id!r}",
                )
            if idx < len(rel_parts) - 1 and cursor.exists() and not cursor.is_dir():
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"Template parent path is not a directory: {clean_id!r}",
                )

        if not for_write:
            resolved = cursor.resolve()
            if not resolved.is_relative_to(self._root_resolved):
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"Template path escapes root directory: {clean_id!r}",
                )
            return resolved

        resolved_parent = cursor.parent.resolve()
        if not resolved_parent.is_relative_to(self._root_resolved):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Template parent escapes root directory: {clean_id!r}",
            )
        return cursor

    def load_template(self, template_id: str) -> LoadedTemplate:
        """从受控根目录读取并校验模板图像，返回 BGR ndarray 与尺寸信息。"""
        clean_id = validate_template_id(template_id)
        target = self._resolve_target(clean_id, for_write=False)
        if not target.exists() or not target.is_file():
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Template {clean_id!r} not found in templates directory",
            )
        stat = target.stat()
        if stat.st_size <= 0 or stat.st_size > self._max_file_bytes:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Template {clean_id!r} file size {stat.st_size} bytes exceeds allowed limit "
                f"(1..{self._max_file_bytes})",
            )

        raw_bytes = target.read_bytes()
        if len(raw_bytes) > self._max_file_bytes:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Template {clean_id!r} exceeds byte limit {self._max_file_bytes}",
            )

        return decode_template_bytes(
            clean_id,
            raw_bytes,
            path=target,
            max_file_bytes=self._max_file_bytes,
            max_pixels=self._max_pixels,
            min_std=self._min_template_std,
        )

    def save_from_frame(
        self,
        template_id: str,
        frame: Any,
        region: tuple[int, int, int, int] | list[int],
        *,
        overwrite: bool = False,
    ) -> SavedTemplateInfo:
        """从原始帧无损裁剪指定区域并原子落盘为受控模板 PNG。"""
        if not isinstance(overwrite, bool):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"overwrite must be a bool, got {overwrite!r}",
            )
        clean_id = validate_template_id(template_id)
        validated_region = validate_region(tuple(region))  # type: ignore[arg-type]
        target = self._resolve_target(clean_id, for_write=True)

        if target.exists() and not overwrite:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Template {clean_id!r} already exists (pass overwrite=True to replace)",
            )

        frame_bgr = frame_to_bgr_array(frame)
        frame_h, frame_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        left, top, right, bottom = region_to_pixel_box(
            validated_region, frame_w, frame_h
        )
        crop_bgr = np.ascontiguousarray(frame_bgr[top:bottom, left:right])
        crop_w, crop_h, std = validate_template_bgr(
            crop_bgr,
            min_std=self._min_template_std,
            max_pixels=self._max_pixels,
        )

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_crop = Image.fromarray(crop_rgb, mode="RGB")
        buf = io.BytesIO()
        pil_crop.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        if len(png_bytes) > self._max_file_bytes:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Encoded template PNG exceeds byte limit {self._max_file_bytes}: {len(png_bytes)}",
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        # 复检父目录未被符号链接替换
        if target.parent.is_symlink() or not target.parent.resolve().is_relative_to(
            self._root_resolved
        ):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Template parent escaped root directory: {clean_id!r}",
            )
        if target.exists() and target.is_symlink():
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Target template file cannot be a symlink: {clean_id!r}",
            )

        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            tmp_path.write_bytes(png_bytes)
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        return SavedTemplateInfo(
            template_id=clean_id,
            path=target,
            width=crop_w,
            height=crop_h,
            frame_width=frame_w,
            frame_height=frame_h,
            region=validated_region,
            std=std,
        )
