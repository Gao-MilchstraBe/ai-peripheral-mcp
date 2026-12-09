"""ScreenCapture 抽象接口与截图数据结构。

详见docs/design-v0.1.md 第 5 节（screenshot 工具与防陈旧帧约束）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ai_peripheral_mcp.protocol import (
    ErrorCode,
    ProtocolError,
    region_to_pixel_box,
    validate_region,
)


def _is_strict_int(value: Any) -> bool:
    """判断是否为严格整数（排除 bool 子类）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def frame_to_bgr_array(frame: Any) -> np.ndarray:
    """将后端返回的原始帧（PIL.Image 或 OpenCV BGR/BGRA/GRAY ndarray）统一转为 uint8 BGR ndarray。"""
    if isinstance(frame, Image.Image):
        width, height = frame.size
        if width <= 0 or height <= 0:
            raise RuntimeError(
                f"Capture backend returned empty PIL image with size={frame.size!r}"
            )
        rgb = frame.convert("RGB") if frame.mode != "RGB" else frame
        rgb_array = np.asarray(rgb, dtype=np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR))

    if isinstance(frame, np.ndarray):
        if frame.size == 0 or frame.ndim not in (2, 3):
            raise RuntimeError(
                f"Capture backend returned invalid ndarray frame with shape={frame.shape!r}"
            )
        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            raise RuntimeError(
                f"Capture backend returned empty ndarray frame with shape={frame.shape!r}"
            )
        if frame.dtype != np.uint8:
            raise RuntimeError(
                f"Capture backend ndarray frame must have dtype uint8, got {frame.dtype!r}"
            )
        contig = np.ascontiguousarray(frame)
        if contig.ndim == 2:
            return np.ascontiguousarray(cv2.cvtColor(contig, cv2.COLOR_GRAY2BGR))
        if contig.shape[2] == 3:
            return contig.copy()
        if contig.shape[2] == 4:
            return np.ascontiguousarray(cv2.cvtColor(contig, cv2.COLOR_BGRA2BGR))
        raise RuntimeError(
            f"Unsupported ndarray channel count in capture frame: {contig.shape[2]}"
        )

    raise RuntimeError(
        f"Capture backend returned unsupported frame type: {type(frame).__name__}"
    )


def _frame_to_rgb_image(frame: Any) -> Image.Image:
    """将后端返回的原始帧（PIL.Image 或 OpenCV BGR/BGRA/GRAY ndarray）统一转为 RGB PIL.Image。"""
    if isinstance(frame, Image.Image):
        width, height = frame.size
        if width <= 0 or height <= 0:
            raise RuntimeError(
                f"Capture backend returned empty PIL image with size={frame.size!r}"
            )
        return frame.convert("RGB") if frame.mode != "RGB" else frame.copy()

    bgr_array = frame_to_bgr_array(frame)
    rgb_array = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_array, mode="RGB")


@dataclass(frozen=True)
class CapturedFrame:
    """原始采集帧及其会话/抓帧新鲜度元数据。"""

    frame: Any
    session_gen: int
    grab_seq: int
    captured_monotonic: float


@dataclass(frozen=True)
class CapturedImage:
    """编码后的截图结果（供 MCP ImageContent 封装）。"""

    data: bytes
    mime_type: str  # 全屏默认 "image/jpeg"；region 裁剪默认 "image/png"
    width: int
    height: int
    source_width: int
    source_height: int
    region: tuple[int, int, int, int] | None
    timestamp_iso: str


@dataclass(frozen=True)
class CaptureStatus:
    """采集驱动健康状态（供 device_status 工具查询）。"""

    ready: bool
    backend: str
    frame_width: int | None = None
    frame_height: int | None = None
    detail: str = ""


class ScreenCapture(ABC):
    """视频采集抽象接口。"""

    @abstractmethod
    def start(self) -> None:
        """打开采集源并启动后台抓帧（如适用）。"""

    @abstractmethod
    def close(self) -> None:
        """释放采集源与后台线程。"""

    @abstractmethod
    def status(self) -> CaptureStatus:
        """返回当前采集状态与最近原帧分辨率。"""

    @abstractmethod
    def get_latest_frame(self) -> Any:
        """获取当前最新一帧原始图像（如 BGR ndarray 或 PIL.Image）。"""

    def get_latest_frame_meta(self) -> CapturedFrame:
        """获取当前最新一帧及会话代次/抓帧序号/单调时间戳（子类应重写以提供真实 grab_seq）。"""
        return CapturedFrame(
            frame=self.get_latest_frame(),
            session_gen=0,
            grab_seq=0,
            captured_monotonic=time.monotonic(),
        )

    def capture_screenshot(
        self,
        region: tuple[int, int, int, int] | None = None,
        *,
        full_width: int = 1920,
        jpeg_quality: int = 80,
        jpeg_subsampling: int = 2,
    ) -> CapturedImage:
        """按第 5 节约定导出截图。

        - ``region`` 为 ``None`` 时：从当前实际输出的未缩放原帧按等比只缩小不放大导出，输出宽为
          ``min(full_width, 原帧宽)``（默认上限 1920px，``PERIPHERAL_FULL_SCREENSHOT_WIDTH`` 只控制上限；
          原帧宽不超过上限时保持原尺寸直出、不重采样），编码为 JPEG（默认质量 80、色度采样 ``jpeg_subsampling=2`` 即 4:2:0，可选 ``0`` 即 4:4:4）；
        - ``region`` 不为 ``None`` 时：校验 ``0..1000`` 归一化边界 ``(x1, y1, x2, y2)`` 后，直接按当前
          未缩放原帧像素范围做无损裁剪并编码为 PNG（不假定原帧必为 1080p）。
        """
        validated_region: tuple[int, int, int, int] | None = None
        if region is not None:
            validated_region = validate_region(region)

        if not _is_strict_int(full_width) or full_width <= 0:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"full_width must be a positive integer, got {full_width!r}",
            )
        if not _is_strict_int(jpeg_quality) or jpeg_quality < 1 or jpeg_quality > 100:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"jpeg_quality must be an integer in 1..100, got {jpeg_quality!r}",
            )
        if not _is_strict_int(jpeg_subsampling) or jpeg_subsampling not in (0, 2):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"jpeg_subsampling must be 0 or 2, got {jpeg_subsampling!r}",
            )

        rgb_frame = _frame_to_rgb_image(self.get_latest_frame())
        source_width, source_height = rgb_frame.size
        timestamp_iso = datetime.now(timezone.utc).isoformat()

        buffer = io.BytesIO()
        if validated_region is None:
            out_width = min(full_width, source_width)
            if out_width == source_width:
                out_image = rgb_frame
            else:
                out_height = max(1, round(source_height * (out_width / source_width)))
                out_image = rgb_frame.resize(
                    (out_width, out_height),
                    resample=Image.Resampling.LANCZOS,
                )
            out_image.save(
                buffer,
                format="JPEG",
                quality=jpeg_quality,
                subsampling=jpeg_subsampling,
            )
            out_width, out_height = out_image.size
            return CapturedImage(
                data=buffer.getvalue(),
                mime_type="image/jpeg",
                width=out_width,
                height=out_height,
                source_width=source_width,
                source_height=source_height,
                region=None,
                timestamp_iso=timestamp_iso,
            )

        left, top, right, bottom = region_to_pixel_box(
            validated_region, source_width, source_height
        )

        cropped = rgb_frame.crop((left, top, right, bottom))
        cropped.save(buffer, format="PNG")
        crop_width, crop_height = cropped.size
        return CapturedImage(
            data=buffer.getvalue(),
            mime_type="image/png",
            width=crop_width,
            height=crop_height,
            source_width=source_width,
            source_height=source_height,
            region=validated_region,
            timestamp_iso=timestamp_iso,
        )
