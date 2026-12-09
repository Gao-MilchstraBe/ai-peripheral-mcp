"""无硬件联调 Mock 采集驱动。

详见docs/design-v0.1.md 第 5、6 节：
- 加载指定测试底图（不假定必为 1080p）或默认生成 1920×1080 合成桌面测试图；
- 与 MockTransport 联动，在下一帧截图上绘制点击红点、准星、拖拽轨迹与动作序号。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from ai_peripheral_mcp.protocol import (
    HID_ABS_COORD_MAX,
    HID_ABS_COORD_MIN,
    ErrorCode,
    ProtocolError,
    hid_to_pixel as protocol_hid_to_pixel,
    norm_to_pixel,
)

from .base import CapturedFrame, CaptureStatus, ScreenCapture

DEFAULT_MOCK_SIZE: tuple[int, int] = (1920, 1080)
VALID_POINTER_ACTIONS: frozenset[str] = frozenset(
    {"move", "click", "mouse_down", "mouse_up"}
)
VALID_MOUSE_BUTTONS: frozenset[str] = frozenset({"left", "right", "middle"})

# 标注配色：底图统一使用冷色调（R <= 215），确保纯红准星/红点/轨迹像素可被精确检出
MARKER_RED: tuple[int, int, int] = (255, 0, 0)
TRAJECTORY_RED: tuple[int, int, int] = (255, 48, 48)
RING_LIGHT: tuple[int, int, int] = (240, 248, 255)
BADGE_BG: tuple[int, int, int] = (18, 24, 38)
BADGE_TEXT: tuple[int, int, int] = (240, 248, 255)
BADGE_BORDER: tuple[int, int, int] = (255, 64, 64)


def _is_strict_int(value: Any) -> bool:
    """判断是否为严格整数（排除 bool 子类）。"""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class PointerAnnotation:
    """单次指针动作可视化记录。"""

    seq: int
    action: str
    hid_x: int
    hid_y: int
    button: str | None = None
    dragging: bool = False
    drag_from_hid: tuple[int, int] | None = None


def _build_synthetic_desktop(width: int, height: int) -> Image.Image:
    """生成含归一化坐标网格、模拟窗口、小字与工具栏图标的冷色调合成桌面图。"""
    img = Image.new("RGB", (width, height), color=(28, 36, 52))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # 1. 绘制 0..1000 归一化坐标 10% 步进网格线（复用协议层统一像素映射）
    for step in range(1, 10):
        gx, gy = norm_to_pixel(step * 100, step * 100, width, height)
        line_color = (56, 72, 98) if step == 5 else (40, 52, 72)
        draw.line([(gx, 0), (gx, height - 1)], fill=line_color, width=1)
        draw.line([(0, gy), (width - 1, gy)], fill=line_color, width=1)
        if width >= 320 and height >= 200:
            draw.text(
                (min(width - 40, gx + 4), 4),
                f"x={step * 100}",
                fill=(120, 148, 184),
                font=font,
            )
            draw.text(
                (4, min(height - 16, gy + 2)),
                f"y={step * 100}",
                fill=(120, 148, 184),
                font=font,
            )

    # 2. 在画面中上部绘制模拟应用窗口、密集工具栏小图标与终端小字（仅当尺寸足够时）
    if width >= 240 and height >= 160:
        win_x1 = round(width * 0.12)
        win_y1 = round(height * 0.14)
        win_x2 = round(width * 0.68)
        win_y2 = round(height * 0.66)
        title_h = max(18, min(32, round(height * 0.03)))

        draw.rectangle(
            [win_x1, win_y1, win_x2, win_y2],
            fill=(210, 218, 230),
            outline=(88, 110, 142),
            width=2,
        )
        draw.rectangle(
            [win_x1, win_y1, win_x2, min(win_y2, win_y1 + title_h)],
            fill=(46, 68, 102),
        )
        draw.text(
            (win_x1 + 10, win_y1 + 4),
            f"AI Peripheral Mock Desktop ({width}x{height})",
            fill=(210, 226, 245),
            font=font,
        )

        # 密集小图标方块（模拟标签栏/工具栏按钮）
        icon_y = min(win_y2 - 14, win_y1 + title_h + 8)
        for idx in range(6):
            ix = win_x1 + 12 + idx * 24
            if ix + 16 < win_x2:
                draw.rectangle(
                    [ix, icon_y, ix + 14, icon_y + 12],
                    fill=(64, 118, 178),
                    outline=(38, 64, 96),
                )

        # 终端风格小字区域
        term_top = min(win_y2 - 8, icon_y + 22)
        if term_top + 24 < win_y2:
            draw.rectangle(
                [win_x1 + 10, term_top, win_x2 - 10, win_y2 - 10],
                fill=(22, 30, 42),
                outline=(68, 86, 112),
            )
            draw.text(
                (win_x1 + 18, term_top + 6),
                "$ status --mode=mock --coord=0..1000 ready",
                fill=(110, 210, 175),
                font=font,
            )

    return img


class MockCapture(ScreenCapture):
    """Mock 画面采集驱动，用于无硬件阶段完整闭环验证。"""

    def __init__(
        self,
        image_path: Path | None = None,
        *,
        default_size: tuple[int, int] = DEFAULT_MOCK_SIZE,
    ) -> None:
        if image_path is not None and not isinstance(image_path, Path):
            raise ValueError(
                f"image_path must be a pathlib.Path or None, got {image_path!r}"
            )
        if (
            not isinstance(default_size, tuple)
            or len(default_size) != 2
            or not _is_strict_int(default_size[0])
            or not _is_strict_int(default_size[1])
            or default_size[0] <= 0
            or default_size[1] <= 0
        ):
            raise ValueError(
                f"default_size must be a (width, height) tuple of positive integers, "
                f"got {default_size!r}"
            )

        self._image_path = image_path
        self._default_size = default_size
        self._lock = threading.Lock()
        self._base_image: Image.Image | None = None
        self._started = False
        self._closed = False
        self._annotations: list[PointerAnnotation] = []
        self._pressed_buttons: set[str] = set()
        self._last_hid_pos: tuple[int, int] | None = None
        self._session_gen = 0
        self._grab_seq = 0

    @staticmethod
    def hid_to_pixel(
        hid_x: int,
        hid_y: int,
        width: int,
        height: int,
    ) -> tuple[int, int]:
        """将 0..32767 HID 绝对坐标映射到当前底图 (0..width-1, 0..height-1) 像素坐标。"""
        return protocol_hid_to_pixel(hid_x, hid_y, width, height)

    @property
    def annotations(self) -> tuple[PointerAnnotation, ...]:
        """返回已记录指针动作的只读快照。"""
        with self._lock:
            return tuple(self._annotations)

    def start(self) -> None:
        """加载指定底图或生成默认合成测试图，并重置本轮标注状态。"""
        if self._image_path is not None:
            if not self._image_path.exists() or not self._image_path.is_file():
                raise FileNotFoundError(
                    f"Mock background image does not exist or is not a file: "
                    f"{self._image_path}"
                )
            try:
                with Image.open(self._image_path) as loaded:
                    base_img = loaded.convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise ValueError(
                    f"Failed to decode mock background image {self._image_path}: {exc}"
                ) from exc
            if base_img.width <= 0 or base_img.height <= 0:
                raise ValueError(
                    f"Mock background image has invalid dimensions: {base_img.size!r}"
                )
        else:
            base_img = _build_synthetic_desktop(*self._default_size)

        with self._lock:
            self._base_image = base_img
            self._started = True
            self._closed = False
            self._annotations.clear()
            self._pressed_buttons.clear()
            self._last_hid_pos = None
            self._session_gen += 1
            self._grab_seq = 1

    def close(self) -> None:
        """清理底图与标注内存资源。"""
        with self._lock:
            self._started = False
            self._closed = True
            self._base_image = None
            self._annotations.clear()
            self._pressed_buttons.clear()
            self._last_hid_pos = None
            self._session_gen += 1
            self._grab_seq = 1

    def status(self) -> CaptureStatus:
        """返回 Mock 采集状态与当前底图实际分辨率。"""
        with self._lock:
            if not self._started or self._base_image is None:
                detail = "closed" if self._closed else "not started"
                return CaptureStatus(
                    ready=False,
                    backend="mock",
                    frame_width=None,
                    frame_height=None,
                    detail=detail,
                )
            width, height = self._base_image.size
            source_desc = (
                f"file:{self._image_path}"
                if self._image_path is not None
                else f"synthetic:{width}x{height}"
            )
            return CaptureStatus(
                ready=True,
                backend="mock",
                frame_width=width,
                frame_height=height,
                detail=f"{source_desc}, annotations={len(self._annotations)}",
            )

    def reset_press_state(self) -> None:
        """清除模拟鼠标按下状态（供 release_all 或断开连接调用，保留已有历史标注）。"""
        with self._lock:
            self._pressed_buttons.clear()
            self._grab_seq += 1

    def record_pointer_action(
        self,
        action: str,
        hid_x: int,
        hid_y: int,
        *,
        button: str | None = None,
    ) -> None:
        """供 MockTransport 回调，记录 0..32767 指针落点与拖拽轨迹用于可视化联调。"""
        if not isinstance(action, str) or action not in VALID_POINTER_ACTIONS:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Unsupported pointer action {action!r}, expected one of "
                f"{sorted(VALID_POINTER_ACTIONS)}",
            )
        if (
            not _is_strict_int(hid_x)
            or not _is_strict_int(hid_y)
            or hid_x < HID_ABS_COORD_MIN
            or hid_x > HID_ABS_COORD_MAX
            or hid_y < HID_ABS_COORD_MIN
            or hid_y > HID_ABS_COORD_MAX
        ):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"HID coordinates out of range ({HID_ABS_COORD_MIN}..{HID_ABS_COORD_MAX}): "
                f"({hid_x!r}, {hid_y!r})",
            )
        if button is not None and (
            not isinstance(button, str) or button not in VALID_MOUSE_BUTTONS
        ):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Invalid mouse button {button!r}, expected one of "
                f"{sorted(VALID_MOUSE_BUTTONS)}",
            )

        with self._lock:
            seq = len(self._annotations) + 1
            dragging = False
            drag_from_hid: tuple[int, int] | None = None
            resolved_btn = button

            if action == "mouse_down":
                resolved_btn = button or "left"
                self._pressed_buttons.add(resolved_btn)
                dragging = True
            elif action == "move":
                if self._pressed_buttons:
                    dragging = True
                    drag_from_hid = self._last_hid_pos
            elif action == "mouse_up":
                resolved_btn = button or "left"
                if self._pressed_buttons:
                    dragging = True
                    drag_from_hid = self._last_hid_pos
                self._pressed_buttons.discard(resolved_btn)
            elif action == "click":
                resolved_btn = button or "left"

            self._annotations.append(
                PointerAnnotation(
                    seq=seq,
                    action=action,
                    hid_x=hid_x,
                    hid_y=hid_y,
                    button=resolved_btn,
                    dragging=dragging,
                    drag_from_hid=drag_from_hid,
                )
            )
            self._last_hid_pos = (hid_x, hid_y)
            self._grab_seq += 1

    def get_latest_frame(self) -> Image.Image:
        """在底图副本上渲染已记录的拖拽轨迹、准星、红点与序号并返回。"""
        return self.get_latest_frame_meta().frame

    def get_latest_frame_meta(self) -> CapturedFrame:
        """渲染当前 Mock 画面并附带会话代次、帧序号与单调时间戳。"""
        with self._lock:
            if not self._started or self._base_image is None:
                raise RuntimeError("MockCapture is not started; call start() first")
            canvas = self._base_image.copy()
            annotations = list(self._annotations)
            session_gen = self._session_gen
            grab_seq = self._grab_seq

        if not annotations:
            return CapturedFrame(
                frame=canvas,
                session_gen=session_gen,
                grab_seq=grab_seq,
                captured_monotonic=time.monotonic(),
            )

        width, height = canvas.size
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        # 1. 先绘制所有拖拽轨迹线段
        for ann in annotations:
            if ann.drag_from_hid is not None:
                x0, y0 = self.hid_to_pixel(
                    ann.drag_from_hid[0], ann.drag_from_hid[1], width, height
                )
                x1, y1 = self.hid_to_pixel(ann.hid_x, ann.hid_y, width, height)
                draw.line([(x0, y0), (x1, y1)], fill=TRAJECTORY_RED, width=3)

        # 2. 绘制每次动作的准星、红点与轮廓
        for ann in annotations:
            px, py = self.hid_to_pixel(ann.hid_x, ann.hid_y, width, height)
            is_drag_waypoint = ann.action == "move" and ann.dragging
            arm = 6 if is_drag_waypoint else 12
            dot_r = 2 if is_drag_waypoint else 4

            if not is_drag_waypoint and width >= 16 and height >= 16:
                ring_r = 7
                rx1 = max(0, px - ring_r)
                ry1 = max(0, py - ring_r)
                rx2 = min(width - 1, px + ring_r)
                ry2 = min(height - 1, py + ring_r)
                if ann.action == "mouse_down":
                    draw.rectangle([rx1, ry1, rx2, ry2], outline=RING_LIGHT, width=1)
                else:
                    draw.ellipse([rx1, ry1, rx2, ry2], outline=RING_LIGHT, width=1)

            draw.line(
                [(max(0, px - arm), py), (min(width - 1, px + arm), py)],
                fill=MARKER_RED,
                width=1,
            )
            draw.line(
                [(px, max(0, py - arm)), (px, min(height - 1, py + arm))],
                fill=MARKER_RED,
                width=1,
            )
            draw.ellipse(
                [
                    max(0, px - dot_r),
                    max(0, py - dot_r),
                    min(width - 1, px + dot_r),
                    min(height - 1, py + dot_r),
                ],
                fill=MARKER_RED,
            )

        # 3. 绘制不遮挡落点中心的动作序号标签 (#1, #2, ...)；同坐标多次动作纵向错开防重叠
        if width >= 36 and height >= 24:
            bucket_counts: dict[tuple[int, int], int] = {}
            for ann in annotations:
                px, py = self.hid_to_pixel(ann.hid_x, ann.hid_y, width, height)
                bucket = (px // 12, py // 12)
                stack_idx = bucket_counts.get(bucket, 0)
                bucket_counts[bucket] = stack_idx + 1

                label = f"#{ann.seq}"
                bbox = draw.textbbox((0, 0), label, font=font)
                text_w = max(8, bbox[2] - bbox[0])
                text_h = max(8, bbox[3] - bbox[1])
                box_w = text_w + 6
                box_h = text_h + 4

                bx = px + 8 if px + 8 + box_w < width else max(0, px - 8 - box_w)
                base_by = (
                    py - 6 - box_h
                    if py - 6 - box_h >= 0
                    else min(height - box_h, py + 8)
                )
                shift = stack_idx * (box_h + 2)
                if base_by + shift + box_h <= height:
                    by = base_by + shift
                else:
                    by = max(0, base_by - shift)

                draw.rectangle(
                    [bx, by, min(width - 1, bx + box_w), min(height - 1, by + box_h)],
                    fill=BADGE_BG,
                    outline=BADGE_BORDER,
                    width=1,
                )
                draw.text((bx + 3, by + 2), label, fill=BADGE_TEXT, font=font)

        # 4. 确保每个落点中心像素严格为纯红 MARKER_RED
        for ann in annotations:
            px, py = self.hid_to_pixel(ann.hid_x, ann.hid_y, width, height)
            canvas.putpixel((px, py), MARKER_RED)

        return CapturedFrame(
            frame=canvas,
            session_gen=session_gen,
            grab_seq=grab_seq,
            captured_monotonic=time.monotonic(),
        )
