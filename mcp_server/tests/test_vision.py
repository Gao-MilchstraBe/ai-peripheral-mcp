"""vision 模块单元测试：坐标互转、帧差、OpenCV 模板匹配守卫与受控模板存储。"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from ai_peripheral_mcp.capture.base import frame_to_bgr_array
from ai_peripheral_mcp.protocol import ErrorCode, ProtocolError, norm_to_pixel
from ai_peripheral_mcp.vision import (
    TemplateStore,
    VisionResolutionError,
    compute_region_diff,
    decode_template_bytes,
    encode_template_png,
    match_template,
    pixel_to_norm,
    validate_template_id,
)


def _make_textured_canvas(width: int = 320, height: int = 240) -> np.ndarray:
    """构造带多色非重复纹理底图（避免局部匹配与真实像素混淆）。"""
    ys, xs = np.mgrid[0:height, 0:width]
    b = ((xs * 3 + ys * 5) % 180 + 20).astype(np.uint8)
    g = ((xs * 7 + ys * 2) % 180 + 20).astype(np.uint8)
    r = ((xs * 5 + ys * 11) % 180 + 20).astype(np.uint8)
    return np.stack([b, g, r], axis=2)


def _make_distinct_button(w: int = 36, h: int = 24) -> np.ndarray:
    """构造带明显边缘与内部十字特征的唯一按钮图案。"""
    btn = np.zeros((h, w, 3), dtype=np.uint8)
    btn[:, :] = (40, 90, 200)
    cv2.rectangle(btn, (1, 1), (w - 2, h - 2), (240, 240, 240), 2)
    cv2.line(btn, (4, 4), (w - 5, h - 5), (20, 230, 80), 2)
    cv2.circle(btn, (w // 2, h // 2), 5, (255, 210, 30), -1)
    return btn


def test_pixel_to_norm_roundtrip_and_frame_normalization() -> None:
    for w, h in ((1920, 1080), (3840, 2160), (1280, 720)):
        for nx, ny in ((0, 0), (500, 500), (1000, 1000), (250, 750)):
            px, py = norm_to_pixel(nx, ny, w, h)
            rx, ry = pixel_to_norm(px, py, w, h)
            assert abs(rx - nx) <= 1
            assert abs(ry - ny) <= 1

    assert pixel_to_norm(0, 0, 1, 1) == (0, 0)

    # PIL RGB / RGBA 与 ndarray BGR / BGRA / GRAY 均可统一为 uint8 BGR
    pil_rgba = Image.new("RGBA", (20, 10), (10, 20, 30, 255))
    arr_from_pil = frame_to_bgr_array(pil_rgba)
    assert arr_from_pil.shape == (10, 20, 3)
    assert tuple(arr_from_pil[0, 0]) == (30, 20, 10)

    gray = np.full((10, 20), 77, dtype=np.uint8)
    arr_from_gray = frame_to_bgr_array(gray)
    assert arr_from_gray.shape == (10, 20, 3)
    assert tuple(arr_from_gray[0, 0]) == (77, 77, 77)

    bgra = np.full((10, 20, 4), 120, dtype=np.uint8)
    assert frame_to_bgr_array(bgra).shape == (10, 20, 3)


def test_compute_region_diff_noise_threshold_and_resolution_guard() -> None:
    base = _make_textured_canvas(200, 100)
    slightly_noisy = base.copy()
    slightly_noisy[10:20, 10:20] = np.clip(
        slightly_noisy[10:20, 10:20].astype(np.int16) + 5, 0, 255
    ).astype(np.uint8)

    diff_noise = compute_region_diff(
        base, slightly_noisy, region=[0, 0, 500, 500], pixel_diff_threshold=12
    )
    assert diff_noise.changed_pixels == 0
    assert diff_noise.changed_ratio == 0.0

    # 在右下角画一个大块变动，左半区域仍无变化，右半区域显著变化
    changed = base.copy()
    changed[60:95, 130:190] = (255, 255, 255)
    diff_left = compute_region_diff(base, changed, region=[0, 0, 450, 1000])
    diff_right = compute_region_diff(base, changed, region=[600, 500, 1000, 1000])
    assert diff_left.changed_ratio == 0.0
    assert diff_right.changed_ratio > 0.2

    with pytest.raises(VisionResolutionError):
        compute_region_diff(base, _make_textured_canvas(320, 240))


def test_match_template_found_not_found_ambiguous_and_guards() -> None:
    canvas = _make_textured_canvas(400, 300)
    btn = _make_distinct_button(40, 28)
    # 放置在 (200, 140)
    canvas[140:168, 200:240] = btn

    res = match_template(canvas, btn, threshold=0.9)
    assert res.status == "found"
    assert res.score > 0.99
    assert res.center_pixel == (220, 154)
    assert res.bbox_pixel == (200, 140, 240, 168)
    assert res.center_norm == pixel_to_norm(220, 154, 400, 300)

    # 局部 search_region 外不命中、局部 search_region 内精确命中
    miss_roi = match_template(canvas, btn, search_region=[0, 0, 400, 400], threshold=0.9)
    assert miss_roi.status == "not_found"

    hit_roi = match_template(canvas, btn, search_region=[450, 400, 700, 700], threshold=0.9)
    assert hit_roi.status == "found"
    assert hit_roi.center_pixel == (220, 154)

    # 放入第二个相同按钮 -> 必须判定为 ambiguous，而不是静默挑一个点
    dup_canvas = canvas.copy()
    dup_canvas[20:48, 30:70] = btn
    amb = match_template(dup_canvas, btn, threshold=0.9, ambiguity_margin=0.05)
    assert amb.status == "ambiguous"
    assert amb.second_best_score is not None and amb.second_best_score > 0.99

    # 纯色常量模板在 TM_CCOEFF_NORMED 下会产生全 1.0 误命中 -> 必须被方差守卫拦截
    solid_tpl = np.full((24, 24, 3), 128, dtype=np.uint8)
    with pytest.raises(ProtocolError) as exc_info:
        match_template(canvas, solid_tpl)
    assert exc_info.value.code == ErrorCode.INVALID_ARG

    # 超出搜索区域的模板 -> 必须提前被 INVALID_ARG 拦截
    with pytest.raises(ProtocolError) as exc_oversize:
        match_template(canvas, btn, search_region=[0, 0, 50, 50])
    assert exc_oversize.value.code == ErrorCode.INVALID_ARG


def test_template_store_security_and_limits(tmp_path: Path) -> None:
    store = TemplateStore(tmp_path, max_file_bytes=4096, max_pixels=10000)

    for bad_id in (
        "",
        " btn",
        "../secret",
        "a/../b",
        "/abs/path",
        r"win\path",
        "C:drive",
        ".hidden",
        "a/b/c/d/e",
        "btn.png",
        "bad\x00id",
    ):
        with pytest.raises(ProtocolError):
            validate_template_id(bad_id) if not bad_id.endswith(".png") else store.load_template(bad_id)

    canvas = _make_textured_canvas(200, 150)
    btn = _make_distinct_button(40, 30)
    canvas[30:60, 40:80] = btn

    # 保存有效模板（含子目录）
    saved = store.save_from_frame("app/login_btn", canvas, [200, 200, 400, 400])
    assert saved.template_id == "app/login_btn"
    assert saved.path.is_file()

    # 未传 overwrite=True 禁止覆盖
    with pytest.raises(ProtocolError):
        store.save_from_frame("app/login_btn", canvas, [200, 200, 400, 400])
    store.save_from_frame("app/login_btn", canvas, [200, 200, 400, 400], overwrite=True)

    loaded = store.load_template("app/login_btn")
    assert loaded.width == saved.width and loaded.height == saved.height

    # 纯色区域禁止存为模板
    solid_canvas = np.full((120, 120, 3), 50, dtype=np.uint8)
    with pytest.raises(ProtocolError):
        store.save_from_frame("solid", solid_canvas, [100, 100, 400, 400])

    # 拦截符号链接逃逸
    outside_file = tmp_path.parent / "outside.png"
    Image.fromarray(btn[:, :, ::-1]).save(outside_file)
    symlink_target = tmp_path / "escape.png"
    os.symlink(outside_file, symlink_target)
    with pytest.raises(ProtocolError):
        store.load_template("escape")

    # 拦截超大像素图（未解码前拦截）
    huge_path = tmp_path / "huge.png"
    Image.new("RGB", (200, 200), (10, 20, 30)).save(huge_path)
    with pytest.raises(ProtocolError):
        store.load_template("huge")


def test_encode_decode_template_bytes_roundtrip_and_guards() -> None:
    button = _make_distinct_button()
    png_bytes, width, height, std = encode_template_png(button)
    assert png_bytes.startswith(b"\x89PNG")
    assert (width, height) == (36, 24)
    assert std > 0.0

    loaded = decode_template_bytes("anchor_1", png_bytes)
    assert loaded.template_id == "anchor_1"
    assert loaded.width == width and loaded.height == height
    assert loaded.image_bgr.shape == (24, 36, 3)

    for bad_bytes in (b"", b"not a png"):
        with pytest.raises(ProtocolError):
            decode_template_bytes("anchor_1", bad_bytes)
    with pytest.raises(ProtocolError):
        decode_template_bytes("anchor_1", png_bytes, max_file_bytes=len(png_bytes) - 1)
    with pytest.raises(ProtocolError):
        decode_template_bytes("../escape", png_bytes)
    with pytest.raises(ProtocolError):
        encode_template_png(np.full((24, 36, 3), 7, dtype=np.uint8))
    with pytest.raises(ProtocolError):
        encode_template_png(button, max_file_bytes=16)
