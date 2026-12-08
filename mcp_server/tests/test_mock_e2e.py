"""Mock 采集 + Mock 传输 + 截图编码端到端闭环与失败路径测试。"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any

from fastmcp import Client
from fastmcp.exceptions import ToolError
import mcp.types as mcp_types
import numpy as np
from PIL import Image, JpegImagePlugin
import pytest

from ai_peripheral_mcp.capture.base import CaptureStatus, ScreenCapture
from ai_peripheral_mcp.capture.mock_cap import MARKER_RED, MockCapture
from ai_peripheral_mcp.config import Settings
from ai_peripheral_mcp.protocol import (
    HID_ABS_COORD_MAX,
    MAX_JSONL_BYTES,
    ErrorCode,
    ProtocolError,
    TransportError,
    norm_to_hid,
    norm_to_pixel,
    region_to_pixel_box,
)
from ai_peripheral_mcp.server import create_server
from ai_peripheral_mcp.transport.mock_tx import MockTransport


def _is_red_marker_pixel(rgb: tuple[int, int, int]) -> bool:
    """判断像素是否属于红点/准星/拖拽轨迹的亮红色标注。"""
    r, g, b = rgb
    return r >= 235 and g <= 70 and b <= 70


def _decode_mcp_image(content_blocks: list[Any]) -> tuple[Image.Image, mcp_types.ImageContent, mcp_types.TextContent]:
    """从 screenshot 工具返回的 MCP 内容块中提取解码后的 PIL.Image、ImageContent 与说明文本。"""
    assert len(content_blocks) == 2
    img_block = content_blocks[0]
    txt_block = content_blocks[1]
    assert isinstance(img_block, mcp_types.ImageContent)
    assert isinstance(txt_block, mcp_types.TextContent)
    raw_bytes = base64.b64decode(img_block.data)
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        decoded = opened.convert("RGB")
    return decoded, img_block, txt_block


def _get_jpeg_subsampling(raw_bytes: bytes) -> int:
    """在 convert('RGB') 之前直接从原始 JPEG 字节读取色度采样头（2=4:2:0，0=4:4:4）。"""
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        assert opened.format == "JPEG"
        return JpegImagePlugin.get_sampling(opened)


def test_mock_visual_click_and_region_crop_loop(tmp_path: Path) -> None:
    """验证 device_status -> screenshot -> mouse_click/mouse_drag -> screenshot(region=...) 无硬件闭环。"""
    cap = MockCapture()
    cap.start()
    tx = MockTransport(cap)
    tx.connect()
    server = create_server(
        Settings(mode="mock", log_file=tmp_path / "e2e_loop.log"),
        capture=cap,
        transport=tx,
    )

    async def _run_loop() -> None:
        async with Client(server) as client:
            # 启动期生命周期自动尽最大努力下发首条 release_all
            assert tx.sent_frames[0] == {"id": 1, "cmd": "release_all"}

            # 1. device_status：检查采集卡、Mock 串口与模拟固件状态（内部触发一次 ping）
            status_res = await client.call_tool("device_status", {})
            status_data = json.loads(status_res.content[0].text)
            assert status_data["mode"] == "mock"
            assert status_data["ready"] is True
            assert status_data["capture"]["ready"] is True
            assert status_data["capture"]["backend"] == "mock"
            assert status_data["capture"]["frame_width"] == 1920
            assert status_data["capture"]["frame_height"] == 1080
            assert status_data["transport"]["connected"] is True
            assert status_data["transport"]["usb_mounted"] is True
            assert status_data["transport"]["fw_version"] == "0.1.0"
            assert tx.sent_frames[1] == {"id": 2, "cmd": "ping"}

            # 2. 全屏 screenshot：默认宽 1920（1920x1080 原帧直出 JPEG），初始画面无红色标注像素
            full_res = await client.call_tool("screenshot", {})
            full_img, full_img_block, full_txt_block = _decode_mcp_image(full_res.content)
            assert full_img_block.mime_type == "image/jpeg"
            assert full_img.size == (1920, 1080)
            assert "mode=full_screen" in full_txt_block.text
            assert "source=1920x1080" in full_txt_block.text
            assert "output=1920x1080" in full_txt_block.text
            assert "0..1000" in full_txt_block.text

            # 动作前先取点击目标局部原图，确认尚无红色标记
            pre_click_res = await client.call_tool(
                "screenshot", {"region": [200, 350, 300, 450]}
            )
            pre_click_img, pre_block, _ = _decode_mcp_image(pre_click_res.content)
            assert pre_block.mime_type == "image/png"
            c_left, c_top, c_right, c_bottom = region_to_pixel_box(
                (200, 350, 300, 450), 1920, 1080
            )
            assert pre_click_img.size == (c_right - c_left, c_bottom - c_top)
            click_hid = norm_to_hid(250, 400)
            click_px, click_py = norm_to_pixel(250, 400, 1920, 1080)
            local_click_x = click_px - c_left
            local_click_y = click_py - c_top
            assert not _is_red_marker_pixel(
                pre_click_img.getpixel((local_click_x, local_click_y))
            )

            # 3. mouse_click(250, 400) 与 mouse_drag(500, 750 -> 700, 750)
            click_res = await client.call_tool(
                "mouse_click", {"x": 250, "y": 400, "button": "left", "clicks": 1}
            )
            click_payload = json.loads(click_res.content[0].text)
            assert click_payload["ok"] is True
            assert (click_payload["hid_x"], click_payload["hid_y"]) == click_hid

            drag_res = await client.call_tool(
                "mouse_drag",
                {"x1": 500, "y1": 750, "x2": 700, "y2": 750, "button": "left"},
            )
            drag_payload = json.loads(drag_res.content[0].text)
            assert drag_payload["ok"] is True
            assert drag_payload["steps"] >= 3

            # 核对串口协议帧拆分顺序：release_all(startup) -> ping -> click -> move(start) -> mouse_down -> N*move -> mouse_up
            cmds = [frame["cmd"] for frame in tx.sent_frames]
            assert cmds[0] == "release_all"
            assert cmds[1] == "ping"
            assert cmds[2] == "click"
            assert cmds[3] == "move"
            assert cmds[4] == "mouse_down"
            assert cmds[-1] == "mouse_up"
            assert all(c == "move" for c in cmds[5:-1])
            assert [frame["id"] for frame in tx.sent_frames] == list(
                range(1, len(tx.sent_frames) + 1)
            )
            assert all(
                raw.endswith(b"\n") and len(raw) <= MAX_JSONL_BYTES
                for raw in tx.raw_frames
            )

            # 4. 带 region 的无损 PNG 裁剪验证：检查点击准星/红点落点与水平拖拽红色轨迹
            post_click_res = await client.call_tool(
                "screenshot", {"region": [200, 350, 300, 450]}
            )
            post_click_img, post_click_block, post_click_txt = _decode_mcp_image(
                post_click_res.content
            )
            assert post_click_block.mime_type == "image/png"
            assert post_click_img.size == (c_right - c_left, c_bottom - c_top)
            assert "region=[200, 350, 300, 450]" in post_click_txt.text
            assert post_click_img.getpixel((local_click_x, local_click_y)) == MARKER_RED
            # 验证十字准星四个方向延伸像素均为纯红
            assert post_click_img.getpixel((local_click_x - 8, local_click_y)) == MARKER_RED
            assert post_click_img.getpixel((local_click_x + 8, local_click_y)) == MARKER_RED
            assert post_click_img.getpixel((local_click_x, local_click_y - 8)) == MARKER_RED
            assert post_click_img.getpixel((local_click_x, local_click_y + 8)) == MARKER_RED

            drag_crop_res = await client.call_tool(
                "screenshot", {"region": [480, 720, 720, 780]}
            )
            drag_crop_img, drag_crop_block, drag_crop_txt = _decode_mcp_image(
                drag_crop_res.content
            )
            assert drag_crop_block.mime_type == "image/png"
            assert "region=[480, 720, 720, 780]" in drag_crop_txt.text

            start_px, start_py = norm_to_pixel(500, 750, 1920, 1080)
            end_px, end_py = norm_to_pixel(700, 750, 1920, 1080)
            crop_left, crop_top, _, _ = region_to_pixel_box(
                (480, 720, 720, 780), 1920, 1080
            )
            local_y = start_py - crop_top
            assert start_py == end_py
            assert (
                drag_crop_img.getpixel((start_px - crop_left, local_y)) == MARKER_RED
            )
            assert drag_crop_img.getpixel((end_px - crop_left, local_y)) == MARKER_RED
            # 轨迹中点 (600, 750) 附近必须存在连续红色拖拽轨迹线像素
            mid_local_x = ((start_px + end_px) // 2) - crop_left
            assert _is_red_marker_pixel(drag_crop_img.getpixel((mid_local_x, local_y)))

            # 5. 紧贴裁剪框左/上边界（含复审指出的 n=525）与右/下边界点击：红点必须精确落在裁剪图四角极点
            await client.call_tool("mouse_click", {"x": 525, "y": 525})
            top_left_edge_res = await client.call_tool(
                "screenshot", {"region": [525, 525, 560, 560]}
            )
            tl_img, _, _ = _decode_mcp_image(top_left_edge_res.content)
            assert tl_img.getpixel((0, 0)) == MARKER_RED

            await client.call_tool("mouse_click", {"x": 860, "y": 880})
            bottom_right_edge_res = await client.call_tool(
                "screenshot", {"region": [820, 840, 860, 880]}
            )
            br_img, _, _ = _decode_mcp_image(bottom_right_edge_res.content)
            assert (
                br_img.getpixel((br_img.width - 1, br_img.height - 1)) == MARKER_RED
            )

    asyncio.run(_run_loop())
    # 退出前生命周期自动尽最大努力补发 release_all
    assert tx.sent_frames[-1]["cmd"] == "release_all"
    tx.close()
    cap.close()


def test_non_1080p_custom_image_and_ndarray_capture_encoding(tmp_path: Path) -> None:
    """验证不假定 1080p（2560x1600 与 640x480 自定义底图）及 OpenCV BGR/BGRA/GRAY ndarray 编码。"""
    # 1. 2560x1600（16:10 非 1080p）底图加载、全屏缩放与无损原帧裁剪
    custom_2k_path = tmp_path / "custom_2560x1600.png"
    Image.new("RGB", (2560, 1600), color=(30, 60, 90)).save(custom_2k_path, format="PNG")

    cap_2k = MockCapture(image_path=custom_2k_path)
    cap_2k.start()
    tx = MockTransport(cap_2k)
    tx.connect()

    st = cap_2k.status()
    assert st.ready is True
    assert (st.frame_width, st.frame_height) == (2560, 1600)

    full_shot = cap_2k.capture_screenshot()
    assert full_shot.mime_type == "image/jpeg"
    assert (full_shot.source_width, full_shot.source_height) == (2560, 1600)
    assert (full_shot.width, full_shot.height) == (1920, 1200)
    assert full_shot.region is None

    full_shot_1280 = cap_2k.capture_screenshot(full_width=1280)
    assert (full_shot_1280.width, full_shot_1280.height) == (1280, 800)

    hid_x, hid_y = norm_to_hid(750, 250)
    resp = tx.send_command("click", {"x": hid_x, "y": hid_y, "btn": "right", "clicks": 2})
    assert resp.ok is True

    crop_shot = cap_2k.capture_screenshot(region=(700, 200, 800, 300))
    assert crop_shot.mime_type == "image/png"
    assert (crop_shot.source_width, crop_shot.source_height) == (2560, 1600)
    k_left, k_top, k_right, k_bottom = region_to_pixel_box(
        (700, 200, 800, 300), 2560, 1600
    )
    assert (crop_shot.width, crop_shot.height) == (k_right - k_left, k_bottom - k_top)
    with Image.open(io.BytesIO(crop_shot.data)) as crop_img:
        rgb_crop = crop_img.convert("RGB")
        px, py = MockCapture.hid_to_pixel(hid_x, hid_y, 2560, 1600)
        assert rgb_crop.getpixel((px - k_left, py - k_top)) == MARKER_RED

    cap_2k.close()
    tx.close()

    # 2. 低分辨率底图（640x480、1280x720）全屏只缩小不放大，且 640x480 极窄 1 单位裁剪不退化为 0 像素
    cap_small = MockCapture(default_size=(640, 480))
    cap_small.start()
    small_full = cap_small.capture_screenshot()
    assert (small_full.source_width, small_full.source_height) == (640, 480)
    assert (small_full.width, small_full.height) == (640, 480)
    tiny_crop = cap_small.capture_screenshot(region=(500, 500, 501, 501))
    assert tiny_crop.width >= 1
    assert tiny_crop.height >= 1
    cap_small.close()

    cap_720p = MockCapture(default_size=(1280, 720))
    cap_720p.start()
    full_720p = cap_720p.capture_screenshot()
    assert (full_720p.source_width, full_720p.source_height) == (1280, 720)
    assert (full_720p.width, full_720p.height) == (1280, 720)
    cap_720p.close()

    cap_1080p = MockCapture(default_size=(1920, 1080))
    cap_1080p.start()
    full_1080p_default = cap_1080p.capture_screenshot()
    assert (full_1080p_default.width, full_1080p_default.height) == (1920, 1080)
    full_1080p_1280 = cap_1080p.capture_screenshot(full_width=1280)
    assert (full_1080p_1280.width, full_1080p_1280.height) == (1280, 720)
    cap_1080p.close()

    # 3. 验证共享基类 ScreenCapture 对 OpenCV BGR / BGRA / GRAY ndarray 的通道转换正确性
    class _StubNdarrayCapture(ScreenCapture):
        def __init__(self, frame: Any) -> None:
            self._frame = frame

        def start(self) -> None:
            pass

        def close(self) -> None:
            pass

        def status(self) -> CaptureStatus:
            return CaptureStatus(ready=True, backend="stub")

        def get_latest_frame(self) -> Any:
            return self._frame

    # OpenCV BGR 中纯蓝为 (255, 0, 0)，转为 RGB PNG 后读出必须是 (0, 0, 255)
    bgr_blue = np.zeros((100, 200, 3), dtype=np.uint8)
    bgr_blue[:, :] = (255, 0, 0)
    bgr_shot = _StubNdarrayCapture(bgr_blue).capture_screenshot(region=(0, 0, 1000, 1000))
    assert (bgr_shot.width, bgr_shot.height) == (200, 100)
    with Image.open(io.BytesIO(bgr_shot.data)) as img:
        assert img.convert("RGB").getpixel((10, 10)) == (0, 0, 255)

    bgra_green = np.zeros((60, 80, 4), dtype=np.uint8)
    bgra_green[:, :] = (0, 200, 0, 255)
    bgra_shot = _StubNdarrayCapture(bgra_green).capture_screenshot(region=(0, 0, 500, 500))
    b_left, b_top, b_right, b_bottom = region_to_pixel_box((0, 0, 500, 500), 80, 60)
    assert (bgra_shot.width, bgra_shot.height) == (b_right - b_left, b_bottom - b_top)
    with Image.open(io.BytesIO(bgra_shot.data)) as img:
        assert img.convert("RGB").getpixel((5, 5)) == (0, 200, 0)

    gray_frame = np.full((50, 100), 128, dtype=np.uint8)
    gray_shot = _StubNdarrayCapture(gray_frame).capture_screenshot(region=(0, 0, 1000, 1000))
    with Image.open(io.BytesIO(gray_shot.data)) as img:
        assert img.convert("RGB").getpixel((0, 0)) == (128, 128, 128)


def test_pointer_annotations_boundary_coords_and_release_all_interrupts_drag() -> None:
    """验证四角极值落点 (0,0)/(32767,32767)、底图不可变隔离，以及 release_all 中断拖拽后的轨迹断开。"""
    cap = MockCapture(default_size=(400, 300))
    cap.start()
    tx = MockTransport(cap)
    tx.connect()

    # 外部修改 get_latest_frame() 返回图像不得污染内部底图
    first_frame = cap.get_latest_frame()
    orig_top_left = first_frame.getpixel((0, 0))
    first_frame.putpixel((0, 0), (255, 0, 255))
    assert cap.get_latest_frame().getpixel((0, 0)) == orig_top_left

    # 四角极值点击与移动：左上 (0,0) 与右下 (32767,32767)
    assert tx.send_command("click", {"x": 0, "y": 0, "btn": "left", "clicks": 1}).ok
    assert tx.send_command(
        "move", {"x": HID_ABS_COORD_MAX, "y": HID_ABS_COORD_MAX}
    ).ok

    # 模拟半途拖拽被 release_all 打断：后续普通 move 不得继续连出红色拖拽轨迹
    assert tx.send_command("move", {"x": 8000, "y": 16000}).ok
    assert tx.send_command("mouse_down", {"btn": "left"}).ok
    assert tx.pressed_mouse_buttons == frozenset({"left"})
    assert tx.send_command("move", {"x": 12000, "y": 16000}).ok

    rel_resp = tx.release_all_best_effort()
    assert rel_resp is not None and rel_resp.ok is True
    assert tx.pressed_mouse_buttons == frozenset()

    assert tx.send_command("move", {"x": 24000, "y": 16000}).ok

    anns = cap.annotations
    assert [a.seq for a in anns] == [1, 2, 3, 4, 5, 6]
    assert anns[4].action == "move" and anns[4].dragging is True
    assert anns[4].drag_from_hid == (8000, 16000)
    # release_all 之后的 move 必须恢复为非拖拽普通移动
    assert anns[5].action == "move" and anns[5].dragging is False
    assert anns[5].drag_from_hid is None

    rendered = cap.get_latest_frame()
    assert rendered.getpixel((0, 0)) == MARKER_RED
    assert rendered.getpixel((399, 299)) == MARKER_RED

    tx.close()
    cap.close()


def test_mock_transport_all_commands_and_frame_immutability() -> None:
    """验证第 4.2 节全部 9 条指令在 MockTransport 上的标准回执及已记录帧防外部篡改。"""
    tx = MockTransport(fw_version="0.1.0")
    tx.connect()

    caller_keys = ["ctrl", "c"]
    caller_params: dict[str, Any] = {"keys": caller_keys}

    r_ping = tx.send_command("ping")
    assert r_ping.ok is True and r_ping.extra["fw"] == "0.1.0"
    assert tx.send_command("move", {"x": 100, "y": 200}).ok is True
    assert tx.send_command("click", {"x": 300, "y": 400, "btn": "middle", "clicks": 1}).ok is True
    assert tx.send_command("mouse_down", {"btn": "right"}).ok is True
    assert tx.send_command("mouse_up", {"btn": "right"}).ok is True
    assert tx.send_command("scroll", {"delta": -5}).ok is True
    assert tx.send_command("type", {"text": "Hello, world! 123"}).ok is True
    assert tx.send_command("hotkey", caller_params).ok is True
    assert tx.send_command("release_all").ok is True

    # 篡改调用方传入的原列表/字典不得影响已记录的历史帧
    caller_keys.append("v")
    caller_params["keys"] = ["alt", "f4"]
    hotkey_frame = next(f for f in tx.sent_frames if f["cmd"] == "hotkey")
    assert hotkey_frame["keys"] == ["ctrl", "c"]

    tx.close()


def test_capture_and_mock_capture_failure_paths(tmp_path: Path) -> None:
    """失败路径测试：未启动/已关闭抓帧、缺失/损坏底图、非法截图参数与非法指针标注参数。"""
    # 1. 未 start() 或已 close() 时抓帧必须报 RuntimeError
    cap = MockCapture()
    assert cap.status().ready is False
    with pytest.raises(RuntimeError, match="not started"):
        cap.get_latest_frame()
    with pytest.raises(RuntimeError, match="not started"):
        cap.capture_screenshot()

    cap.start()
    cap.close()
    assert cap.status().ready is False
    assert cap.status().detail == "closed"
    with pytest.raises(RuntimeError, match="not started"):
        cap.capture_screenshot()

    # 2. 底图路径不存在、指向目录或文件内容损坏
    missing_cap = MockCapture(image_path=tmp_path / "does_not_exist.png")
    with pytest.raises(FileNotFoundError):
        missing_cap.start()

    dir_cap = MockCapture(image_path=tmp_path)
    with pytest.raises(FileNotFoundError):
        dir_cap.start()

    corrupt_file = tmp_path / "broken.png"
    corrupt_file.write_bytes(b"not a valid png image stream")
    corrupt_cap = MockCapture(image_path=corrupt_file)
    with pytest.raises(ValueError, match="Failed to decode"):
        corrupt_cap.start()

    # 3. MockCapture 构造参数非法
    with pytest.raises(ValueError, match="image_path"):
        MockCapture(image_path="not_a_path_obj")  # type: ignore[arg-type]
    for bad_size in ((0, 1080), (1920, -1), (True, 1080), (1920,), "1920x1080"):
        with pytest.raises(ValueError, match="default_size"):
            MockCapture(default_size=bad_size)  # type: ignore[arg-type]

    # 4. capture_screenshot 非法 region / full_width / jpeg_quality
    cap.start()
    for bad_region in (
        (600, 100, 500, 300),
        (-1, 0, 500, 500),
        (0, 0, 1001, 500),
        (100, 200, 100, 400),
        (0, 0, 100),
    ):
        with pytest.raises(ProtocolError) as exc_info:
            cap.capture_screenshot(region=bad_region)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_ARG

    for bad_width in (0, -100, True):
        with pytest.raises(ProtocolError) as exc_info:
            cap.capture_screenshot(full_width=bad_width)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_ARG

    for bad_quality in (0, 101, -5, False):
        with pytest.raises(ProtocolError) as exc_info:
            cap.capture_screenshot(jpeg_quality=bad_quality)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_ARG

    # 5. record_pointer_action 非法动作、越界坐标、布尔坐标与非法按键名
    invalid_records: list[tuple[Any, Any, Any, Any]] = [
        ("drag", 100, 100, None),
        ("click", -1, 100, "left"),
        ("click", 100, HID_ABS_COORD_MAX + 1, "left"),
        ("move", True, 100, None),
        ("click", 100, 100, "side_button"),
    ]
    for act, hx, hy, btn in invalid_records:
        with pytest.raises(ProtocolError) as exc_info:
            cap.record_pointer_action(act, hx, hy, button=btn)
        assert exc_info.value.code == ErrorCode.INVALID_ARG

    cap.close()


def test_mock_transport_and_mcp_tool_failure_paths(tmp_path: Path) -> None:
    """失败路径测试：断连发送、>512B 帧拦截、固件错误码回执、拖拽中途失败补发 release_all 及全工具未挂载拦截。"""
    cap = MockCapture()
    cap.start()
    tx = MockTransport(cap)

    # 1. 未连接状态下发送报 SERIAL_DISCONNECTED，release_all_best_effort 返回 None
    assert tx.status().connected is False
    assert tx.release_all_best_effort() is None
    with pytest.raises(TransportError) as tx_exc:
        tx.send_command("ping")
    assert tx_exc.value.code == ErrorCode.SERIAL_DISCONNECTED

    tx.connect()

    # 2. encode_jsonl 超 512 字节或 NaN 必须在本地拦截，不污染 sent_frames 与递增 id
    with pytest.raises(ProtocolError) as json_exc:
        tx.send_command("type", {"text": "x" * 600})
    assert json_exc.value.code == ErrorCode.INVALID_JSON
    assert tx.sent_frames == []

    with pytest.raises(ProtocolError) as nan_exc:
        tx.send_command("move", {"x": float("nan"), "y": 0})
    assert nan_exc.value.code == ErrorCode.INVALID_JSON
    assert tx.sent_frames == []

    # 禁止 params 覆盖保留字段 id / cmd，禁止非法 timeout_s
    for bad_params in ({"id": 99}, {"cmd": "ping"}, "not_a_dict"):
        with pytest.raises(ProtocolError) as arg_exc:
            tx.send_command("ping", bad_params)  # type: ignore[arg-type]
        assert arg_exc.value.code == ErrorCode.INVALID_ARG

    for bad_timeout in (0, -1.0, float("inf"), True):
        with pytest.raises(ProtocolError) as timeout_exc:
            tx.send_command("ping", timeout_s=bad_timeout)  # type: ignore[arg-type]
        assert timeout_exc.value.code == ErrorCode.INVALID_ARG

    # 3. 模拟固件协议层错误回执（UNKNOWN_CMD / INVALID_ARG / USB_NOT_MOUNTED），且不产生脏画面标注
    unknown_resp = tx.send_command("reboot_board")
    assert unknown_resp.ok is False and unknown_resp.err == ErrorCode.UNKNOWN_CMD

    invalid_cmd_cases: list[tuple[str, dict[str, Any]]] = [
        ("move", {"x": 40000, "y": 0}),
        ("move", {"x": 0}),
        ("click", {"x": 100, "y": 100, "btn": "left", "clicks": 3}),
        ("mouse_down", {}),
        ("mouse_up", {"btn": "invalid"}),
        ("scroll", {"delta": 128}),
        ("type", {"text": "a" * 129}),
        ("type", {"text": "中文"}),
        ("hotkey", {"keys": ["CTRL"]}),
    ]
    for bad_cmd, bad_p in invalid_cmd_cases:
        resp = tx.send_command(bad_cmd, bad_p)
        assert resp.ok is False, f"{bad_cmd} with {bad_p} should fail"
        assert resp.err == ErrorCode.INVALID_ARG
    assert len(cap.annotations) == 0

    # USB OTG 未挂载时：ping 仍返回 ok=True 且 usb_mounted=False；release_all 仍可执行；键鼠动作报 USB_NOT_MOUNTED
    tx.usb_mounted = False
    ping_unmounted = tx.send_command("ping")
    assert ping_unmounted.ok is True and ping_unmounted.extra["usb_mounted"] is False
    assert tx.send_command("release_all").ok is True
    click_unmounted = tx.send_command("click", {"x": 100, "y": 100, "btn": "left", "clicks": 1})
    assert click_unmounted.ok is False and click_unmounted.err == ErrorCode.USB_NOT_MOUNTED

    # 4. MCP 工具层失败路径与未挂载（usb_mounted=False）拦截验证
    server = create_server(
        Settings(mode="mock", log_file=tmp_path / "e2e_failures.log"),
        capture=cap,
        transport=tx,
    )

    async def _run_mcp_failures() -> None:
        async with Client(server) as client:
            # usb_mounted=False 时 device_status.ready 应为 False，mouse_click 应报错且绝不重发
            st_res = await client.call_tool("device_status", {})
            st_payload = json.loads(st_res.content[0].text)
            assert st_payload["ready"] is False
            assert st_payload["transport"]["usb_mounted"] is False

            before_count = len(tx.sent_frames)
            with pytest.raises(ToolError):
                await client.call_tool("mouse_click", {"x": 500, "y": 500})
            # 仅发送了 1 次 click，绝无自动重发
            assert len(tx.sent_frames) == before_count + 1
            assert tx.sent_frames[-1]["cmd"] == "click"

            # mouse_drag 失败时立即补发 release_all 兜底
            before_drag = len(tx.sent_frames)
            with pytest.raises(ToolError):
                await client.call_tool(
                    "mouse_drag", {"x1": 100, "y1": 100, "x2": 300, "y2": 300}
                )
            drag_tail_cmds = [f["cmd"] for f in tx.sent_frames[before_drag:]]
            assert drag_tail_cmds == ["move", "release_all"]

            # screenshot 非法裁剪区域必须报错
            with pytest.raises(ToolError):
                await client.call_tool("screenshot", {"region": [700, 200, 300, 600]})

            # 第 4 项实现的其余键鼠工具在 usb_mounted=False 时同样报 USB_NOT_MOUNTED 且绝不重发
            for hid_tool, args in (
                ("mouse_move", {"x": 100, "y": 100}),
                ("mouse_scroll", {"delta": -3}),
                ("type_text", {"text": "abc"}),
                ("key_press", {"keys": ["enter"]}),
            ):
                before_tool = len(tx.sent_frames)
                with pytest.raises(ToolError, match="USB_NOT_MOUNTED"):
                    await client.call_tool(hid_tool, args)
                assert len(tx.sent_frames) == before_tool + 1

            # release_all 在 usb_mounted=False 时仍可作为紧急清理正常成功执行
            rel_res = await client.call_tool("release_all", {})
            assert json.loads(rel_res.content[0].text)["ok"] is True

    asyncio.run(_run_mcp_failures())
    tx.close()
    cap.close()


def test_default_create_server_owned_mock_and_mid_drag_failure_recovery(
    tmp_path: Path,
) -> None:
    """验证默认 create_server() 无需手工注入即可闭环，以及 mouse_down 之后中途 move 失败自动释放按下态。"""
    # 1. 默认 create_server() 内部自建 Mock 驱动可直接跑通完整闭环
    default_server = create_server(
        Settings(mode="mock", log_file=tmp_path / "e2e_default.log")
    )

    async def _run_default_loop() -> None:
        async with Client(default_server) as client:
            st = json.loads((await client.call_tool("device_status", {})).content[0].text)
            assert st["ready"] is True
            assert st["capture"]["frame_width"] == 1920
            await client.call_tool("mouse_click", {"x": 500, "y": 500})
            crop_res = await client.call_tool(
                "screenshot", {"region": [480, 480, 520, 520]}
            )
            crop_img, crop_block, _ = _decode_mcp_image(crop_res.content)
            assert crop_block.mime_type == "image/png"
            px, py = norm_to_pixel(500, 500, 1920, 1080)
            left, top, _, _ = region_to_pixel_box((480, 480, 520, 520), 1920, 1080)
            assert crop_img.getpixel((px - left, py - top)) == MARKER_RED

    asyncio.run(_run_default_loop())

    # 2. 模拟 mouse_drag 在 mouse_down 成功之后的第 2 次步进 move 处发生故障
    cap = MockCapture()
    cap.start()

    class _FailMidDragMockTransport(MockTransport):
        def __init__(self, mock_cap: MockCapture) -> None:
            super().__init__(mock_cap)
            self._move_after_down_count = 0

        def send_command(
            self,
            cmd: str,
            params: dict[str, Any] | None = None,
            *,
            timeout_s: float | None = None,
        ) -> Any:
            if cmd == "move" and self.pressed_mouse_buttons:
                self._move_after_down_count += 1
                if self._move_after_down_count == 2:
                    raise TransportError(
                        ErrorCode.SERIAL_TIMEOUT,
                        "Simulated timeout during mid-drag move",
                        may_have_taken_effect=True,
                    )
            return super().send_command(cmd, params, timeout_s=timeout_s)

    tx = _FailMidDragMockTransport(cap)
    tx.connect()
    server = create_server(
        Settings(mode="mock", log_file=tmp_path / "e2e_mid_drag.log"),
        capture=cap,
        transport=tx,
    )

    async def _run_mid_drag_failure() -> None:
        async with Client(server) as client:
            with pytest.raises(ToolError, match="Simulated timeout"):
                await client.call_tool(
                    "mouse_drag", {"x1": 100, "y1": 200, "x2": 600, "y2": 200}
                )

    asyncio.run(_run_mid_drag_failure())
    # 验证序列：release_all(startup) -> move(start) -> mouse_down -> move(step1)
    # -> (step2 超时且不重发) -> release_all(编排兜底) -> release_all(shutdown)
    assert [f["cmd"] for f in tx.sent_frames] == [
        "release_all",
        "move",
        "mouse_down",
        "move",
        "release_all",
        "release_all",
    ]
    # 按下态已在 MockTransport 与 MockCapture 中被双双清理
    assert tx.pressed_mouse_buttons == frozenset()
    tx.send_command("move", {"x": 20000, "y": 20000})
    assert cap.annotations[-1].dragging is False
    tx.close()
    cap.close()


def _make_color_edge_test_image(width: int = 320, height: int = 240) -> Image.Image:
    """构造含锐利红/蓝/绿/青彩色细条纹与色块边界的确定性 RGB 图（4:2:0 与 4:4:4 编码差异显著）。"""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    # 细彩色棋盘与竖条纹，构造高频色度跳变
    xs = np.arange(width)[None, :]
    ys = np.arange(height)[:, None]
    stripe = (xs // 2) % 2 == 0
    checker = ((xs + ys) % 2) == 0
    arr[:, :, 0] = np.where(stripe, 240, 15)
    arr[:, :, 1] = np.where(checker, 220, 20)
    arr[:, :, 2] = np.where(stripe, 20, 245)
    # 已知固定色块便于校验 region 裁剪精确对应原图坐标
    arr[48:120, 64:160] = (210, 45, 180)
    arr[120:192, 160:256] = (30, 195, 225)
    return Image.fromarray(arr, mode="RGB")


def test_full_screenshot_jpeg_subsampling_encoding_mcp_and_region_isolation(
    tmp_path: Path,
) -> None:
    """验证默认 4:2:0 与旧编码逐字节一致、4:4:4 原始采样头透传、只缩小不放大及 region PNG 完全隔离。"""
    source_img = _make_color_edge_test_image(320, 240)
    source_path = tmp_path / "color_edges.png"
    source_img.save(source_path, format="PNG")

    # 1. 独立旧编码对照：同进程用旧写法 img.save(buf, format="JPEG", quality=80) 生成期望字节
    expected_old_buf = io.BytesIO()
    source_img.save(expected_old_buf, format="JPEG", quality=80)
    expected_old_bytes = expected_old_buf.getvalue()
    assert _get_jpeg_subsampling(expected_old_bytes) == 2

    cap = MockCapture(image_path=source_path)
    cap.start()
    try:
        # 直接调用 capture_screenshot：默认输出与旧编码逐字节一致
        shot_default = cap.capture_screenshot()
        shot_420 = cap.capture_screenshot(jpeg_subsampling=2)
        shot_444 = cap.capture_screenshot(jpeg_subsampling=0)

        assert shot_default.mime_type == "image/jpeg"
        assert shot_default.data == expected_old_bytes
        assert shot_420.data == expected_old_bytes
        assert _get_jpeg_subsampling(shot_default.data) == 2
        assert _get_jpeg_subsampling(shot_420.data) == 2
        assert _get_jpeg_subsampling(shot_444.data) == 0
        assert shot_444.data != shot_420.data

        # 2. MCP screenshot 工具端到端路径：默认 / 显式 420 / 显式 444 透传与 region 隔离
        server_default = create_server(
            Settings(mode="mock", log_file=tmp_path / "sub_default.log"),
            capture=cap,
        )
        server_420 = create_server(
            Settings(
                mode="mock",
                log_file=tmp_path / "sub_420.log",
                full_screenshot_jpeg_subsampling="420",
            ),
            capture=cap,
        )
        server_444 = create_server(
            Settings(
                mode="mock",
                log_file=tmp_path / "sub_444.log",
                full_screenshot_jpeg_subsampling="444",
            ),
            capture=cap,
        )

        async def _call_full_and_region(
            srv: Any,
        ) -> tuple[bytes, str, bytes, str]:
            async with Client(srv) as client:
                full_res = await client.call_tool("screenshot", {})
                assert len(full_res.content) == 2
                full_block = full_res.content[0]
                assert isinstance(full_block, mcp_types.ImageContent)
                full_raw = base64.b64decode(full_block.data)

                reg_res = await client.call_tool(
                    "screenshot", {"region": [200, 200, 800, 800]}
                )
                assert len(reg_res.content) == 2
                reg_block = reg_res.content[0]
                assert isinstance(reg_block, mcp_types.ImageContent)
                reg_raw = base64.b64decode(reg_block.data)
                return full_raw, full_block.mime_type, reg_raw, reg_block.mime_type

        def_full, def_mime, def_reg, def_reg_mime = asyncio.run(
            _call_full_and_region(server_default)
        )
        c420_full, c420_mime, c420_reg, c420_reg_mime = asyncio.run(
            _call_full_and_region(server_420)
        )
        c444_full, c444_mime, c444_reg, c444_reg_mime = asyncio.run(
            _call_full_and_region(server_444)
        )

        assert def_mime == "image/jpeg"
        assert c420_mime == "image/jpeg"
        assert c444_mime == "image/jpeg"
        assert def_full == expected_old_bytes
        assert c420_full == expected_old_bytes
        assert _get_jpeg_subsampling(def_full) == 2
        assert _get_jpeg_subsampling(c420_full) == 2
        assert _get_jpeg_subsampling(c444_full) == 0
        assert c444_full != c420_full

        # region 路径：均为 image/png、420/444 原始字节逐字节完全一致、像素与原图裁剪精确一致
        assert def_reg_mime == "image/png"
        assert c420_reg_mime == "image/png"
        assert c444_reg_mime == "image/png"
        assert def_reg == c420_reg == c444_reg

        crop_box = region_to_pixel_box((200, 200, 800, 800), 320, 240)
        expected_crop = source_img.crop(crop_box)
        with Image.open(io.BytesIO(c444_reg)) as actual_crop:
            assert actual_crop.format == "PNG"
            assert actual_crop.size == expected_crop.size
            assert np.array_equal(
                np.asarray(actual_crop.convert("RGB")),
                np.asarray(expected_crop),
            )
    finally:
        cap.close()

    # 3. 只缩小不放大：4 种源尺寸在 420 (2) 与 444 (0) 下均成立
    size_expectations = (
        ((640, 480), (640, 480)),
        ((1280, 720), (1280, 720)),
        ((1920, 1080), (1920, 1080)),
        ((2560, 1600), (1920, 1200)),
    )
    for src_size, expected_out_size in size_expectations:
        sized_cap = MockCapture(default_size=src_size)
        sized_cap.start()
        try:
            for subsampling in (2, 0):
                shot = sized_cap.capture_screenshot(jpeg_subsampling=subsampling)
                assert shot.mime_type == "image/jpeg"
                assert (shot.source_width, shot.source_height) == src_size
                assert (shot.width, shot.height) == expected_out_size
                assert _get_jpeg_subsampling(shot.data) == subsampling
        finally:
            sized_cap.close()


def test_capture_screenshot_invalid_jpeg_subsampling_rejected_before_frame_fetch() -> None:
    """非法 jpeg_subsampling（含 bool/float/str/None）须在 get_latest_frame() 之前报 INVALID_ARG，传 region 时亦然。"""

    class _ExplodingFrameCapture(ScreenCapture):
        def __init__(self) -> None:
            self.frame_calls = 0

        def start(self) -> None:
            pass

        def close(self) -> None:
            pass

        def status(self) -> CaptureStatus:
            return CaptureStatus(ready=True, backend="stub")

        def get_latest_frame(self) -> Any:
            self.frame_calls += 1
            raise AssertionError(
                "get_latest_frame must not be called when jpeg_subsampling is invalid"
            )

    stub = _ExplodingFrameCapture()
    invalid_values: tuple[Any, ...] = (
        1,
        -1,
        3,
        420,
        444,
        False,
        True,
        "0",
        "2",
        "420",
        "444",
        0.0,
        2.0,
        None,
    )
    for bad_sub in invalid_values:
        for region_arg in (None, (100, 100, 300, 300)):
            with pytest.raises(ProtocolError) as exc_info:
                stub.capture_screenshot(
                    region=region_arg,
                    jpeg_subsampling=bad_sub,
                )
            assert exc_info.value.code == ErrorCode.INVALID_ARG
            assert "jpeg_subsampling" in str(exc_info.value)

    assert stub.frame_calls == 0
