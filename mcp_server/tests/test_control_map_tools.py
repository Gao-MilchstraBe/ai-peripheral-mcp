"""控制地图 Phase 2 PR3：FastMCP 工具暴露、锁互斥、日志脱敏与全链路 Mock E2E 测试。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

import cv2
from fastmcp import Client
from fastmcp.exceptions import ToolError
import mcp.types as mcp_types
import numpy as np
import pytest

from ai_peripheral_mcp.capture.base import CapturedFrame, CaptureStatus, ScreenCapture
from ai_peripheral_mcp.capture.mock_cap import MockCapture
from ai_peripheral_mcp.config import DEFAULT_MAPS_DIR, ENV_MAPS_DIR, Settings, load_settings
from ai_peripheral_mcp.control_map import MapStore, parse_map_draft
from ai_peripheral_mcp.protocol import TransportResponse, region_to_pixel_box
from ai_peripheral_mcp.server import (
    CORE_TOOL_NAMES,
    LOGGER_NAME,
    MAP_TOOL_NAMES,
    TOOL_NAMES,
    _resolve_maps_dir,
    create_server,
)
from ai_peripheral_mcp.transport.mock_tx import MockTransport


# ---------------------------------------------------------------------------
# 合成画面与事件驱动测试桩
# ---------------------------------------------------------------------------

FRAME_W = 320
FRAME_H = 240

_ANCHOR_REGIONS: dict[str, list[int]] = {
    "form_header": [0, 0, 125, 125],
    "btn_open_confirm": [0, 400, 125, 525],
    "modal_header": [300, 0, 425, 125],
    "btn_submit": [300, 400, 425, 525],
    "badge_done": [600, 0, 725, 125],
}

_SEARCH_REGIONS: dict[str, list[int]] = {
    "form_header": [0, 0, 220, 220],
    "btn_open_confirm": [0, 350, 220, 620],
    "modal_header": [260, 0, 480, 220],
    "btn_submit": [260, 350, 480, 620],
    "badge_done": [560, 0, 780, 220],
}


@pytest.fixture(autouse=True)
def _isolate_logger_and_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "_xdg_state"))
    monkeypatch.delenv(ENV_MAPS_DIR, raising=False)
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


def _textured_bg(width: int = FRAME_W, height: int = FRAME_H) -> np.ndarray:
    ys, xs = np.mgrid[0:height, 0:width]
    b = ((xs * 3 + ys * 5) % 90 + 20).astype(np.uint8)
    g = ((xs * 7 + ys * 2) % 90 + 20).astype(np.uint8)
    r = ((xs * 5 + ys * 11) % 90 + 20).astype(np.uint8)
    return np.stack([b, g, r], axis=2)


def _distinct_patch(width: int, height: int, variant: int) -> np.ndarray:
    palettes = [
        ((30, 60, 220), (245, 245, 245), (20, 230, 80)),
        ((210, 80, 30), (255, 230, 40), (30, 30, 220)),
        ((40, 190, 60), (20, 20, 20), (240, 240, 240)),
        ((180, 40, 200), (240, 240, 240), (40, 220, 220)),
        ((40, 170, 230), (30, 30, 30), (230, 40, 160)),
    ]
    bg, fg, accent = palettes[variant % len(palettes)]
    patch = np.full((height, width, 3), bg, dtype=np.uint8)
    cv2.rectangle(patch, (1, 1), (width - 2, height - 2), fg, 2)
    if variant % 3 == 0:
        cv2.line(patch, (4, 4), (width - 5, height - 5), accent, 2)
        cv2.circle(patch, (width // 2, height // 2), 6, fg, -1)
    elif variant % 3 == 1:
        cv2.line(patch, (width - 5, 4), (4, height - 5), accent, 2)
        cv2.rectangle(patch, (8, 8), (width - 9, height - 9), fg, 2)
    else:
        cv2.circle(patch, (width // 3, height // 2), 5, accent, -1)
        cv2.circle(patch, (2 * width // 3, height // 2), 5, fg, -1)
        cv2.line(patch, (4, height // 2), (width - 5, height // 2), fg, 2)
    return patch


def _build_patches() -> dict[str, np.ndarray]:
    patches: dict[str, np.ndarray] = {}
    for idx, (aid, reg) in enumerate(_ANCHOR_REGIONS.items()):
        left, top, right, bottom = region_to_pixel_box(tuple(reg), FRAME_W, FRAME_H)
        patches[aid] = _distinct_patch(right - left, bottom - top, idx)
    return patches


def _render_scene(
    patches: dict[str, np.ndarray],
    present: list[str],
    *,
    width: int = FRAME_W,
    height: int = FRAME_H,
) -> np.ndarray:
    canvas = _textured_bg(width, height)
    if width == FRAME_W and height == FRAME_H:
        for aid in present:
            left, top, right, bottom = region_to_pixel_box(
                tuple(_ANCHOR_REGIONS[aid]), FRAME_W, FRAME_H
            )
            canvas[top:bottom, left:right] = patches[aid]
    return canvas


class E2ECapture(ScreenCapture):
    """线程安全的可编程采集桩：显式控制 (session_gen, grab_seq)、场景切换与帧新鲜度。"""

    def __init__(self, initial_frame: np.ndarray, *, auto_advance: bool = False) -> None:
        self._lock = threading.Lock()
        self._frame = initial_frame.copy()
        self._session_gen = 1
        self._grab_seq = 1
        self._age_offset_s = 0.0
        self._auto_advance = auto_advance
        self._error: str | None = None
        self.meta_calls = 0

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    def status(self) -> CaptureStatus:
        with self._lock:
            return CaptureStatus(
                ready=self._error is None,
                backend="e2e_stub",
                frame_width=int(self._frame.shape[1]),
                frame_height=int(self._frame.shape[0]),
                detail=self._error or "ok",
            )

    def set_scene(
        self,
        frame: np.ndarray,
        *,
        bump_seq: bool = True,
        age_offset_s: float = 0.0,
    ) -> None:
        with self._lock:
            self._frame = frame.copy()
            if bump_seq:
                self._grab_seq += 1
            self._age_offset_s = age_offset_s

    def advance_seq(self, delta: int = 1) -> None:
        with self._lock:
            self._grab_seq += delta

    def set_auto_advance(self, enabled: bool) -> None:
        with self._lock:
            self._auto_advance = enabled

    def get_latest_frame(self) -> np.ndarray:
        return self.get_latest_frame_meta().frame

    def get_latest_frame_meta(self) -> CapturedFrame:
        with self._lock:
            self.meta_calls += 1
            if self._error is not None:
                raise RuntimeError(self._error)
            if self._auto_advance:
                self._grab_seq += 1
            return CapturedFrame(
                frame=self._frame.copy(),
                session_gen=self._session_gen,
                grab_seq=self._grab_seq,
                captured_monotonic=time.monotonic() - self._age_offset_s,
            )


class HookedMockTransport(MockTransport):
    """支持在业务命令回执前后触发回调的 MockTransport（用于驱动画面状态切换与并发测试）。"""

    def __init__(self) -> None:
        super().__init__()
        self.on_command: Callable[[str, dict[str, Any] | None], None] | None = None
        self.after_command: Callable[[str, dict[str, Any] | None], None] | None = None

    def send_command(
        self,
        cmd: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> TransportResponse:
        if self.on_command is not None:
            self.on_command(cmd, params)
        resp = super().send_command(cmd, params, timeout_s=timeout_s)
        if self.after_command is not None:
            self.after_command(cmd, params)
        return resp


def _business_cmds(tx: MockTransport) -> list[dict[str, Any]]:
    return [f for f in tx.sent_frames if f.get("cmd") not in {"ping", "release_all"}]


def _parse_log_events(log_file: Path) -> list[dict[str, Any]]:
    assert log_file.exists(), f"Missing log file: {log_file}"
    events: list[dict[str, Any]] = []
    for line in log_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _, _, payload = line.split(" | ", 2)
        events.append(json.loads(payload))
    return events


def _standard_save_args(
    map_id: str = "erp_flow_v1",
    *,
    include_irreversible: bool = True,
    title: str = "ERP Order Flow",
    description: str = "Two reversible edges plus one irreversible edge",
    app_name: str = "erp_demo",
    dry_run: bool = False,
) -> dict[str, Any]:
    anchors = {
        aid: {
            "source": {"kind": "capture_region", "region": reg},
            "search_region": _SEARCH_REGIONS[aid],
        }
        for aid, reg in _ANCHOR_REGIONS.items()
    }
    nodes: dict[str, Any] = {
        "order_form": {
            "title": "Order Form",
            "anchors": {
                "all_of": ["form_header", "btn_open_confirm"],
                "none_of": ["modal_header", "badge_done"],
            },
        },
        "confirm_dialog": {
            "title": "Confirm Dialog",
            "anchors": {
                "all_of": ["modal_header", "btn_submit"],
                "none_of": ["badge_done"],
            },
        },
        "submitted": {
            "title": "Submitted",
            "irreversible": include_irreversible,
            "anchors": {
                "all_of": ["badge_done"],
                "none_of": ["modal_header"],
            },
        },
    }
    edges: dict[str, Any] = {
        "fill_and_open_confirm": {
            "from_node": "order_form",
            "to_node": "confirm_dialog",
            "description": "Type order code and open confirm dialog",
            "params_schema": {
                "order_code": {"type": "ascii", "max_len": 32, "required": True}
            },
            "steps": [
                {"action": "type", "text_param": "order_code"},
                {"action": "locate_and_click", "anchor_id": "btn_open_confirm"},
            ],
            "post_check": {"timeout_ms": 600, "poll_ms": 15, "settle_delay_ms": 0},
        },
        "cancel_confirm": {
            "from_node": "confirm_dialog",
            "to_node": "order_form",
            "description": "Return from confirm dialog back to form",
            "steps": [
                {"action": "key_press", "keys": ["esc"]},
            ],
            "post_check": {"timeout_ms": 600, "poll_ms": 15, "settle_delay_ms": 0},
        },
        "submit_order": {
            "from_node": "confirm_dialog",
            "to_node": "submitted",
            "irreversible": include_irreversible,
            "steps": [
                {"action": "locate_and_click", "anchor_id": "btn_submit"},
            ],
            "post_check": {"timeout_ms": 600, "poll_ms": 15, "settle_delay_ms": 0},
        },
    }
    return {
        "map_id": map_id,
        "title": title,
        "description": description,
        "app_name": app_name,
        "anchors": anchors,
        "nodes": nodes,
        "edges": edges,
        "dry_run": dry_run,
    }


# ---------------------------------------------------------------------------
# 1. 工具发现数量、顺序与原有 13 个工具签名/描述冻结断言
# ---------------------------------------------------------------------------


def test_tool_discovery_count_order_and_existing_13_unchanged(tmp_path: Path) -> None:
    expected_13_order = [
        "screenshot",
        "mouse_move",
        "mouse_click",
        "mouse_drag",
        "mouse_scroll",
        "type_text",
        "key_press",
        "device_status",
        "release_all",
        "capture_template",
        "locate_template",
        "wait_for_condition",
        "run_sequence",
    ]
    assert list(CORE_TOOL_NAMES) == expected_13_order[:9]
    assert MAP_TOOL_NAMES == ("map_list", "map_get", "map_save", "map_run")
    assert list(TOOL_NAMES) == expected_13_order + list(MAP_TOOL_NAMES)
    assert len(TOOL_NAMES) == 17

    server = create_server(
        Settings(
            maps_dir=tmp_path / "maps",
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "tools.log",
        )
    )

    async def _check() -> None:
        async with Client(server) as client:
            tools = await client.list_tools()
            names = [t.name for t in tools]
            assert len(names) == 17
            assert names == list(TOOL_NAMES)
            assert names[:13] == expected_13_order

            by_name = {t.name: t for t in tools}
            # 冻结原有 13 个工具的输入参数键集合（发现顺序已在上方断言）
            expected_13_props = {
                "screenshot": {"region"},
                "mouse_move": {"x", "y"},
                "mouse_click": {"x", "y", "button", "clicks"},
                "mouse_drag": {"x1", "y1", "x2", "y2", "button"},
                "mouse_scroll": {"x", "y", "delta"},
                "type_text": {"text"},
                "key_press": {"keys"},
                "device_status": set(),
                "release_all": set(),
                "capture_template": {"template_id", "region", "overwrite"},
                "locate_template": {
                    "template_id",
                    "search_region",
                    "threshold",
                    "ambiguity_margin",
                },
                "wait_for_condition": {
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
                    "include_screenshot_on_failure",
                },
                "run_sequence": {
                    "steps",
                    "max_duration_s",
                    "expected_resolution",
                    "max_frame_age_s",
                    "include_screenshot_on_failure",
                },
            }
            for tool_name, expected_props in expected_13_props.items():
                assert set(by_name[tool_name].input_schema["properties"]) == expected_props
            assert "output=" in (by_name["screenshot"].description or "")
            assert set(by_name["map_list"].input_schema["properties"]) == {
                "include_invalid"
            }
            assert set(by_name["map_get"].input_schema["properties"]) == {
                "map_id",
                "check_integrity",
                "detect_current_node",
            }
            assert set(by_name["map_save"].input_schema["properties"]) == {
                "map_id",
                "title",
                "anchors",
                "nodes",
                "edges",
                "source_width",
                "source_height",
                "description",
                "app_name",
                "base_map_id",
                "dry_run",
            }
            assert set(by_name["map_run"].input_schema["properties"]) == {
                "map_id",
                "edges",
                "params",
                "allow_irreversible",
                "confirm_irreversible_edges",
                "confirm_map_revision",
                "max_duration_s",
                "max_frame_age_s",
                "include_screenshot_on_failure",
            }

    asyncio.run(_check())
    # 启动期不得创建 maps_root
    assert not (tmp_path / "maps").exists()


def test_resolve_maps_dir_default_and_explicit_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xdg = tmp_path / "xdg_state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg))
    monkeypatch.chdir(tmp_path)

    # 默认哨兵锚定用户状态目录
    assert _resolve_maps_dir(DEFAULT_MAPS_DIR, explicit_custom=False) == (
        xdg / "ai-peripheral-mcp" / "maps"
    )
    # 显式传入同值哨兵按 cwd 解析
    assert _resolve_maps_dir(DEFAULT_MAPS_DIR, explicit_custom=True) == (
        tmp_path / "maps"
    )

    # 环境变量显式设置为默认哨兵 "maps" 时，create_server 应按 cwd/maps 解析
    monkeypatch.setenv(ENV_MAPS_DIR, "maps")
    settings = load_settings()
    assert settings.maps_dir == DEFAULT_MAPS_DIR
    patches = _build_patches()
    cap = E2ECapture(_render_scene(patches, list(_ANCHOR_REGIONS)))
    tx = HookedMockTransport()
    tx.connect()
    server = create_server(
        Settings(
            maps_dir=settings.maps_dir,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "env_sentinel.log",
        ),
        capture=cap,
        transport=tx,
    )

    async def _run() -> None:
        async with Client(server) as client:
            res = await client.call_tool("map_save", _standard_save_args("cwd_map_v1"))
            assert res.structured_content["ok"] is True

    asyncio.run(_run())
    assert (tmp_path / "maps" / "cwd_map_v1" / "map.json").is_file()
    assert not (xdg / "ai-peripheral-mcp" / "maps").exists()


# ---------------------------------------------------------------------------
# 2, 3, 4. map_save / map_list / map_get 全链路生命周期、继承与只读节点检测
# ---------------------------------------------------------------------------


def test_map_save_dry_run_list_get_and_readonly_detection(tmp_path: Path) -> None:
    maps_root = tmp_path / "maps"
    patches = _build_patches()
    all_anchors_scene = _render_scene(patches, list(_ANCHOR_REGIONS))
    form_scene = _render_scene(patches, ["form_header", "btn_open_confirm"])
    empty_scene = _render_scene(patches, [])
    wrong_res_scene = _render_scene(patches, [], width=640, height=480)

    cap = E2ECapture(all_anchors_scene)
    tx = HookedMockTransport()
    tx.connect()
    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "crud.log",
        ),
        capture=cap,
        transport=tx,
    )

    async def _run() -> None:
        async with Client(server) as client:
            # 1. dry_run=True 不创建 maps_root
            dry_res = await client.call_tool(
                "map_save", _standard_save_args("erp_v1", dry_run=True)
            )
            dry_data = dry_res.structured_content
            assert dry_data["ok"] is True
            assert dry_data["dry_run"] is True
            assert dry_data["source_width"] == FRAME_W
            assert dry_data["source_height"] == FRAME_H
            assert dry_data["anchor_count"] == 5
            assert dry_data["node_count"] == 3
            assert dry_data["edge_count"] == 3
            assert dry_data["irreversible_edges"] == ["submit_order"]
            assert "path" not in dry_data
            assert not maps_root.exists()

            # 2. 正式保存后 map_list 可见
            save_res = await client.call_tool(
                "map_save", _standard_save_args("erp_v1", dry_run=False)
            )
            save_data = save_res.structured_content
            assert save_data["ok"] is True
            assert save_data["dry_run"] is False
            assert "path" not in save_data
            assert (maps_root / "erp_v1" / "map.json").is_file()

            list_res = await client.call_tool("map_list", {"include_invalid": True})
            list_data = list_res.structured_content
            assert list_data["ok"] is True
            assert list_data["maps_count"] == 1
            assert list_data["truncated"] is False
            assert list_data["maps"][0]["map_id"] == "erp_v1"
            assert list_data["maps"][0]["valid"] is True
            assert list_data["maps"][0]["irreversible_edge_count"] == 1

            # 3. map_get(check_integrity=True) 返回完整文档与 integrity
            get_full = await client.call_tool(
                "map_get",
                {"map_id": "erp_v1", "check_integrity": True, "detect_current_node": False},
            )
            full_data = get_full.structured_content
            assert full_data["ok"] is True
            assert full_data["map_id"] == "erp_v1"
            assert full_data["revision"] == save_data["revision"]
            assert full_data["integrity"] == {
                "checked": True,
                "ok": True,
                "anchors_validated": True,
                "level": "full",
            }
            assert "current_state" not in full_data
            assert set(full_data["map"]["nodes"]) == {
                "order_form",
                "confirm_dialog",
                "submitted",
            }

            # 4. map_get(check_integrity=False, detect_current_node=False) 仅校验文档结构，不读 PNG
            get_light = await client.call_tool(
                "map_get",
                {"map_id": "erp_v1", "check_integrity": False, "detect_current_node": False},
            )
            light_data = get_light.structured_content
            assert light_data["ok"] is True
            assert light_data["integrity"] == {
                "checked": False,
                "ok": None,
                "anchors_validated": False,
                "level": "structure",
            }

            # 5. map_get(detect_current_node=True): matched / unknown / resolution_mismatch，且 0 HID
            hid_before = len(_business_cmds(tx))
            cap.set_scene(form_scene)
            det_matched = await client.call_tool(
                "map_get",
                {"map_id": "erp_v1", "check_integrity": False, "detect_current_node": True},
            )
            md = det_matched.structured_content
            assert md["ok"] is True
            assert md["integrity"]["anchors_validated"] is True
            assert md["current_state"]["status"] == "matched"
            assert md["current_state"]["node_id"] == "order_form"
            assert md["current_state"]["matched_nodes"] == ["order_form"]
            matched_meta = md["current_state"]["frame_meta"]
            assert matched_meta["stale"] is False
            assert matched_meta["frame_age_s"] >= 0.0

            # 陈旧帧仍按只读诊断返回 matched，但必须携带 stale=True 与帧年龄。
            cap.set_scene(form_scene, age_offset_s=2.0)
            det_stale = await client.call_tool(
                "map_get",
                {"map_id": "erp_v1", "check_integrity": False, "detect_current_node": True},
            )
            stale_meta = det_stale.structured_content["current_state"]["frame_meta"]
            assert det_stale.structured_content["current_state"]["status"] == "matched"
            assert stale_meta["stale"] is True
            assert stale_meta["frame_age_s"] > 1.0

            cap.set_scene(empty_scene)
            det_unknown = await client.call_tool(
                "map_get",
                {"map_id": "erp_v1", "check_integrity": True, "detect_current_node": True},
            )
            ud = det_unknown.structured_content
            assert ud["ok"] is True
            assert ud["current_state"]["status"] == "unknown"
            assert ud["current_state"]["node_id"] is None
            assert ud["current_state"]["error_code"] == "CURRENT_NODE_UNKNOWN"

            cap.set_scene(wrong_res_scene)
            det_mismatch = await client.call_tool(
                "map_get",
                {"map_id": "erp_v1", "check_integrity": True, "detect_current_node": True},
            )
            rmd = det_mismatch.structured_content
            assert rmd["ok"] is True
            assert rmd["current_state"]["status"] == "resolution_mismatch"
            assert rmd["current_state"]["error_code"] == "RESOLUTION_MISMATCH"
            assert rmd["current_state"]["expected_resolution"] == [FRAME_W, FRAME_H]
            assert rmd["current_state"]["actual_resolution"] == [640, 480]
            mismatch_meta = rmd["current_state"]["frame_meta"]
            assert mismatch_meta["stale"] is False
            assert mismatch_meta["frame_age_s"] >= 0.0
            assert len(_business_cmds(tx)) == hid_before

    asyncio.run(_run())


def test_map_save_inheritance_duplicate_and_resolution_errors(tmp_path: Path) -> None:
    maps_root = tmp_path / "maps"
    patches = _build_patches()
    all_anchors_scene = _render_scene(patches, list(_ANCHOR_REGIONS))
    cap = E2ECapture(all_anchors_scene)
    tx = HookedMockTransport()
    tx.connect()
    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "inherit.log",
        ),
        capture=cap,
        transport=tx,
    )

    async def _run() -> None:
        async with Client(server) as client:
            base_args = _standard_save_args("base_v1")
            r1 = await client.call_tool("map_save", base_args)
            assert r1.structured_content["ok"] is True

            # 1. 同 ID 二次保存 -> MAP_ALREADY_EXISTS
            dup = await client.call_tool("map_save", base_args)
            assert dup.structured_content["ok"] is False
            assert dup.structured_content["error_code"] == "MAP_ALREADY_EXISTS"
            assert str(maps_root) not in dup.structured_content["message"]

            # 2. capture_region 与显式宽高不一致 -> RESOLUTION_MISMATCH
            bad_res_args = _standard_save_args("bad_res_v1")
            bad_res_args["source_width"] = 640
            bad_res_args["source_height"] = 480
            bad_res = await client.call_tool("map_save", bad_res_args)
            assert bad_res.structured_content["ok"] is False
            assert bad_res.structured_content["error_code"] == "RESOLUTION_MISMATCH"

            # 3. 用 base_map_id 继承锚点并覆写元数据（省略宽高自动继承基图分辨率，且不抓帧）
            calls_before = cap.meta_calls
            inherit_args = _standard_save_args("derived_v2")
            inherit_args["base_map_id"] = "base_v1"
            inherit_args["anchors"] = {
                "form_header": {
                    "search_region": [0, 0, 240, 240],
                    "threshold": 0.9,
                    "description": "tighter threshold",
                }
            }
            r2 = await client.call_tool("map_save", inherit_args)
            d2 = r2.structured_content
            assert d2["ok"] is True
            assert d2["source_width"] == FRAME_W
            assert d2["source_height"] == FRAME_H
            assert d2["anchor_count"] == 5
            assert cap.meta_calls == calls_before

            # 校验覆写元数据已写入
            g2 = await client.call_tool("map_get", {"map_id": "derived_v2"})
            assert g2.structured_content["map"]["anchors"]["form_header"]["threshold"] == 0.9
            assert (
                g2.structured_content["map"]["anchors"]["form_header"]["description"]
                == "tighter threshold"
            )

            # 4. 无 capture_region 且无 base_map_id 且省略宽高 -> INVALID_ARG
            no_dim_args = _standard_save_args("no_dim_v1")
            no_dim_args["anchors"] = {}
            no_dim = await client.call_tool("map_save", no_dim_args)
            assert no_dim.structured_content["ok"] is False
            assert no_dim.structured_content["error_code"] == "INVALID_ARG"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5, 6, 7. map_run 可逆 2 边 E2E、起点不匹配、不可逆门禁拒绝与诊断图策略
# ---------------------------------------------------------------------------


def test_map_run_reversible_e2e_start_mismatch_gate_and_diagnostic_image(
    tmp_path: Path,
) -> None:
    maps_root = tmp_path / "maps"
    patches = _build_patches()
    all_scene = _render_scene(patches, list(_ANCHOR_REGIONS))
    form_scene = _render_scene(patches, ["form_header", "btn_open_confirm"])
    confirm_scene = _render_scene(patches, ["modal_header", "btn_submit"])

    cap = E2ECapture(all_scene)
    tx = HookedMockTransport()
    tx.connect()
    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "run_e2e.log",
        ),
        capture=cap,
        transport=tx,
    )

    async def _run() -> None:
        async with Client(server) as client:
            saved = (await client.call_tool("map_save", _standard_save_args("flow_v1"))).structured_content
            assert saved["ok"] is True
            revision = saved["revision"]

            # 1. 可逆 2 边 E2E：order_form -> confirm_dialog -> order_form
            #    在 click 后切到 confirm_dialog，在 hotkey(esc) 后切回 order_form，并推进 grab_seq
            def _after_cmd(cmd: str, params: dict[str, Any] | None) -> None:
                if cmd == "click":
                    cap.set_scene(confirm_scene, bump_seq=True)
                elif cmd == "hotkey" and (params or {}).get("keys") == ["esc"]:
                    cap.set_scene(form_scene, bump_seq=True)

            # 注意：_GuardedHidTransport 会在命令回执后立刻读一帧作为 post-cmd baseline，
            # 随后 wait_for_node_state 等待比 baseline 严格更新的 (session_gen, grab_seq)。
            # 用后台定时器或 auto_advance 在场景切换后持续推进序号即可模拟采集卡出帧。
            cap.set_scene(form_scene, bump_seq=True)
            cap.set_auto_advance(True)
            tx.after_command = _after_cmd

            run_ok = await client.call_tool(
                "map_run",
                {
                    "map_id": "flow_v1",
                    "edges": ["fill_and_open_confirm", "cancel_confirm"],
                    "params": {"order_code": "ORD-2026-001"},
                },
            )
            ok_data = run_ok.structured_content
            assert ok_data["ok"] is True
            assert ok_data["status"] == "completed"
            assert ok_data["completed_edges"] == 2
            assert ok_data["total_edges"] == 2
            assert ok_data["start_node"] == "order_form"
            assert ok_data["final_node"] == "order_form"
            assert ok_data["business_commands_sent"] >= 3
            # 成功时 0 B 图像（纯文本/JSON）
            assert not any(
                isinstance(b, mcp_types.ImageContent) for b in run_ok.content
            )
            typed_texts = [f["text"] for f in tx.sent_frames if f.get("cmd") == "type"]
            assert typed_texts == ["ORD-2026-001"]

            # 2. 起点不匹配 -> 0 HID、START_NODE_MISMATCH，且 include_screenshot_on_failure=True 附诊断图
            tx.after_command = None
            tx.sent_frames.clear()
            cap.set_scene(confirm_scene, bump_seq=True)
            mismatch_res = await client.call_tool(
                "map_run",
                {
                    "map_id": "flow_v1",
                    "edges": ["fill_and_open_confirm"],
                    "params": {"order_code": "ORD-002"},
                    "include_screenshot_on_failure": True,
                },
            )
            mm_data = mismatch_res.structured_content
            assert mm_data["ok"] is False
            assert mm_data["error_code"] == "START_NODE_MISMATCH"
            assert mm_data["business_commands_sent"] == 0
            assert mm_data["may_have_taken_effect"] is False
            assert _business_cmds(tx) == []
            assert any(
                isinstance(b, mcp_types.TextContent) for b in mismatch_res.content
            )
            assert any(
                isinstance(b, mcp_types.ImageContent) for b in mismatch_res.content
            )

            # 3. 不可逆边即使 allow_irreversible=True + 精确确认，也静态拒绝 IRREVERSIBLE_GATE_BLOCKED、0 HID、无诊断图
            tx.sent_frames.clear()
            cap.set_scene(confirm_scene, bump_seq=True)
            gate_res = await client.call_tool(
                "map_run",
                {
                    "map_id": "flow_v1",
                    "edges": ["submit_order"],
                    "allow_irreversible": True,
                    "confirm_irreversible_edges": ["submit_order"],
                    "confirm_map_revision": revision,
                    "include_screenshot_on_failure": True,
                },
            )
            gate_data = gate_res.structured_content
            assert gate_data["ok"] is False
            assert gate_data["status"] == "blocked"
            assert gate_data["error_code"] == "IRREVERSIBLE_GATE_BLOCKED"
            assert gate_data["failure_phase"] == "gate"
            assert gate_data["business_commands_sent"] == 0
            assert gate_data["may_have_taken_effect"] is False
            assert _business_cmds(tx) == []
            # gate 失败绝不附带诊断图
            assert not any(
                isinstance(b, mcp_types.ImageContent) for b in gate_res.content
            )

            # 4. 非法边 ID（参数领域错误）返回结构化失败而非崩溃服务
            bad_edge = await client.call_tool(
                "map_run",
                {
                    "map_id": "flow_v1",
                    "edges": ["nonexistent_edge"],
                },
            )
            be_data = bad_edge.structured_content
            assert be_data["ok"] is False
            assert be_data["status"] == "error"
            assert be_data["error_code"] == "INVALID_ARG"
            assert be_data["may_have_taken_effect"] is False
            assert be_data["business_commands_sent"] == 0

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 8. 只读 map_get(detect_current_node=True) 不等待 hid_exec_lock
# ---------------------------------------------------------------------------


def test_map_get_detect_does_not_wait_for_hid_exec_lock(tmp_path: Path) -> None:
    maps_root = tmp_path / "maps"
    patches = _build_patches()
    all_scene = _render_scene(patches, list(_ANCHOR_REGIONS))
    form_scene = _render_scene(patches, ["form_header", "btn_open_confirm"])

    cap = E2ECapture(all_scene)
    tx = HookedMockTransport()
    tx.connect()

    hid_entered = threading.Event()
    hid_release = threading.Event()

    def _slow_click(cmd: str, _params: dict[str, Any] | None) -> None:
        if cmd == "click":
            hid_entered.set()
            assert hid_release.wait(timeout=5.0)

    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "lock_free_get.log",
        ),
        capture=cap,
        transport=tx,
    )

    async def _run() -> None:
        async with Client(server) as client:
            saved = (
                await client.call_tool("map_save", _standard_save_args("ro_map_v1"))
            ).structured_content
            assert saved["ok"] is True
            cap.set_scene(form_scene, bump_seq=True)

            tx.on_command = _slow_click
            slow_task = asyncio.create_task(
                client.call_tool("mouse_click", {"x": 500, "y": 500})
            )
            # 等待慢速 mouse_click 真正进入 send_command 并持住 hid_exec_lock
            assert await asyncio.to_thread(hid_entered.wait, 2.0)

            try:
                t0 = time.monotonic()
                get_res = await asyncio.wait_for(
                    client.call_tool(
                        "map_get",
                        {
                            "map_id": "ro_map_v1",
                            "check_integrity": True,
                            "detect_current_node": True,
                        },
                    ),
                    timeout=1.5,
                )
                elapsed = time.monotonic() - t0
                assert elapsed < 1.5
                assert get_res.structured_content["ok"] is True
                assert get_res.structured_content["current_state"]["node_id"] == "order_form"
                assert not slow_task.done()
            finally:
                hid_release.set()

            click_res = await slow_task
            assert click_res.structured_content["ok"] is True

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 9. 日志脱敏与错误路径脱敏
# ---------------------------------------------------------------------------


def test_map_tools_logging_redaction_and_no_path_leak(tmp_path: Path) -> None:
    maps_root = tmp_path / "secret_maps_dir"
    log_path = tmp_path / "redaction.log"
    patches = _build_patches()
    all_scene = _render_scene(patches, list(_ANCHOR_REGIONS))
    confirm_scene = _render_scene(patches, ["modal_header", "btn_submit"])

    cap = E2ECapture(all_scene)
    tx = HookedMockTransport()
    tx.connect()
    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=log_path,
        ),
        capture=cap,
        transport=tx,
    )

    secret_title = "SECRET_TITLE_XYZ_999"
    secret_desc = "SECRET_DESC_ABC_888"
    secret_param_val = "TOP_SECRET_PASSWORD_777"
    secret_non_ascii = "秘密口令_NONASCII_666"
    secret_bad_id = "bad id with SECRET_MAPID_555"
    secret_bad_edge = "bad edge SECRET_EDGE_444"
    secret_type_err = "SECRET_TYPE_ERR_333"

    async def _run() -> None:
        async with Client(server) as client:
            # 1. map_save（含敏感 title/description）
            save_args = _standard_save_args(
                "redact_v1",
                title=secret_title,
                description=secret_desc,
                app_name="SECRET_APP_111",
            )
            save_res = await client.call_tool("map_save", save_args)
            assert save_res.structured_content["ok"] is True

            # 2. map_get（成功返回包含 map.json，但日志绝不能落盘 map 原文）
            get_res = await client.call_tool("map_get", {"map_id": "redact_v1"})
            assert get_res.structured_content["ok"] is True

            # 3. map_get 非法 map_id（含敏感串）
            bad_get = await client.call_tool("map_get", {"map_id": secret_bad_id})
            assert bad_get.structured_content["ok"] is False

            # 4. map_run 起点不匹配（含敏感 params 值 + 诊断图）
            cap.set_scene(confirm_scene, bump_seq=True)
            fail_run = await client.call_tool(
                "map_run",
                {
                    "map_id": "redact_v1",
                    "edges": ["fill_and_open_confirm"],
                    "params": {"order_code": secret_param_val},
                    "include_screenshot_on_failure": True,
                },
            )
            assert fail_run.structured_content["ok"] is False
            assert any(
                isinstance(b, mcp_types.ImageContent) for b in fail_run.content
            )

            # 5. map_run 非 ASCII 参数触发编译报错（绝不把非法字符原文写进日志）
            non_ascii_run = await client.call_tool(
                "map_run",
                {
                    "map_id": "redact_v1",
                    "edges": ["fill_and_open_confirm"],
                    "params": {"order_code": secret_non_ascii},
                },
            )
            assert non_ascii_run.structured_content["ok"] is False
            assert non_ascii_run.structured_content["error_code"] == "INVALID_ARG"

            # 6. map_run 非法 edge ID（含敏感串）
            bad_edge_run = await client.call_tool(
                "map_run",
                {
                    "map_id": "redact_v1",
                    "edges": [secret_bad_edge],
                },
            )
            assert bad_edge_run.structured_content["ok"] is False

            # 7. FastMCP 框架层类型校验异常（如 allow_irreversible 传入含敏感串的非 bool）
            with pytest.raises(ToolError):
                await client.call_tool(
                    "map_run",
                    {
                        "map_id": "redact_v1",
                        "edges": ["fill_and_open_confirm"],
                        "allow_irreversible": secret_type_err,
                    },
                )

            # 8. 破坏 maps_root 为普通文件/符号链接时，错误消息不得泄露绝对路径
            bad_root_file = tmp_path / "not_a_dir_maps_file"
            bad_root_file.write_text("x", encoding="utf-8")
            bad_server = create_server(
                Settings(
                    maps_dir=bad_root_file,
                    templates_dir=tmp_path / "tpls",
                    log_file=log_path,
                ),
                capture=cap,
                transport=tx,
            )
            async with Client(bad_server) as bad_client:
                bl = (await bad_client.call_tool("map_list", {})).structured_content
                assert bl["ok"] is False
                assert bl["error_code"] == "INVALID_ARG"
                assert str(bad_root_file) not in bl["message"]
                assert "<maps_root>" in bl["message"]

                bg = (
                    await bad_client.call_tool("map_get", {"map_id": "redact_v1"})
                ).structured_content
                assert bg["ok"] is False
                assert str(bad_root_file) not in bg["message"]

    asyncio.run(_run())

    raw_log_text = log_path.read_text(encoding="utf-8")
    for secret in (
        secret_title,
        secret_desc,
        "SECRET_APP_111",
        secret_param_val,
        secret_non_ascii,
        secret_bad_id,
        secret_bad_edge,
        secret_type_err,
        str(maps_root),
        str(tmp_path / "not_a_dir_maps_file"),
        "/9j/",  # JPEG base64 header
        "iVBOR",  # PNG base64 header
    ):
        assert secret not in raw_log_text, f"Secret leaked to log: {secret!r}"

    events = _parse_log_events(log_path)
    save_ev = next(e for e in events if e.get("tool") == "map_save")
    assert save_ev["params"]["title_len"] == len(secret_title)
    assert save_ev["params"]["description_len"] == len(secret_desc)
    assert save_ev["params"]["anchors_count"] == 5
    assert "anchors" not in save_ev["params"]

    get_evs = [e for e in events if e.get("tool") == "map_get" and e.get("ok") is True]
    assert len(get_evs) == 1
    assert "map" not in get_evs[0]["result"]
    assert get_evs[0]["result"]["anchor_count"] == 5

    run_evs = [e for e in events if e.get("tool") == "map_run"]
    # 含诊断图的那次失败调用必须记录图像摘要且不记录 message/diagnostics/edge_results
    diag_ev = next(
        e for e in run_evs if e.get("error_code") == "START_NODE_MISMATCH"
    )
    assert diag_ev["params"]["params"] == {
        "order_code": f"<redacted len={len(secret_param_val)}>"
    }
    assert "message" not in diag_ev["result"]
    assert "diagnostics" not in diag_ev["result"]
    assert "edge_results" not in diag_ev["result"]
    assert len(diag_ev["result"]["diagnostic_images"]) == 1
    assert diag_ev["result"]["diagnostic_images"][0]["type"] == "image"
    assert diag_ev["result"]["diagnostic_images"][0]["base64_chars"] > 100

    # 框架异常路径不记录 str(exc)（无 error 字段，只有 error_type 与 error_code）
    exc_evs = [e for e in run_evs if "error_type" in e]
    assert len(exc_evs) == 1
    assert "error" not in exc_evs[0]


# ---------------------------------------------------------------------------
# 10. maps_io_lock 串行化与并发安全 + release_all 急停代次打断 map_run
# ---------------------------------------------------------------------------


def test_maps_io_lock_serializes_concurrent_saves_and_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    maps_root = tmp_path / "maps"
    patches = _build_patches()
    all_scene = _render_scene(patches, list(_ANCHOR_REGIONS))
    cap = E2ECapture(all_scene)
    tx = HookedMockTransport()
    tx.connect()

    active_publishes = 0
    max_concurrent_publishes = 0
    probe_lock = threading.Lock()
    orig_publish = MapStore._publish

    def _slow_publish(self: MapStore, control_map: Any, *, png_bytes: Any) -> Path:
        nonlocal active_publishes, max_concurrent_publishes
        with probe_lock:
            active_publishes += 1
            if active_publishes > max_concurrent_publishes:
                max_concurrent_publishes = active_publishes
        try:
            time.sleep(0.08)
            return orig_publish(self, control_map, png_bytes=png_bytes)
        finally:
            with probe_lock:
                active_publishes -= 1

    monkeypatch.setattr(MapStore, "_publish", _slow_publish)

    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "concurrent_io.log",
        ),
        capture=cap,
        transport=tx,
    )

    async def _run() -> None:
        async with Client(server) as client:
            args_same = _standard_save_args("race_map_v1")
            args_other = _standard_save_args("race_map_v2")
            r1, r2, r3, rl = await asyncio.gather(
                client.call_tool("map_save", args_same),
                client.call_tool("map_save", args_same),
                client.call_tool("map_save", args_other),
                client.call_tool("map_list", {}),
            )
            same_results = [r1.structured_content, r2.structured_content]
            oks = [r for r in same_results if r["ok"] is True]
            fails = [r for r in same_results if r["ok"] is False]
            assert len(oks) == 1
            assert len(fails) == 1
            assert fails[0]["error_code"] == "MAP_ALREADY_EXISTS"
            assert r3.structured_content["ok"] is True
            assert rl.structured_content["ok"] is True

    asyncio.run(_run())
    # maps_io_lock 保证任何时刻最多只有一个 publish 进入发布区
    assert max_concurrent_publishes == 1


def test_release_all_stop_generation_cancels_map_run_during_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    maps_root = tmp_path / "maps"
    patches = _build_patches()
    all_scene = _render_scene(patches, list(_ANCHOR_REGIONS))
    form_scene = _render_scene(patches, ["form_header", "btn_open_confirm"])
    cap = E2ECapture(all_scene, auto_advance=True)
    tx = HookedMockTransport()
    tx.connect()

    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "stop_gen.log",
        ),
        capture=cap,
        transport=tx,
    )

    load_entered = threading.Event()
    load_continue = threading.Event()
    orig_load = MapStore.load_snapshot

    async def _run() -> None:
        async with Client(server) as client:
            saved = (
                await client.call_tool("map_save", _standard_save_args("stop_v1"))
            ).structured_content
            assert saved["ok"] is True
            cap.set_scene(form_scene, bump_seq=True)
            tx.sent_frames.clear()

            def _paused_load(self: MapStore, map_id: str) -> Any:
                load_entered.set()
                assert load_continue.wait(timeout=5.0)
                return orig_load(self, map_id)

            monkeypatch.setattr(MapStore, "load_snapshot", _paused_load)

            run_task = asyncio.create_task(
                client.call_tool(
                    "map_run",
                    {
                        "map_id": "stop_v1",
                        "edges": ["fill_and_open_confirm"],
                        "params": {"order_code": "ORD-CANCEL"},
                    },
                )
            )
            assert await asyncio.to_thread(load_entered.wait, 2.0)

            # 在 map_run 仍在加载快照、尚未获取 hid_exec_lock 时触发 release_all 推进急停代次
            rel = await client.call_tool("release_all", {})
            assert rel.structured_content["ok"] is True
            load_continue.set()

            res = await run_task
            data = res.structured_content
            assert data["ok"] is False
            assert data["status"] == "cancelled"
            assert data["error_code"] == "CANCELLED"
            assert data["business_commands_sent"] == 0
            assert data["may_have_taken_effect"] is False
            assert _business_cmds(tx) == []
            # precheck 阶段取消不附带诊断图
            assert not any(
                isinstance(b, mcp_types.ImageContent) for b in res.content
            )

    asyncio.run(_run())


def test_map_list_truncation_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai_peripheral_mcp.server as server_mod

    maps_root = tmp_path / "maps"
    patches = _build_patches()
    cap = E2ECapture(_render_scene(patches, list(_ANCHOR_REGIONS)))
    tx = HookedMockTransport()
    tx.connect()
    monkeypatch.setattr(server_mod, "DEFAULT_MAP_LIST_LIMIT", 2)

    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "truncate.log",
        ),
        capture=cap,
        transport=tx,
    )

    async def _run() -> None:
        async with Client(server) as client:
            for mid in ("map_c", "map_a", "map_b"):
                res = await client.call_tool("map_save", _standard_save_args(mid))
                assert res.structured_content["ok"] is True

            listed = (await client.call_tool("map_list", {})).structured_content
            assert listed["ok"] is True
            assert listed["maps_count"] == 2
            assert listed["truncated"] is True
            # 稳定按字典序排序
            assert [m["map_id"] for m in listed["maps"]] == ["map_a", "map_b"]

    asyncio.run(_run())


def test_map_get_structure_only_skips_png_and_detects_ambiguous(tmp_path: Path) -> None:
    maps_root = tmp_path / "maps"
    patches = _build_patches()
    all_scene = _render_scene(patches, list(_ANCHOR_REGIONS))
    cap = E2ECapture(all_scene)
    tx = HookedMockTransport()
    tx.connect()
    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "ambig_struct.log",
        ),
        capture=cap,
        transport=tx,
    )

    # 构造两节点可同时命中的地图（无 none_of 互斥）
    save_args = _standard_save_args("ambig_v1", include_irreversible=False)
    save_args["nodes"] = {
        "node_a": {"title": "A", "anchors": {"all_of": ["form_header"]}},
        "node_b": {"title": "B", "anchors": {"all_of": ["modal_header"]}},
    }
    save_args["anchors"] = {
        "form_header": save_args["anchors"]["form_header"],
        "modal_header": save_args["anchors"]["modal_header"],
    }
    save_args["edges"] = {
        "a_to_b": {
            "from_node": "node_a",
            "to_node": "node_b",
            "steps": [{"action": "sleep", "ms": 20}],
            "post_check": {"timeout_ms": 300, "poll_ms": 15, "settle_delay_ms": 0},
        }
    }

    async def _run() -> None:
        async with Client(server) as client:
            assert (await client.call_tool("map_save", save_args)).structured_content["ok"] is True

            # 两个锚点都在画面里 -> ambiguous，但顶层 ok=True 且 0 HID
            hid_before = len(_business_cmds(tx))
            cap.set_scene(_render_scene(patches, ["form_header", "modal_header"]))
            amb = (
                await client.call_tool(
                    "map_get",
                    {"map_id": "ambig_v1", "check_integrity": True, "detect_current_node": True},
                )
            ).structured_content
            assert amb["ok"] is True
            assert amb["current_state"]["status"] == "ambiguous"
            assert amb["current_state"]["error_code"] == "CURRENT_NODE_AMBIGUOUS"
            assert amb["current_state"]["matched_nodes"] == ["node_a", "node_b"]
            assert len(_business_cmds(tx)) == hid_before

            # 篡改磁盘锚点 PNG 字节：check_integrity=False 仍只读文档成功，check_integrity=True 报 ANCHOR_INTEGRITY_ERROR
            (maps_root / "ambig_v1" / "anchors" / "form_header.png").write_bytes(b"corrupted")
            light = (
                await client.call_tool(
                    "map_get",
                    {"map_id": "ambig_v1", "check_integrity": False, "detect_current_node": False},
                )
            ).structured_content
            assert light["ok"] is True
            assert light["integrity"]["level"] == "structure"
            assert light["integrity"]["ok"] is None

            full = (
                await client.call_tool(
                    "map_get",
                    {"map_id": "ambig_v1", "check_integrity": True, "detect_current_node": False},
                )
            ).structured_content
            assert full["ok"] is False
            assert full["error_code"] == "ANCHOR_INTEGRITY_ERROR"
            assert str(maps_root) not in full["message"]

    asyncio.run(_run())


def test_map_run_mid_execution_cancel_and_no_screenshot_option(tmp_path: Path) -> None:
    maps_root = tmp_path / "maps"
    patches = _build_patches()
    all_scene = _render_scene(patches, list(_ANCHOR_REGIONS))
    form_scene = _render_scene(patches, ["form_header", "btn_open_confirm"])
    confirm_scene = _render_scene(patches, ["modal_header", "btn_submit"])

    cap = E2ECapture(all_scene, auto_advance=True)
    tx = HookedMockTransport()
    tx.connect()
    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "mid_cancel.log",
        ),
        capture=cap,
        transport=tx,
    )

    save_args = _standard_save_args("slow_v1", include_irreversible=False)
    save_args["edges"]["slow_edge"] = {
        "from_node": "order_form",
        "to_node": "confirm_dialog",
        "steps": [
            {"action": "sleep", "ms": 2000},
            {"action": "click", "x": 100, "y": 100},
        ],
        "post_check": {"timeout_ms": 400, "poll_ms": 15, "settle_delay_ms": 0},
    }

    async def _run() -> None:
        async with Client(server) as client:
            assert (await client.call_tool("map_save", save_args)).structured_content["ok"] is True

            # 1. include_screenshot_on_failure=False 时，起点不匹配不附图像
            cap.set_scene(confirm_scene, bump_seq=True)
            no_img = await client.call_tool(
                "map_run",
                {
                    "map_id": "slow_v1",
                    "edges": ["slow_edge"],
                    "include_screenshot_on_failure": False,
                },
            )
            assert no_img.structured_content["ok"] is False
            assert no_img.structured_content["error_code"] == "START_NODE_MISMATCH"
            assert not any(
                isinstance(b, mcp_types.ImageContent) for b in no_img.content
            )

            # 2. 运行中途 sleep 时由 release_all 打断，后续 click 绝不下发
            cap.set_scene(form_scene, bump_seq=True)
            tx.sent_frames.clear()
            run_task = asyncio.create_task(
                client.call_tool(
                    "map_run",
                    {
                        "map_id": "slow_v1",
                        "edges": ["slow_edge"],
                        "include_screenshot_on_failure": False,
                    },
                )
            )
            await asyncio.sleep(0.08)
            rel = await client.call_tool("release_all", {})
            assert rel.structured_content["ok"] is True
            res = await run_task
            assert res.structured_content["ok"] is False
            assert res.structured_content["status"] == "cancelled"
            assert res.structured_content["error_code"] == "CANCELLED"
            assert _business_cmds(tx) == []

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 11. PERIPHERAL_MAX_MAP_EDGES 语义：限制单次 map_run 路径，不限制图资产总边数
# ---------------------------------------------------------------------------


def test_max_map_edges_limits_run_path_not_asset_graph(tmp_path: Path) -> None:
    """设计 §5.4/§9.1：max_map_edges 是单次 run 的显式路径上限，不是图的资产上限。

    图中可以有多条分支边供不同路径选择；MapStore 的资产 Schema 上限仍是
    MAX_MAP_EDGES=128。这里同时冻结 map_save 可保存 3 条边、map_get 完整性通过、
    但 2 条边的执行路径在配置 max_map_edges=1 时被 0 HID 拒绝。
    """
    maps_root = tmp_path / "maps"
    patches = _build_patches()
    cap = E2ECapture(_render_scene(patches, list(_ANCHOR_REGIONS)))
    tx = HookedMockTransport()
    tx.connect()
    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "max_edges.log",
            max_map_edges=1,
        ),
        capture=cap,
        transport=tx,
    )

    async def _run() -> None:
        async with Client(server) as client:
            saved = (
                await client.call_tool("map_save", _standard_save_args("branch_graph_v1"))
            ).structured_content
            assert saved["ok"] is True
            assert saved["edge_count"] == 3

            got = (
                await client.call_tool("map_get", {"map_id": "branch_graph_v1"})
            ).structured_content
            assert got["ok"] is True
            assert got["integrity"]["ok"] is True
            assert set(got["map"]["edges"]) == {
                "fill_and_open_confirm",
                "cancel_confirm",
                "submit_order",
            }

            tx.sent_frames.clear()
            too_long = await client.call_tool(
                "map_run",
                {
                    "map_id": "branch_graph_v1",
                    "edges": ["fill_and_open_confirm", "cancel_confirm"],
                    "params": {"order_code": "ORD-LIMIT-1"},
                },
            )
            data = too_long.structured_content
            assert data["ok"] is False
            assert data["status"] == "error"
            assert data["error_code"] == "INVALID_ARG"
            assert data["failure_phase"] == "precheck"
            assert data["business_commands_sent"] == 0
            assert data["may_have_taken_effect"] is False
            assert _business_cmds(tx) == []

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 12. 非领域异常必须落在地图工具错误边界内，不能变成框架 ToolError
# ---------------------------------------------------------------------------


def test_map_tools_wrap_non_domain_load_save_and_execute_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai_peripheral_mcp.server as server_mod

    maps_root = tmp_path / "maps"
    patches = _build_patches()
    cap = E2ECapture(_render_scene(patches, list(_ANCHOR_REGIONS)))
    tx = HookedMockTransport()
    tx.connect()
    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "internal_errors.log",
        ),
        capture=cap,
        transport=tx,
    )

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("boom-secret-SECRET_INTERNAL_999")

    async def _run() -> None:
        async with Client(server) as client:
            saved = (
                await client.call_tool("map_save", _standard_save_args("internal_v1"))
            ).structured_content
            assert saved["ok"] is True

            # map_get：快照加载的非领域异常 -> 结构化 INTERNAL_ERROR
            with monkeypatch.context() as m:
                m.setattr(MapStore, "load_snapshot", _boom)
                get_res = await client.call_tool(
                    "map_get", {"map_id": "internal_v1", "check_integrity": True}
                )
            get_data = get_res.structured_content
            assert get_data["ok"] is False
            assert get_data["error_code"] == "INTERNAL_ERROR"
            assert "boom-secret" not in get_data["message"]

            # map_save：保存过程的非领域异常 -> 结构化 INTERNAL_ERROR
            with monkeypatch.context() as m:
                m.setattr(MapStore, "save_new", _boom)
                save_res = await client.call_tool(
                    "map_save", _standard_save_args("internal_v2")
                )
            save_data = save_res.structured_content
            assert save_data["ok"] is False
            assert save_data["error_code"] == "INTERNAL_ERROR"
            assert "boom-secret" not in save_data["message"]

            # map_run：加载阶段的非领域异常 -> precheck、0 HID、非保守生效
            with monkeypatch.context() as m:
                m.setattr(MapStore, "load_snapshot", _boom)
                load_run = await client.call_tool(
                    "map_run",
                    {
                        "map_id": "internal_v1",
                        "edges": ["fill_and_open_confirm"],
                        "params": {"order_code": "ORD-INTERNAL"},
                    },
                )
            load_data = load_run.structured_content
            assert load_data["ok"] is False
            assert load_data["error_code"] == "INTERNAL_ERROR"
            assert load_data["failure_phase"] == "precheck"
            assert load_data["may_have_taken_effect"] is False
            assert load_data["business_commands_sent"] == 0
            assert "boom-secret" not in load_data["message"]

            # map_run：执行器抛非领域异常 -> 无法证明 0 HID，保守标记可能生效
            with monkeypatch.context() as m:
                m.setattr(server_mod, "execute_map_run", _boom)
                exec_run = await client.call_tool(
                    "map_run",
                    {
                        "map_id": "internal_v1",
                        "edges": ["fill_and_open_confirm"],
                        "params": {"order_code": "ORD-INTERNAL"},
                    },
                )
            exec_data = exec_run.structured_content
            assert exec_data["ok"] is False
            assert exec_data["error_code"] == "INTERNAL_ERROR"
            assert exec_data["failure_phase"] == "execute"
            assert exec_data["may_have_taken_effect"] is True
            assert exec_data["diagnostics"]["effect_state_unknown"] is True
            assert "boom-secret" not in exec_data["message"]

    asyncio.run(_run())

    log_text = (tmp_path / "internal_errors.log").read_text(encoding="utf-8")
    assert "boom-secret-SECRET_INTERNAL_999" not in log_text


def test_map_run_execute_phase_errors_keep_effect_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """执行器异常逃逸按实际派发/释放/效果状态上报，不得回落到 precheck/0 HID 模板。"""
    import ai_peripheral_mcp.server as server_mod
    from ai_peripheral_mcp.control_map import ControlMapError, MapErrorCode
    from ai_peripheral_mcp.protocol import ErrorCode, ProtocolError, TransportError

    maps_root = tmp_path / "maps"
    patches = _build_patches()
    cap = E2ECapture(_render_scene(patches, list(_ANCHOR_REGIONS)))
    tx = HookedMockTransport()
    tx.connect()
    server = create_server(
        Settings(
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "execute_domain.log",
        ),
        capture=cap,
        transport=tx,
    )

    def _fake_after_dispatch(exc: BaseException) -> Any:
        def _run(*_args: Any, **kwargs: Any) -> Any:
            transport = kwargs["transport"]
            transport.send_command("move", {"x": 100, "y": 100})
            raise exc

        return _run

    async def _run() -> None:
        async with Client(server) as client:
            saved = (
                await client.call_tool("map_save", _standard_save_args("domain_v1"))
            ).structured_content
            assert saved["ok"] is True

            # 已派发 1 条业务 HID 后抛 ControlMapError：保留原错误码，但按执行阶段保守上报。
            tx.sent_frames.clear()
            with monkeypatch.context() as m:
                m.setattr(
                    server_mod,
                    "execute_map_run",
                    _fake_after_dispatch(
                        ControlMapError(
                            MapErrorCode.INVALID_ARG, "post-hid control map failure"
                        )
                    ),
                )
                res = await client.call_tool(
                    "map_run",
                    {
                        "map_id": "domain_v1",
                        "edges": ["fill_and_open_confirm"],
                        "params": {"order_code": "ORD-DOMAIN"},
                    },
                )
            data = res.structured_content
            assert data["ok"] is False
            assert data["error_code"] == "INVALID_ARG"
            assert data["failure_phase"] == "execute"
            assert data["business_commands_sent"] == 1
            assert data["may_have_taken_effect"] is True
            assert data["failed_step_may_have_taken_effect"] is True
            assert data["release_all_attempted"] is True
            assert data["release_all_succeeded"] is True
            assert data["diagnostics"]["effect_state_unknown"] is True
            assert data["diagnostics"]["dispatch_attempts"] == 1
            assert [f["cmd"] for f in _business_cmds(tx)] == ["move"]
            assert any(f["cmd"] == "release_all" for f in tx.sent_frames)
            # 执行阶段失败默认附诊断图。
            assert any(isinstance(b, mcp_types.ImageContent) for b in res.content)

            # 已派发 1 条业务 HID 后抛 ProtocolError：同样不得声称 0 HID；关闭截图开关时不附图。
            tx.sent_frames.clear()
            with monkeypatch.context() as m:
                m.setattr(
                    server_mod,
                    "execute_map_run",
                    _fake_after_dispatch(
                        ProtocolError(
                            ErrorCode.INVALID_JSON, "post-hid protocol failure"
                        )
                    ),
                )
                res = await client.call_tool(
                    "map_run",
                    {
                        "map_id": "domain_v1",
                        "edges": ["fill_and_open_confirm"],
                        "params": {"order_code": "ORD-DOMAIN"},
                        "include_screenshot_on_failure": False,
                    },
                )
            data = res.structured_content
            assert data["ok"] is False
            assert data["error_code"] == "INVALID_JSON"
            assert data["failure_phase"] == "execute"
            assert data["business_commands_sent"] == 1
            assert data["may_have_taken_effect"] is True
            assert data["release_all_attempted"] is True
            assert not any(isinstance(b, mcp_types.ImageContent) for b in res.content)

            # 未知执行异常同样走执行阶段模板并附图。
            tx.sent_frames.clear()
            with monkeypatch.context() as m:
                m.setattr(
                    server_mod,
                    "execute_map_run",
                    _fake_after_dispatch(RuntimeError("unknown execute failure")),
                )
                res = await client.call_tool(
                    "map_run",
                    {
                        "map_id": "domain_v1",
                        "edges": ["fill_and_open_confirm"],
                        "params": {"order_code": "ORD-DOMAIN"},
                    },
                )
            data = res.structured_content
            assert data["ok"] is False
            assert data["error_code"] == "INTERNAL_ERROR"
            assert data["failure_phase"] == "execute"
            assert data["may_have_taken_effect"] is True
            assert data["release_all_attempted"] is True
            assert any(isinstance(b, mcp_types.ImageContent) for b in res.content)

            # 传输层已尝试过释放：沿用其历史，不得重复补发或覆盖成功结果。
            tx.sent_frames.clear()
            with monkeypatch.context() as m:
                m.setattr(
                    server_mod,
                    "execute_map_run",
                    _fake_after_dispatch(
                        TransportError(
                            ErrorCode.SERIAL_TIMEOUT,
                            "post-hid serial timeout",
                            may_have_taken_effect=True,
                            release_all_attempted=True,
                            release_all_succeeded=True,
                        )
                    ),
                )
                res = await client.call_tool(
                    "map_run",
                    {
                        "map_id": "domain_v1",
                        "edges": ["fill_and_open_confirm"],
                        "params": {"order_code": "ORD-DOMAIN"},
                        "include_screenshot_on_failure": False,
                    },
                )
            data = res.structured_content
            assert data["ok"] is False
            assert data["error_code"] == "SERIAL_TIMEOUT"
            assert data["failure_phase"] == "execute"
            assert data["business_commands_sent"] == 1
            assert data["may_have_taken_effect"] is True
            assert data["release_all_attempted"] is True
            assert data["release_all_succeeded"] is True
            assert not any(f["cmd"] == "release_all" for f in tx.sent_frames)

            # 传输层明确 may_have_taken_effect=False（写前断连）：
            # 即使发生了派发尝试，也不得误报步骤/顶层已生效。
            tx.sent_frames.clear()

            def _prewrite_fail(
                cmd: str,
                params: dict[str, Any] | None = None,
                *,
                timeout_s: float | None = None,
            ) -> TransportResponse:
                raise TransportError(
                    ErrorCode.SERIAL_DISCONNECTED,
                    "pre-write serial disconnect",
                    may_have_taken_effect=False,
                )

            def _fake_dispatch_then_propagate(*_args: Any, **kwargs: Any) -> Any:
                kwargs["transport"].send_command("move", {"x": 100, "y": 100})

            with monkeypatch.context() as m:
                m.setattr(tx, "send_command", _prewrite_fail)
                m.setattr(
                    server_mod, "execute_map_run", _fake_dispatch_then_propagate
                )
                res = await client.call_tool(
                    "map_run",
                    {
                        "map_id": "domain_v1",
                        "edges": ["fill_and_open_confirm"],
                        "params": {"order_code": "ORD-DOMAIN"},
                        "include_screenshot_on_failure": False,
                    },
                )
            data = res.structured_content
            assert data["ok"] is False
            assert data["error_code"] == "SERIAL_DISCONNECTED"
            assert data["failure_phase"] == "execute"
            assert data["business_commands_sent"] == 0
            assert data["may_have_taken_effect"] is False
            assert data["failed_step_may_have_taken_effect"] is False
            assert data["diagnostics"]["effect_state_unknown"] is False
            assert data["release_all_attempted"] is True
            assert _business_cmds(tx) == []

            # 执行器静态校验阶段（0 派发）抛 ControlMapError：仍可证明 0 HID。
            tx.sent_frames.clear()
            unknown_edge = await client.call_tool(
                "map_run",
                {
                    "map_id": "domain_v1",
                    "edges": ["no_such_edge"],
                },
            )
            data = unknown_edge.structured_content
            assert data["ok"] is False
            assert data["error_code"] == "INVALID_ARG"
            assert data["failure_phase"] == "precheck"
            assert data["business_commands_sent"] == 0
            assert data["may_have_taken_effect"] is False
            assert data["release_all_attempted"] is False
            assert _business_cmds(tx) == []

    asyncio.run(_run())


def test_map_run_wraps_owned_mock_readiness_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai_peripheral_mcp.server as server_mod

    class _FailingReadyCapture(MockCapture):
        """lifespan 首次 start 成功，随后 status 始终为未就绪，第二次 start 抛错。"""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.start_calls = 0

        def start(self) -> None:
            self.start_calls += 1
            if self.start_calls > 1:
                raise RuntimeError("readiness-secret-SECRET_READY_888")
            super().start()

        def status(self) -> CaptureStatus:
            st = super().status()
            return CaptureStatus(
                ready=False,
                backend=st.backend,
                frame_width=st.frame_width,
                frame_height=st.frame_height,
                detail="forced-not-ready",
            )

    maps_root = tmp_path / "maps"
    patches = _build_patches()
    # 先用正常路径落一张地图，避免让待测 readiness 失败影响保存。
    draft_payload = _standard_save_args("ready_v1")
    draft_payload.pop("dry_run", None)
    draft_payload["source_width"] = FRAME_W
    draft_payload["source_height"] = FRAME_H
    MapStore(maps_root).save_new(
        parse_map_draft(draft_payload),
        patches,
        capture_frame_size=(FRAME_W, FRAME_H),
    )
    monkeypatch.setattr(server_mod, "MockCapture", _FailingReadyCapture)
    server = create_server(
        Settings(
            mode="mock",
            maps_dir=maps_root,
            templates_dir=tmp_path / "tpls",
            log_file=tmp_path / "readiness.log",
        )
    )

    async def _run() -> None:
        async with Client(server) as client:
            res = await client.call_tool(
                "map_run",
                {
                    "map_id": "ready_v1",
                    "edges": ["fill_and_open_confirm"],
                    "params": {"order_code": "ORD-READY"},
                },
            )
            data = res.structured_content
            assert data["ok"] is False
            assert data["error_code"] == "INTERNAL_ERROR"
            assert data["failure_phase"] == "precheck"
            assert data["business_commands_sent"] == 0
            assert data["may_have_taken_effect"] is False
            assert "readiness-secret" not in data["message"]

    asyncio.run(_run())
    log_text = (tmp_path / "readiness.log").read_text(encoding="utf-8")
    assert "readiness-secret-SECRET_READY_888" not in log_text
