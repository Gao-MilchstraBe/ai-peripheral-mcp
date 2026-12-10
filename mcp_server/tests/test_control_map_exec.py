"""控制地图 Phase 2 PR2：节点判定、等待与按边执行器单元测试。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np
import pytest

from ai_peripheral_mcp.capture.base import (
    CapturedFrame,
    CaptureStatus,
    ScreenCapture,
)
from ai_peripheral_mcp.control_map import (
    ControlMapError,
    MapErrorCode,
    MapSnapshot,
    MapStore,
    NodeAnchorRef,
    NodeSpec,
    PostCheckSpec,
    detect_current_node,
    evaluate_node_state,
    execute_map_run,
    parse_map_draft,
    wait_for_node_state,
)
from ai_peripheral_mcp.protocol import (
    ErrorCode,
    ProtocolError,
    TransportError,
    TransportResponse,
    region_to_pixel_box,
)
from ai_peripheral_mcp.transport.base import HidTransport, TransportStatus
from ai_peripheral_mcp.transport.mock_tx import MockTransport


# ---------------------------------------------------------------------------
# 合成画面与测试夹具
# ---------------------------------------------------------------------------

FRAME_W = 320
FRAME_H = 240

# 6 个互不重叠的锚点裁剪区域（归一化 0..1000）与对应的像素放置框
_ANCHOR_REGIONS: dict[str, tuple[int, int, int, int]] = {
    "form_header": (0, 0, 125, 125),
    "btn_open_confirm": (0, 400, 125, 525),
    "modal_header": (300, 0, 425, 125),
    "btn_submit": (300, 400, 425, 525),
    "badge_submitted": (600, 0, 725, 125),
    "badge_error": (600, 400, 725, 525),
}

_SEARCH_REGIONS: dict[str, list[int]] = {
    "form_header": [0, 0, 220, 220],
    "btn_open_confirm": [0, 350, 220, 620],
    "modal_header": [260, 0, 480, 220],
    "btn_submit": [260, 350, 480, 620],
    "badge_submitted": [560, 0, 780, 220],
    "badge_error": [560, 350, 780, 620],
}


def _textured_bg(width: int = FRAME_W, height: int = FRAME_H) -> np.ndarray:
    ys, xs = np.mgrid[0:height, 0:width]
    b = ((xs * 3 + ys * 5) % 90 + 20).astype(np.uint8)
    g = ((xs * 7 + ys * 2) % 90 + 20).astype(np.uint8)
    r = ((xs * 5 + ys * 11) % 90 + 20).astype(np.uint8)
    return np.stack([b, g, r], axis=2)


def _distinct_patch(width: int, height: int, variant: int) -> np.ndarray:
    """构造互相差异显著且方差远大于 MIN_TEMPLATE_STD 的合成控件块。"""
    palettes = [
        ((30, 60, 220), (245, 245, 245), (20, 230, 80)),
        ((210, 80, 30), (255, 230, 40), (30, 30, 220)),
        ((40, 190, 60), (20, 20, 20), (240, 240, 240)),
        ((180, 40, 200), (240, 240, 240), (40, 220, 220)),
        ((40, 170, 230), (30, 30, 30), (230, 40, 160)),
        ((20, 30, 180), (250, 250, 60), (250, 250, 250)),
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


def _build_anchor_patches() -> dict[str, np.ndarray]:
    patches: dict[str, np.ndarray] = {}
    for idx, (anchor_id, region) in enumerate(_ANCHOR_REGIONS.items()):
        left, top, right, bottom = region_to_pixel_box(region, FRAME_W, FRAME_H)
        patches[anchor_id] = _distinct_patch(right - left, bottom - top, idx)
    return patches


def _render_scene(
    patches: dict[str, np.ndarray],
    present_anchors: list[str],
    *,
    width: int = FRAME_W,
    height: int = FRAME_H,
    extra_placements: list[tuple[str, int, int]] | None = None,
) -> np.ndarray:
    canvas = _textured_bg(width, height)
    if width == FRAME_W and height == FRAME_H:
        for aid in present_anchors:
            left, top, right, bottom = region_to_pixel_box(
                _ANCHOR_REGIONS[aid], FRAME_W, FRAME_H
            )
            canvas[top:bottom, left:right] = patches[aid]
    if extra_placements:
        for aid, px, py in extra_placements:
            p = patches[aid]
            ph, pw = p.shape[:2]
            canvas[py : py + ph, px : px + pw] = p
    return canvas


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt

    def sleep(self, dt: float) -> None:
        self.slept.append(dt)
        self.now += dt


class ProgrammableCapture(ScreenCapture):
    """支持状态切换、帧序号控制、陈旧时间戳和分辨率突变的测试采集桩。"""

    def __init__(
        self,
        initial_frame: np.ndarray,
        *,
        clock: Callable[[], float],
        auto_advance_seq: bool = True,
        session_gen: int = 1,
        grab_seq: int = 1,
    ) -> None:
        self._frame = initial_frame.copy()
        self._clock = clock
        self._auto_advance_seq = auto_advance_seq
        self._session_gen = session_gen
        self._grab_seq = grab_seq
        self._captured_monotonic_override: float | None = None
        self._age_offset_s: float = 0.0
        self._error: str | None = None
        self._scripted: list[CapturedFrame] | None = None
        self._script_idx = 0
        self.on_get_meta: Callable[[int], None] | None = None
        self.meta_calls = 0

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    def status(self) -> CaptureStatus:
        return CaptureStatus(
            ready=self._error is None,
            backend="prog_stub",
            frame_width=int(self._frame.shape[1]),
            frame_height=int(self._frame.shape[0]),
            detail=self._error or "ok",
        )

    def set_scene(
        self,
        frame: np.ndarray,
        *,
        bump_seq: bool = True,
        session_gen: int | None = None,
        grab_seq: int | None = None,
        age_offset_s: float = 0.0,
    ) -> None:
        self._scripted = None
        self._frame = frame.copy()
        self._age_offset_s = age_offset_s
        self._captured_monotonic_override = None
        if session_gen is not None:
            self._session_gen = session_gen
        if grab_seq is not None:
            self._grab_seq = grab_seq
        elif bump_seq:
            self._grab_seq += 1

    def set_scripted(self, frames: list[CapturedFrame]) -> None:
        self._scripted = list(frames)
        self._script_idx = 0

    def set_error(self, message: str | None) -> None:
        self._error = message

    def set_age_offset(self, age_offset_s: float) -> None:
        self._age_offset_s = age_offset_s

    def get_latest_frame(self) -> np.ndarray:
        return self.get_latest_frame_meta().frame

    def get_latest_frame_meta(self) -> CapturedFrame:
        self.meta_calls += 1
        if self.on_get_meta is not None:
            self.on_get_meta(self.meta_calls)
        if self._error is not None:
            raise RuntimeError(self._error)
        if self._scripted is not None:
            idx = min(self._script_idx, len(self._scripted) - 1)
            item = self._scripted[idx]
            if self._script_idx < len(self._scripted) - 1:
                self._script_idx += 1
            return item
        if self._auto_advance_seq:
            self._grab_seq += 1
        ts = (
            self._captured_monotonic_override
            if self._captured_monotonic_override is not None
            else self._clock() - self._age_offset_s
        )
        return CapturedFrame(
            frame=self._frame.copy(),
            session_gen=self._session_gen,
            grab_seq=self._grab_seq,
            captured_monotonic=ts,
        )


class ScriptedTransport(HidTransport):
    """记录所有业务指令与清理指令，并在派发时触发界面转换或注入故障的测试传输桩。"""

    def __init__(
        self,
        *,
        connected: bool = True,
        usb_mounted: bool = True,
        on_send: Callable[[str, dict[str, Any] | None, int], TransportResponse | None]
        | None = None,
        release_all_ok: bool = True,
    ) -> None:
        self._connected = connected
        self._usb_mounted = usb_mounted
        self._on_send = on_send
        self._release_all_ok = release_all_ok
        self.sent: list[tuple[str, dict[str, Any] | None]] = []
        self.release_all_calls = 0
        self._next_id = 1

    @property
    def business_commands(self) -> list[tuple[str, dict[str, Any] | None]]:
        return [
            item for item in self.sent if item[0] not in {"ping", "release_all"}
        ]

    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def status(self) -> TransportStatus:
        return TransportStatus(
            connected=self._connected,
            backend="scripted",
            usb_mounted=self._usb_mounted,
            fw_version="0.1.0",
        )

    def send_command(
        self,
        cmd: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> TransportResponse:
        call_index = len(self.sent)
        self.sent.append((cmd, dict(params) if params is not None else None))
        req_id = self._next_id
        self._next_id += 1
        if self._on_send is not None:
            custom = self._on_send(cmd, params, call_index)
            if custom is not None:
                return custom
        return TransportResponse(id=req_id, ok=True)

    def release_all_best_effort(self) -> TransportResponse | None:
        self.release_all_calls += 1
        self.sent.append(("release_all", None))
        if not self._release_all_ok:
            return None
        return TransportResponse(id=self._next_id, ok=True)


def _fixed_now() -> datetime:
    return datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def _build_workflow_snapshot(
    tmp_path: Path,
    *,
    map_id: str = "erp_demo_v1",
    extra_nodes: dict[str, Any] | None = None,
    extra_edges: dict[str, Any] | None = None,
    post_check: dict[str, Any] | None = None,
) -> tuple[MapSnapshot, dict[str, np.ndarray]]:
    patches = _build_anchor_patches()
    pc = post_check or {"timeout_ms": 500, "poll_ms": 50, "settle_delay_ms": 50}
    anchors_payload: dict[str, Any] = {}
    for aid, region in _ANCHOR_REGIONS.items():
        anchors_payload[aid] = {
            "source": {"kind": "capture_region", "region": list(region)},
            "search_region": list(_SEARCH_REGIONS[aid]),
            "threshold": 0.9,
            "ambiguity_margin": 0.05,
        }

    nodes: dict[str, Any] = {
        "order_form": {
            "title": "Order Form",
            "anchors": {
                "all_of": ["form_header", "btn_open_confirm"],
                "none_of": ["modal_header"],
            },
        },
        "confirm_dialog": {
            "title": "Confirm Dialog",
            "anchors": {
                "all_of": ["modal_header"],
                "none_of": ["badge_submitted"],
            },
        },
        "order_submitted": {
            "title": "Order Submitted",
            "irreversible": True,
            "anchors": {
                "all_of": ["badge_submitted"],
                "none_of": ["modal_header"],
            },
        },
        "error_dialog": {
            "title": "Error Dialog",
            "anchors": {
                "all_of": ["badge_error"],
                "none_of": ["badge_submitted"],
            },
        },
    }
    if extra_nodes:
        nodes.update(extra_nodes)

    edges: dict[str, Any] = {
        "fill_and_open_confirm": {
            "from_node": "order_form",
            "to_node": "confirm_dialog",
            "params_schema": {
                "order_code": {"type": "ascii", "max_len": 32, "required": True}
            },
            "steps": [
                {"action": "click", "x": 200, "y": 200},
                {"action": "type", "text_param": "order_code"},
                {"action": "locate_and_click", "anchor_id": "btn_open_confirm"},
            ],
            "post_check": dict(pc),
        },
        "open_confirm_only": {
            "from_node": "order_form",
            "to_node": "confirm_dialog",
            "steps": [
                {"action": "locate_and_click", "anchor_id": "btn_open_confirm"},
            ],
            "post_check": dict(pc),
        },
        "submit_order": {
            "from_node": "confirm_dialog",
            "to_node": "order_submitted",
            "irreversible": True,
            "steps": [
                {"action": "locate_and_click", "anchor_id": "btn_submit"},
            ],
            "post_check": dict(pc),
        },
        "submit_by_target_node_irrev": {
            "from_node": "confirm_dialog",
            "to_node": "order_submitted",
            "irreversible": False,  # 目标节点 irreversible=True 同样触发不可逆门禁
            "steps": [
                {"action": "locate_and_click", "anchor_id": "btn_submit"},
            ],
            "post_check": dict(pc),
        },
        "dismiss_error": {
            "from_node": "error_dialog",
            "to_node": "order_form",
            "steps": [{"action": "key_press", "keys": ["esc"]}],
            "post_check": dict(pc),
        },
        "back_to_form": {
            "from_node": "confirm_dialog",
            "to_node": "order_form",
            "steps": [{"action": "key_press", "keys": ["esc"]}],
            "post_check": dict(pc),
        },
        "observe_only_edge": {
            "from_node": "order_form",
            "to_node": "confirm_dialog",
            "steps": [{"action": "sleep", "ms": 20}],
            "post_check": dict(pc),
        },
        "after_submit_noop": {
            "from_node": "order_submitted",
            "to_node": "order_form",
            "steps": [{"action": "click", "x": 100, "y": 100}],
            "post_check": dict(pc),
        },
    }
    if extra_edges:
        edges.update(extra_edges)

    payload = {
        "map_id": map_id,
        "title": "ERP Demo Map",
        "description": "PR2 executor test fixture",
        "app_name": "erp",
        "source_width": FRAME_W,
        "source_height": FRAME_H,
        "anchors": anchors_payload,
        "nodes": nodes,
        "edges": edges,
    }
    store = MapStore(tmp_path / "maps")
    store.save_new(
        parse_map_draft(payload),
        patches,
        capture_frame_size=(FRAME_W, FRAME_H),
        now=_fixed_now(),
    )
    return store.load_snapshot(map_id), patches


# ---------------------------------------------------------------------------
# 1. evaluate_node_state 与 detect_current_node
# ---------------------------------------------------------------------------


def test_evaluate_node_state_all_of_none_of_ambiguity_and_overrides(
    tmp_path: Path,
) -> None:
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    assert snapshot.control_map is not None
    order_node = snapshot.control_map.nodes["order_form"]

    # 1. all_of 全部 found 且 none_of 全部 not_found -> 匹配
    frame_ok = _render_scene(patches, ["form_header", "btn_open_confirm"])
    ev_ok = evaluate_node_state(frame_ok, order_node, snapshot)
    assert ev_ok.matched is True
    assert ev_ok.all_of_passed is True
    assert ev_ok.none_of_passed is True
    assert ev_ok.min_all_of_score is not None and ev_ok.min_all_of_score > 0.99
    assert ev_ok.ambiguous_anchors == ()

    # 2. all_of 缺失一个 -> 不匹配，不抛异常
    frame_missing = _render_scene(patches, ["form_header"])
    ev_miss = evaluate_node_state(frame_missing, order_node, snapshot)
    assert ev_miss.matched is False
    assert ev_miss.all_of_passed is False
    assert ev_miss.anchor_results["btn_open_confirm"].status == "not_found"

    # 3. none_of 存在 -> 不匹配
    frame_blocked = _render_scene(
        patches, ["form_header", "btn_open_confirm", "modal_header"]
    )
    ev_none = evaluate_node_state(frame_blocked, order_node, snapshot)
    assert ev_none.matched is False
    assert ev_none.all_of_passed is True
    assert ev_none.none_of_passed is False
    assert ev_none.anchor_results["modal_header"].status == "found"

    # 4. all_of 中出现歧义（同一搜索区域放两个相同按钮）-> 保守判不通过
    amb_all_node = NodeSpec(
        node_id="amb_all",
        title="Amb",
        description="",
        irreversible=False,
        all_of=(
            NodeAnchorRef(
                anchor_id="form_header",
                search_region=(0, 0, 1000, 1000),
                threshold=0.9,
                ambiguity_margin=0.05,
            ),
        ),
        none_of=(),
    )
    frame_dup_header = _render_scene(
        patches, ["form_header"], extra_placements=[("form_header", 200, 100)]
    )
    ev_amb_all = evaluate_node_state(frame_dup_header, amb_all_node, snapshot)
    assert ev_amb_all.matched is False
    assert ev_amb_all.all_of_passed is False
    assert ev_amb_all.anchor_results["form_header"].status == "ambiguous"
    assert ev_amb_all.ambiguous_anchors == ("form_header",)

    # 5. none_of 中出现歧义 -> 保守判不通过（不能当成 not_found）
    amb_none_node = NodeSpec(
        node_id="amb_none",
        title="AmbNone",
        description="",
        irreversible=False,
        all_of=(NodeAnchorRef(anchor_id="btn_open_confirm"),),
        none_of=(
            NodeAnchorRef(
                anchor_id="modal_header",
                search_region=(0, 0, 1000, 1000),
                threshold=0.9,
                ambiguity_margin=0.05,
            ),
        ),
    )
    frame_dup_modal = _render_scene(
        patches,
        ["btn_open_confirm", "modal_header"],
        extra_placements=[("modal_header", 200, 150)],
    )
    ev_amb_none = evaluate_node_state(frame_dup_modal, amb_none_node, snapshot)
    assert ev_amb_none.matched is False
    assert ev_amb_none.none_of_passed is False
    assert ev_amb_none.anchor_results["modal_header"].status == "ambiguous"

    # 6. NodeAnchorRef 覆写 search_region / threshold 优先生效
    shifted_frame = _render_scene(
        patches, [], extra_placements=[("form_header", 220, 160)]
    )
    default_node = NodeSpec(
        node_id="default_roi",
        title="",
        description="",
        irreversible=False,
        all_of=(NodeAnchorRef(anchor_id="form_header"),),
        none_of=(),
    )
    override_node = NodeSpec(
        node_id="override_roi",
        title="",
        description="",
        irreversible=False,
        all_of=(
            NodeAnchorRef(
                anchor_id="form_header",
                search_region=(600, 500, 1000, 1000),
                threshold=0.95,
            ),
        ),
        none_of=(),
    )
    assert evaluate_node_state(shifted_frame, default_node, snapshot).matched is False
    assert evaluate_node_state(shifted_frame, override_node, snapshot).matched is True

    # 7. 快照模板缺失属于完整性错误，必须抛 ControlMapError/ProtocolError，不能静默 not_found
    broken_node = NodeSpec(
        node_id="broken",
        title="",
        description="",
        irreversible=False,
        all_of=(NodeAnchorRef(anchor_id="nonexistent_anchor"),),
        none_of=(),
    )
    with pytest.raises((ControlMapError, ProtocolError)):
        evaluate_node_state(frame_ok, broken_node, snapshot)

    broken_snapshot = replace(snapshot, anchors={})
    with pytest.raises((ControlMapError, ProtocolError)):
        evaluate_node_state(frame_ok, order_node, broken_snapshot)


def test_detect_current_node_unique_unknown_and_ambiguous(tmp_path: Path) -> None:
    snapshot, patches = _build_workflow_snapshot(tmp_path)

    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    d1 = detect_current_node(f_form, snapshot)
    assert d1.status == "matched"
    assert d1.node_id == "order_form"
    assert d1.matched_nodes == ("order_form",)
    assert d1.error_code is None

    f_empty = _render_scene(patches, [])
    d0 = detect_current_node(f_empty, snapshot)
    assert d0.status == "unknown"
    assert d0.node_id is None
    assert d0.error_code == MapErrorCode.CURRENT_NODE_UNKNOWN.value

    # 同时满足 confirm_dialog (modal_header, !badge_submitted) 与 error_dialog (badge_error, !badge_submitted)
    f_both = _render_scene(patches, ["modal_header", "badge_error"])
    d2 = detect_current_node(f_both, snapshot)
    assert d2.status == "ambiguous"
    assert d2.node_id is None
    assert d2.matched_nodes == ("confirm_dialog", "error_dialog")
    assert d2.error_code == MapErrorCode.CURRENT_NODE_AMBIGUOUS.value


# ---------------------------------------------------------------------------
# 2. wait_for_node_state
# ---------------------------------------------------------------------------


def test_wait_for_node_state_strict_seq_settle_age_cancel_and_diagnosis(
    tmp_path: Path,
) -> None:
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    assert snapshot.control_map is not None
    target_confirm = snapshot.control_map.nodes["confirm_dialog"]

    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])
    f_error = _render_scene(patches, ["badge_error"])
    f_empty = _render_scene(patches, [])

    # 1. 只接受 (session_gen, grab_seq) 严格大于基线的新帧，且遵守 settle_delay_ms
    clock = FakeClock(100.0)
    cap = ProgrammableCapture(f_form, clock=clock, auto_advance_seq=False)
    cap.set_scripted(
        [
            CapturedFrame(f_confirm, session_gen=1, grab_seq=10, captured_monotonic=100.1),  # == baseline，跳过
            CapturedFrame(f_confirm, session_gen=1, grab_seq=9, captured_monotonic=100.15),  # < baseline，跳过
            CapturedFrame(f_form, session_gen=1, grab_seq=11, captured_monotonic=100.2),     # 新帧但不匹配
            CapturedFrame(f_confirm, session_gen=2, grab_seq=1, captured_monotonic=100.25),  # 新 session_gen > baseline，命中
        ]
    )
    res = wait_for_node_state(
        cap,
        snapshot,
        target_confirm,
        baseline_seq=(1, 10),
        post_check=PostCheckSpec(timeout_ms=1000, poll_ms=50, settle_delay_ms=100),
        max_frame_age_s=1.0,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert res.ok is True
    assert res.status == "satisfied"
    assert res.samples == 2
    assert res.may_have_taken_effect is False
    assert clock.slept[0] == pytest.approx(0.1)
    assert res.last_frame is not None and (res.last_frame.session_gen, res.last_frame.grab_seq) == (2, 1)

    # 2. 所有轮询帧超龄 -> STALE_MATCH_FRAME，may_have_taken_effect=False
    clock2 = FakeClock(200.0)
    cap2 = ProgrammableCapture(f_confirm, clock=clock2, auto_advance_seq=True)
    cap2.set_age_offset(5.0)
    res_stale = wait_for_node_state(
        cap2,
        snapshot,
        target_confirm,
        baseline_seq=(1, 0),
        post_check=PostCheckSpec(timeout_ms=200, poll_ms=50, settle_delay_ms=0),
        max_frame_age_s=1.0,
        clock=clock2,
        sleep_fn=clock2.sleep,
    )
    assert res_stale.ok is False
    assert res_stale.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert res_stale.may_have_taken_effect is False

    # 3. 轮询途中分辨率变化 -> RESOLUTION_CHANGED
    clock3 = FakeClock(300.0)
    cap3 = ProgrammableCapture(f_form, clock=clock3, auto_advance_seq=False)
    cap3.set_scripted(
        [
            CapturedFrame(f_form, session_gen=1, grab_seq=2, captured_monotonic=300.0),
            CapturedFrame(_textured_bg(640, 480), session_gen=1, grab_seq=3, captured_monotonic=300.05),
        ]
    )
    res_res = wait_for_node_state(
        cap3,
        snapshot,
        target_confirm,
        baseline_seq=(1, 1),
        post_check=PostCheckSpec(timeout_ms=500, poll_ms=50, settle_delay_ms=0),
        clock=clock3,
        sleep_fn=clock3.sleep,
    )
    assert res_res.ok is False
    assert res_res.error_code == MapErrorCode.RESOLUTION_CHANGED.value
    assert res_res.may_have_taken_effect is False

    # 4. 超时全节点诊断：唯一命中非目标节点 -> WRONG_NODE_REACHED
    clock4 = FakeClock(400.0)
    cap4 = ProgrammableCapture(f_error, clock=clock4, auto_advance_seq=True)
    res_wrong = wait_for_node_state(
        cap4,
        snapshot,
        target_confirm,
        baseline_seq=(1, 0),
        post_check=PostCheckSpec(timeout_ms=150, poll_ms=50, settle_delay_ms=0),
        clock=clock4,
        sleep_fn=clock4.sleep,
    )
    assert res_wrong.ok is False
    assert res_wrong.error_code == MapErrorCode.WRONG_NODE_REACHED.value
    assert res_wrong.observed_node == "error_dialog"
    assert res_wrong.may_have_taken_effect is False

    # 5. 超时且未唯一命中任何已知节点 -> NODE_TRANSITION_FAILED
    clock5 = FakeClock(500.0)
    cap5 = ProgrammableCapture(f_empty, clock=clock5, auto_advance_seq=True)
    res_fail = wait_for_node_state(
        cap5,
        snapshot,
        target_confirm,
        baseline_seq=(1, 0),
        post_check=PostCheckSpec(timeout_ms=150, poll_ms=50, settle_delay_ms=0),
        clock=clock5,
        sleep_fn=clock5.sleep,
    )
    assert res_fail.ok is False
    assert res_fail.error_code == MapErrorCode.NODE_TRANSITION_FAILED.value
    assert res_fail.observed_node is None
    assert res_fail.may_have_taken_effect is False

    # 6. settle 期间急停代次变化 -> CANCELLED
    clock6 = FakeClock(600.0)
    gen = [1]

    def _bump_gen_on_sleep(dt: float) -> None:
        clock6.sleep(dt)
        gen[0] += 1

    cap6 = ProgrammableCapture(f_confirm, clock=clock6, auto_advance_seq=True)
    res_cancel = wait_for_node_state(
        cap6,
        snapshot,
        target_confirm,
        baseline_seq=(1, 0),
        post_check=PostCheckSpec(timeout_ms=500, poll_ms=50, settle_delay_ms=100),
        stop_generation=1,
        stop_generation_getter=lambda: gen[0],
        clock=clock6,
        sleep_fn=_bump_gen_on_sleep,
    )
    assert res_cancel.ok is False
    assert res_cancel.status == "cancelled"
    assert res_cancel.error_code == "CANCELLED"
    assert res_cancel.may_have_taken_effect is False


# ---------------------------------------------------------------------------
# 3. execute_map_run：单边/多边成功
# ---------------------------------------------------------------------------


def test_execute_map_run_single_and_multi_edge_success(tmp_path: Path) -> None:
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])

    clock = FakeClock(1000.0)
    cap = ProgrammableCapture(f_form, clock=clock, auto_advance_seq=True)

    def _on_send(cmd: str, params: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click" and params and params.get("x") is not None:
            # 边 0 第 3 步 locate_and_click 会点 btn_open_confirm；边 0 第 1 步点 (200,200)
            # 当看到 type 已发完后再点 click 时切到 confirm_dialog
            if any(c == "type" for c, _ in tx.sent):
                cap.set_scene(f_confirm)
        elif cmd == "hotkey" and params == {"keys": ["esc"]}:
            cap.set_scene(f_form)

    tx = ScriptedTransport(on_send=_on_send)

    # 1. 单边成功（带 text_param，3 步 = click + type + locate_and_click -> 3 条业务 HID）
    outcome = execute_map_run(
        snapshot,
        ["fill_and_open_confirm"],
        params={"order_code": "ORD-2026-01"},
        capture=cap,
        transport=tx,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert outcome.ok is True
    assert outcome.status == "completed"
    assert outcome.completed_edges == 1
    assert outcome.total_edges == 1
    assert outcome.completed_steps == 3
    assert outcome.total_steps == 3
    assert outcome.start_node == "order_form"
    assert outcome.final_node == "confirm_dialog"
    assert outcome.business_commands_sent == 3
    assert outcome.may_have_taken_effect is False
    assert len(tx.business_commands) == 3

    pub = outcome.to_public_dict()
    assert pub["ok"] is True
    assert pub["status"] == "completed"
    assert pub["business_commands_sent"] == 3
    assert pub["may_have_taken_effect"] is False
    assert set(pub["frame_meta"].keys()) == {
        "session_gen",
        "grab_seq",
        "captured_monotonic",
    }
    # 确认可 JSON 序列化且不含原始图像
    json.dumps(pub)

    # 2. 多边显式路径：order_form -> confirm_dialog -> order_form -> confirm_dialog
    cap.set_scene(f_form)
    tx2 = ScriptedTransport()

    def _on_send_multi(cmd: str, params: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            cap.set_scene(f_confirm)
        elif cmd == "hotkey" and params == {"keys": ["esc"]}:
            cap.set_scene(f_form)

    tx2._on_send = _on_send_multi
    outcome2 = execute_map_run(
        snapshot,
        ["open_confirm_only", "back_to_form", "open_confirm_only"],
        capture=cap,
        transport=tx2,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert outcome2.ok is True
    assert outcome2.completed_edges == 3
    assert outcome2.total_edges == 3
    assert outcome2.completed_steps == 3
    assert outcome2.final_node == "confirm_dialog"
    assert outcome2.business_commands_sent == 3
    assert len(outcome2.edge_results) == 3
    assert all(er["ok"] is True for er in outcome2.edge_results)


# ---------------------------------------------------------------------------
# 4. 起点不匹配、起点歧义、未知节点（0 HID）
# ---------------------------------------------------------------------------


def test_execute_map_run_start_node_mismatch_unknown_and_ambiguous_zero_hid(
    tmp_path: Path,
) -> None:
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_nodes={
            "dup_form": {
                "title": "Overlapping Form",
                "anchors": {"all_of": ["form_header"]},
            }
        },
    )
    clock = FakeClock(1000.0)

    # 1. 0 命中（空白帧）-> START_NODE_MISMATCH, 0 HID
    cap_empty = ProgrammableCapture(_render_scene(patches, []), clock=clock)
    tx1 = ScriptedTransport()
    out_empty = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap_empty,
        transport=tx1,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_empty.ok is False
    assert out_empty.status == "verify_failed"
    assert out_empty.error_code == MapErrorCode.START_NODE_MISMATCH.value
    assert out_empty.failure_phase == "start_node_check"
    assert out_empty.business_commands_sent == 0
    assert out_empty.may_have_taken_effect is False
    assert len(tx1.business_commands) == 0

    # 2. 当前帧唯一命中其它节点（confirm_dialog != order_form）-> START_NODE_MISMATCH, 0 HID
    cap_wrong = ProgrammableCapture(
        _render_scene(patches, ["modal_header", "btn_submit"]), clock=clock
    )
    tx2 = ScriptedTransport()
    out_wrong = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap_wrong,
        transport=tx2,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_wrong.ok is False
    assert out_wrong.error_code == MapErrorCode.START_NODE_MISMATCH.value
    assert out_wrong.diagnostics["observed_node"] == "confirm_dialog"
    assert out_wrong.business_commands_sent == 0
    assert out_wrong.may_have_taken_effect is False
    assert len(tx2.business_commands) == 0

    # 3. 起点匹配但同帧还匹配另一节点（order_form + dup_form）-> CURRENT_NODE_AMBIGUOUS, 0 HID
    cap_amb = ProgrammableCapture(
        _render_scene(patches, ["form_header", "btn_open_confirm"]), clock=clock
    )
    tx3 = ScriptedTransport()
    out_amb = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap_amb,
        transport=tx3,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_amb.ok is False
    assert out_amb.status == "verify_failed"
    assert out_amb.error_code == MapErrorCode.CURRENT_NODE_AMBIGUOUS.value
    assert set(out_amb.diagnostics["matched_nodes"]) == {"order_form", "dup_form"}
    assert out_amb.business_commands_sent == 0
    assert out_amb.may_have_taken_effect is False
    assert len(tx3.business_commands) == 0

    # 4. 入口帧超龄 -> STALE_MATCH_FRAME, 0 HID
    cap_stale = ProgrammableCapture(
        _render_scene(patches, ["form_header", "btn_open_confirm"]), clock=clock
    )
    cap_stale.set_age_offset(3.0)
    tx4 = ScriptedTransport()
    out_stale = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        max_frame_age_s=1.0,
        capture=cap_stale,
        transport=tx4,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_stale.ok is False
    assert out_stale.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert out_stale.business_commands_sent == 0
    assert out_stale.may_have_taken_effect is False
    assert len(tx4.business_commands) == 0


# ---------------------------------------------------------------------------
# 5. 边后错节点与边后超时
# ---------------------------------------------------------------------------


def test_execute_map_run_wrong_node_reached_and_post_edge_timeout(
    tmp_path: Path,
) -> None:
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_error = _render_scene(patches, ["badge_error"])
    f_empty = _render_scene(patches, [])

    clock = FakeClock(2000.0)
    cap = ProgrammableCapture(f_form, clock=clock, auto_advance_seq=True)

    # 1. 点击后进入 error_dialog 而非 confirm_dialog -> WRONG_NODE_REACHED
    def _to_error(cmd: str, _params: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click" and any(c == "type" for c, _ in tx.sent):
            cap.set_scene(f_error)

    tx = ScriptedTransport(on_send=_to_error)
    out = execute_map_run(
        snapshot,
        ["fill_and_open_confirm"],
        params={"order_code": "BAD-001"},
        capture=cap,
        transport=tx,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out.ok is False
    assert out.status == "verify_failed"
    assert out.error_code == MapErrorCode.WRONG_NODE_REACHED.value
    assert out.failure_phase == "post_edge_node_check"
    assert out.failed_edge_index == 0
    assert out.failed_edge_id == "fill_and_open_confirm"
    assert out.failed_step_index is None
    assert out.completed_edges == 0
    assert out.completed_steps == 3
    assert out.business_commands_sent == 3
    assert out.may_have_taken_effect is True
    assert out.diagnostics["observed_node"] == "error_dialog"
    assert out.diagnostics["expected_node"] == "confirm_dialog"
    pub = out.to_public_dict()
    assert pub["failed_step_index"] is None
    assert pub["frame_meta"] is not None

    # 2. HID 边后等待超时（落入未知画面）-> NODE_TRANSITION_FAILED, may_have_taken_effect=True
    cap2 = ProgrammableCapture(f_form, clock=clock, auto_advance_seq=True)
    tx2 = ScriptedTransport(
        on_send=lambda cmd, _p, _i: cap2.set_scene(f_empty) if cmd == "click" else None
    )
    out_timeout = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap2,
        transport=tx2,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_timeout.ok is False
    assert out_timeout.status == "verify_failed"
    assert out_timeout.error_code == MapErrorCode.NODE_TRANSITION_FAILED.value
    assert out_timeout.completed_edges == 0
    assert out_timeout.completed_steps == 1
    assert out_timeout.business_commands_sent == 1
    assert out_timeout.may_have_taken_effect is True

    # 3. 纯观察边（0 HID）边后等待超时 -> NODE_TRANSITION_FAILED, may_have_taken_effect=False
    cap3 = ProgrammableCapture(f_form, clock=clock, auto_advance_seq=True)
    tx3 = ScriptedTransport()
    out_obs = execute_map_run(
        snapshot,
        ["observe_only_edge"],
        capture=cap3,
        transport=tx3,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_obs.ok is False
    assert out_obs.error_code == MapErrorCode.WRONG_NODE_REACHED.value  # 仍在 order_form
    assert out_obs.business_commands_sent == 0
    assert out_obs.may_have_taken_effect is False
    assert len(tx3.business_commands) == 0

    # 纯观察边在未知画面超时 -> NODE_TRANSITION_FAILED 且 may_have_taken_effect=False
    cap4 = ProgrammableCapture(f_form, clock=clock, auto_advance_seq=True)
    tx4 = ScriptedTransport()

    def _clear_after_entry(call_n: int) -> None:
        if call_n >= 3:
            cap4._frame = f_empty.copy()

    cap4.on_get_meta = _clear_after_entry
    out_obs2 = execute_map_run(
        snapshot,
        ["observe_only_edge"],
        capture=cap4,
        transport=tx4,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_obs2.ok is False
    assert out_obs2.error_code == MapErrorCode.NODE_TRANSITION_FAILED.value
    assert out_obs2.business_commands_sent == 0
    assert out_obs2.may_have_taken_effect is False
    assert len(tx4.business_commands) == 0


# ---------------------------------------------------------------------------
# 6. 不可逆门禁全排列（负例 0 HID）与正例 + 同帧锚点阻断
# ---------------------------------------------------------------------------


def test_execute_map_run_irreversible_gate_negative_matrix_zero_hid(
    tmp_path: Path,
) -> None:
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    clock = FakeClock(3000.0)
    cap = ProgrammableCapture(f_form, clock=clock)

    # 1. 默认拒绝（edge.irreversible=True 与 to_node.irreversible=True 均触发）
    for irrev_edge in ("submit_order", "submit_by_target_node_irrev"):
        tx = ScriptedTransport()
        out = execute_map_run(
            snapshot,
            ["open_confirm_only", irrev_edge],
            capture=cap,
            transport=tx,
            clock=clock,
            sleep_fn=clock.sleep,
        )
        assert out.ok is False
        assert out.status == "blocked"
        assert out.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
        assert out.failure_phase == "gate"
        assert out.blocked_edges == [irrev_edge]
        assert out.safe_prefix_edges == ["open_confirm_only"]
        assert out.business_commands_sent == 0
        assert out.may_have_taken_effect is False
        assert len(tx.business_commands) == 0

    # 2. allow_irreversible 非严格 bool（字符串/数字/None）-> 写前拒绝 INVALID_ARG，0 HID
    for bad_bool in ("true", "yes", 1, 0, None):
        tx = ScriptedTransport()
        with pytest.raises(ControlMapError) as exc:
            execute_map_run(
                snapshot,
                ["open_confirm_only", "submit_order"],
                allow_irreversible=bad_bool,  # type: ignore[arg-type]
                confirm_irreversible_edges=["submit_order"],
                confirm_map_revision=snapshot.revision,
                capture=cap,
                transport=tx,
                clock=clock,
                sleep_fn=clock.sleep,
            )
        assert exc.value.code == MapErrorCode.INVALID_ARG
        assert len(tx.business_commands) == 0

    # 3. confirm_irreversible_edges 缺失 / 空 / 多传 / 错传 -> IRREVERSIBLE_GATE_BLOCKED, 0 HID
    for bad_confirm in (
        None,
        [],
        ["open_confirm_only"],
        ["submit_order", "open_confirm_only"],
    ):
        tx = ScriptedTransport()
        out = execute_map_run(
            snapshot,
            ["open_confirm_only", "submit_order"],
            allow_irreversible=True,
            confirm_irreversible_edges=bad_confirm,
            confirm_map_revision=snapshot.revision,
            capture=cap,
            transport=tx,
            clock=clock,
            sleep_fn=clock.sleep,
        )
        assert out.ok is False
        assert out.status == "blocked"
        assert out.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
        assert out.blocked_edges == ["submit_order"]
        assert out.safe_prefix_edges == ["open_confirm_only"]
        assert out.business_commands_sent == 0
        assert out.may_have_taken_effect is False
        assert len(tx.business_commands) == 0

    # 4. confirm_map_revision 缺失 -> IRREVERSIBLE_GATE_BLOCKED；不符 -> MAP_REVISION_MISMATCH
    tx_norev = ScriptedTransport()
    out_norev = execute_map_run(
        snapshot,
        ["open_confirm_only", "submit_order"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_order"],
        confirm_map_revision=None,
        capture=cap,
        transport=tx_norev,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_norev.ok is False
    assert out_norev.status == "blocked"
    assert out_norev.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
    assert len(tx_norev.business_commands) == 0

    tx_badrev = ScriptedTransport()
    out_badrev = execute_map_run(
        snapshot,
        ["open_confirm_only", "submit_order"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_order"],
        confirm_map_revision="0" * 64,
        capture=cap,
        transport=tx_badrev,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_badrev.ok is False
    assert out_badrev.status == "blocked"
    assert out_badrev.error_code == MapErrorCode.MAP_REVISION_MISMATCH.value
    assert out_badrev.blocked_edges == ["submit_order"]
    assert out_badrev.safe_prefix_edges == ["open_confirm_only"]
    assert out_badrev.may_have_taken_effect is False
    assert len(tx_badrev.business_commands) == 0

    # 5. 非终边不可逆 -> IRREVERSIBLE_NOT_TERMINAL, 0 HID
    tx_nonterm = ScriptedTransport()
    out_nonterm = execute_map_run(
        snapshot,
        ["open_confirm_only", "submit_order", "after_submit_noop"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_order"],
        confirm_map_revision=snapshot.revision,
        capture=cap,
        transport=tx_nonterm,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_nonterm.ok is False
    assert out_nonterm.status == "blocked"
    assert out_nonterm.error_code == MapErrorCode.IRREVERSIBLE_NOT_TERMINAL.value
    assert out_nonterm.blocked_edges == ["submit_order"]
    assert out_nonterm.safe_prefix_edges == ["open_confirm_only"]
    assert out_nonterm.business_commands_sent == 0
    assert out_nonterm.may_have_taken_effect is False
    assert len(tx_nonterm.business_commands) == 0

    # 6. 双不可逆边 -> IRREVERSIBLE_NOT_TERMINAL, 0 HID
    tx_double = ScriptedTransport()
    out_double = execute_map_run(
        snapshot,
        ["submit_order", "after_submit_noop", "open_confirm_only", "submit_order"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_order"],
        confirm_map_revision=snapshot.revision,
        capture=cap,
        transport=tx_double,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_double.ok is False
    assert out_double.status == "blocked"
    assert out_double.error_code == MapErrorCode.IRREVERSIBLE_NOT_TERMINAL.value
    assert out_double.blocked_edges == ["submit_order", "submit_order"]
    assert out_double.safe_prefix_edges == []
    assert out_double.business_commands_sent == 0
    assert out_double.may_have_taken_effect is False
    assert len(tx_double.business_commands) == 0

    # 7. 非法参数在 0 HID 前拒绝
    for bad_kwargs in (
        {"max_frame_age_s": 0},
        {"max_frame_age_s": -1.0},
        {"max_frame_age_s": math.nan},
        {"max_frame_age_s": math.inf},
        {"max_frame_age_s": True},
        {"confirm_irreversible_edges": "submit_order"},
        {"confirm_irreversible_edges": [123]},
        {"confirm_map_revision": 123},
    ):
        tx_inv = ScriptedTransport()
        with pytest.raises(ControlMapError) as exc:
            execute_map_run(
                snapshot,
                ["open_confirm_only"],
                capture=cap,
                transport=tx_inv,
                clock=clock,
                sleep_fn=clock.sleep,
                **bad_kwargs,  # type: ignore[arg-type]
            )
        assert exc.value.code == MapErrorCode.INVALID_ARG
        assert len(tx_inv.business_commands) == 0


def test_execute_map_run_irreversible_positive_and_same_frame_anchor_guard(
    tmp_path: Path,
) -> None:
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_confirm_full = _render_scene(patches, ["modal_header", "btn_submit"])
    f_confirm_no_btn = _render_scene(patches, ["modal_header"])  # 满足 confirm_dialog，但缺目标点击按钮
    f_submitted = _render_scene(patches, ["badge_submitted"])

    clock = FakeClock(4000.0)

    # 1. 目标点击锚点缺失 -> 同帧核对阻断 IRREVERSIBLE_GATE_BLOCKED，0 HID
    cap_nobtn = ProgrammableCapture(f_confirm_no_btn, clock=clock)
    tx_nobtn = ScriptedTransport()
    out_nobtn = execute_map_run(
        snapshot,
        ["submit_order"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_order"],
        confirm_map_revision=snapshot.revision,
        capture=cap_nobtn,
        transport=tx_nobtn,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_nobtn.ok is False
    assert out_nobtn.status == "blocked"
    assert out_nobtn.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
    assert out_nobtn.diagnostics["reason"] == "target_anchor_not_found"
    assert out_nobtn.diagnostics["match_status"] == "not_found"
    assert out_nobtn.business_commands_sent == 0
    assert out_nobtn.may_have_taken_effect is False
    assert len(tx_nobtn.business_commands) == 0

    # 2. 目标点击锚点歧义（同一搜索区内两个 btn_submit）-> IRREVERSIBLE_GATE_BLOCKED，0 HID
    snapshot_wide, patches_wide = _build_workflow_snapshot(
        tmp_path / "wide",
        map_id="erp_wide_v1",
        extra_edges={
            "submit_wide": {
                "from_node": "confirm_dialog",
                "to_node": "order_submitted",
                "irreversible": True,
                "steps": [
                    {
                        "action": "locate_and_click",
                        "anchor_id": "btn_submit",
                        "search_region": [0, 300, 1000, 1000],
                    }
                ],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_dup = _render_scene(
        patches_wide,
        ["modal_header", "btn_submit"],
        extra_placements=[("btn_submit", 200, 150)],
    )
    cap_dup = ProgrammableCapture(f_dup, clock=clock)
    tx_dup = ScriptedTransport()
    out_dup = execute_map_run(
        snapshot_wide,
        ["submit_wide"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_wide"],
        confirm_map_revision=snapshot_wide.revision,
        capture=cap_dup,
        transport=tx_dup,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_dup.ok is False
    assert out_dup.status == "blocked"
    assert out_dup.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
    assert out_dup.diagnostics["match_status"] == "ambiguous"
    assert out_dup.business_commands_sent == 0
    assert out_dup.may_have_taken_effect is False
    assert len(tx_dup.business_commands) == 0

    # 3. 完整授权 + 起点与目标锚点均通过 -> 正常执行并提交成功
    cap_ok = ProgrammableCapture(f_confirm_full, clock=clock)
    tx_ok = ScriptedTransport(
        on_send=lambda cmd, _p, _i: cap_ok.set_scene(f_submitted) if cmd == "click" else None
    )
    out_ok = execute_map_run(
        snapshot,
        ["submit_order"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_order"],
        confirm_map_revision=snapshot.revision,
        capture=cap_ok,
        transport=tx_ok,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_ok.ok is True
    assert out_ok.status == "completed"
    assert out_ok.completed_edges == 1
    assert out_ok.final_node == "order_submitted"
    assert out_ok.business_commands_sent == 1
    assert len(tx_ok.business_commands) == 1
    assert tx_ok.business_commands[0][0] == "click"


# ---------------------------------------------------------------------------
# 7. 分辨率入口不符与执行中途变化
# ---------------------------------------------------------------------------


def test_execute_map_run_resolution_mismatch_and_midrun_change(tmp_path: Path) -> None:
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])
    f_wrong_res = _textured_bg(640, 480)
    clock = FakeClock(5000.0)

    # 1. 入口分辨率不符 -> RESOLUTION_MISMATCH，0 HID
    cap_bad = ProgrammableCapture(f_wrong_res, clock=clock)
    tx_bad = ScriptedTransport()
    out_bad = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap_bad,
        transport=tx_bad,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_bad.ok is False
    assert out_bad.error_code == MapErrorCode.RESOLUTION_MISMATCH.value
    assert out_bad.diagnostics["expected_resolution"] == [FRAME_W, FRAME_H]
    assert out_bad.diagnostics["actual_resolution"] == [640, 480]
    assert out_bad.business_commands_sent == 0
    assert out_bad.may_have_taken_effect is False
    assert len(tx_bad.business_commands) == 0

    # 2. 执行途中（第 1 条边第 1 步 click 后、第 2 步 type 派发前）分辨率突变 -> RESOLUTION_CHANGED 且不再发 type/click
    cap_mid = ProgrammableCapture(f_form, clock=clock)

    def _drift_after_first_click(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            cap_mid.set_scene(f_wrong_res)

    tx_mid = ScriptedTransport(on_send=_drift_after_first_click)
    out_mid = execute_map_run(
        snapshot,
        ["fill_and_open_confirm"],
        params={"order_code": "ABC"},
        capture=cap_mid,
        transport=tx_mid,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_mid.ok is False
    assert out_mid.error_code == MapErrorCode.RESOLUTION_CHANGED.value
    assert out_mid.business_commands_sent == 1
    assert out_mid.may_have_taken_effect is True
    assert [c for c, _ in tx_mid.business_commands] == ["click"]

    # 3. 边 0 完成后、边 1 入口前分辨率突变 -> RESOLUTION_CHANGED，边 1 零 HID
    cap_between = ProgrammableCapture(f_form, clock=clock)
    edge0_done = [False]

    def _on_send_between(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            cap_between.set_scene(f_confirm)
            edge0_done[0] = True

    def _drift_on_edge1(call_n: int) -> None:
        # 边 0 完成 post_check 后，下一次抓帧切成分辨率漂移
        if edge0_done[0] and call_n >= 8:
            cap_between._frame = f_wrong_res.copy()

    cap_between.on_get_meta = _drift_on_edge1
    tx_between = ScriptedTransport(on_send=_on_send_between)
    out_between = execute_map_run(
        snapshot,
        ["open_confirm_only", "back_to_form"],
        capture=cap_between,
        transport=tx_between,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_between.ok is False
    assert out_between.error_code == MapErrorCode.RESOLUTION_CHANGED.value
    assert out_between.completed_edges == 1
    assert out_between.failed_edge_index == 1
    assert [c for c, _ in tx_between.business_commands] == ["click"]


# ---------------------------------------------------------------------------
# 8. 急停事件与急停代次变化（含 park_cursor 后取消的部分生效检查）
# ---------------------------------------------------------------------------


def test_execute_map_run_cancel_event_stop_generation_and_partial_effect(
    tmp_path: Path,
) -> None:
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "park_and_click": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [
                    {
                        "action": "locate_and_click",
                        "anchor_id": "btn_open_confirm",
                        "park_cursor": [950, 950],
                        "park_settle_ms": 80,
                    }
                ],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    clock = FakeClock(6000.0)

    # 1. 入口前 stop_event 已置位 -> CANCELLED，0 HID，may_have_taken_effect=False
    ev_pre = threading.Event()
    ev_pre.set()
    cap1 = ProgrammableCapture(f_form, clock=clock)
    tx1 = ScriptedTransport()
    out1 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap1,
        transport=tx1,
        stop_event=ev_pre,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out1.ok is False
    assert out1.status == "cancelled"
    assert out1.error_code == "CANCELLED"
    assert out1.business_commands_sent == 0
    assert out1.may_have_taken_effect is False
    assert len(tx1.business_commands) == 0

    # 2. 步间 stop_generation 推进（第 1 步 click 后推进代次）-> 第 2 步 type 绝不派发
    gen = [10]
    cap2 = ProgrammableCapture(f_form, clock=clock)

    def _bump_after_click(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            gen[0] += 1

    tx2 = ScriptedTransport(on_send=_bump_after_click)
    out2 = execute_map_run(
        snapshot,
        ["fill_and_open_confirm"],
        params={"order_code": "SECRET"},
        capture=cap2,
        transport=tx2,
        stop_generation_getter=lambda: gen[0],
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out2.ok is False
    assert out2.status == "cancelled"
    assert out2.error_code == "CANCELLED"
    assert out2.business_commands_sent == 1
    assert out2.may_have_taken_effect is True
    assert [c for c, _ in tx2.business_commands] == ["click"]

    # 3. locate_and_click 发送 park_cursor move 后在 park_settle 期间取消 ->
    #    click 不派发，且因 move 已发送，business_commands_sent=1、may_have_taken_effect=True
    ev_park = threading.Event()
    cap3 = ProgrammableCapture(f_form, clock=clock)

    def _cancel_during_park_sleep(dt: float) -> None:
        clock.sleep(dt)
        ev_park.set()

    tx3 = ScriptedTransport()
    out3 = execute_map_run(
        snapshot,
        ["park_and_click"],
        capture=cap3,
        transport=tx3,
        stop_event=ev_park,
        clock=clock,
        sleep_fn=_cancel_during_park_sleep,
    )
    assert out3.ok is False
    assert out3.status == "cancelled"
    assert out3.error_code == "CANCELLED"
    assert out3.business_commands_sent == 1
    assert out3.may_have_taken_effect is True
    assert out3.failed_step_may_have_taken_effect is True
    assert [c for c, _ in tx3.business_commands] == ["move"]


# ---------------------------------------------------------------------------
# 9. 传输故障（超时/断开/未挂载）：不重发、may_have_taken_effect=True、补 release_all
# ---------------------------------------------------------------------------


def test_execute_map_run_transport_faults_no_retry_and_release_all(
    tmp_path: Path,
) -> None:
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    clock = FakeClock(7000.0)

    # 1. SERIAL_TIMEOUT（经 MockTransport 真实故障注入路径）-> 不重发、触发 release_all、may_have_taken_effect=True
    cap1 = ProgrammableCapture(f_form, clock=clock)
    tx1 = MockTransport()
    tx1.connect()
    tx1.set_fault_injector(
        lambda frame: TimeoutError("serial read timeout")
        if frame.get("cmd") == "type"
        else None
    )
    out1 = execute_map_run(
        snapshot,
        ["fill_and_open_confirm"],
        params={"order_code": "ORD-9"},
        capture=cap1,
        transport=tx1,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out1.ok is False
    assert out1.status == "error"
    assert out1.error_code == ErrorCode.SERIAL_TIMEOUT.value
    assert out1.failed_edge_index == 0
    assert out1.failed_step_index == 1
    assert out1.completed_steps == 1
    assert out1.business_commands_sent == 2  # click + timed-out type
    assert out1.may_have_taken_effect is True
    assert out1.release_all_attempted is True
    assert out1.release_all_succeeded is True
    sent_cmds = [f["cmd"] for f in tx1.sent_frames]
    assert sent_cmds.count("type") == 1  # 绝不重发
    assert "release_all" in sent_cmds

    # 2. SERIAL_DISCONNECTED 且 release_all 失败 -> release_all_succeeded=False
    cap2 = ProgrammableCapture(f_form, clock=clock)

    def _disconnect_on_click(
        cmd: str, _params: dict[str, Any] | None, _idx: int
    ) -> TransportResponse | None:
        if cmd == "click":
            raise TransportError(
                ErrorCode.SERIAL_DISCONNECTED,
                "serial link dropped mid-click",
                may_have_taken_effect=True,
            )
        return None

    tx2 = ScriptedTransport(on_send=_disconnect_on_click, release_all_ok=False)
    out2 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap2,
        transport=tx2,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out2.ok is False
    assert out2.error_code == ErrorCode.SERIAL_DISCONNECTED.value
    assert out2.may_have_taken_effect is True
    assert out2.business_commands_sent == 1
    assert out2.release_all_attempted is True
    assert out2.release_all_succeeded is False
    assert tx2.release_all_calls == 1
    assert len(tx2.business_commands) == 1  # 绝不重发

    # 3. 入口 status() 显示 USB_NOT_MOUNTED -> 0 业务 HID，may_have_taken_effect=False
    cap3 = ProgrammableCapture(f_form, clock=clock)
    tx3 = ScriptedTransport(connected=True, usb_mounted=False)
    out3 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap3,
        transport=tx3,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out3.ok is False
    assert out3.error_code == ErrorCode.USB_NOT_MOUNTED.value
    assert out3.business_commands_sent == 0
    assert out3.may_have_taken_effect is False
    assert len(tx3.business_commands) == 0


# ---------------------------------------------------------------------------
# 10. 共享单调截止时间（多边共享同一 deadline，第二条边不获新预算）
# ---------------------------------------------------------------------------


def test_execute_map_run_shared_monotonic_deadline_across_edges(tmp_path: Path) -> None:
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "slow_edge_1": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [
                    {"action": "sleep", "ms": 700},
                    {"action": "locate_and_click", "anchor_id": "btn_open_confirm"},
                ],
                "post_check": {"timeout_ms": 500, "poll_ms": 50, "settle_delay_ms": 100},
            },
            "slow_edge_2": {
                "from_node": "confirm_dialog",
                "to_node": "order_form",
                "steps": [
                    {"action": "sleep", "ms": 500},
                    {"action": "key_press", "keys": ["esc"]},
                ],
                "post_check": {"timeout_ms": 500, "poll_ms": 50, "settle_delay_ms": 50},
            },
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])

    clock = FakeClock(8000.0)
    cap = ProgrammableCapture(f_form, clock=clock, auto_advance_seq=True)
    tx = ScriptedTransport(
        on_send=lambda cmd, _p, _i: cap.set_scene(f_confirm) if cmd == "click" else None
    )

    # 总预算 1.0s：边 0 消耗 0.7s(sleep) + 0.1s(settle) = 0.8s，
    # 边 1 仅剩 0.2s（扣去 0.05s cleanup reserve 仅 0.15s），绝不能得到新的 1.0s，
    # 因此边 1 在 sleep(500) 超时中止且不发送 hotkey!
    out = execute_map_run(
        snapshot,
        ["slow_edge_1", "slow_edge_2"],
        max_duration_s=1.0,
        max_sequence_duration_s=20.0,
        capture=cap,
        transport=tx,
        clock=clock,
        sleep_fn=clock.sleep,
        started_monotonic=8000.0,
    )
    assert out.ok is False
    assert out.status == "timeout"
    assert out.error_code == "SEQUENCE_TIMEOUT"
    assert out.completed_edges == 1
    assert out.failed_edge_index == 1
    assert out.failed_edge_id == "slow_edge_2"
    assert out.final_node == "confirm_dialog"
    assert out.business_commands_sent == 1
    assert out.may_have_taken_effect is True
    assert [c for c, _ in tx.business_commands] == ["click"]
    assert clock.now - 8000.0 <= 1.01

    # max_duration_s 超出 max_sequence_duration_s 时受后者封顶
    clock_cap = FakeClock(9000.0)
    cap_cap = ProgrammableCapture(f_form, clock=clock_cap, auto_advance_seq=True)
    tx_cap = ScriptedTransport()
    out_cap = execute_map_run(
        snapshot,
        ["slow_edge_1"],
        max_duration_s=60.0,
        max_sequence_duration_s=0.4,
        capture=cap_cap,
        transport=tx_cap,
        clock=clock_cap,
        sleep_fn=clock_cap.sleep,
        started_monotonic=9000.0,
    )
    assert out_cap.ok is False
    assert out_cap.status == "timeout"
    assert out_cap.error_code == "SEQUENCE_TIMEOUT"
    assert out_cap.business_commands_sent == 0
    assert out_cap.may_have_taken_effect is False
    assert len(tx_cap.business_commands) == 0


# ---------------------------------------------------------------------------
# 11. 补充边界：多边不可逆、预校验 0 HID、步内 wait 分辨率漂移、type 分片急停、release_all_fn
# ---------------------------------------------------------------------------


def test_execute_map_run_multi_edge_irreversible_and_precheck_budget_guards(
    tmp_path: Path,
) -> None:
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "type_long": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "params_schema": {"body": {"type": "ascii", "max_len": 300}},
                "steps": [{"action": "type", "text_param": "body"}],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            },
            "wait_and_click": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [
                    {
                        "action": "wait_for_condition",
                        "mode": "template_present",
                        "anchor_id": "modal_header",
                        "timeout_ms": 400,
                        "poll_ms": 50,
                    },
                    {"action": "click", "x": 100, "y": 100},
                ],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            },
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm_no_btn = _render_scene(patches, ["modal_header"])
    f_confirm_full = _render_scene(patches, ["modal_header", "btn_submit"])
    f_submitted = _render_scene(patches, ["badge_submitted"])
    clock = FakeClock(10000.0)

    # 1. 多边 [可逆, 不可逆]：边 0 成功到达 confirm_dialog，但边 1 缺目标按钮 ->
    #    边 1 0 HID 阻断，同时因边 0 已派发 1 条业务 HID，may_have_taken_effect=True
    cap_m = ProgrammableCapture(f_form, clock=clock)
    tx_m = ScriptedTransport(
        on_send=lambda cmd, _p, _i: cap_m.set_scene(f_confirm_no_btn) if cmd == "click" else None
    )
    out_m = execute_map_run(
        snapshot,
        ["open_confirm_only", "submit_order"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_order"],
        confirm_map_revision=snapshot.revision,
        capture=cap_m,
        transport=tx_m,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_m.ok is False
    assert out_m.status == "blocked"
    assert out_m.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
    assert out_m.completed_edges == 1
    assert out_m.failed_edge_index == 1
    assert out_m.blocked_edges == ["submit_order"]
    assert out_m.safe_prefix_edges == ["open_confirm_only"]
    assert out_m.business_commands_sent == 1
    assert out_m.may_have_taken_effect is True
    assert len(tx_m.business_commands) == 1

    # 2. 多边 [可逆, 不可逆] 正例全通过
    cap_m2 = ProgrammableCapture(f_form, clock=clock)
    clicks_seen = [0]

    def _step_scenes(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            clicks_seen[0] += 1
            if clicks_seen[0] == 1:
                cap_m2.set_scene(f_confirm_full)
            else:
                cap_m2.set_scene(f_submitted)

    tx_m2 = ScriptedTransport(on_send=_step_scenes)
    out_m2 = execute_map_run(
        snapshot,
        ["open_confirm_only", "submit_order"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_order"],
        confirm_map_revision=snapshot.revision,
        capture=cap_m2,
        transport=tx_m2,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_m2.ok is True
    assert out_m2.completed_edges == 2
    assert out_m2.final_node == "order_submitted"
    assert out_m2.business_commands_sent == 2
    assert out_m2.may_have_taken_effect is False

    # 3. 路径预校验（空边/未知边/不连通/超预算/缺参）均在 0 HID 前抛 INVALID_ARG
    for bad_call in (
        lambda tx: execute_map_run(snapshot, [], capture=cap_m, transport=tx),
        lambda tx: execute_map_run(snapshot, ["no_such_edge"], capture=cap_m, transport=tx),
        lambda tx: execute_map_run(
            snapshot, ["open_confirm_only", "open_confirm_only"], capture=cap_m, transport=tx
        ),
        lambda tx: execute_map_run(
            snapshot, ["open_confirm_only", "back_to_form"], max_edges=1, capture=cap_m, transport=tx
        ),
        lambda tx: execute_map_run(
            snapshot,
            ["fill_and_open_confirm"],
            params={"order_code": "A"},
            max_hid_cmds=2,
            capture=cap_m,
            transport=tx,
        ),
        lambda tx: execute_map_run(
            snapshot, ["fill_and_open_confirm"], params={}, capture=cap_m, transport=tx
        ),
    ):
        tx_pre = ScriptedTransport()
        with pytest.raises(ControlMapError) as exc:
            bad_call(tx_pre)
        assert exc.value.code == MapErrorCode.INVALID_ARG
        assert len(tx_pre.business_commands) == 0

    # 4. 步内 wait_for_condition 期间分辨率漂移 -> RESOLUTION_CHANGED 且不发后续 click
    cap_wait = ProgrammableCapture(f_form, clock=clock)
    calls = [0]

    def _drift_in_wait(call_n: int) -> None:
        calls[0] = call_n
        if call_n >= 4:
            cap_wait._frame = _textured_bg(640, 480)

    cap_wait.on_get_meta = _drift_in_wait
    tx_wait = ScriptedTransport()
    out_wait = execute_map_run(
        snapshot,
        ["wait_and_click"],
        capture=cap_wait,
        transport=tx_wait,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_wait.ok is False
    assert out_wait.error_code == MapErrorCode.RESOLUTION_CHANGED.value
    assert out_wait.business_commands_sent == 0
    assert out_wait.may_have_taken_effect is False
    assert len(tx_wait.business_commands) == 0

    # 5. 多分片 type 在第 1 片后触发急停代次推进 -> 第 2 片不派发，已发片数与效果准确，且触发 release_all_fn
    gen = [5]
    rel_calls = [0]
    cap_type = ProgrammableCapture(f_form, clock=clock)

    def _bump_after_chunk1(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "type":
            gen[0] += 1

    def _custom_release_all() -> bool:
        rel_calls[0] += 1
        return True

    tx_type = ScriptedTransport(on_send=_bump_after_chunk1)
    out_type = execute_map_run(
        snapshot,
        ["type_long"],
        params={"body": "X" * 200},  # 分成 128 + 72 两片
        capture=cap_type,
        transport=tx_type,
        stop_generation_getter=lambda: gen[0],
        release_all_fn=_custom_release_all,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out_type.ok is False
    assert out_type.status == "cancelled"
    assert out_type.error_code == "CANCELLED"
    assert out_type.business_commands_sent == 1
    assert out_type.may_have_taken_effect is True
    assert out_type.failed_step_may_have_taken_effect is True
    assert out_type.release_all_attempted is True
    assert out_type.release_all_succeeded is True
    assert rel_calls[0] == 1
    assert len(tx_type.business_commands) == 1

