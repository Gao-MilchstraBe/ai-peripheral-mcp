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
    """事件驱动采集桩：重复读取返回同一帧，仅在显式 ``advance()`` / ``set_scene()`` 时推进 ``grab_seq``。"""

    def __init__(
        self,
        initial_frame: np.ndarray,
        *,
        clock: Callable[[], float],
        session_gen: int = 1,
        grab_seq: int = 1,
        captured_monotonic: float | None = None,
    ) -> None:
        self._frame = initial_frame.copy()
        self._clock = clock
        self._session_gen = session_gen
        self._grab_seq = grab_seq
        self._captured_monotonic = (
            captured_monotonic if captured_monotonic is not None else clock()
        )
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

    def advance(
        self,
        frame: np.ndarray | None = None,
        *,
        session_gen: int | None = None,
        grab_seq: int | None = None,
        age_offset_s: float = 0.0,
    ) -> None:
        """模拟新采集帧到达：显式推进帧序号与捕获时间戳。"""
        self._scripted = None
        if frame is not None:
            self._frame = frame.copy()
        if session_gen is not None:
            self._session_gen = session_gen
        if grab_seq is not None:
            self._grab_seq = grab_seq
        else:
            self._grab_seq += 1
        self._captured_monotonic = self._clock() - age_offset_s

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
        if session_gen is not None:
            self._session_gen = session_gen
        if grab_seq is not None:
            self._grab_seq = grab_seq
        elif bump_seq:
            self._grab_seq += 1
        self._captured_monotonic = self._clock() - age_offset_s

    def set_scripted(self, frames: list[CapturedFrame]) -> None:
        self._scripted = list(frames)
        self._script_idx = 0

    def set_error(self, message: str | None) -> None:
        self._error = message

    def set_age_offset(self, age_offset_s: float) -> None:
        self._captured_monotonic = self._clock() - age_offset_s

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
        return CapturedFrame(
            frame=self._frame.copy(),
            session_gen=self._session_gen,
            grab_seq=self._grab_seq,
            captured_monotonic=self._captured_monotonic,
        )


def _sleep_and_tick(
    clock: FakeClock, cap: ProgrammableCapture
) -> Callable[[float], None]:
    """模拟时间推进期间 UVC 后台采集线程产出新帧（同一时刻重复读取仍返回同帧）。"""

    def _sleep(dt: float) -> None:
        clock.sleep(dt)
        if dt > 0:
            cap.advance()

    return _sleep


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
        self.sent_timeouts: list[tuple[str, float | None]] = []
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
        self.sent_timeouts.append((cmd, timeout_s))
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
        "submit_order_park": {
            "from_node": "confirm_dialog",
            "to_node": "order_submitted",
            "irreversible": True,
            "steps": [
                {
                    "action": "locate_and_click",
                    "anchor_id": "btn_submit",
                    "park_cursor": [950, 950],
                    "park_settle_ms": 20,
                },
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
# 0. Fake capture 事件驱动语义自检
# ---------------------------------------------------------------------------


def test_programmable_capture_repeats_same_frame_until_explicit_advance() -> None:
    clock = FakeClock(50.0)
    cap = ProgrammableCapture(_textured_bg(), clock=clock, session_gen=1, grab_seq=7)
    m1 = cap.get_latest_frame_meta()
    m2 = cap.get_latest_frame_meta()
    assert (m1.session_gen, m1.grab_seq, m1.captured_monotonic) == (1, 7, 50.0)
    assert (m2.session_gen, m2.grab_seq, m2.captured_monotonic) == (1, 7, 50.0)

    clock.advance(0.05)
    cap.advance()
    m3 = cap.get_latest_frame_meta()
    assert (m3.session_gen, m3.grab_seq, m3.captured_monotonic) == (1, 8, 50.05)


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

    f_both = _render_scene(patches, ["modal_header", "badge_error"])
    d2 = detect_current_node(f_both, snapshot)
    assert d2.status == "ambiguous"
    assert d2.node_id is None
    assert d2.matched_nodes == ("confirm_dialog", "error_dialog")
    assert d2.error_code == MapErrorCode.CURRENT_NODE_AMBIGUOUS.value


# ---------------------------------------------------------------------------
# 2. wait_for_node_state（含 P1-1 / P1-2 / P1-3 回归）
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

    # 1. 只接受 (session_gen, grab_seq) 严格大于基线与 high-water 的新帧，遵守 settle_delay_ms
    clock = FakeClock(100.0)
    cap = ProgrammableCapture(f_form, clock=clock)
    cap.set_scripted(
        [
            CapturedFrame(f_confirm, session_gen=1, grab_seq=10, captured_monotonic=100.1),  # == baseline，跳过
            CapturedFrame(f_confirm, session_gen=1, grab_seq=9, captured_monotonic=100.15),  # < baseline，跳过
            CapturedFrame(f_form, session_gen=1, grab_seq=11, captured_monotonic=100.2),     # 新帧但不匹配
            CapturedFrame(f_confirm, session_gen=2, grab_seq=1, captured_monotonic=100.25),  # 新 session_gen > high_water，命中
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
    assert res.last_frame is not None and (
        res.last_frame.session_gen,
        res.last_frame.grab_seq,
    ) == (2, 1)

    # 2. P1-2：baseline=10，先见 12（不匹配），再见倒退的 11（匹配目标）-> 绝不能验收成功
    clock_hw = FakeClock(150.0)
    cap_hw = ProgrammableCapture(f_form, clock=clock_hw)
    cap_hw.set_scripted(
        [
            CapturedFrame(f_form, session_gen=1, grab_seq=12, captured_monotonic=150.0),
            CapturedFrame(f_confirm, session_gen=1, grab_seq=11, captured_monotonic=150.05),
            CapturedFrame(f_confirm, session_gen=1, grab_seq=11, captured_monotonic=150.10),
            # 超时诊断帧为严格新于 high-water(12) 的新鲜非目标帧
            CapturedFrame(f_form, session_gen=1, grab_seq=13, captured_monotonic=150.15),
        ]
    )
    res_hw = wait_for_node_state(
        cap_hw,
        snapshot,
        target_confirm,
        baseline_seq=(1, 10),
        post_check=PostCheckSpec(timeout_ms=150, poll_ms=50, settle_delay_ms=0),
        max_frame_age_s=1.0,
        clock=clock_hw,
        sleep_fn=clock_hw.sleep,
    )
    assert res_hw.ok is False
    assert res_hw.samples == 1  # 只评估了 12，绝未评估倒退的 11
    assert res_hw.error_code == MapErrorCode.WRONG_NODE_REACHED.value
    assert res_hw.observed_node == "order_form"

    # 3. 所有轮询帧超龄 -> STALE_MATCH_FRAME，may_have_taken_effect=False
    clock2 = FakeClock(200.0)
    cap2 = ProgrammableCapture(f_confirm, clock=clock2, grab_seq=1)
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

    # 4. P1-3：轮询早期见过新鲜 error_dialog，但超时诊断时最新帧已超龄 -> STALE_MATCH_FRAME，不得用旧帧报 WRONG_NODE_REACHED
    clock_stale_diag = FakeClock(250.0)
    cap_stale_diag = ProgrammableCapture(f_error, clock=clock_stale_diag, grab_seq=2)
    cap_stale_diag.set_scripted(
        [
            CapturedFrame(f_error, session_gen=1, grab_seq=2, captured_monotonic=250.0),
            CapturedFrame(f_error, session_gen=1, grab_seq=2, captured_monotonic=250.0),
            # 诊断时（t=251.2）该帧年龄 1.2s > 1.0s
            CapturedFrame(f_error, session_gen=1, grab_seq=2, captured_monotonic=250.0),
        ]
    )
    res_stale_diag = wait_for_node_state(
        cap_stale_diag,
        snapshot,
        target_confirm,
        baseline_seq=(1, 1),
        post_check=PostCheckSpec(timeout_ms=1200, poll_ms=600, settle_delay_ms=0),
        max_frame_age_s=1.0,
        clock=clock_stale_diag,
        sleep_fn=clock_stale_diag.sleep,
    )
    assert res_stale_diag.ok is False
    assert res_stale_diag.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert res_stale_diag.observed_node is None

    # 5. 轮询途中分辨率变化 -> RESOLUTION_CHANGED
    clock3 = FakeClock(300.0)
    cap3 = ProgrammableCapture(f_form, clock=clock3)
    cap3.set_scripted(
        [
            CapturedFrame(f_form, session_gen=1, grab_seq=2, captured_monotonic=300.0),
            CapturedFrame(
                _textured_bg(640, 480),
                session_gen=1,
                grab_seq=3,
                captured_monotonic=300.05,
            ),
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

    # 6. 超时全节点诊断（新鲜帧）：唯一命中非目标节点 -> WRONG_NODE_REACHED
    clock4 = FakeClock(400.0)
    cap4 = ProgrammableCapture(f_error, clock=clock4, grab_seq=1)
    res_wrong = wait_for_node_state(
        cap4,
        snapshot,
        target_confirm,
        baseline_seq=(1, 0),
        post_check=PostCheckSpec(timeout_ms=150, poll_ms=50, settle_delay_ms=0),
        clock=clock4,
        sleep_fn=_sleep_and_tick(clock4, cap4),
    )
    assert res_wrong.ok is False
    assert res_wrong.error_code == MapErrorCode.WRONG_NODE_REACHED.value
    assert res_wrong.observed_node == "error_dialog"
    assert res_wrong.may_have_taken_effect is False

    # 7. 超时且未唯一命中任何已知节点 -> NODE_TRANSITION_FAILED
    clock5 = FakeClock(500.0)
    cap5 = ProgrammableCapture(f_empty, clock=clock5, grab_seq=1)
    res_fail = wait_for_node_state(
        cap5,
        snapshot,
        target_confirm,
        baseline_seq=(1, 0),
        post_check=PostCheckSpec(timeout_ms=150, poll_ms=50, settle_delay_ms=0),
        clock=clock5,
        sleep_fn=_sleep_and_tick(clock5, cap5),
    )
    assert res_fail.ok is False
    assert res_fail.error_code == MapErrorCode.NODE_TRANSITION_FAILED.value
    assert res_fail.observed_node is None
    assert res_fail.may_have_taken_effect is False

    # 8. P1-1：入口 deadline 已到 -> 直接 SEQUENCE_TIMEOUT，不 poll 一次
    clock_exp = FakeClock(550.0)
    cap_exp = ProgrammableCapture(f_confirm, clock=clock_exp, grab_seq=2)
    res_exp = wait_for_node_state(
        cap_exp,
        snapshot,
        target_confirm,
        baseline_seq=(1, 1),
        post_check=PostCheckSpec(timeout_ms=500, poll_ms=50, settle_delay_ms=0),
        deadline_monotonic=550.0,
        clock=clock_exp,
        sleep_fn=clock_exp.sleep,
    )
    assert res_exp.ok is False
    assert res_exp.error_code == "SEQUENCE_TIMEOUT"
    assert cap_exp.meta_calls == 0

    # 9. P1-1：50ms settle 只剩 20ms -> 直接 SEQUENCE_TIMEOUT，不得缩短 settle 后验收成功
    clock_settle = FakeClock(560.0)
    cap_settle = ProgrammableCapture(f_confirm, clock=clock_settle, grab_seq=2)
    res_short_settle = wait_for_node_state(
        cap_settle,
        snapshot,
        target_confirm,
        baseline_seq=(1, 1),
        post_check=PostCheckSpec(timeout_ms=500, poll_ms=50, settle_delay_ms=50),
        deadline_monotonic=560.02,
        clock=clock_settle,
        sleep_fn=clock_settle.sleep,
    )
    assert res_short_settle.ok is False
    assert res_short_settle.error_code == "SEQUENCE_TIMEOUT"
    assert cap_settle.meta_calls == 0
    assert clock_settle.slept == []

    # 10. settle 期间急停代次变化 -> CANCELLED
    clock6 = FakeClock(600.0)
    gen = [1]

    def _bump_gen_on_sleep(dt: float) -> None:
        clock6.sleep(dt)
        gen[0] += 1

    cap6 = ProgrammableCapture(f_confirm, clock=clock6, grab_seq=2)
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
    cap = ProgrammableCapture(f_form, clock=clock)

    def _on_send(cmd: str, params: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click" and params and params.get("x") is not None:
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
        sleep_fn=_sleep_and_tick(clock, cap),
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
    assert [c for c, _ in tx.business_commands] == ["click", "type", "click"]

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
        sleep_fn=_sleep_and_tick(clock, cap),
    )
    assert outcome2.ok is True
    assert outcome2.completed_edges == 3
    assert outcome2.total_edges == 3
    assert outcome2.completed_steps == 3
    assert outcome2.final_node == "confirm_dialog"
    assert outcome2.business_commands_sent == 3
    assert [c for c, _ in tx2.business_commands] == ["click", "hotkey", "click"]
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
        sleep_fn=_sleep_and_tick(clock, cap_empty),
    )
    assert out_empty.ok is False
    assert out_empty.status == "verify_failed"
    assert out_empty.error_code == MapErrorCode.START_NODE_MISMATCH.value
    assert out_empty.failure_phase == "start_node_check"
    assert out_empty.business_commands_sent == 0
    assert out_empty.may_have_taken_effect is False
    assert tx1.business_commands == []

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
        sleep_fn=_sleep_and_tick(clock, cap_wrong),
    )
    assert out_wrong.ok is False
    assert out_wrong.error_code == MapErrorCode.START_NODE_MISMATCH.value
    assert out_wrong.diagnostics["observed_node"] == "confirm_dialog"
    assert out_wrong.business_commands_sent == 0
    assert out_wrong.may_have_taken_effect is False
    assert tx2.business_commands == []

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
        sleep_fn=_sleep_and_tick(clock, cap_amb),
    )
    assert out_amb.ok is False
    assert out_amb.status == "verify_failed"
    assert out_amb.error_code == MapErrorCode.CURRENT_NODE_AMBIGUOUS.value
    assert set(out_amb.diagnostics["matched_nodes"]) == {"order_form", "dup_form"}
    assert out_amb.business_commands_sent == 0
    assert out_amb.may_have_taken_effect is False
    assert tx3.business_commands == []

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
        sleep_fn=_sleep_and_tick(clock, cap_stale),
    )
    assert out_stale.ok is False
    assert out_stale.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert out_stale.business_commands_sent == 0
    assert out_stale.may_have_taken_effect is False
    assert tx4.business_commands == []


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
    cap = ProgrammableCapture(f_form, clock=clock)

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
        sleep_fn=_sleep_and_tick(clock, cap),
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
    assert [c for c, _ in tx.business_commands] == ["click", "type", "click"]
    pub = out.to_public_dict()
    assert pub["failed_step_index"] is None
    assert pub["frame_meta"] is not None

    # 2. HID 边后等待超时（落入未知画面）-> NODE_TRANSITION_FAILED, may_have_taken_effect=True
    cap2 = ProgrammableCapture(f_form, clock=clock)
    tx2 = ScriptedTransport(
        on_send=lambda cmd, _p, _i: cap2.set_scene(f_empty) if cmd == "click" else None
    )
    out_timeout = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap2,
        transport=tx2,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap2),
    )
    assert out_timeout.ok is False
    assert out_timeout.status == "verify_failed"
    assert out_timeout.error_code == MapErrorCode.NODE_TRANSITION_FAILED.value
    assert out_timeout.completed_edges == 0
    assert out_timeout.completed_steps == 1
    assert out_timeout.business_commands_sent == 1
    assert out_timeout.may_have_taken_effect is True
    assert [c for c, _ in tx2.business_commands] == ["click"]

    # 3. 纯观察边（0 HID）边后等待超时 -> may_have_taken_effect=False，0 HID
    cap3 = ProgrammableCapture(f_form, clock=clock)
    tx3 = ScriptedTransport()
    out_obs = execute_map_run(
        snapshot,
        ["observe_only_edge"],
        capture=cap3,
        transport=tx3,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap3),
    )
    assert out_obs.ok is False
    assert out_obs.error_code == MapErrorCode.WRONG_NODE_REACHED.value
    assert out_obs.business_commands_sent == 0
    assert out_obs.may_have_taken_effect is False
    assert tx3.business_commands == []

    # 纯观察边在未知画面超时 -> NODE_TRANSITION_FAILED 且 may_have_taken_effect=False
    cap4 = ProgrammableCapture(f_form, clock=clock)
    tx4 = ScriptedTransport()

    def _sleep_to_empty(dt: float) -> None:
        clock.sleep(dt)
        cap4.set_scene(f_empty)

    out_obs2 = execute_map_run(
        snapshot,
        ["observe_only_edge"],
        capture=cap4,
        transport=tx4,
        clock=clock,
        sleep_fn=_sleep_to_empty,
    )
    assert out_obs2.ok is False
    assert out_obs2.error_code == MapErrorCode.NODE_TRANSITION_FAILED.value
    assert out_obs2.business_commands_sent == 0
    assert out_obs2.may_have_taken_effect is False
    assert tx4.business_commands == []


# ---------------------------------------------------------------------------
# 6. 不可逆门禁全排列（负例 0 HID）、正例、以及 P0-1 同帧绑定回归
# ---------------------------------------------------------------------------


def test_execute_map_run_irreversible_gate_negative_matrix_zero_hid(
    tmp_path: Path,
) -> None:
    """PR2 静态不可逆门禁矩阵：凡含不可逆边均 0 HID 阻断（含完整授权），可逆路径不受 allow_irreversible 影响。"""
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])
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
            sleep_fn=_sleep_and_tick(clock, cap),
        )
        assert out.ok is False
        assert out.status == "blocked"
        assert out.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
        assert out.failure_phase == "gate"
        assert out.diagnostics["reason"] == "irreversible_disabled_in_pr2"
        assert out.blocked_edges == [irrev_edge]
        assert out.safe_prefix_edges == ["open_confirm_only"]
        assert out.business_commands_sent == 0
        assert out.may_have_taken_effect is False
        assert tx.business_commands == []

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
                sleep_fn=_sleep_and_tick(clock, cap),
            )
        assert exc.value.code == MapErrorCode.INVALID_ARG
        assert tx.business_commands == []

    # 3. 无论 confirm_irreversible_edges / confirm_map_revision 组合如何（含完整精确授权），PR2 均静态阻断 0 HID
    for confirm_edges, confirm_rev in (
        (None, snapshot.revision),
        ([], snapshot.revision),
        (["open_confirm_only"], snapshot.revision),
        (["submit_order"], None),
        (["submit_order"], "0" * 64),
        (["submit_order"], snapshot.revision),
    ):
        tx = ScriptedTransport()
        out = execute_map_run(
            snapshot,
            ["open_confirm_only", "submit_order"],
            allow_irreversible=True,
            confirm_irreversible_edges=confirm_edges,
            confirm_map_revision=confirm_rev,
            capture=cap,
            transport=tx,
            clock=clock,
            sleep_fn=_sleep_and_tick(clock, cap),
        )
        assert out.ok is False
        assert out.status == "blocked"
        assert out.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
        assert out.failure_phase == "gate"
        assert out.diagnostics["reason"] == "irreversible_disabled_in_pr2"
        assert out.blocked_edges == ["submit_order"]
        assert out.safe_prefix_edges == ["open_confirm_only"]
        assert out.business_commands_sent == 0
        assert out.may_have_taken_effect is False
        assert tx.business_commands == []

    # 4. 非终边不可逆 -> IRREVERSIBLE_GATE_BLOCKED（irreversible_disabled_in_pr2）, 0 HID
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
        sleep_fn=_sleep_and_tick(clock, cap),
    )
    assert out_nonterm.ok is False
    assert out_nonterm.status == "blocked"
    assert out_nonterm.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
    assert out_nonterm.failure_phase == "gate"
    assert out_nonterm.diagnostics["reason"] == "irreversible_disabled_in_pr2"
    assert out_nonterm.blocked_edges == ["submit_order"]
    assert out_nonterm.safe_prefix_edges == ["open_confirm_only"]
    assert out_nonterm.business_commands_sent == 0
    assert out_nonterm.may_have_taken_effect is False
    assert tx_nonterm.business_commands == []

    # 5. 双不可逆边 -> IRREVERSIBLE_GATE_BLOCKED，列出全部不可逆边，safe_prefix 为空，0 HID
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
        sleep_fn=_sleep_and_tick(clock, cap),
    )
    assert out_double.ok is False
    assert out_double.status == "blocked"
    assert out_double.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
    assert out_double.failure_phase == "gate"
    assert out_double.diagnostics["reason"] == "irreversible_disabled_in_pr2"
    assert out_double.blocked_edges == ["submit_order", "submit_order"]
    assert out_double.safe_prefix_edges == []
    assert out_double.business_commands_sent == 0
    assert out_double.may_have_taken_effect is False
    assert tx_double.business_commands == []

    # 6. 可逆路径的 confirm_map_revision 不符 -> MAP_REVISION_MISMATCH，0 HID；
    #    且可逆路径不受 allow_irreversible=True / False 影响
    tx_rev_mismatch = ScriptedTransport()
    out_rev_mismatch = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        confirm_map_revision="0" * 64,
        capture=cap,
        transport=tx_rev_mismatch,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap),
    )
    assert out_rev_mismatch.ok is False
    assert out_rev_mismatch.status == "blocked"
    assert out_rev_mismatch.error_code == MapErrorCode.MAP_REVISION_MISMATCH.value
    assert out_rev_mismatch.business_commands_sent == 0
    assert tx_rev_mismatch.business_commands == []

    for allow_flag in (False, True):
        cap_rev = ProgrammableCapture(f_form, clock=clock)
        tx_rev = ScriptedTransport(
            on_send=lambda cmd, _p, _i, _c=cap_rev: _c.set_scene(f_confirm)
            if cmd == "click"
            else None
        )
        out_rev = execute_map_run(
            snapshot,
            ["open_confirm_only"],
            allow_irreversible=allow_flag,
            confirm_map_revision=snapshot.revision,
            capture=cap_rev,
            transport=tx_rev,
            clock=clock,
            sleep_fn=_sleep_and_tick(clock, cap_rev),
        )
        assert out_rev.ok is True
        assert out_rev.completed_edges == 1
        assert out_rev.business_commands_sent == 1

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
                sleep_fn=_sleep_and_tick(clock, cap),
                **bad_kwargs,  # type: ignore[arg-type]
            )
        assert exc.value.code == MapErrorCode.INVALID_ARG
        assert tx_inv.business_commands == []


def test_execute_map_run_irreversible_full_auth_still_blocked_zero_hid(
    tmp_path: Path,
) -> None:
    """PR2 禁用不可逆执行：单边不可逆与 [可逆, 不可逆] 即使授权齐全且画面匹配，也 0 HID 静态阻断。"""
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm_full = _render_scene(patches, ["modal_header", "btn_submit"])
    clock = FakeClock(4000.0)

    # 1. 单边不可逆（edge.irreversible=True），画面与授权参数全部齐全 -> 仍 blocked，0 HID
    cap_single = ProgrammableCapture(f_confirm_full, clock=clock)
    tx_single = ScriptedTransport()
    out_single = execute_map_run(
        snapshot,
        ["submit_order"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_order"],
        confirm_map_revision=snapshot.revision,
        capture=cap_single,
        transport=tx_single,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap_single),
    )
    assert out_single.ok is False
    assert out_single.status == "blocked"
    assert out_single.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
    assert out_single.failure_phase == "gate"
    assert out_single.diagnostics["reason"] == "irreversible_disabled_in_pr2"
    assert out_single.blocked_edges == ["submit_order"]
    assert out_single.safe_prefix_edges == []
    assert out_single.completed_edges == 0
    assert out_single.business_commands_sent == 0
    assert out_single.may_have_taken_effect is False
    assert tx_single.business_commands == []

    # 2. 多边 [可逆, 不可逆] 且授权齐全 -> 静态阶段直接阻断，连可逆前缀边 0 也不执行（0 HID）
    cap_multi = ProgrammableCapture(f_form, clock=clock)
    tx_multi = ScriptedTransport()
    out_multi = execute_map_run(
        snapshot,
        ["open_confirm_only", "submit_by_target_node_irrev"],
        allow_irreversible=True,
        confirm_irreversible_edges=["submit_by_target_node_irrev"],
        confirm_map_revision=snapshot.revision,
        capture=cap_multi,
        transport=tx_multi,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap_multi),
    )
    assert out_multi.ok is False
    assert out_multi.status == "blocked"
    assert out_multi.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
    assert out_multi.failure_phase == "gate"
    assert out_multi.diagnostics["reason"] == "irreversible_disabled_in_pr2"
    assert out_multi.blocked_edges == ["submit_by_target_node_irrev"]
    assert out_multi.safe_prefix_edges == ["open_confirm_only"]
    assert out_multi.completed_edges == 0
    assert out_multi.business_commands_sent == 0
    assert out_multi.may_have_taken_effect is False
    assert tx_multi.business_commands == []


# ---------------------------------------------------------------------------
# 7. 分辨率入口不符、中途变化、以及 P0-3 粘性分辨率漂移回归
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
        sleep_fn=_sleep_and_tick(clock, cap_bad),
    )
    assert out_bad.ok is False
    assert out_bad.error_code == MapErrorCode.RESOLUTION_MISMATCH.value
    assert out_bad.diagnostics["expected_resolution"] == [FRAME_W, FRAME_H]
    assert out_bad.diagnostics["actual_resolution"] == [640, 480]
    assert out_bad.business_commands_sent == 0
    assert out_bad.may_have_taken_effect is False
    assert tx_bad.business_commands == []

    # 2. 执行途中（第 1 步 click 后、第 2 步 type 派发前）分辨率突变 -> RESOLUTION_CHANGED 且不再发 type/click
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
        sleep_fn=_sleep_and_tick(clock, cap_mid),
    )
    assert out_mid.ok is False
    assert out_mid.error_code == MapErrorCode.RESOLUTION_CHANGED.value
    assert out_mid.business_commands_sent == 1
    assert out_mid.may_have_taken_effect is True
    assert [c for c, _ in tx_mid.business_commands] == ["click"]

    # 3. 边 0 完成后、边 1 入口前分辨率突变 -> RESOLUTION_CHANGED，边 1 零 HID
    cap_between = ProgrammableCapture(f_form, clock=clock)
    edge0_clicked = [False]

    def _on_send_between(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            cap_between.set_scene(f_confirm)
            edge0_clicked[0] = True

    def _drift_after_edge0_postcheck(call_n: int) -> None:
        # call 1: f0, call 2: locked_res, call 3: match_frame, call 4: pre-send probe,
        # call 5: post-cmd baseline, call 6: wait_for_node_state poll,
        # call 7: edge 1 entry check -> 漂移
        if edge0_clicked[0] and call_n >= 7:
            cap_between._frame = f_wrong_res.copy()

    cap_between.on_get_meta = _drift_after_edge0_postcheck
    tx_between = ScriptedTransport(on_send=_on_send_between)
    out_between = execute_map_run(
        snapshot,
        ["open_confirm_only", "back_to_form"],
        capture=cap_between,
        transport=tx_between,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap_between),
    )
    assert out_between.ok is False
    assert out_between.error_code == MapErrorCode.RESOLUTION_CHANGED.value
    assert out_between.completed_edges == 1
    assert out_between.failed_edge_index == 1
    assert [c for c, _ in tx_between.business_commands] == ["click"]


def test_p0_3_transient_resolution_drift_is_sticky_across_park_and_post_cmd(
    tmp_path: Path,
) -> None:
    """P0-3 回归：短暂一帧分辨率漂移随后恢复原尺寸 -> 粘性中止，后续 0 HID。"""
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "park_open": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [
                    {
                        "action": "locate_and_click",
                        "anchor_id": "btn_open_confirm",
                        "park_cursor": [950, 950],
                        "park_settle_ms": 0,
                    }
                ],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])
    f_wrong = _textured_bg(640, 480)
    clock = FakeClock(5500.0)

    # Case 1：park_cursor 的 pre_park 抓帧（sequence.py 会 except Exception 吞掉）遇到 640x480，
    # 紧接着下一帧恢复 320x240 -> 粘性 abort 仍拦截 move/click，底层 0 HID！
    cap1 = ProgrammableCapture(f_form, clock=clock)

    def _one_shot_drift_at_pre_park(call_n: int) -> None:
        # call 1: f0, call 2: locked_res, call 3: pre_park (吞异常处!) -> 短暂 640x480
        # call 4+: 恢复 320x240
        if call_n == 3:
            cap1.set_scene(f_wrong)
        elif call_n == 4:
            cap1.set_scene(f_form)

    cap1.on_get_meta = _one_shot_drift_at_pre_park
    tx1 = ScriptedTransport()
    out1 = execute_map_run(
        snapshot,
        ["park_open"],
        capture=cap1,
        transport=tx1,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap1),
    )
    assert out1.ok is False
    assert out1.error_code == MapErrorCode.RESOLUTION_CHANGED.value
    assert out1.business_commands_sent == 0
    assert out1.may_have_taken_effect is False
    assert tx1.business_commands == []

    # Case 2：边 0 click 回执后的 post-cmd baseline 遇到短暂 640x480，随后恢复 320x240 ->
    # 边 0 即使 execute_sequence.ok 也必须失败且边 1 零 HID！
    cap2 = ProgrammableCapture(f_form, clock=clock)
    post_cmd_calls = [0]
    click_sent = [False]

    def _on_send_click(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            click_sent[0] = True
            cap2.set_scene(f_wrong)

    def _recover_after_post_cmd(_call_n: int) -> None:
        if click_sent[0]:
            post_cmd_calls[0] += 1
            if post_cmd_calls[0] >= 2:
                cap2.set_scene(f_confirm)

    cap2.on_get_meta = _recover_after_post_cmd
    tx2 = ScriptedTransport(on_send=_on_send_click)
    out2 = execute_map_run(
        snapshot,
        ["open_confirm_only", "back_to_form"],
        capture=cap2,
        transport=tx2,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap2),
    )
    assert out2.ok is False
    assert out2.error_code == MapErrorCode.RESOLUTION_CHANGED.value
    assert out2.completed_edges == 0
    assert out2.business_commands_sent == 1
    assert out2.may_have_taken_effect is True
    assert [c for c, _ in tx2.business_commands] == ["click"]


# ---------------------------------------------------------------------------
# 8. 急停事件、急停代次、park_cursor 部分生效、以及 P0-2 probe 期间急停回归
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
        sleep_fn=_sleep_and_tick(clock, cap1),
    )
    assert out1.ok is False
    assert out1.status == "cancelled"
    assert out1.error_code == "CANCELLED"
    assert out1.business_commands_sent == 0
    assert out1.may_have_taken_effect is False
    assert tx1.business_commands == []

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
        sleep_fn=_sleep_and_tick(clock, cap2),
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


def test_p0_2_stop_during_pre_dispatch_probe_blocks_hid_send(tmp_path: Path) -> None:
    """P0-2 回归：派发前分辨率 probe 期间置位 stop_event / 推进 stop_generation -> 0 业务发送，CANCELLED。"""
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    clock = FakeClock(6500.0)

    # Case 1：probe 期间同时置位 stop_event 并推进代次
    ev = threading.Event()
    gen = [1]
    cap1 = ProgrammableCapture(f_form, clock=clock)

    def _stop_during_probe(call_n: int) -> None:
        # call 1: f0, call 2: locked_res, call 3: locate_and_click match_frame, call 4: send_command pre-dispatch probe
        if call_n == 4:
            ev.set()
            gen[0] += 1

    cap1.on_get_meta = _stop_during_probe
    tx1 = ScriptedTransport()
    out1 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap1,
        transport=tx1,
        stop_event=ev,
        stop_generation_getter=lambda: gen[0],
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap1),
    )
    assert out1.ok is False
    assert out1.status == "cancelled"
    assert out1.error_code == "CANCELLED"
    assert out1.business_commands_sent == 0
    assert out1.may_have_taken_effect is False
    assert tx1.business_commands == []

    # Case 2：probe 期间仅推进代次（不置 stop_event）
    gen2 = [5]
    cap2 = ProgrammableCapture(f_form, clock=clock)

    def _bump_gen_during_probe(call_n: int) -> None:
        if call_n == 4:
            gen2[0] += 1

    cap2.on_get_meta = _bump_gen_during_probe
    tx2 = ScriptedTransport()
    out2 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap2,
        transport=tx2,
        stop_generation_getter=lambda: gen2[0],
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap2),
    )
    assert out2.ok is False
    assert out2.status == "cancelled"
    assert out2.error_code == "CANCELLED"
    assert out2.business_commands_sent == 0
    assert out2.may_have_taken_effect is False
    assert tx2.business_commands == []


# ---------------------------------------------------------------------------
# 9. 传输故障、P1-4 精确业务计数与 P1-5 序列入口失败归类
# ---------------------------------------------------------------------------


def test_execute_map_run_transport_faults_counting_and_entry_phase(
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
        sleep_fn=_sleep_and_tick(clock, cap1),
    )
    assert out1.ok is False
    assert out1.status == "error"
    assert out1.error_code == ErrorCode.SERIAL_TIMEOUT.value
    assert out1.failed_edge_index == 0
    assert out1.failed_step_index == 1
    assert out1.completed_steps == 1
    assert out1.business_commands_sent == 2
    assert out1.may_have_taken_effect is True
    assert out1.release_all_attempted is True
    assert out1.release_all_succeeded is True
    sent_cmds = [f["cmd"] for f in tx1.sent_frames]
    assert sent_cmds.count("type") == 1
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
        sleep_fn=_sleep_and_tick(clock, cap2),
    )
    assert out2.ok is False
    assert out2.error_code == ErrorCode.SERIAL_DISCONNECTED.value
    assert out2.may_have_taken_effect is True
    assert out2.business_commands_sent == 1
    assert out2.release_all_attempted is True
    assert out2.release_all_succeeded is False
    assert tx2.release_all_calls == 1
    assert [c for c, _ in tx2.business_commands] == ["click"]

    # 3. P1-5：入口 status() 显示 USB_NOT_MOUNTED -> failure_phase="edge_entry", failed_step_index=None, 0 HID
    cap3 = ProgrammableCapture(f_form, clock=clock)
    tx3 = ScriptedTransport(connected=True, usb_mounted=False)
    out3 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap3,
        transport=tx3,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap3),
    )
    assert out3.ok is False
    assert out3.error_code == ErrorCode.USB_NOT_MOUNTED.value
    assert out3.failure_phase == "edge_entry"
    assert out3.failed_edge_index == 0
    assert out3.failed_step_index is None
    assert out3.business_commands_sent == 0
    assert out3.may_have_taken_effect is False
    assert tx3.business_commands == []

    # 4. P1-4：业务命令写出并收到固件 INVALID_ARG 回执 -> business_commands_sent == 1
    cap4 = ProgrammableCapture(f_form, clock=clock)
    tx4 = ScriptedTransport(
        on_send=lambda cmd, _p, _i: TransportResponse(
            id=1, ok=False, err=ErrorCode.INVALID_ARG, msg="device rejected"
        )
        if cmd == "click"
        else None
    )
    out4 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap4,
        transport=tx4,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap4),
    )
    assert out4.ok is False
    assert out4.error_code == ErrorCode.INVALID_ARG.value
    assert out4.business_commands_sent == 1
    assert [c for c, _ in tx4.business_commands] == ["click"]

    # 5. P1-4：写前 SERIAL_TIMEOUT（may_have_taken_effect=False，例如写前串口阻塞/锁超时）-> business_commands_sent == 0
    cap5 = ProgrammableCapture(f_form, clock=clock)

    def _prewrite_timeout(
        cmd: str, _p: dict[str, Any] | None, _idx: int
    ) -> TransportResponse | None:
        if cmd == "click":
            raise TransportError(
                ErrorCode.SERIAL_TIMEOUT,
                "pre-write timeout before wire write",
                may_have_taken_effect=False,
            )
        return None

    tx5 = ScriptedTransport(on_send=_prewrite_timeout)
    out5 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap5,
        transport=tx5,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap5),
    )
    assert out5.ok is False
    assert out5.error_code == ErrorCode.SERIAL_TIMEOUT.value
    assert out5.business_commands_sent == 0


# ---------------------------------------------------------------------------
# 10. 共享单调截止时间与 P1-1 慢 probe / 短 deadline 回归
# ---------------------------------------------------------------------------


def test_execute_map_run_shared_monotonic_deadline_and_slow_probe(
    tmp_path: Path,
) -> None:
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
    cap = ProgrammableCapture(f_form, clock=clock)
    tx = ScriptedTransport(
        on_send=lambda cmd, _p, _i: cap.set_scene(f_confirm) if cmd == "click" else None
    )

    # 1. 多边共享 1.0s 截止时间：边 0 消耗 0.8s，边 1 不获新预算并在 sleep(500) 超时且不发 hotkey
    out = execute_map_run(
        snapshot,
        ["slow_edge_1", "slow_edge_2"],
        max_duration_s=1.0,
        max_sequence_duration_s=20.0,
        capture=cap,
        transport=tx,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap),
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

    # 2. max_duration_s 超出 max_sequence_duration_s 时受后者封顶
    clock_cap = FakeClock(9000.0)
    cap_cap = ProgrammableCapture(f_form, clock=clock_cap)
    tx_cap = ScriptedTransport()
    out_cap = execute_map_run(
        snapshot,
        ["slow_edge_1"],
        max_duration_s=60.0,
        max_sequence_duration_s=0.4,
        capture=cap_cap,
        transport=tx_cap,
        clock=clock_cap,
        sleep_fn=_sleep_and_tick(clock_cap, cap_cap),
        started_monotonic=9000.0,
    )
    assert out_cap.ok is False
    assert out_cap.status == "timeout"
    assert out_cap.error_code == "SEQUENCE_TIMEOUT"
    assert out_cap.business_commands_sent == 0
    assert out_cap.may_have_taken_effect is False
    assert tx_cap.business_commands == []

    # 3. P1-1：总预算 200ms，派发前 probe 耗时 250ms -> 不发送 click，SEQUENCE_TIMEOUT
    clock_slow = FakeClock(9500.0)
    cap_slow = ProgrammableCapture(f_form, clock=clock_slow)

    def _slow_probe(call_n: int) -> None:
        # call 4 为 _GuardedHidTransport.send_command 的派发前 probe
        if call_n == 4:
            clock_slow.advance(0.25)
            cap_slow.advance()

    cap_slow.on_get_meta = _slow_probe
    tx_slow = ScriptedTransport()
    out_slow = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        max_duration_s=0.2,
        capture=cap_slow,
        transport=tx_slow,
        clock=clock_slow,
        sleep_fn=_sleep_and_tick(clock_slow, cap_slow),
        started_monotonic=9500.0,
    )
    assert out_slow.ok is False
    assert out_slow.status == "timeout"
    assert out_slow.error_code == "SEQUENCE_TIMEOUT"
    assert out_slow.business_commands_sent == 0
    assert out_slow.may_have_taken_effect is False
    assert tx_slow.business_commands == []


def test_step_verify_uses_shared_deadline_error_priority(tmp_path: Path) -> None:
    """步内 verify 横跨总截止时须报 SEQUENCE_TIMEOUT，不得降级为局部 WAIT_TIMEOUT。"""
    verify = {
        "mode": "template_present",
        "anchor_id": "modal_header",
        "settle_delay_ms": 0,
        "poll_ms": 50,
        "timeout_ms": 500,
    }
    steps = [
        {"action": "click", "x": 100, "y": 100, "verify": verify},
        {"action": "key_press", "keys": ["enter"]},
    ]
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "click_verify_then_enter": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": steps,
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])

    # 1. 总预算 200ms 小于 verify 的 500ms 局部超时：总截止绑定 -> SEQUENCE_TIMEOUT
    clock = FakeClock(43000.0)
    cap = ProgrammableCapture(f_form, clock=clock)
    tx = ScriptedTransport()
    out = execute_map_run(
        snapshot,
        ["click_verify_then_enter"],
        max_duration_s=0.2,
        capture=cap,
        transport=tx,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap),
    )
    assert out.ok is False
    assert out.status == "timeout"
    assert out.error_code == "SEQUENCE_TIMEOUT"
    assert out.business_commands_sent == 1
    assert [cmd for cmd, _ in tx.business_commands] == ["click"]

    # 2. 总预算 1.0s 大于 verify 的 500ms 局部超时：局部超时绑定 -> WAIT_TIMEOUT
    clock2 = FakeClock(44000.0)
    cap2 = ProgrammableCapture(f_form, clock=clock2)
    tx2 = ScriptedTransport()
    out2 = execute_map_run(
        snapshot,
        ["click_verify_then_enter"],
        max_duration_s=1.0,
        capture=cap2,
        transport=tx2,
        clock=clock2,
        sleep_fn=_sleep_and_tick(clock2, cap2),
    )
    assert out2.ok is False
    assert out2.status == "verify_failed"
    assert out2.error_code == "WAIT_TIMEOUT"
    assert out2.business_commands_sent == 1
    assert [cmd for cmd, _ in tx2.business_commands] == ["click"]


def test_status_latency_cannot_start_capture_after_deadline(tmp_path: Path) -> None:
    """transport.status() 阻塞耗尽总预算后，不得再启动入口抓帧或派发 HID。"""
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    clock = FakeClock(45000.0)
    cap = ProgrammableCapture(f_form, clock=clock)

    class _SlowStatusTransport(ScriptedTransport):
        def status(self) -> TransportStatus:
            clock.advance(0.25)
            return super().status()

    tx = _SlowStatusTransport()
    out = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        max_duration_s=0.2,
        capture=cap,
        transport=tx,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap),
    )
    assert out.ok is False
    assert out.status == "timeout"
    assert out.error_code == "SEQUENCE_TIMEOUT"
    assert out.business_commands_sent == 0
    assert out.may_have_taken_effect is False
    assert tx.business_commands == []
    # 入口帧仅抓取一次；status 超预算后不得再发起 execute_sequence 的入口抓帧
    assert cap.meta_calls == 1


# ---------------------------------------------------------------------------
# 11. P1-2 / P1-3 回归与多边不可逆、预检、type 分片急停
# ---------------------------------------------------------------------------


def test_p1_2_missing_post_cmd_baseline_fails_without_fallback_to_pre_edge(
    tmp_path: Path,
) -> None:
    """P1-2 回归：最后命令回执后 baseline 抓取失败 -> 边失败，绝不回退到命令前帧使边误成功。"""
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "click_fixed_to_confirm": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [{"action": "click", "x": 100, "y": 100}],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])
    clock = FakeClock(9800.0)
    cap = ProgrammableCapture(f_form, clock=clock)
    click_done = [False]
    after_click_reads = [0]

    def _on_click(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            click_done[0] = True
            cap.set_error("transient uvc drop on post-cmd baseline")

    def _recover_after_failed_baseline(_call_n: int) -> None:
        if click_done[0]:
            after_click_reads[0] += 1
            if after_click_reads[0] >= 2:
                cap.set_error(None)
                cap.set_scene(f_confirm)

    cap.on_get_meta = _recover_after_failed_baseline
    tx = ScriptedTransport(on_send=_on_click)
    out = execute_map_run(
        snapshot,
        ["click_fixed_to_confirm"],
        capture=cap,
        transport=tx,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap),
    )
    assert out.ok is False
    assert out.error_code == "CAPTURE_ERROR"
    assert out.completed_edges == 0
    assert out.business_commands_sent == 1
    assert out.may_have_taken_effect is True
    assert [c for c, _ in tx.business_commands] == ["click"]


def test_p1_3_stale_frame_in_step_verify_and_after_slow_probe_blocks_subsequent_hid(
    tmp_path: Path,
) -> None:
    """P1-3 回归：步内 verify 遇超龄帧阻断后续 hotkey；慢 probe 使已匹配点击帧超龄阻断 click。"""
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "click_verify_then_enter": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [
                    {
                        "action": "click",
                        "x": 100,
                        "y": 100,
                        "verify": {
                            "mode": "template_present",
                            "anchor_id": "modal_header",
                            "settle_delay_ms": 0,
                            "poll_ms": 50,
                            "timeout_ms": 400,
                        },
                    },
                    {"action": "key_press", "keys": ["enter"]},
                ],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])

    # Case 1：步内 verify 拿到年龄 2.0s (> 1.0s) 的 confirm 帧 -> 绝不通过并阻断后续 hotkey
    clock1 = FakeClock(9900.0)
    cap1 = ProgrammableCapture(f_form, clock=clock1)

    def _produce_stale_confirm_after_click(
        cmd: str, _p: dict[str, Any] | None, _idx: int
    ) -> None:
        if cmd == "click":
            cap1.set_scene(f_confirm, age_offset_s=2.0)

    tx1 = ScriptedTransport(on_send=_produce_stale_confirm_after_click)
    out1 = execute_map_run(
        snapshot,
        ["click_verify_then_enter"],
        max_frame_age_s=1.0,
        capture=cap1,
        transport=tx1,
        clock=clock1,
        sleep_fn=_sleep_and_tick(clock1, cap1),
    )
    assert out1.ok is False
    assert out1.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert out1.business_commands_sent == 1
    assert out1.may_have_taken_effect is True
    assert [c for c, _ in tx1.business_commands] == ["click"]  # hotkey 绝未派发

    # Case 2：locate_and_click 匹配新鲜帧后，派发前 probe 耗时 1.2s（即使 probe 帧本身新鲜），
    # 已匹配点击帧超龄 -> 阻断 click，STALE_MATCH_FRAME，0 HID
    clock2 = FakeClock(9950.0)
    cap2 = ProgrammableCapture(f_form, clock=clock2)

    def _probe_ages_match_frame(call_n: int) -> None:
        # call 4 为 _GuardedHidTransport.send_command("click") 的 probe
        if call_n == 4:
            clock2.advance(1.2)
            cap2.advance()  # probe 帧时间戳最新，但此前 match_frame 已老去 1.2s > 1.0s

    cap2.on_get_meta = _probe_ages_match_frame
    tx2 = ScriptedTransport()
    out2 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        max_duration_s=10.0,
        max_frame_age_s=1.0,
        capture=cap2,
        transport=tx2,
        clock=clock2,
        sleep_fn=_sleep_and_tick(clock2, cap2),
    )
    assert out2.ok is False
    assert out2.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert out2.business_commands_sent == 0
    assert out2.may_have_taken_effect is False
    assert tx2.business_commands == []


def test_execute_map_run_precheck_budget_wait_drift_and_type_chunk_guards(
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
    clock = FakeClock(10000.0)
    cap_m = ProgrammableCapture(f_form, clock=clock)

    # 1. 路径预校验（空边/未知边/不连通/超预算/缺参）均在 0 HID 前抛 INVALID_ARG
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
        assert tx_pre.business_commands == []

    # 2. 步内 wait_for_condition 期间分辨率漂移 -> RESOLUTION_CHANGED 且不发后续 click
    cap_wait = ProgrammableCapture(f_form, clock=clock)

    def _drift_in_wait(call_n: int) -> None:
        if call_n >= 4:
            cap_wait.set_scene(_textured_bg(640, 480))

    cap_wait.on_get_meta = _drift_in_wait
    tx_wait = ScriptedTransport()
    out_wait = execute_map_run(
        snapshot,
        ["wait_and_click"],
        capture=cap_wait,
        transport=tx_wait,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap_wait),
    )
    assert out_wait.ok is False
    assert out_wait.error_code == MapErrorCode.RESOLUTION_CHANGED.value
    assert out_wait.business_commands_sent == 0
    assert out_wait.may_have_taken_effect is False
    assert tx_wait.business_commands == []

    # 3. 多分片 type 在第 1 片后触发急停代次推进 -> 第 2 片不派发，已发片数与效果准确，且触发 release_all_fn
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
        sleep_fn=_sleep_and_tick(clock, cap_type),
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
    assert [c for c, _ in tx_type.business_commands] == ["type"]


# ---------------------------------------------------------------------------
# 12. 复审回归：P1-A / P1-B / P1-C / P2
# ---------------------------------------------------------------------------


def test_p1_a_slow_probe_clamps_timeout_and_no_post_deadline_diag_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-A 回归：慢 probe 压缩传给底层 transport 的 timeout_s；总截止后 0 诊断抓帧；诊断期间急停返回 CANCELLED。"""
    import ai_peripheral_mcp.control_map as cm_mod

    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])
    f_error = _render_scene(patches, ["badge_error"])

    # Case 1：总预算 250ms（cleanup reserve=50ms），派发前 probe 耗时 180ms ->
    # 底层 inner.send_command 收到的 timeout_s 必须压缩到 <= 20ms（而非旧的 200ms）
    clock1 = FakeClock(12000.0)
    cap1 = ProgrammableCapture(f_form, clock=clock1)

    def _probe_consumes_180ms(call_n: int) -> None:
        if call_n == 4:
            clock1.advance(0.18)
            cap1.advance()

    cap1.on_get_meta = _probe_consumes_180ms
    tx1 = ScriptedTransport(
        on_send=lambda cmd, _p, _i: cap1.set_scene(f_confirm) if cmd == "click" else None
    )
    execute_map_run(
        snapshot,
        ["open_confirm_only"],
        max_duration_s=0.25,
        command_timeout_s=2.0,
        capture=cap1,
        transport=tx1,
        clock=clock1,
        sleep_fn=_sleep_and_tick(clock1, cap1),
        started_monotonic=12000.0,
    )
    click_timeouts = [t for c, t in tx1.sent_timeouts if c == "click"]
    assert len(click_timeouts) == 1
    assert click_timeouts[0] is not None
    assert 0.0 < click_timeouts[0] <= 0.02 + 1e-6

    # Case 2：wait_for_node_state 总截止已耗尽 -> 绝不发起额外诊断抓帧，返回 SEQUENCE_TIMEOUT（非 WRONG_NODE_REACHED）
    clock2 = FakeClock(12100.0)
    cap2 = ProgrammableCapture(f_error, clock=clock2, grab_seq=1)
    calls_after_deadline = [0]
    total_deadline = 12100.12

    def _track_post_deadline_capture(_call_n: int) -> None:
        if clock2() >= total_deadline - 1e-9:
            calls_after_deadline[0] += 1

    cap2.on_get_meta = _track_post_deadline_capture
    wres_expired = wait_for_node_state(
        cap2,
        snapshot,
        snapshot.control_map.nodes["confirm_dialog"],  # type: ignore[union-attr]
        baseline_seq=(1, 1),
        post_check=PostCheckSpec(timeout_ms=500, poll_ms=50, settle_delay_ms=0),
        deadline_monotonic=total_deadline,
        clock=clock2,
        sleep_fn=_sleep_and_tick(clock2, cap2),
    )
    assert wres_expired.ok is False
    assert wres_expired.error_code == "SEQUENCE_TIMEOUT"
    assert calls_after_deadline[0] == 0

    # Case 3：有剩余总预算进入诊断，诊断抓帧期间置位 stop_event -> 返回 CANCELLED（而非 WRONG_NODE_REACHED）
    clock3 = FakeClock(12200.0)
    cap3 = ProgrammableCapture(f_error, clock=clock3, grab_seq=1)
    ev_diag_cap = threading.Event()

    def _stop_on_diag_capture(_call_n: int) -> None:
        # post_check timeout_ms=100 到期后的诊断抓帧（clock >= 12200.10）置位 stop
        if clock3() >= 12200.10 - 1e-9:
            ev_diag_cap.set()

    cap3.on_get_meta = _stop_on_diag_capture
    wres_stop_cap = wait_for_node_state(
        cap3,
        snapshot,
        snapshot.control_map.nodes["confirm_dialog"],  # type: ignore[union-attr]
        baseline_seq=(1, 1),
        post_check=PostCheckSpec(timeout_ms=100, poll_ms=50, settle_delay_ms=0),
        deadline_monotonic=12205.0,
        stop_event=ev_diag_cap,
        clock=clock3,
        sleep_fn=_sleep_and_tick(clock3, cap3),
    )
    assert wres_stop_cap.ok is False
    assert wres_stop_cap.status == "cancelled"
    assert wres_stop_cap.error_code == "CANCELLED"

    # Case 4：诊断匹配 detect_current_node 执行期间急停代次推进 -> 返回 CANCELLED（而非 WRONG_NODE_REACHED）
    clock4 = FakeClock(12300.0)
    cap4 = ProgrammableCapture(f_error, clock=clock4, grab_seq=1)
    gen_diag = [1]
    real_detect = cm_mod.detect_current_node

    def _detect_with_mid_stop(bgr: np.ndarray, snap: MapSnapshot) -> Any:
        res = real_detect(bgr, snap)
        gen_diag[0] += 1
        return res

    monkeypatch.setattr(cm_mod, "detect_current_node", _detect_with_mid_stop)
    wres_stop_match = wait_for_node_state(
        cap4,
        snapshot,
        snapshot.control_map.nodes["confirm_dialog"],  # type: ignore[union-attr]
        baseline_seq=(1, 1),
        post_check=PostCheckSpec(timeout_ms=100, poll_ms=50, settle_delay_ms=0),
        deadline_monotonic=12305.0,
        stop_generation_getter=lambda: gen_diag[0],
        clock=clock4,
        sleep_fn=_sleep_and_tick(clock4, cap4),
    )
    assert wres_stop_match.ok is False
    assert wres_stop_match.status == "cancelled"
    assert wres_stop_match.error_code == "CANCELLED"


def test_p1_b_post_cmd_baseline_monotonic_no_regression_or_pre_ack_frame(
    tmp_path: Path,
) -> None:
    """P1-B 回归：pre=11 -> 回执后读 9 -> 重见命令前 11 必须失败；回执前时间戳帧必须失败；纯观察边允许边前基线。"""
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "click_fixed_to_confirm": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [{"action": "click", "x": 100, "y": 100}],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])

    # Case 1：pre_dispatch probe=seq 11（含 confirm 画面），回执后先读到倒退 seq=9，再重见 seq=11 -> 边失败，绝不误通过
    clock1 = FakeClock(13000.0)
    cap1 = ProgrammableCapture(f_form, clock=clock1, grab_seq=10)
    post_ack_script_set = [False]

    def _on_meta_before_send(call_n: int) -> None:
        # call 1: f0(seq=10), call 2: locked_res(seq=10), call 3: pre-dispatch probe(seq=11, confirm!)
        if call_n == 3 and not post_ack_script_set[0]:
            cap1.set_scene(f_confirm, grab_seq=11)

    def _on_click_regress(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            post_ack_script_set[0] = True
            t_ack = clock1()
            cap1.set_scripted(
                [
                    CapturedFrame(f_form, 1, 9, t_ack),
                    CapturedFrame(f_confirm, 1, 11, t_ack + 0.02),
                ]
            )

    cap1.on_get_meta = _on_meta_before_send
    tx1 = ScriptedTransport(on_send=_on_click_regress)
    out1 = execute_map_run(
        snapshot,
        ["click_fixed_to_confirm"],
        capture=cap1,
        transport=tx1,
        clock=clock1,
        sleep_fn=clock1.sleep,
    )
    assert out1.ok is False
    assert out1.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert out1.diagnostics["reason"] == "frame_seq_regressed"
    assert out1.completed_edges == 0
    assert out1.business_commands_sent == 1
    assert out1.may_have_taken_effect is True
    assert [c for c, _ in tx1.business_commands] == ["click"]

    # Case 2：回执后读到 seq=12 (>11)，但其 captured_monotonic 早于命令回执时刻 -> 拒绝，STALE_MATCH_FRAME
    clock2 = FakeClock(13100.0)
    cap2 = ProgrammableCapture(f_form, clock=clock2, grab_seq=11)

    def _on_click_pre_ack_frame(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            t_before_ack = clock2()
            clock2.advance(0.05)  # 模拟串口往返耗时 50ms，ack 发生在 t_before_ack + 0.05
            # 但帧采于回执前（t_before_ack + 0.01 < ack_monotonic）
            cap2.set_scripted(
                [CapturedFrame(f_confirm, 1, 12, t_before_ack + 0.01)]
            )

    tx2 = ScriptedTransport(on_send=_on_click_pre_ack_frame)
    out2 = execute_map_run(
        snapshot,
        ["click_fixed_to_confirm"],
        capture=cap2,
        transport=tx2,
        clock=clock2,
        sleep_fn=clock2.sleep,
    )
    assert out2.ok is False
    assert out2.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert out2.completed_edges == 0
    assert out2.business_commands_sent == 1
    assert out2.may_have_taken_effect is True
    assert [c for c, _ in tx2.business_commands] == ["click"]

    # Case 3：无 HID 的纯观察边仍允许使用边前 baseline，新帧到达后成功通过
    clock3 = FakeClock(13200.0)
    cap3 = ProgrammableCapture(f_form, clock=clock3, grab_seq=5)
    tx3 = ScriptedTransport()

    def _sleep_transition_confirm(dt: float) -> None:
        clock3.sleep(dt)
        cap3.set_scene(f_confirm)

    out3 = execute_map_run(
        snapshot,
        ["observe_only_edge"],
        capture=cap3,
        transport=tx3,
        clock=clock3,
        sleep_fn=_sleep_transition_confirm,
    )
    assert out3.ok is True
    assert out3.completed_edges == 1
    assert out3.final_node == "confirm_dialog"
    assert out3.business_commands_sent == 0
    assert out3.may_have_taken_effect is False
    assert tx3.business_commands == []


def test_p1_c_opencv_stable_grab_timestamp_and_verify_post_match_age_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-C 回归：OpenCVCapture 同 grab 重复 retrieve 不刷新时间戳；verify 匹配超龄阻断后续 hotkey；默认 None 不变。"""
    import time as real_time

    import ai_peripheral_mcp.sequence as seq_mod
    from ai_peripheral_mcp.capture.opencv_cap import OpenCVCapture
    from ai_peripheral_mcp.sequence import WaitSpec, run_wait_for_condition

    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "click_verify_then_enter": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [
                    {
                        "action": "click",
                        "x": 100,
                        "y": 100,
                        "verify": {
                            "mode": "template_present",
                            "anchor_id": "modal_header",
                            "settle_delay_ms": 0,
                            "poll_ms": 50,
                            "timeout_ms": 400,
                        },
                    },
                    {"action": "key_press", "keys": ["enter"]},
                ],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])

    # Case 1：真实 OpenCVCapture 同一次 grab 后隔 40ms 重复 get_latest_frame_meta()，
    # captured_monotonic 保持原 grab 时刻不刷新，在 max_frame_age_s=0.015 下正确触发 STALE_MATCH_FRAME 且 0 HID
    class _FakeVideoCapture:
        def __init__(self, _idx: int) -> None:
            self._opened = True

        def isOpened(self) -> bool:
            return self._opened

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return float(FRAME_W)
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(FRAME_H)
            return 0.0

        def grab(self) -> bool:
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            return True, f_form.copy()

        def release(self) -> None:
            self._opened = False

    # 暂停后台循环的二次 grab，精确验证同一次 grab_seq=1 隔 40ms 重复 retrieve 不刷新时间戳
    monkeypatch.setattr(
        OpenCVCapture, "_grab_loop", lambda self, session: session.stop_event.wait()
    )
    cap_ocv = OpenCVCapture(
        device_index=0,
        capture_factory=lambda idx: _FakeVideoCapture(idx),
    )
    cap_ocv.start()
    try:
        meta1 = cap_ocv.get_latest_frame_meta()
        real_time.sleep(0.04)
        meta2 = cap_ocv.get_latest_frame_meta()
        assert meta1.grab_seq == meta2.grab_seq == 1
        assert meta2.captured_monotonic == meta1.captured_monotonic
        assert real_time.monotonic() - meta2.captured_monotonic >= 0.035

        tx_ocv = ScriptedTransport()
        out_ocv = execute_map_run(
            snapshot,
            ["open_confirm_only"],
            max_frame_age_s=0.015,
            capture=cap_ocv,
            transport=tx_ocv,
        )
        assert out_ocv.ok is False
        assert out_ocv.error_code == MapErrorCode.STALE_MATCH_FRAME.value
        assert out_ocv.business_commands_sent == 0
        assert tx_ocv.business_commands == []
    finally:
        cap_ocv.close()

    # Case 2：步内 verify 读出时帧新鲜，但匹配耗时 600ms 超过 max_frame_age_s=0.5s ->
    # verify 不得返回成功，后续 hotkey 0 派发
    clock2 = FakeClock(14000.0)
    cap2 = ProgrammableCapture(f_form, clock=clock2)
    real_seq_match = seq_mod.match_template

    def _slow_verify_match(*args: Any, **kwargs: Any) -> Any:
        res = real_seq_match(*args, **kwargs)
        clock2.advance(0.6)
        return res

    monkeypatch.setattr(seq_mod, "match_template", _slow_verify_match)
    tx2 = ScriptedTransport(
        on_send=lambda cmd, _p, _i: cap2.set_scene(f_confirm) if cmd == "click" else None
    )
    out2 = execute_map_run(
        snapshot,
        ["click_verify_then_enter"],
        max_frame_age_s=0.5,
        max_duration_s=5.0,
        capture=cap2,
        transport=tx2,
        clock=clock2,
        sleep_fn=_sleep_and_tick(clock2, cap2),
    )
    assert out2.ok is False
    assert out2.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert out2.business_commands_sent == 1
    assert out2.may_have_taken_effect is True
    assert [c for c, _ in tx2.business_commands] == ["click"]  # hotkey 绝未派发

    # Case 3：直接调用 run_wait_for_condition 且 max_frame_age_s=None（Phase 1 默认）时行为不变
    clock3 = FakeClock(14100.0)
    cap3 = ProgrammableCapture(f_confirm, clock=clock3, grab_seq=2)
    spec = WaitSpec(
        mode="template_present",
        template_id="modal_header",
        loaded_template=snapshot.anchors["modal_header"],
        timeout_ms=2000,
        poll_ms=50,
        settle_delay_ms=0,
    )
    wres_phase1 = run_wait_for_condition(
        cap3,
        spec,
        clock=clock3,
        sleep_fn=_sleep_and_tick(clock3, cap3),
    )
    assert wres_phase1.ok is True


def test_p2_failure_phase_entry_vs_step0_and_primary_error_priority(
    tmp_path: Path,
) -> None:
    """P2 回归：USB_NOT_MOUNTED + 回执后基线抓帧失败保留主错误并附 secondary_abort；首步写前断连标 step 0；入口未挂载标 None。"""
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    clock = FakeClock(16000.0)

    # Case 1：设备回执 USB_NOT_MOUNTED（失败回执不做 post-command baseline 抓帧，0 次额外抓帧，保留主错误 USB_NOT_MOUNTED）
    cap1 = ProgrammableCapture(f_form, clock=clock)
    calls_at_unmounted = [0]

    def _unmounted_and_drop_capture(
        cmd: str, _p: dict[str, Any] | None, _idx: int
    ) -> TransportResponse | None:
        if cmd == "click":
            calls_at_unmounted[0] = cap1.meta_calls
            cap1.set_error("capture dropped right after USB_NOT_MOUNTED")
            return TransportResponse(
                id=1,
                ok=False,
                err=ErrorCode.USB_NOT_MOUNTED,
                msg="USB HID not mounted on target",
            )
        return None

    tx1 = ScriptedTransport(on_send=_unmounted_and_drop_capture)
    out1 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap1,
        transport=tx1,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap1),
    )
    assert out1.ok is False
    assert out1.error_code == ErrorCode.USB_NOT_MOUNTED.value
    assert out1.failure_phase == "edge_steps"
    assert out1.failed_step_index == 0
    assert out1.business_commands_sent == 1
    assert out1.may_have_taken_effect is True
    assert cap1.meta_calls == calls_at_unmounted[0]  # 失败回执绝不发起额外基线抓帧
    assert [c for c, _ in tx1.business_commands] == ["click"]

    # Case 2：入口 status() 正常，但第 0 步写前 SERIAL_DISCONNECTED ->
    # failure_phase="edge_steps"、failed_step_index=0（不再误归 edge_entry）
    cap2 = ProgrammableCapture(f_form, clock=clock)

    def _step0_prewrite_disconnect(
        cmd: str, _p: dict[str, Any] | None, _idx: int
    ) -> TransportResponse | None:
        if cmd == "click":
            raise TransportError(
                ErrorCode.SERIAL_DISCONNECTED,
                "disconnected before step 0 write",
                may_have_taken_effect=False,
            )
        return None

    tx2 = ScriptedTransport(on_send=_step0_prewrite_disconnect)
    out2 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap2,
        transport=tx2,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap2),
    )
    assert out2.ok is False
    assert out2.error_code == ErrorCode.SERIAL_DISCONNECTED.value
    assert out2.failure_phase == "edge_steps"
    assert out2.failed_edge_index == 0
    assert out2.failed_step_index == 0
    assert out2.business_commands_sent == 0
    assert out2.may_have_taken_effect is False

    # Case 3：入口 transport.status() 报 USB_NOT_MOUNTED ->
    # failure_phase="edge_entry"、failed_step_index=None、0 HID
    cap3 = ProgrammableCapture(f_form, clock=clock)
    tx3 = ScriptedTransport(connected=True, usb_mounted=False)
    out3 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        capture=cap3,
        transport=tx3,
        clock=clock,
        sleep_fn=_sleep_and_tick(clock, cap3),
    )
    assert out3.ok is False
    assert out3.error_code == ErrorCode.USB_NOT_MOUNTED.value
    assert out3.failure_phase == "edge_entry"
    assert out3.failed_edge_index == 0
    assert out3.failed_step_index is None
    assert out3.business_commands_sent == 0
    assert out3.may_have_taken_effect is False
    assert tx3.business_commands == []


# ---------------------------------------------------------------------------
# 13. 复审回归：OpenCV 并发重启 / 步内 verify / 50ms 边界 / 超时跳过基线 / 诊断高水位
# ---------------------------------------------------------------------------


def test_p1_1_opencv_concurrent_restart_discards_stale_session_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1 回归：OpenCVCapture 并发 close()/start() 期间旧 retrieve() 完成后必须丢弃，不得配新会话元数据。"""
    from ai_peripheral_mcp.capture.opencv_cap import OpenCVCapture

    red_frame = np.full((FRAME_H, FRAME_W, 3), (0, 0, 255), dtype=np.uint8)
    blue_frame = np.full((FRAME_H, FRAME_W, 3), (255, 0, 0), dtype=np.uint8)

    old_retrieve_entered = threading.Event()
    release_old_retrieve = threading.Event()
    session_counter = [0]

    class _ControlledVideoCapture:
        def __init__(self, sid: int) -> None:
            self._sid = sid
            self._opened = True

        def isOpened(self) -> bool:
            return self._opened

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return float(FRAME_W)
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(FRAME_H)
            return 0.0

        def grab(self) -> bool:
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            if self._sid == 1:
                old_retrieve_entered.set()
                release_old_retrieve.wait(timeout=2.0)
                return True, red_frame.copy()
            return True, blue_frame.copy()

        def release(self) -> None:
            self._opened = False

    monkeypatch.setattr(
        OpenCVCapture, "_grab_loop", lambda self, session: session.stop_event.wait()
    )

    def _factory(_idx: int) -> _ControlledVideoCapture:
        session_counter[0] += 1
        return _ControlledVideoCapture(session_counter[0])

    cap = OpenCVCapture(
        device_index=0,
        capture_factory=_factory,
        close_timeout_s=0.05,
        io_timeout_s=1.0,
    )
    cap.start()
    old_result: dict[str, Any] = {}

    def _bg_old_read() -> None:
        try:
            old_result["frame"] = cap.get_latest_frame_meta()
        except Exception as exc:
            old_result["error"] = exc

    t = threading.Thread(target=_bg_old_read, daemon=True)
    t.start()
    try:
        assert old_retrieve_entered.wait(timeout=1.0)
        # 在旧 retrieve() 仍未返回时并发重启会话 -> 新会话 session_gen=2, grab_seq=1（蓝色像素）
        cap.close()
        cap.start()
        # 放行旧会话 retrieve()（红色像素）
        release_old_retrieve.set()
        t.join(timeout=2.0)
        assert not t.is_alive()

        # 旧读取必须被丢弃并抛错，绝不得返回红色旧像素配上 session_gen=2
        assert "frame" not in old_result
        assert isinstance(old_result.get("error"), RuntimeError)

        # 新会话正常返回蓝色像素与 (session_gen=2, grab_seq=1)
        fresh = cap.get_latest_frame_meta()
        assert (fresh.session_gen, fresh.grab_seq) == (2, 1)
        assert tuple(int(v) for v in fresh.frame[0, 0]) == (255, 0, 0)
    finally:
        release_old_retrieve.set()
        cap.close()


def test_p1_2_step_verify_rejects_pre_action_old_frame_and_accepts_post_frame(
    tmp_path: Path,
) -> None:
    """P1-2 回归：pre=10、post=11 时 verify 读到旧帧 9 不得通过且后续 HID 为 0；读到 11 正常通过。"""
    from ai_peripheral_mcp.sequence import WaitSpec, run_wait_for_condition

    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "click_verify_then_enter": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [
                    {
                        "action": "click",
                        "x": 100,
                        "y": 100,
                        "verify": {
                            "mode": "template_present",
                            "anchor_id": "modal_header",
                            "settle_delay_ms": 0,
                            "poll_ms": 50,
                            "timeout_ms": 200,
                        },
                    },
                    {"action": "key_press", "keys": ["enter"]},
                ],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])

    # Case 1：直接测 run_wait_for_condition(strict_monotonic=True)：floor=10，帧 9 跳过不得命中，帧 11 命中
    clock_u = FakeClock(22000.0)
    cap_u = ProgrammableCapture(f_confirm, clock=clock_u)
    cap_u.set_scripted(
        [
            CapturedFrame(f_confirm, 1, 9, 22000.0),
            CapturedFrame(f_confirm, 1, 10, 22000.05),
            CapturedFrame(f_confirm, 1, 9, 22000.10),
        ]
    )
    spec = WaitSpec(
        mode="template_present",
        template_id="modal_header",
        loaded_template=snapshot.anchors["modal_header"],
        timeout_ms=150,
        poll_ms=50,
        settle_delay_ms=0,
    )
    wres_old = run_wait_for_condition(
        cap_u,
        spec,
        require_newer_than_seq=(1, 10),
        strict_monotonic=True,
        clock=clock_u,
        sleep_fn=clock_u.sleep,
    )
    assert wres_old.ok is False
    assert wres_old.samples == 0

    cap_u2 = ProgrammableCapture(f_confirm, clock=clock_u)
    cap_u2.set_scripted(
        [
            CapturedFrame(f_confirm, 1, 9, clock_u()),
            CapturedFrame(f_confirm, 1, 11, clock_u() + 0.05),
        ]
    )
    wres_new = run_wait_for_condition(
        cap_u2,
        spec,
        require_newer_than_seq=(1, 10),
        strict_monotonic=True,
        clock=clock_u,
        sleep_fn=clock_u.sleep,
    )
    assert wres_new.ok is True
    assert wres_new.samples == 1
    assert wres_new.last_frame is not None and wres_new.last_frame.grab_seq == 11

    # Case 2：execute_map_run 完整路径：pre=10、post=11，随后 verify 读到旧帧 9（含 modal_header）->
    # 拒绝通过、hotkey 0 派发
    clock_m = FakeClock(22100.0)
    cap_m = ProgrammableCapture(f_form, clock=clock_m, grab_seq=10)

    def _post_11_then_old_9(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            t_ack = clock_m()
            cap_m.set_scripted(
                [
                    CapturedFrame(f_form, 1, 11, t_ack),       # post-command baseline (seq=11)
                    CapturedFrame(f_confirm, 1, 9, t_ack),     # verify 读到旧帧 9（含目标锚点！）
                ]
            )

    tx_m = ScriptedTransport(on_send=_post_11_then_old_9)
    out_m = execute_map_run(
        snapshot,
        ["click_verify_then_enter"],
        capture=cap_m,
        transport=tx_m,
        clock=clock_m,
        sleep_fn=clock_m.sleep,
    )
    assert out_m.ok is False
    assert out_m.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert out_m.business_commands_sent == 1
    assert [c for c, _ in tx_m.business_commands] == ["click"]  # hotkey 绝未派发

    # Case 3（P1-1）：pre=10、post=11（回执后基线），verify 始终只读到 11 -> 必须拒绝（0 hotkey）
    clock_eq = FakeClock(22150.0)
    cap_eq = ProgrammableCapture(f_form, clock=clock_eq, grab_seq=10)

    def _post_11_stuck(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            cap_eq.set_scene(f_confirm, grab_seq=11)

    tx_eq = ScriptedTransport(on_send=_post_11_stuck)
    out_eq = execute_map_run(
        snapshot,
        ["click_verify_then_enter"],
        capture=cap_eq,
        transport=tx_eq,
        clock=clock_eq,
        sleep_fn=clock_eq.sleep,  # 帧序号保持在 11 不推进
    )
    assert out_eq.ok is False
    assert out_eq.error_code == "WAIT_TIMEOUT"
    assert out_eq.business_commands_sent == 1
    assert [c for c, _ in tx_eq.business_commands] == ["click"]  # hotkey 绝未派发

    # Case 4（P1-1）：pre=10、post=11，verify 收到严格新于 11 的帧 12 -> 正常通过并派发 hotkey 完成整条边
    clock_ok = FakeClock(22200.0)
    cap_ok = ProgrammableCapture(f_form, clock=clock_ok, grab_seq=10)

    def _on_send_ok(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            t_ack = clock_ok()
            cap_ok.set_scripted(
                [
                    CapturedFrame(f_confirm, 1, 11, t_ack),  # post-command baseline (11)
                    CapturedFrame(f_confirm, 1, 12, t_ack),  # verify 收到 12 > 11 -> 通过
                ]
            )
        elif cmd == "hotkey":
            cap_ok.set_scene(f_confirm, grab_seq=13)

    tx_ok = ScriptedTransport(on_send=_on_send_ok)
    out_ok = execute_map_run(
        snapshot,
        ["click_verify_then_enter"],
        capture=cap_ok,
        transport=tx_ok,
        clock=clock_ok,
        sleep_fn=_sleep_and_tick(clock_ok, cap_ok),
    )
    assert out_ok.ok is True
    assert out_ok.completed_edges == 1
    assert out_ok.business_commands_sent == 2
    assert [c for c, _ in tx_ok.business_commands] == ["click", "hotkey"]


def test_p1_3_verify_50ms_immediate_match_succeeds_and_stop_during_match_cancels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-3 回归：50ms verify 首帧命中成功（无双重扣减清理预留）；匹配期间置 stop 绝不成功、不发下一条 HID。"""
    import ai_peripheral_mcp.sequence as seq_mod

    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "click_fast_verify_50ms": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [
                    {
                        "action": "click",
                        "x": 100,
                        "y": 100,
                        "verify": {
                            "mode": "template_present",
                            "anchor_id": "modal_header",
                            "settle_delay_ms": 0,
                            "poll_ms": 50,
                            "timeout_ms": 50,
                        },
                    },
                    {"action": "key_press", "keys": ["enter"]},
                ],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])

    # Case 1：timeout_ms=50、settle=0、首帧（seq=3 > post_baseline=2）即时命中 -> 必须成功并派发后续 hotkey
    clock1 = FakeClock(23000.0)
    cap1 = ProgrammableCapture(f_form, clock=clock1, grab_seq=1)

    def _on_send_50ms_ok(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            t_ack = clock1()
            cap1.set_scripted(
                [
                    CapturedFrame(f_confirm, 1, 2, t_ack),  # post-command baseline
                    CapturedFrame(f_confirm, 1, 3, t_ack),  # verify 首帧 > 2 即时命中
                ]
            )
        elif cmd == "hotkey":
            cap1.set_scene(f_confirm, grab_seq=4)

    tx1 = ScriptedTransport(on_send=_on_send_50ms_ok)
    out1 = execute_map_run(
        snapshot,
        ["click_fast_verify_50ms"],
        max_frame_age_s=1.0,
        max_duration_s=5.0,
        capture=cap1,
        transport=tx1,
        clock=clock1,
        sleep_fn=_sleep_and_tick(clock1, cap1),
    )
    assert out1.ok is True
    assert out1.completed_edges == 1
    assert out1.business_commands_sent == 2
    assert [c for c, _ in tx1.business_commands] == ["click", "hotkey"]

    # Case 2：verify 匹配过程中置位 stop_event -> 必须返回 CANCELLED，绝不返回成功且不发后续 hotkey
    clock2 = FakeClock(23100.0)
    cap2 = ProgrammableCapture(f_form, clock=clock2, grab_seq=1)
    ev2 = threading.Event()
    real_match = seq_mod.match_template

    def _match_sets_stop(*args: Any, **kwargs: Any) -> Any:
        res = real_match(*args, **kwargs)
        ev2.set()
        return res

    monkeypatch.setattr(seq_mod, "match_template", _match_sets_stop)

    def _on_send_ev2(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            t_ack = clock2()
            cap2.set_scripted(
                [
                    CapturedFrame(f_confirm, 1, 2, t_ack),
                    CapturedFrame(f_confirm, 1, 3, t_ack),
                ]
            )

    tx2 = ScriptedTransport(on_send=_on_send_ev2)
    out2 = execute_map_run(
        snapshot,
        ["click_fast_verify_50ms"],
        max_frame_age_s=1.0,
        max_duration_s=5.0,
        capture=cap2,
        transport=tx2,
        stop_event=ev2,
        clock=clock2,
        sleep_fn=_sleep_and_tick(clock2, cap2),
    )
    assert out2.ok is False
    assert out2.status == "cancelled"
    assert out2.error_code == "CANCELLED"
    assert out2.business_commands_sent == 1
    assert [c for c, _ in tx2.business_commands] == ["click"]

    # Case 3：verify 匹配过程中推进 stop_generation（不置 stop_event）-> 同样返回 CANCELLED 且不发 hotkey
    clock3 = FakeClock(23200.0)
    cap3 = ProgrammableCapture(f_form, clock=clock3, grab_seq=1)
    gen3 = [7]

    def _match_bumps_gen(*args: Any, **kwargs: Any) -> Any:
        res = real_match(*args, **kwargs)
        gen3[0] += 1
        return res

    monkeypatch.setattr(seq_mod, "match_template", _match_bumps_gen)

    def _on_send_gen3(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            t_ack = clock3()
            cap3.set_scripted(
                [
                    CapturedFrame(f_confirm, 1, 2, t_ack),
                    CapturedFrame(f_confirm, 1, 3, t_ack),
                ]
            )

    tx3 = ScriptedTransport(on_send=_on_send_gen3)
    out3 = execute_map_run(
        snapshot,
        ["click_fast_verify_50ms"],
        max_frame_age_s=1.0,
        max_duration_s=5.0,
        capture=cap3,
        transport=tx3,
        stop_generation_getter=lambda: gen3[0],
        clock=clock3,
        sleep_fn=_sleep_and_tick(clock3, cap3),
    )
    assert out3.ok is False
    assert out3.status == "cancelled"
    assert out3.error_code == "CANCELLED"
    assert out3.business_commands_sent == 1
    assert [c for c, _ in tx3.business_commands] == ["click"]


def test_p1_4_late_ack_after_deadline_skips_baseline_capture(tmp_path: Path) -> None:
    """P1-4 回归：总截止后迟到成功回执 0 次抓帧直接 SEQUENCE_TIMEOUT；迟到失败回执 0 次抓帧保留原设备错误。"""
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])

    # Case 1：总预算 250ms，click 在 270ms 返回成功回执 -> 0 次回执后抓帧，直接 SEQUENCE_TIMEOUT
    clock1 = FakeClock(24000.0)
    cap1 = ProgrammableCapture(f_form, clock=clock1)
    calls_at_ack = [0]

    def _late_ok_ack(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            clock1.advance(0.27)
            calls_at_ack[0] = cap1.meta_calls

    tx1 = ScriptedTransport(on_send=_late_ok_ack)
    out1 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        max_duration_s=0.25,
        capture=cap1,
        transport=tx1,
        clock=clock1,
        sleep_fn=_sleep_and_tick(clock1, cap1),
        started_monotonic=24000.0,
    )
    assert out1.ok is False
    assert out1.status == "timeout"
    assert out1.error_code == "SEQUENCE_TIMEOUT"
    assert out1.business_commands_sent == 1
    assert out1.may_have_taken_effect is True
    assert cap1.meta_calls == calls_at_ack[0]  # 0 次回执后抓帧

    # Case 2：总预算 250ms，click 在 270ms 返回设备失败回执（USB_NOT_MOUNTED）-> 0 次回执后抓帧且保留原设备错误
    clock2 = FakeClock(24100.0)
    cap2 = ProgrammableCapture(f_form, clock=clock2)
    calls_at_fail_ack = [0]

    def _late_fail_ack(
        cmd: str, _p: dict[str, Any] | None, _idx: int
    ) -> TransportResponse | None:
        if cmd == "click":
            clock2.advance(0.27)
            calls_at_fail_ack[0] = cap2.meta_calls
            return TransportResponse(
                id=1,
                ok=False,
                err=ErrorCode.USB_NOT_MOUNTED,
                msg="late device unmounted response",
            )
        return None

    tx2 = ScriptedTransport(on_send=_late_fail_ack)
    out2 = execute_map_run(
        snapshot,
        ["open_confirm_only"],
        max_duration_s=0.25,
        capture=cap2,
        transport=tx2,
        clock=clock2,
        sleep_fn=_sleep_and_tick(clock2, cap2),
        started_monotonic=24100.0,
    )
    assert out2.ok is False
    assert out2.error_code == ErrorCode.USB_NOT_MOUNTED.value
    assert out2.business_commands_sent == 1
    assert out2.may_have_taken_effect is True
    assert cap2.meta_calls == calls_at_fail_ack[0]  # 0 次回执后抓帧


def test_p2_1_wait_diagnosis_rejects_regressed_and_post_match_stale_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-1 回归：诊断读到倒退帧（8 < 已采样 11）或匹配期间超龄 -> STALE_MATCH_FRAME，不报 WRONG_NODE_REACHED。"""
    import ai_peripheral_mcp.control_map as cm_mod

    snapshot, patches = _build_workflow_snapshot(tmp_path)
    assert snapshot.control_map is not None
    target_confirm = snapshot.control_map.nodes["confirm_dialog"]
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_error = _render_scene(patches, ["badge_error"])

    # Case 1：baseline=10、已采样 11（order_form），超时诊断读到倒退帧 8（error_dialog）-> STALE_MATCH_FRAME，非 WRONG
    clock1 = FakeClock(25000.0)
    cap1 = ProgrammableCapture(f_form, clock=clock1)
    cap1.set_scripted(
        [
            CapturedFrame(f_form, 1, 11, 25000.0),    # poll 1：采样 11，high_water=11
            CapturedFrame(f_form, 1, 11, 25000.05),   # poll 2：重复 11
            CapturedFrame(f_error, 1, 8, 25000.10),   # 诊断帧倒退为 8 < 11（画面是 error_dialog）
        ]
    )
    wres_reg = wait_for_node_state(
        cap1,
        snapshot,
        target_confirm,
        baseline_seq=(1, 10),
        post_check=PostCheckSpec(timeout_ms=100, poll_ms=50, settle_delay_ms=0),
        deadline_monotonic=25005.0,
        max_frame_age_s=1.0,
        clock=clock1,
        sleep_fn=clock1.sleep,
    )
    assert wres_reg.ok is False
    assert wres_reg.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert wres_reg.observed_node is None

    # Case 2：诊断帧 seq=12 新鲜（0s），但在 detect_current_node 匹配期间耗时 1.2s 超过 max_frame_age_s=1.0s ->
    # 必须返回 STALE_MATCH_FRAME，绝不报 WRONG_NODE_REACHED
    clock2 = FakeClock(25100.0)
    cap2 = ProgrammableCapture(f_form, clock=clock2)
    cap2.set_scripted(
        [
            CapturedFrame(f_form, 1, 11, 25100.0),
            CapturedFrame(f_form, 1, 11, 25100.05),
            CapturedFrame(f_error, 1, 12, 25100.10),
        ]
    )
    real_detect = cm_mod.detect_current_node

    def _slow_detect(bgr: np.ndarray, snap: MapSnapshot) -> Any:
        res = real_detect(bgr, snap)
        clock2.advance(1.2)
        return res

    monkeypatch.setattr(cm_mod, "detect_current_node", _slow_detect)
    wres_aged = wait_for_node_state(
        cap2,
        snapshot,
        target_confirm,
        baseline_seq=(1, 10),
        post_check=PostCheckSpec(timeout_ms=100, poll_ms=50, settle_delay_ms=0),
        deadline_monotonic=25110.0,
        max_frame_age_s=1.0,
        clock=clock2,
        sleep_fn=clock2.sleep,
    )
    assert wres_aged.ok is False
    assert wres_aged.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert wres_aged.observed_node is None


# ---------------------------------------------------------------------------
# 14. 复审回归：跨边共享高水位 / 回执后抓帧失败优先级 / Phase 1 默认行为不变
# ---------------------------------------------------------------------------


def test_r4_p0_1_cross_edge_high_water_blocks_stale_second_edge_reversible_click(
    tmp_path: Path,
) -> None:
    """第四轮 P0-1 回归（可逆双边路径）：首边 wait 用 seq=26 确认对话，次边读到旧帧 seq=24 -> 次边 0 HID、STALE_MATCH_FRAME。"""
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "click_back_to_form": {
                "from_node": "confirm_dialog",
                "to_node": "order_form",
                "steps": [
                    {"action": "locate_and_click", "anchor_id": "btn_submit"},
                ],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    f_confirm_old = _render_scene(patches, ["modal_header", "btn_submit"])
    # 按钮已移动后的新确认对话框（seq=26）
    left, top, _right, _bottom = region_to_pixel_box(
        _ANCHOR_REGIONS["btn_submit"], FRAME_W, FRAME_H
    )
    f_confirm_moved = _render_scene(
        patches,
        ["modal_header"],
        extra_placements=[("btn_submit", left + 16, top + 12)],
    )

    clock = FakeClock(30000.0)
    cap = ProgrammableCapture(f_form, clock=clock, grab_seq=10)

    def _on_edge0_click(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            t_ack = clock()
            # 回执后基线 seq=11，随后边 0 wait_for_node_state 读到 seq=26（新对话框）通过，
            # 紧接着边 1 入口/匹配/probe 连续返回旧对话框 seq=24（旧坐标！）
            cap.set_scripted(
                [
                    CapturedFrame(f_form, 1, 11, t_ack),
                    CapturedFrame(f_confirm_moved, 1, 26, t_ack + 0.01),
                    CapturedFrame(f_confirm_old, 1, 24, t_ack + 0.02),
                    CapturedFrame(f_confirm_old, 1, 24, t_ack + 0.02),
                    CapturedFrame(f_confirm_old, 1, 24, t_ack + 0.02),
                ]
            )

    tx = ScriptedTransport(on_send=_on_edge0_click)
    out = execute_map_run(
        snapshot,
        ["open_confirm_only", "click_back_to_form"],
        capture=cap,
        transport=tx,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert out.ok is False
    assert out.error_code == MapErrorCode.STALE_MATCH_FRAME.value
    assert out.diagnostics["reason"] == "frame_seq_regressed"
    assert out.diagnostics["max_seen_seq"] == [1, 26]
    assert out.diagnostics["observed_seq"] == [1, 24]
    assert out.completed_edges == 1
    assert out.failed_edge_index == 1
    assert out.business_commands_sent == 1
    assert out.may_have_taken_effect is True
    assert len(tx.business_commands) == 1  # 仅首边 click 写出，可逆次边 0 HID


def test_r4_p1_4_post_ack_capture_error_priority_stop_and_deadline_over_capture(
    tmp_path: Path,
) -> None:
    """第四轮 P1-4 回归：回执后基线抓帧失败并发急停/超时 -> 分别报 CANCELLED / SEQUENCE_TIMEOUT 并附 secondary_abort。"""
    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])

    # Case 1：成功回执后抓基线抛错 + 急停同时触发 -> 主错误 CANCELLED，diagnostics.secondary_abort 含 CAPTURE_ERROR
    clock1 = FakeClock(33000.0)
    cap1 = ProgrammableCapture(f_form, clock=clock1)
    ev1 = threading.Event()
    clicked1 = [False]

    def _on_click1(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            clicked1[0] = True

    def _fail_and_stop_on_post_ack(_call_n: int) -> None:
        if clicked1[0]:
            ev1.set()
            cap1.set_error("uvc disconnect during post-ack baseline")

    cap1.on_get_meta = _fail_and_stop_on_post_ack
    tx1 = ScriptedTransport(on_send=_on_click1)
    out1 = execute_map_run(
        snapshot,
        ["open_confirm_only", "back_to_form"],
        capture=cap1,
        transport=tx1,
        stop_event=ev1,
        clock=clock1,
        sleep_fn=_sleep_and_tick(clock1, cap1),
    )
    assert out1.ok is False
    assert out1.status == "cancelled"
    assert out1.error_code == "CANCELLED"
    assert out1.diagnostics["secondary_abort"]["error_code"] == "CAPTURE_ERROR"
    assert out1.business_commands_sent == 1
    assert [c for c, _ in tx1.business_commands] == ["click"]

    # Case 2：成功回执后抓基线抛错 + 同时耗尽总预算 -> 主错误 SEQUENCE_TIMEOUT，diagnostics.secondary_abort 含 CAPTURE_ERROR
    clock2 = FakeClock(33100.0)
    cap2 = ProgrammableCapture(f_form, clock=clock2)
    clicked2 = [False]

    def _on_click2(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            clicked2[0] = True

    def _fail_and_expire_on_post_ack(_call_n: int) -> None:
        if clicked2[0]:
            clock2.advance(0.50)  # 超出 0.30s 总预算
            cap2.set_error("uvc timeout during post-ack baseline")

    cap2.on_get_meta = _fail_and_expire_on_post_ack
    tx2 = ScriptedTransport(on_send=_on_click2)
    out2 = execute_map_run(
        snapshot,
        ["open_confirm_only", "back_to_form"],
        max_duration_s=0.30,
        capture=cap2,
        transport=tx2,
        clock=clock2,
        sleep_fn=_sleep_and_tick(clock2, cap2),
        started_monotonic=33100.0,
    )
    assert out2.ok is False
    assert out2.status == "timeout"
    assert out2.error_code == "SEQUENCE_TIMEOUT"
    assert out2.diagnostics["secondary_abort"]["error_code"] == "CAPTURE_ERROR"
    assert out2.business_commands_sent == 1
    assert [c for c, _ in tx2.business_commands] == ["click"]

    # Case 3：仅回执后抓基线抛错（无急停、预算充足）-> 主错误 CAPTURE_ERROR，后续 0 HID
    clock3 = FakeClock(33200.0)
    cap3 = ProgrammableCapture(f_form, clock=clock3)
    clicked3 = [False]

    def _on_click3(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            clicked3[0] = True
            cap3.set_error("uvc read failed")

    tx3 = ScriptedTransport(on_send=_on_click3)
    out3 = execute_map_run(
        snapshot,
        ["open_confirm_only", "back_to_form"],
        capture=cap3,
        transport=tx3,
        clock=clock3,
        sleep_fn=_sleep_and_tick(clock3, cap3),
    )
    assert out3.ok is False
    assert out3.error_code == "CAPTURE_ERROR"
    assert out3.business_commands_sent == 1
    assert [c for c, _ in tx3.business_commands] == ["click"]


def test_r4_p2_1_phase1_default_wait_and_type_behavior_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """第四轮 P2-1 回归：Phase 1 默认参数下 run_wait_for_condition 与多片 type 取消行为保持原语义。"""
    import ai_peripheral_mcp.sequence as seq_mod
    from ai_peripheral_mcp.sequence import (
        WaitSpec,
        execute_sequence,
        run_wait_for_condition,
        validate_sequence_steps,
    )

    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_confirm = _render_scene(patches, ["modal_header", "btn_submit"])

    # 1. Phase 1 默认 run_wait_for_condition：匹配期间置 stop_event，默认路径仍保持原成功语义
    clock1 = FakeClock(34000.0)
    cap1 = ProgrammableCapture(f_confirm, clock=clock1, grab_seq=2)
    ev1 = threading.Event()
    real_match = seq_mod.match_template

    def _match_sets_ev(*args: Any, **kwargs: Any) -> Any:
        res = real_match(*args, **kwargs)
        ev1.set()
        return res

    monkeypatch.setattr(seq_mod, "match_template", _match_sets_ev)
    spec = WaitSpec(
        mode="template_present",
        template_id="modal_header",
        loaded_template=snapshot.anchors["modal_header"],
        timeout_ms=500,
        poll_ms=50,
        settle_delay_ms=0,
    )
    wres = run_wait_for_condition(
        cap1, spec, stop_event=ev1, clock=clock1, sleep_fn=clock1.sleep
    )
    assert wres.ok is True

    # 2. Phase 1 默认 execute_sequence 多片 type：第 1 片后置 stop_event，不新增 release_all
    ev2 = threading.Event()
    rel_calls = [0]

    def _on_chunk1(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "type":
            ev2.set()

    def _rel() -> bool:
        rel_calls[0] += 1
        return True

    tx2 = ScriptedTransport(on_send=_on_chunk1)
    steps = validate_sequence_steps(
        [{"action": "type", "text": "A" * 200}],
        template_store=snapshot,
    )
    seq_out = execute_sequence(
        steps,
        capture=cap1,
        transport=tx2,
        command_timeout_s=1.0,
        stop_event=ev2,
        release_all_fn=_rel,
        clock=clock1,
        sleep_fn=clock1.sleep,
    )
    assert seq_out.ok is False
    assert seq_out.error_code == "CANCELLED"
    assert seq_out.release_all_attempted is False
    assert rel_calls[0] == 0


def test_r5_p1_3_verify_does_not_mask_post_ack_capture_stop_or_timeout(
    tmp_path: Path,
) -> None:
    """第五轮 P1-3 回归：带 verify 的 click 回执后抓帧失败+超时/急停 -> 主 SEQUENCE_TIMEOUT/CANCELLED，secondary 为原始 CAPTURE_ERROR。"""
    snapshot, patches = _build_workflow_snapshot(
        tmp_path,
        extra_edges={
            "click_verify_then_enter": {
                "from_node": "order_form",
                "to_node": "confirm_dialog",
                "steps": [
                    {
                        "action": "click",
                        "x": 100,
                        "y": 100,
                        "verify": {
                            "mode": "template_present",
                            "anchor_id": "modal_header",
                            "settle_delay_ms": 0,
                            "poll_ms": 50,
                            "timeout_ms": 200,
                        },
                    },
                    {"action": "key_press", "keys": ["enter"]},
                ],
                "post_check": {"timeout_ms": 300, "poll_ms": 50, "settle_delay_ms": 0},
            }
        },
    )
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])

    # Case 1：带 verify 的 click 成功回执后，基线抓帧抛错同时耗尽总预算 ->
    # 主错误 SEQUENCE_TIMEOUT（非 WAIT_TIMEOUT），secondary_abort 为原始 CAPTURE_ERROR，0 hotkey
    clock1 = FakeClock(43000.0)
    cap1 = ProgrammableCapture(f_form, clock=clock1)
    clicked1 = [False]

    def _on_click1(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            clicked1[0] = True

    def _drop_and_expire(_call_n: int) -> None:
        if clicked1[0]:
            clock1.advance(0.50)
            cap1.set_error("uvc drop on post-ack baseline")

    cap1.on_get_meta = _drop_and_expire
    tx1 = ScriptedTransport(on_send=_on_click1)
    out1 = execute_map_run(
        snapshot,
        ["click_verify_then_enter"],
        max_duration_s=0.30,
        capture=cap1,
        transport=tx1,
        clock=clock1,
        sleep_fn=_sleep_and_tick(clock1, cap1),
        started_monotonic=43000.0,
    )
    assert out1.ok is False
    assert out1.status == "timeout"
    assert out1.error_code == "SEQUENCE_TIMEOUT"
    assert out1.diagnostics["secondary_abort"]["error_code"] == "CAPTURE_ERROR"
    assert "uvc drop on post-ack baseline" in out1.diagnostics["secondary_abort"]["message"]
    assert out1.business_commands_sent == 1
    assert [c for c, _ in tx1.business_commands] == ["click"]

    # Case 2：带 verify 的 click 成功回执后，基线抓帧抛错同时置位急停 ->
    # 主错误 CANCELLED，secondary_abort 直接是原始 CAPTURE_ERROR（不嵌套 CANCELLED），0 hotkey
    clock2 = FakeClock(43100.0)
    cap2 = ProgrammableCapture(f_form, clock=clock2)
    ev2 = threading.Event()
    clicked2 = [False]

    def _on_click2(cmd: str, _p: dict[str, Any] | None, _idx: int) -> None:
        if cmd == "click":
            clicked2[0] = True

    def _drop_and_stop(_call_n: int) -> None:
        if clicked2[0]:
            ev2.set()
            cap2.set_error("uvc drop alongside stop")

    cap2.on_get_meta = _drop_and_stop
    tx2 = ScriptedTransport(on_send=_on_click2)
    out2 = execute_map_run(
        snapshot,
        ["click_verify_then_enter"],
        capture=cap2,
        transport=tx2,
        stop_event=ev2,
        clock=clock2,
        sleep_fn=_sleep_and_tick(clock2, cap2),
    )
    assert out2.ok is False
    assert out2.status == "cancelled"
    assert out2.error_code == "CANCELLED"
    assert out2.diagnostics["secondary_abort"]["error_code"] == "CAPTURE_ERROR"
    assert "uvc drop alongside stop" in out2.diagnostics["secondary_abort"]["message"]
    assert out2.business_commands_sent == 1
    assert [c for c, _ in tx2.business_commands] == ["click"]


def test_r5_p2_1_phase1_default_wait_capture_error_with_stop_returns_capture_error(
    tmp_path: Path,
) -> None:
    """第五轮 P2-1 回归：Phase 1 默认 run_wait_for_condition 抓帧抛错并发 stop 时保持 CAPTURE_ERROR；strict map 模式报 CANCELLED。"""
    from ai_peripheral_mcp.sequence import WaitSpec, run_wait_for_condition

    snapshot, patches = _build_workflow_snapshot(tmp_path)
    f_form = _render_scene(patches, ["form_header", "btn_open_confirm"])
    spec = WaitSpec(
        mode="template_present",
        template_id="modal_header",
        loaded_template=snapshot.anchors["modal_header"],
        timeout_ms=500,
        poll_ms=50,
        settle_delay_ms=0,
    )

    # 1. Phase 1 默认路径 -> CAPTURE_ERROR
    clock1 = FakeClock(44000.0)
    ev1 = threading.Event()
    cap1 = ProgrammableCapture(f_form, clock=clock1)

    def _stop_and_fail1(_call_n: int) -> None:
        ev1.set()
        cap1.set_error("capture failed while stopping")

    cap1.on_get_meta = _stop_and_fail1
    wres_p1 = run_wait_for_condition(
        cap1, spec, stop_event=ev1, clock=clock1, sleep_fn=clock1.sleep
    )
    assert wres_p1.ok is False
    assert wres_p1.error_code == "CAPTURE_ERROR"

    # 2. strict map 模式（strict_monotonic=True）-> CANCELLED
    clock2 = FakeClock(44100.0)
    ev2 = threading.Event()
    cap2 = ProgrammableCapture(f_form, clock=clock2)

    def _stop_and_fail2(_call_n: int) -> None:
        ev2.set()
        cap2.set_error("capture failed while stopping")

    cap2.on_get_meta = _stop_and_fail2
    wres_map = run_wait_for_condition(
        cap2,
        spec,
        stop_event=ev2,
        strict_monotonic=True,
        clock=clock2,
        sleep_fn=clock2.sleep,
    )
    assert wres_map.ok is False
    assert wres_map.error_code == "CANCELLED"
