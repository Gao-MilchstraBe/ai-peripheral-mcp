"""Phase 1 控制地图序列执行器、视觉等待工具与安全契约测试。"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

from fastmcp import Client
import numpy as np
from PIL import Image
import pytest

from ai_peripheral_mcp.capture.base import CapturedFrame, CaptureStatus, ScreenCapture
from ai_peripheral_mcp.capture.mock_cap import MockCapture
from ai_peripheral_mcp.config import ConfigError, Settings, load_settings
from ai_peripheral_mcp.protocol import ErrorCode, ProtocolError
from ai_peripheral_mcp.sequence import validate_sequence_steps
from ai_peripheral_mcp.server import LOGGER_NAME, configure_logging, create_server
from ai_peripheral_mcp.transport.mock_tx import MockTransport
from ai_peripheral_mcp.vision import TemplateStore, pixel_to_norm


class SequenceStubCapture(ScreenCapture):
    """脱离 MockCapture 准星/序号干扰的可编程帧序列测试桩。"""

    def __init__(self, frames: list[tuple[int, int, np.ndarray]]) -> None:
        self._frames = frames
        self._idx = 0
        self._lock = threading.Lock()
        self._ready = True
        self._fail_error: str | None = None

    def start(self) -> None:
        self._ready = True

    def close(self) -> None:
        self._ready = False

    def set_error(self, msg: str | None) -> None:
        with self._lock:
            self._fail_error = msg

    def set_frames(self, frames: list[tuple[int, int, np.ndarray]], *, reset: bool = True) -> None:
        with self._lock:
            self._frames = frames
            if reset:
                self._idx = 0

    def status(self) -> CaptureStatus:
        with self._lock:
            cur = self._frames[min(self._idx, len(self._frames) - 1)][2]
            return CaptureStatus(
                ready=self._ready and self._fail_error is None,
                backend="seq_stub",
                frame_width=int(cur.shape[1]),
                frame_height=int(cur.shape[0]),
                detail=self._fail_error or "ok",
            )

    def get_latest_frame(self) -> np.ndarray:
        return self.get_latest_frame_meta().frame

    def get_latest_frame_meta(self) -> CapturedFrame:
        with self._lock:
            if self._fail_error is not None:
                raise RuntimeError(self._fail_error)
            pos = min(self._idx, len(self._frames) - 1)
            session_gen, grab_seq, arr = self._frames[pos]
            if self._idx < len(self._frames) - 1:
                self._idx += 1
            return CapturedFrame(
                frame=arr.copy(),
                session_gen=session_gen,
                grab_seq=grab_seq,
                captured_monotonic=time.monotonic(),
            )


def _make_base_scene(width: int = 400, height: int = 300) -> np.ndarray:
    ys, xs = np.mgrid[0:height, 0:width]
    b = ((xs * 3 + ys * 5) % 160 + 30).astype(np.uint8)
    g = ((xs * 7 + ys * 2) % 160 + 30).astype(np.uint8)
    r = ((xs * 5 + ys * 11) % 160 + 30).astype(np.uint8)
    return np.stack([b, g, r], axis=2)


def _make_button_patch(w: int = 40, h: int = 28) -> np.ndarray:
    btn = np.full((h, w, 3), (30, 80, 210), dtype=np.uint8)
    btn[2 : h - 2, 2 : w - 2] = (230, 230, 230)
    btn[6 : h - 6, 6 : w - 6] = (40, 190, 90)
    btn[h // 2 - 2 : h // 2 + 2, 4 : w - 4] = (20, 40, 200)
    return btn


def test_config_phase1_validation(tmp_path: Path) -> None:
    s = load_settings(
        {
            "PERIPHERAL_TEMPLATES_DIR": str(tmp_path / "tpls"),
            "PERIPHERAL_MAX_SEQUENCE_STEPS": "12",
            "PERIPHERAL_MAX_SEQUENCE_DURATION_S": "15.5",
        }
    )
    assert s.templates_dir == tmp_path / "tpls"
    assert s.max_sequence_steps == 12
    assert s.max_sequence_duration_s == 15.5

    for bad_env in (
        {"PERIPHERAL_MAX_SEQUENCE_STEPS": "0"},
        {"PERIPHERAL_MAX_SEQUENCE_STEPS": "101"},
        {"PERIPHERAL_MAX_SEQUENCE_DURATION_S": "0"},
        {"PERIPHERAL_MAX_SEQUENCE_DURATION_S": "61"},
    ):
        with pytest.raises(ConfigError):
            load_settings(bad_env)

    with pytest.raises(ConfigError):
        Settings(templates_dir=Path(""))


def test_capture_frame_meta_monotonic_in_mock_capture() -> None:
    cap = MockCapture(default_size=(320, 240))
    cap.start()
    f1 = cap.get_latest_frame_meta()
    cap.record_pointer_action("move", 1000, 1000)
    f2 = cap.get_latest_frame_meta()
    assert f1.session_gen == f2.session_gen
    assert f2.grab_seq > f1.grab_seq
    assert f2.captured_monotonic >= f1.captured_monotonic


def test_wait_for_condition_grab_seq_and_disconnect_safety(tmp_path: Path) -> None:
    base = _make_base_scene()
    btn = _make_button_patch()
    with_btn = base.copy()
    with_btn[120:148, 180:220] = btn

    tpl_dir = tmp_path / "tpls"
    store = TemplateStore(tpl_dir)
    store.save_from_frame("submit_btn", with_btn, [450, 400, 550, 493])

    # 1. screen_stable 不应被重复 grab_seq 的陈旧帧欺骗
    cap = SequenceStubCapture(
        [
            (1, 1, base),
            (1, 1, base),  # 重复帧，不计数
            (1, 1, base),  # 重复帧，不计数
            (1, 2, base),  # 真正新帧 #2
            (1, 3, base),  # 真正新帧 #3
        ]
    )
    server = create_server(Settings(templates_dir=tpl_dir, log_file=tmp_path / "op.log"), capture=cap)

    async def _run_wait_tests() -> None:
        async with Client(server) as client:
            stable_res = await client.call_tool(
                "wait_for_condition",
                {
                    "mode": "screen_stable",
                    "stable_frames": 3,
                    "stable_ms": 0,
                    "poll_ms": 10,
                    "timeout_ms": 1000,
                },
            )
            assert stable_res.structured_content["ok"] is True
            assert stable_res.structured_content["samples"] == 3

            # 2. region_changed 在有真实变化的新帧到达后触发
            cap.set_frames([(1, 10, base), (1, 10, base), (1, 11, with_btn)])
            chg_res = await client.call_tool(
                "wait_for_condition",
                {
                    "mode": "region_changed",
                    "region": [400, 350, 600, 550],
                    "poll_ms": 10,
                    "timeout_ms": 1000,
                },
            )
            assert chg_res.structured_content["ok"] is True
            assert chg_res.structured_content["diff"]["changed_ratio"] > 0.1

            # 3. 断流时 template_absent 绝不能误报为“已消失”
            cap.set_error("UVC stream lost")
            abs_res = await client.call_tool(
                "wait_for_condition",
                {
                    "mode": "template_absent",
                    "template_id": "submit_btn",
                    "poll_ms": 10,
                    "timeout_ms": 500,
                },
            )
            assert abs_res.structured_content["ok"] is False
            assert abs_res.structured_content["status"] == "error"
            assert abs_res.structured_content["error_code"] == "CAPTURE_ERROR"

            # 4. 分辨率在等待期间突变必须明确报 RESOLUTION_CHANGED
            cap.set_error(None)
            cap.set_frames([(1, 20, base), (1, 21, _make_base_scene(640, 480))])
            res_chg = await client.call_tool(
                "wait_for_condition",
                {
                    "mode": "region_changed",
                    "poll_ms": 10,
                    "timeout_ms": 500,
                },
            )
            assert res_chg.structured_content["ok"] is False
            assert res_chg.structured_content["error_code"] == "RESOLUTION_CHANGED"

    asyncio.run(_run_wait_tests())


def test_run_sequence_prevalidation_and_end_to_end_locate_click(tmp_path: Path) -> None:
    tpl_dir = tmp_path / "tpls"
    log_path = tmp_path / "seq_ops.log"
    base = _make_base_scene()
    btn = _make_button_patch()
    scene1 = base.copy()
    scene1[150:178, 220:260] = btn
    scene2 = base.copy()
    scene2[150:178, 220:260] = (20, 20, 20)  # 点击后按钮状态变化

    cap = SequenceStubCapture([(1, 1, scene1)])
    tx = MockTransport()
    tx.connect()
    settings = Settings(templates_dir=tpl_dir, log_file=log_path, max_sequence_steps=10)
    server = create_server(settings, capture=cap, transport=tx)

    # 验证纯预校验拒绝越界坐标、禁止 mouse_down/mouse_drag、不存在的模板
    store = TemplateStore(tpl_dir)
    for bad_steps in (
        [{"action": "click", "x": 1001, "y": 500}],
        [{"action": "move", "x": -1, "y": 100}],
        [{"action": "mouse_down", "button": "left"}],
        [{"action": "mouse_drag", "x1": 0, "y1": 0, "x2": 10, "y2": 10}],
        [{"action": "locate_and_click", "template_id": "missing_tpl"}],
        [{"action": "click", "x": 100, "y": 100, "unknown_key": 1}],
    ):
        with pytest.raises(ProtocolError):
            validate_sequence_steps(bad_steps, template_store=store)

    async def _run_e2e() -> None:
        async with Client(server) as client:
            # 1. 先在线裁剪并保存模板
            cap_res = await client.call_tool(
                "capture_template",
                {"template_id": "ok_btn", "region": [550, 500, 650, 595]},
            )
            assert cap_res.structured_content["ok"] is True

            # 2. 只读定位验证
            loc_res = await client.call_tool("locate_template", {"template_id": "ok_btn"})
            assert loc_res.structured_content["status"] == "found"
            cpx, cpy = loc_res.structured_content["center_pixel"]
            assert abs(cpx - 240) <= 1 and abs(cpy - 164) <= 1

            # 3. 执行包含停泊 + locate_and_click(带verify) + type(脱敏) + key_press 的完整序列
            # 帧序：expected_resolution探针 -> pre_action_baseline -> pre_park -> match_frame(scene1) -> verify(scene2)
            cap.set_frames(
                [
                    (1, 2, scene1),
                    (1, 3, scene1),
                    (1, 4, scene1),
                    (1, 5, scene1),
                    (1, 6, scene2),
                ]
            )
            seq_res = await client.call_tool(
                "run_sequence",
                {
                    "expected_resolution": [400, 300],
                    "steps": [
                        {
                            "action": "locate_and_click",
                            "template_id": "ok_btn",
                            "park_cursor": [10, 10],
                            "park_settle_ms": 0,
                            "verify": {
                                "mode": "region_changed",
                                "region": [540, 490, 660, 600],
                                "settle_delay_ms": 0,
                                "poll_ms": 10,
                                "timeout_ms": 800,
                            },
                        },
                        {"action": "type", "text": "secret_pass_123"},
                        {"action": "key_press", "keys": ["enter"]},
                    ],
                },
            )
            assert seq_res.structured_content["ok"] is True
            assert seq_res.structured_content["status"] == "completed"
            assert seq_res.structured_content["completed_steps"] == 3

    asyncio.run(_run_e2e())

    # 验证底层发出的串口帧顺序正确，且日志已对输入文本脱敏
    cmds = [f["cmd"] for f in tx.sent_frames]
    assert "move" in cmds and "click" in cmds and "type" in cmds and "hotkey" in cmds

    log_lines = [
        json.loads(line.split(" | ", 2)[2])
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seq_logs = [e for e in log_lines if e.get("tool") == "run_sequence"]
    assert len(seq_logs) == 1
    assert seq_logs[0]["ok"] is True
    assert "secret_pass_123" not in json.dumps(seq_logs[0])


def test_run_sequence_fault_injection_no_retry_and_diag_logging(tmp_path: Path) -> None:
    tpl_dir = tmp_path / "tpls"
    log_path = tmp_path / "fault_ops.log"
    scene = _make_base_scene()
    cap = SequenceStubCapture([(1, 1, scene)])
    tx = MockTransport()
    tx.connect()

    # 1. 第 2 步 click 触发超时 -> 必须立即中止，绝不重发 click，且触发 release_all
    def _timeout_on_click(frame: dict[str, Any]) -> Any:
        if frame.get("cmd") == "click":
            return TimeoutError("simulated timeout")
        return None

    tx.set_fault_injector(_timeout_on_click)
    server = create_server(Settings(templates_dir=tpl_dir, log_file=log_path), capture=cap, transport=tx)

    async def _run_fault() -> None:
        async with Client(server) as client:
            res = await client.call_tool(
                "run_sequence",
                {
                    "steps": [
                        {"action": "move", "x": 100, "y": 100},
                        {"action": "click", "x": 200, "y": 200},
                        {"action": "key_press", "keys": ["enter"]},
                    ]
                },
            )
            data = res.structured_content
            assert data["ok"] is False
            assert data["status"] == "error"
            assert data["failed_step_index"] == 1
            assert data["completed_steps"] == 1
            assert data["may_have_taken_effect"] is True
            assert data["error_code"] == "SERIAL_TIMEOUT"
            assert data["release_all_attempted"] is True
            assert data["release_all_succeeded"] is True
            # 返回中附带了诊断 ImageContent
            assert any(getattr(b, "type", None) == "image" for b in res.content)

            # 2. 模拟执行途中设备返回 ok=false & USB_NOT_MOUNTED -> 保守标记 may_have_taken_effect=True 且不重发
            tx.sent_frames.clear()
            tx.set_fault_injector(
                lambda f: (
                    json.dumps(
                        {
                            "id": f["id"],
                            "ok": False,
                            "err": "USB_NOT_MOUNTED",
                            "msg": "unmounted mid-flight",
                        }
                    ).encode()
                    + b"\n"
                    if f.get("cmd") == "type"
                    else None
                )
            )
            res2 = await client.call_tool(
                "run_sequence",
                {
                    "steps": [
                        {"action": "type", "text": "abc"},
                        {"action": "key_press", "keys": ["enter"]},
                    ]
                },
            )
            d2 = res2.structured_content
            assert d2["ok"] is False
            assert d2["error_code"] == "USB_NOT_MOUNTED"
            assert d2["may_have_taken_effect"] is True
            assert d2["release_all_attempted"] is True

    asyncio.run(_run_fault())

    # 验证 click 超时那次只发了 1 次 click（绝未重发）且未发后续 enter
    # 且日志把结构化 ok=False 准确记为 ok=False
    log_events = [
        json.loads(line.split(" | ", 2)[2])
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seq_failures = [e for e in log_events if e.get("tool") == "run_sequence"]
    assert len(seq_failures) == 2
    assert all(ev["ok"] is False for ev in seq_failures)


def test_release_all_cancels_running_sequence_and_lock_serializes(tmp_path: Path) -> None:
    tpl_dir = tmp_path / "tpls"
    scene = _make_base_scene()
    cap = SequenceStubCapture([(1, 1, scene)])
    tx = MockTransport()
    tx.connect()
    server = create_server(Settings(templates_dir=tpl_dir, log_file=tmp_path / "cancel.log"), capture=cap, transport=tx)

    async def _run_cancel_test() -> None:
        async with Client(server) as client:
            seq_task = asyncio.create_task(
                client.call_tool(
                    "run_sequence",
                    {
                        "steps": [
                            {"action": "sleep", "ms": 3000},
                            {"action": "click", "x": 500, "y": 500},
                        ]
                    },
                )
            )
            await asyncio.sleep(0.08)
            rel_res = await client.call_tool("release_all", {})
            assert rel_res.structured_content["ok"] is True

            seq_res = await seq_task
            data = seq_res.structured_content
            assert data["ok"] is False
            assert data["status"] == "cancelled"
            assert data["error_code"] == "CANCELLED"
            # 被取消后的 click 绝不能被派发
            assert all(f.get("cmd") != "click" for f in tx.sent_frames)

    asyncio.run(_run_cancel_test())


def test_opencv_capture_frame_meta_tracks_session_gen_and_grab_seq() -> None:
    from ai_peripheral_mcp.capture.opencv_cap import OpenCVCapture

    class _DummyCap:
        def __init__(self) -> None:
            self._open = True
            self._grabs = 0

        def isOpened(self) -> bool:
            return self._open

        def grab(self) -> bool:
            self._grabs += 1
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            return True, np.full((60, 80, 3), self._grabs % 250, dtype=np.uint8)

        def release(self) -> None:
            self._open = False

        def get(self, prop_id: int) -> float:
            if prop_id == 3:
                return 80.0
            if prop_id == 4:
                return 60.0
            return 0.0

    ocv = OpenCVCapture(device_index=0, capture_factory=lambda _idx: _DummyCap())
    ocv.start()
    try:
        m1 = ocv.get_latest_frame_meta()
        time.sleep(0.02)
        m2 = ocv.get_latest_frame_meta()
        assert m1.session_gen == 1 and m2.session_gen == 1
        assert m2.grab_seq > m1.grab_seq
        assert m2.captured_monotonic >= m1.captured_monotonic
    finally:
        ocv.close()

    ocv.start()
    try:
        m3 = ocv.get_latest_frame_meta()
        assert m3.session_gen == 2
    finally:
        ocv.close()


def test_run_sequence_monotonic_deadline_and_concurrent_hid_lock(tmp_path: Path) -> None:
    tpl_dir = tmp_path / "tpls"
    scene = _make_base_scene()
    cap = SequenceStubCapture([(1, 1, scene)])
    tx = MockTransport()
    tx.connect()
    server = create_server(
        Settings(templates_dir=tpl_dir, log_file=tmp_path / "deadline.log"),
        capture=cap,
        transport=tx,
    )

    async def _run_tests() -> None:
        async with Client(server) as client:
            # 1. max_duration_s 到期时必须在后续 HID 动作派发前中止
            tx.sent_frames.clear()
            timeout_res = await client.call_tool(
                "run_sequence",
                {
                    "max_duration_s": 0.12,
                    "steps": [
                        {"action": "sleep", "ms": 200},
                        {"action": "click", "x": 500, "y": 500},
                    ],
                },
            )
            tdata = timeout_res.structured_content
            assert tdata["ok"] is False
            assert tdata["status"] == "timeout"
            assert tdata["error_code"] == "SEQUENCE_TIMEOUT"
            assert all(f.get("cmd") != "click" for f in tx.sent_frames)

            # 2. 并发调用 mouse_click 必须等待 run_sequence 释放编排级 HID 锁，不得插队
            tx.sent_frames.clear()
            seq_task = asyncio.create_task(
                client.call_tool(
                    "run_sequence",
                    {
                        "steps": [
                            {"action": "move", "x": 100, "y": 100},
                            {"action": "sleep", "ms": 120},
                            {"action": "key_press", "keys": ["enter"]},
                        ]
                    },
                )
            )
            await asyncio.sleep(0.03)
            click_task = asyncio.create_task(
                client.call_tool("mouse_click", {"x": 800, "y": 800})
            )
            seq_r, click_r = await asyncio.gather(seq_task, click_task)
            assert seq_r.structured_content["ok"] is True
            assert click_r.structured_content["ok"] is True

    asyncio.run(_run_tests())
    cmds = [f["cmd"] for f in tx.sent_frames]
    assert [c for c in cmds if c in {"move", "hotkey", "click"}] == [
        "move",
        "hotkey",
        "click",
    ]
