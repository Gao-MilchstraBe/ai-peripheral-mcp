"""YUYV 对照实验采集驱动与盲测分析器的无硬件自动化测试。

tools/hwtest 不在 Python 包内，统一通过 importlib.util.spec_from_file_location
按仓库绝对路径加载被测脚本模块。
"""
from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import threading
import time
from types import ModuleType
from typing import Any

from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CAPTURE_SCRIPT = REPO_ROOT / "tools" / "hwtest" / "yuyv_matrix_capture.py"
ANALYZE_SCRIPT = REPO_ROOT / "tools" / "hwtest" / "yuyv_matrix_analyze.py"


def _load_script_module(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    assert spec is not None and spec.loader is not None, f"Cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


capture_mod = _load_script_module(CAPTURE_SCRIPT, "hwtest_yuyv_matrix_capture")
analyze_mod = _load_script_module(ANALYZE_SCRIPT, "hwtest_yuyv_matrix_analyze")


def _make_truth(tmp_path: Path, *, seed: int = 20261208, name: str = "text_ground_truth.json") -> Path:
    truth = {
        "seed": seed,
        "s12": [f"{i:02d} 会议 审批 第{10 + i}页 共{100 + i}项 元" for i in range(1, 21)],
        "s10": [f"{i:02d} 订单 alpha-{10 + i}A 金额 {200 + i}.50 件" for i in range(1, 21)],
    }
    p = tmp_path / name
    p.write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


@dataclass
class _FakeText:
    text: str
    type: str = "text"


@dataclass
class _FakeImage:
    data: str
    mime_type: str
    type: str = "image"


@dataclass
class _FakeToolResult:
    content: list[Any]
    isError: bool = False


def _encode_image_bytes(
    width: int,
    height: int,
    *,
    fmt: str = "JPEG",
    quality: int = 80,
    subsampling: int = 2,
    color: tuple[int, int, int] = (240, 240, 240),
) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class _FakeSessionRecord:
    case_id: str
    env: dict[str, str]
    initialized: bool = False
    closed: bool = False
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


class _FakeMcpSession:
    """可注入故障行为的假 MCP 会话，用于快速覆盖全 7 项矩阵与全部故障分支。"""

    def __init__(
        self,
        case: Any,
        env: dict[str, str],
        tracker: _FakeSessionRecord,
        active_sessions: list[str],
        *,
        faults: dict[str, str] | None = None,
        clock: _FakeClock | None = None,
    ) -> None:
        self._case = case
        self._env = env
        self._tracker = tracker
        self._active = active_sessions
        self._fault = (faults or {}).get(case.case_id)
        self._clock = clock
        self._ds_calls = 0

    async def initialize(self) -> None:
        assert not self._active, f"Previous subprocess not closed before starting {self._case.case_id}: {self._active}"
        self._active.append(self._case.case_id)
        self._tracker.initialized = True
        if self._fault == "init_timeout":
            raise asyncio.TimeoutError("simulated initialize timeout")
        if self._fault == "init_broken_pipe":
            raise BrokenPipeError("simulated subprocess crash on init")

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> _FakeToolResult:
        self._tracker.calls.append((name, dict(arguments)))
        if self._clock is not None:
            self._clock.now += 0.01

        if name == "device_status":
            self._ds_calls += 1
            mode = self._env["PERIPHERAL_MODE"]
            if mode == "mock":
                payload = {
                    "mode": "mock",
                    "ready": True,
                    "capture": {
                        "ready": True,
                        "backend": "mock",
                        "frame_width": 1920,
                        "frame_height": 1080,
                        "detail": "synthetic:1920x1080, annotations=0",
                    },
                    "transport": {
                        "connected": True,
                        "backend": "mock",
                        "usb_mounted": True,
                        "uptime_ms": 100,
                        "fw_version": "0.1.0",
                        "detail": "mock",
                    },
                }
                return _FakeToolResult([_FakeText(json.dumps(payload))])

            fourcc_cfg = self._env["PERIPHERAL_CAPTURE_FOURCC"]
            fourcc_rb = fourcc_cfg
            frame_w, frame_h = 1920, 1080
            extra_note = ""
            if self._ds_calls == 1:
                grabs: int | None = 100
            else:
                grabs = 160  # ~30 fps over 2.0s

            if self._fault == "fourcc_mismatch":
                fourcc_rb = "MJPG" if fourcc_cfg == "YUYV" else "YUYV"
                extra_note = f", negotiation_mismatch(fourcc_config={fourcc_cfg} fourcc_readback={fourcc_rb})"
            elif self._fault == "res_readback_mismatch":
                frame_w, frame_h = 1280, 720
                extra_note = ", negotiation_mismatch(resolution requested=1920x1080 readback=1280x720)"
            elif self._fault == "low_fps":
                grabs = 100 if self._ds_calls == 1 else 104  # 2.0 fps < 5.0
            elif self._fault == "missing_grabs":
                grabs = None
            elif self._fault == "grabs_regression":
                grabs = 100 if self._ds_calls == 1 else 90
            elif self._fault == "capture_disconnected":
                payload = {
                    "mode": "real",
                    "ready": False,
                    "capture": {
                        "ready": False,
                        "backend": "opencv",
                        "frame_width": None,
                        "frame_height": None,
                        "detail": "device closed, grab thread stopped",
                    },
                    "transport": {
                        "connected": True,
                        "backend": "serial",
                        "usb_mounted": True,
                        "uptime_ms": 500,
                        "fw_version": "0.1.0",
                        "detail": "ok",
                    },
                }
                return _FakeToolResult([_FakeText(json.dumps(payload))])

            detail_parts = [
                f"device={self._env['PERIPHERAL_CAPTURE_INDEX']}",
                f"resolution={frame_w}x{frame_h}",
                f"fourcc_config={fourcc_cfg} fourcc_readback={fourcc_rb}",
            ]
            if grabs is not None:
                detail_parts.append(f"grabs={grabs}")
            detail = ", ".join(detail_parts) + extra_note
            payload = {
                "mode": "real",
                "ready": True,
                "capture": {
                    "ready": True,
                    "backend": "opencv",
                    "frame_width": frame_w,
                    "frame_height": frame_h,
                    "detail": detail,
                },
                "transport": {
                    "connected": True,
                    "backend": "serial",
                    "usb_mounted": True,
                    "uptime_ms": 500,
                    "fw_version": "0.1.0",
                    "detail": "ok",
                },
            }
            return _FakeToolResult([_FakeText(json.dumps(payload))])

        if name == "screenshot":
            if self._fault == "rpc_timeout":
                raise asyncio.TimeoutError("simulated screenshot RPC timeout")
            if self._fault == "broken_pipe":
                raise BrokenPipeError("simulated broken pipe on screenshot")
            if self._fault == "no_live_frame":
                return _FakeToolResult(
                    [_FakeText("UVC capture device 4 has no live frame (cap.grab() returned False)")],
                    isError=True,
                )
            if self._fault == "negotiation_error_shot":
                return _FakeToolResult(
                    [_FakeText("negotiation_error(set() unavailable on capture handle)")],
                    isError=True,
                )
            if self._fault == "generic_tool_error":
                return _FakeToolResult(
                    [_FakeText("unexpected encoder failure: buffer corrupt")],
                    isError=True,
                )

            region = arguments.get("region")
            if region is None:
                quality = int(self._env["PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY"])
                sub_str = self._env["PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"]
                sub = capture_mod.SUBSAMPLING_TO_PILLOW[sub_str]
                out_w, out_h = 1920, 1080
                fmt = "JPEG"
                mime = "image/jpeg"
                if self._fault == "wrong_sampling":
                    sub = 2 if sub == 0 else 0
                elif self._fault == "wrong_output_size":
                    out_w, out_h = 1280, 720
                elif self._fault == "wrong_full_format_png":
                    fmt = "PNG"
                    mime = "image/png"
                raw = _encode_image_bytes(out_w, out_h, fmt=fmt, quality=quality, subsampling=sub)
                meta = (
                    f"mode=full_screen | timestamp=2026-12-08T04:00:00+00:00 | "
                    f"source=1920x1080 | output={out_w}x{out_h} ({mime}) | coord_space=0..1000"
                )
                return _FakeToolResult(
                    [_FakeImage(base64.b64encode(raw).decode("ascii"), mime), _FakeText(meta)]
                )

            left, top, right, bottom = capture_mod.region_to_pixel_box(
                tuple(region), 1920, 1080
            )
            rw, rh = right - left, bottom - top
            fmt = "PNG"
            mime = "image/png"
            if self._fault == "wrong_region_format_jpeg":
                fmt = "JPEG"
                mime = "image/jpeg"
            raw = _encode_image_bytes(rw, rh, fmt=fmt, quality=90, subsampling=0)
            meta = (
                f"mode=region_crop | timestamp=2026-12-08T04:00:01+00:00 | "
                f"region={list(region)} | source=1920x1080 | output={rw}x{rh} ({mime}) | coord_space=0..1000"
            )
            return _FakeToolResult(
                [_FakeImage(base64.b64encode(raw).decode("ascii"), mime), _FakeText(meta)]
            )

        raise AssertionError(f"Unexpected tool call forwarded to fake session: {name}")

    async def close(self) -> None:
        if self._case.case_id in self._active:
            self._active.remove(self._case.case_id)
        self._tracker.closed = True


def _make_fake_factory(
    *,
    faults: dict[str, str] | None = None,
    clock: _FakeClock | None = None,
) -> tuple[Any, list[_FakeSessionRecord]]:
    launched: list[_FakeSessionRecord] = []
    active: list[str] = []

    def factory(case: Any, env: dict[str, str]) -> Any:
        rec = _FakeSessionRecord(case_id=case.case_id, env=dict(env))
        launched.append(rec)
        return _FakeMcpSession(case, env, rec, active, faults=faults, clock=clock)

    return factory, launched


# ---------------------------------------------------------------------------
# 1. 全 7 项矩阵 + 盲包 + 白名单验证（可注入假 MCP 会话）
# ---------------------------------------------------------------------------

def test_full_7_case_matrix_and_blind_pack(tmp_path: Path) -> None:
    truth_path = _make_truth(tmp_path, seed=20261208)
    outdir = tmp_path / "run_real_tuning"
    clock = _FakeClock()
    factory, launched = _make_fake_factory(clock=clock)

    cfg = capture_mod.RunConfig(
        mode="real",
        serial_port="/dev/ttyUSB9",
        capture_index=4,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=list(capture_mod.DEFAULT_MATRIX_CASES),
        probe_s=2.0,
        min_fps=5.0,
        blind_seed=777,
        cooldown_s=0.5,
        confirm_page=True,
    )
    manifest = asyncio.run(
        capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
    )

    assert manifest["aborted"] is False
    assert manifest["mode"] == "real"
    assert manifest["hardware_eligible"] is True
    assert manifest["split"] == "tuning"
    assert manifest["seed"] == 20261208
    assert len(launched) == 7
    assert all(s.initialized and s.closed for s in launched)

    # 验证每个子进程环境变量按配置独立设置且不硬编码 /dev/ttyACM0
    for session_rec, case in zip(launched, capture_mod.DEFAULT_MATRIX_CASES, strict=True):
        env = session_rec.env
        assert env["PERIPHERAL_MODE"] == "real"
        assert env["PERIPHERAL_SERIAL_PORT"] == "/dev/ttyUSB9"
        assert env["PERIPHERAL_CAPTURE_INDEX"] == "4"
        assert env["PERIPHERAL_CAPTURE_FOURCC"] == case.fourcc
        assert env["PERIPHERAL_CAPTURE_WIDTH"] == "1920"
        assert env["PERIPHERAL_CAPTURE_HEIGHT"] == "1080"
        assert env["PERIPHERAL_FULL_SCREENSHOT_WIDTH"] == "1920"
        assert env["PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY"] == str(case.jpeg_quality)
        assert env["PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"] == case.jpeg_subsampling
        assert env["PERIPHERAL_LOG_FILE"].endswith(f"{case.case_id}.log")

    # 7 张全屏 JPEG + 4 张 region PNG = 11 条有效记录
    jsonl_lines = [
        json.loads(line)
        for line in (outdir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_lines) == 11
    full_recs = [r for r in jsonl_lines if r["sample_kind"] == "full"]
    reg_recs = [r for r in jsonl_lines if r["sample_kind"] == "region"]
    assert len(full_recs) == 7
    assert len(reg_recs) == 4
    assert all(r["status"] == "ok" and r["hardware_eligible"] is True for r in jsonl_lines)

    # 验证采样头（420->2, 444->0）与 region PNG（sampling=None）
    for r in full_recs:
        assert r["mime_type"] == "image/jpeg"
        expected_sampling = 2 if r["jpeg_subsampling"] == "420" else 0
        assert r["actual_jpeg_sampling"] == expected_sampling
        assert r["negotiation_ok"] is True
        assert r["fourcc_readback"] == r["fourcc_config"]
        assert r["measured_grab_fps"] is not None and r["measured_grab_fps"] > 20.0
        assert r["frame_timestamp_note"] == "host_capture_time_not_device_frame_time"
        assert r["region"] is None

    for r in reg_recs:
        assert r["mime_type"] == "image/png"
        assert r["actual_jpeg_sampling"] is None
        assert r["jpeg_quality"] is None
        assert r["jpeg_subsampling"] is None
        assert r["region"] in (list(capture_mod.DEFAULT_REGION_12), list(capture_mod.DEFAULT_REGION_10))

    # 验证实际工具调用非空且严格位于白名单（2*7=14 次 device_status + 11 次 screenshot）
    tool_calls = manifest["tool_calls"]
    assert len(tool_calls) == 25
    assert {c["tool"] for c in tool_calls} == {"device_status", "screenshot"}
    assert sum(1 for c in tool_calls if c["tool"] == "device_status") == 14
    assert sum(1 for c in tool_calls if c["tool"] == "screenshot") == 11

    # 验证盲包匿名性、数量（7 JPEG + 4 PNG）与完整一一对应映射
    blind_dir = outdir / "blind_pack"
    blind_index = json.loads((blind_dir / "blind_index.json").read_text(encoding="utf-8"))
    blind_key = json.loads((outdir / "blind_key.json").read_text(encoding="utf-8"))

    assert len(blind_index["items"]) == 11
    assert len(blind_key["entries"]) == 11
    jpg_files = list(blind_dir.glob("*.jpg"))
    png_files = list(blind_dir.glob("*.png"))
    assert len(jpg_files) == 7
    assert len(png_files) == 4

    forbidden_tokens = ("mjpg", "yuyv", "420", "444", "q80", "q85", "q90", "q95", "region")
    index_text_low = json.dumps(blind_index, ensure_ascii=False).lower()
    for tok in forbidden_tokens:
        assert tok not in index_text_low
    for f in jpg_files + png_files:
        low_name = f.name.lower()
        for tok in forbidden_tokens:
            assert tok not in low_name

    # 一一对应且无重复
    idx_ids = [item["blind_id"] for item in blind_index["items"]]
    key_ids = [entry["blind_id"] for entry in blind_key["entries"]]
    key_case_ids = [entry["case_id"] for entry in blind_key["entries"]]
    assert len(set(idx_ids)) == 11
    assert idx_ids == key_ids
    assert set(key_case_ids) == {r["case_id"] for r in jsonl_lines}
    assert len(set(key_case_ids)) == 11


# ---------------------------------------------------------------------------
# 2. 故障状态机覆盖（FOURCC/分辨率/采样/格式不符、低 FPS、缺 grabs、无实时帧、断管/超时）
# ---------------------------------------------------------------------------

def test_fault_states_degraded_and_excluded_from_blind_pack(tmp_path: Path) -> None:
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / "run_faults"
    clock = _FakeClock()
    faults = {
        "mjpg_q80_420": "fourcc_mismatch",
        "mjpg_q80_444": "res_readback_mismatch",
        "mjpg_q95_420": "wrong_sampling",
        "mjpg_q85_444": "low_fps",
        "mjpg_q90_444": "missing_grabs",
        "yuyv_q80_444": "no_live_frame",
        "yuyv_q90_444": "generic_tool_error",
    }
    factory, launched = _make_fake_factory(faults=faults, clock=clock)

    cfg = capture_mod.RunConfig(
        mode="real",
        serial_port="/dev/ttyUSB9",
        capture_index=4,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=list(capture_mod.DEFAULT_MATRIX_CASES),
        probe_s=2.0,
        min_fps=5.0,
        cooldown_s=0.0,
        confirm_page=True,
    )
    manifest = asyncio.run(
        capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
    )

    assert manifest["aborted"] is False
    assert len(launched) == 7
    by_id = {r["case_id"]: r for r in manifest["records"]}

    assert by_id["mjpg_q80_420"]["status"] == "degraded_mismatch"
    assert by_id["mjpg_q80_420"]["negotiation_ok"] is False
    assert by_id["mjpg_q80_420"]["negotiation_warnings"]

    assert by_id["mjpg_q80_444"]["status"] == "degraded_mismatch"
    assert by_id["mjpg_q80_444"]["negotiation_ok"] is False

    # FOURCC 吻合但实际 JPEG 采样与配置不符 -> 亦必须降级并排除出盲包
    assert by_id["mjpg_q95_420"]["fourcc_readback"] == "MJPG"
    assert by_id["mjpg_q95_420"]["status"] == "degraded_mismatch"
    assert by_id["mjpg_q95_420"]["negotiation_ok"] is False

    assert by_id["mjpg_q85_444"]["status"] == "degraded_low_fps"
    assert by_id["mjpg_q85_444"]["measured_grab_fps"] == pytest.approx(2.0, abs=0.05)

    assert by_id["mjpg_q90_444"]["status"] == "fps_invalid"
    assert by_id["mjpg_q90_444"]["measured_grab_fps"] is None

    # screenshot.isError 按证据区分，不得一律归为无实时帧
    assert by_id["yuyv_q80_444"]["status"] == "failed_no_live_frame"
    assert by_id["yuyv_q80_444"]["error_category"] == "no_live_frame"
    assert "no live frame" in by_id["yuyv_q80_444"]["error"]

    assert by_id["yuyv_q90_444"]["status"] == "failed_tool_error"
    assert by_id["yuyv_q90_444"]["error_category"] == "tool_error"
    assert "buffer corrupt" in by_id["yuyv_q90_444"]["error"]

    # 故障/降级样本全部不得进入盲包
    blind_index = json.loads((outdir / "blind_pack" / "blind_index.json").read_text(encoding="utf-8"))
    assert blind_index["items"] == []
    assert manifest["blind_pack_count"] == 0


def test_fault_wrong_output_size_and_region_format_and_grabs_regression(tmp_path: Path) -> None:
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / "run_more_faults"
    clock = _FakeClock()
    cases = [
        capture_mod.DEFAULT_CASE_MAP["mjpg_q80_420"],  # region returns JPEG instead of PNG
        capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"],  # full returns 1280x720
        capture_mod.DEFAULT_CASE_MAP["mjpg_q90_444"],  # grabs regression
    ]
    faults = {
        "mjpg_q80_420": "wrong_region_format_jpeg",
        "mjpg_q80_444": "wrong_output_size",
        "mjpg_q90_444": "grabs_regression",
    }
    factory, _launched = _make_fake_factory(faults=faults, clock=clock)
    cfg = capture_mod.RunConfig(
        mode="real",
        serial_port="/dev/ttyUSB9",
        capture_index=4,
        truth_path=truth_path,
        split="holdout",
        outdir=outdir,
        cases=cases,
        probe_s=2.0,
        min_fps=5.0,
        cooldown_s=0.0,
        confirm_page=True,
    )
    manifest = asyncio.run(
        capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
    )
    by_id = {r["case_id"]: r for r in manifest["records"]}
    assert by_id["mjpg_q80_420"]["status"] == "ok"
    assert by_id["mjpg_q80_420_region_s12"]["status"] == "degraded_mismatch"
    assert by_id["mjpg_q80_420_region_s10"]["status"] == "degraded_mismatch"
    assert by_id["mjpg_q80_444"]["status"] == "degraded_mismatch"
    assert by_id["mjpg_q90_444"]["status"] == "fps_invalid"
    assert by_id["mjpg_q90_444"]["measured_grab_fps"] is None

    blind_key = json.loads((outdir / "blind_key.json").read_text(encoding="utf-8"))
    assert [e["case_id"] for e in blind_key["entries"]] == ["mjpg_q80_420"]


@pytest.mark.parametrize("disconnect_fault", ["rpc_timeout", "broken_pipe", "capture_disconnected"])
def test_disconnect_stops_subsequent_cases_and_preserves_completed_records(
    tmp_path: Path, disconnect_fault: str
) -> None:
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / f"run_{disconnect_fault}"
    clock = _FakeClock()
    cases = [
        capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"],
        capture_mod.DEFAULT_CASE_MAP["mjpg_q90_444"],
        capture_mod.DEFAULT_CASE_MAP["yuyv_q90_444"],
    ]
    factory, launched = _make_fake_factory(
        faults={"mjpg_q90_444": disconnect_fault},
        clock=clock,
    )
    cfg = capture_mod.RunConfig(
        mode="real",
        serial_port="/dev/ttyUSB9",
        capture_index=4,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=cases,
        probe_s=2.0,
        min_fps=5.0,
        cooldown_s=0.0,
        confirm_page=True,
    )
    manifest = asyncio.run(
        capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
    )

    assert manifest["aborted"] is True
    assert manifest["abort_reason"] is not None
    # 故障发生在第 2 项，第 3 项启动次数必须为 0
    assert [s.case_id for s in launched] == ["mjpg_q80_444", "mjpg_q90_444"]
    assert all(s.closed for s in launched)

    # 已完成记录仍可读，故障样本状态正确且不进盲包
    jsonl = [
        json.loads(line)
        for line in (outdir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["case_id"] for r in jsonl] == ["mjpg_q80_444", "mjpg_q90_444"]
    assert jsonl[0]["status"] == "ok"
    assert jsonl[1]["status"] == "failed_disconnected"

    blind_key = json.loads((outdir / "blind_key.json").read_text(encoding="utf-8"))
    assert [e["case_id"] for e in blind_key["entries"]] == ["mjpg_q80_444"]


# ---------------------------------------------------------------------------
# 3. 安全白名单与负向 CLI 校验
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "forbidden_tool",
    [
        "mouse_move",
        "mouse_click",
        "mouse_drag",
        "mouse_scroll",
        "type_text",
        "key_press",
        "release_all",
        "unknown_tool",
    ],
)
def test_safety_whitelist_blocks_hid_tools(forbidden_tool: str) -> None:
    calls: list[str] = []

    class _DummySession:
        async def initialize(self) -> None:
            pass

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            calls.append(name)
            return _FakeToolResult([])

        async def close(self) -> None:
            pass

    client = capture_mod.SafeToolClient(_DummySession())
    with pytest.raises(capture_mod.DisallowedToolError):
        asyncio.run(client.call_tool(forbidden_tool, {}, timeout_s=1.0))
    assert calls == []


def test_negative_cli_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / "cli_neg"

    # real 缺串口（命令行与环境变量皆无）-> 非零退出
    monkeypatch.delenv("PERIPHERAL_SERIAL_PORT", raising=False)
    rc = capture_mod.main(
        [
            "--mode",
            "real",
            "--truth",
            str(truth_path),
            "--split",
            "tuning",
            "--outdir",
            str(outdir),
            "--confirm-page",
        ]
    )
    assert rc != 0

    # real 缺 --confirm-page -> 非零退出
    rc2 = capture_mod.main(
        [
            "--mode",
            "real",
            "--serial-port",
            "/dev/ttyUSB9",
            "--truth",
            str(truth_path),
            "--split",
            "tuning",
            "--outdir",
            str(outdir),
        ]
    )
    assert rc2 != 0

    # real 模式不允许 --probe-s 0
    rc3 = capture_mod.main(
        [
            "--mode",
            "real",
            "--serial-port",
            "/dev/ttyUSB9",
            "--truth",
            str(truth_path),
            "--split",
            "tuning",
            "--outdir",
            str(outdir),
            "--probe-s",
            "0",
            "--confirm-page",
        ]
    )
    assert rc3 != 0

    # real 回退环境变量 PERIPHERAL_SERIAL_PORT（不得硬编码 /dev/ttyACM0）
    cfg_env = capture_mod.parse_run_config(
        [
            "--mode",
            "real",
            "--truth",
            str(truth_path),
            "--split",
            "holdout",
            "--outdir",
            str(outdir),
            "--confirm-page",
        ],
        environ={"PERIPHERAL_SERIAL_PORT": "/dev/ttyUSB42"},
    )
    assert cfg_env.serial_port == "/dev/ttyUSB42"

    # 缺 --split 或非法 --split -> SystemExit(2)
    with pytest.raises(SystemExit) as exc_missing:
        capture_mod.parse_run_config(["--truth", str(truth_path), "--outdir", str(outdir)])
    assert exc_missing.value.code != 0

    with pytest.raises(SystemExit) as exc_invalid:
        capture_mod.parse_run_config(
            ["--truth", str(truth_path), "--split", "validation", "--outdir", str(outdir)]
        )
    assert exc_invalid.value.code != 0


def test_cli_help_renders_percent_sign_and_exits_zero() -> None:
    # argparse 的 help 文本会走 % 格式化，裸 "%" 会抛 ValueError；--help 必须正常渲染。
    help_text = capture_mod.build_arg_parser().format_help()
    assert "100% 缩放" in help_text

    proc = subprocess.run(
        [sys.executable, str(CAPTURE_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "100% 缩放" in proc.stdout


def test_mock_probe_zero_does_not_fabricate_fps_or_negotiation(tmp_path: Path) -> None:
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / "mock_probe0"
    clock = _FakeClock()
    factory, launched = _make_fake_factory(clock=clock)

    cfg = capture_mod.RunConfig(
        mode="mock",
        serial_port=None,
        capture_index=0,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=[capture_mod.DEFAULT_CASE_MAP["mjpg_q80_420"]],
        probe_s=0.0,
        cooldown_s=0.0,
        confirm_page=False,
    )
    manifest = asyncio.run(
        capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
    )
    assert manifest["hardware_eligible"] is False
    # mock + probe_s=0 仅调用 1 次 device_status（跳过第二次 FPS 探测）
    ds_calls = [c for c in launched[0].calls if c[0] == "device_status"]
    assert len(ds_calls) == 1

    rec = manifest["records"][0]
    assert rec["status"] == "ok"
    assert rec["hardware_eligible"] is False
    assert rec["fps_applicable"] is False
    assert rec["fps_status"] == "not_applicable"
    assert rec["measured_grab_fps"] is None
    assert rec["grab_count_start"] is None
    assert rec["grab_count_end"] is None
    assert rec["negotiation_applicable"] is False
    assert rec["negotiation_ok"] is None
    assert rec["negotiation_status"] == "not_applicable"
    assert rec["fourcc_readback"] is None


# ---------------------------------------------------------------------------
# 4. 真实 Mock stdio 子进程端到端样例（验证真实 MCP 进程启停、采样 2/0 与 region PNG）
# ---------------------------------------------------------------------------

def test_real_mock_stdio_e2e_representative(tmp_path: Path) -> None:
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / "real_mock_stdio"
    cfg = capture_mod.RunConfig(
        mode="mock",
        serial_port=None,
        capture_index=0,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=[
            capture_mod.DEFAULT_CASE_MAP["mjpg_q80_420"],
            capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"],
        ],
        probe_s=0.0,
        cooldown_s=0.0,
        confirm_page=False,
    )
    manifest = asyncio.run(capture_mod.run_matrix(cfg))
    assert manifest["aborted"] is False
    assert manifest["hardware_eligible"] is False
    # mjpg_q80_420 (+2 regions) + mjpg_q80_444 = 4 valid samples
    assert manifest["valid_count"] == 4
    by_id = {r["case_id"]: r for r in manifest["records"]}
    assert by_id["mjpg_q80_420"]["actual_jpeg_sampling"] == 2
    assert by_id["mjpg_q80_444"]["actual_jpeg_sampling"] == 0
    assert by_id["mjpg_q80_420_region_s12"]["mime_type"] == "image/png"
    assert by_id["mjpg_q80_420_region_s12"]["actual_jpeg_sampling"] is None
    assert by_id["mjpg_q80_420_region_s10"]["mime_type"] == "image/png"
    assert by_id["mjpg_q80_420_region_s10"]["actual_jpeg_sampling"] is None
    # 独立日志已落盘且仅调用了白名单工具
    assert (outdir / "logs" / "mjpg_q80_420.log").exists()
    assert (outdir / "logs" / "mjpg_q80_444.log").exists()
    assert {c["tool"] for c in manifest["tool_calls"]} == {"device_status", "screenshot"}


# ---------------------------------------------------------------------------
# 5. 盲测分析器：严格逐字整行判分、有效配对与全部负向拒绝用例
# ---------------------------------------------------------------------------

def _build_valid_blind_run(
    tmp_path: Path,
    *,
    seed: int = 20261208,
    split: str = "tuning",
    cases: list[Any] | None = None,
    outdir_name: str | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    truth_path = _make_truth(tmp_path, seed=seed, name=f"text_ground_truth_{split}_{seed}.json")
    outdir = tmp_path / (outdir_name or f"analyze_src_{split}_{seed}")
    clock = _FakeClock()
    factory, _launched = _make_fake_factory(clock=clock)
    cfg = capture_mod.RunConfig(
        mode="real",
        serial_port="/dev/ttyUSB9",
        capture_index=4,
        truth_path=truth_path,
        split=split,
        outdir=outdir,
        cases=list(cases) if cases is not None else list(capture_mod.DEFAULT_MATRIX_CASES),
        probe_s=2.0,
        min_fps=5.0,
        blind_seed=1234,
        cooldown_s=0.0,
        confirm_page=True,
    )
    asyncio.run(
        capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
    )
    key_path = outdir / "blind_key.json"
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    return truth_path, key_path, key_data


def _make_transcriptions_from_key(
    key_data: dict[str, Any],
    truth: dict[str, Any],
    *,
    model_name: str = "test-vlm-1.0",
    mutator: Any = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for entry in key_data["entries"]:
        item: dict[str, Any] = {"blind_id": entry["blind_id"]}
        for blk in entry["blocks"]:
            lines = list(truth[blk])
            if mutator is not None:
                mutator(entry, blk, lines)
            item[blk] = lines
        rows.append(item)
    return {
        "pack_id": key_data["pack_id"],
        "model_name": model_name,
        "transcriptions": rows,
    }


def test_analyzer_strict_line_scoring_two_errors_one_line() -> None:
    truth_lines = [f"{i:02d} 订单 alpha-{10 + i}A 金额 {100 + i}.50 元" for i in range(1, 21)]
    pred_lines = list(truth_lines)
    # 同一行内错两字 + 大小写不符 -> 仅扣该 1 行（19/20）
    pred_lines[2] = pred_lines[2].replace("alpha", "Alpha").replace("金额", "总额")
    res = analyze_mod.score_block_strict(truth_lines, pred_lines)
    assert res["correct"] == 19
    assert res["total"] == 20
    assert len(res["errors"]) == 1
    assert res["errors"][0]["line_index"] == 3

    # 另错一行大小写 + 另一行多空格 -> 再扣 2 行（17/20）
    pred_lines[5] = pred_lines[5].replace("A ", "a ")
    pred_lines[9] = pred_lines[9] + " "
    res2 = analyze_mod.score_block_strict(truth_lines, pred_lines)
    assert res2["correct"] == 17
    assert [e["line_index"] for e in res2["errors"]] == [3, 6, 10]


def test_analyzer_valid_full_matrix_paired_report(tmp_path: Path) -> None:
    truth_path, key_path, key_data = _build_valid_blind_run(tmp_path, seed=20261208, split="tuning")
    truth = json.loads(truth_path.read_text(encoding="utf-8"))

    def _mutate(entry: dict[str, Any], blk: str, lines: list[str]) -> None:
        cid = entry["case_id"]
        if cid == "mjpg_q80_420" and blk == "s10":
            lines[0] = lines[0].replace("alpha", "BETA")
            lines[1] = lines[1][:-1]
        elif cid == "mjpg_q80_444" and blk == "s10":
            lines[0] = lines[0].replace("alpha", "BETA")
        elif cid == "mjpg_q80_420_region_s10" and blk == "s10":
            lines[4] = "wrong line"

    trans_payload = _make_transcriptions_from_key(key_data, truth, model_name="vlm-alpha", mutator=_mutate)
    trans_path = tmp_path / "transcriptions.json"
    trans_path.write_text(json.dumps(trans_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_path = tmp_path / "report.json"

    rc = analyze_mod.main(
        [
            "--transcriptions",
            str(trans_path),
            "--blind-key",
            str(key_path),
            "--truth",
            str(truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["model_name"] == "vlm-alpha"
    assert report["split"] == "tuning"
    assert report["seed"] == 20261208
    assert report["source"] == "1920x1080"
    assert len(report["items"]) == 11

    by_id = {it["case_id"]: it for it in report["items"]}
    assert by_id["mjpg_q80_420"]["scores"]["s10"]["correct"] == 18
    assert by_id["mjpg_q80_444"]["scores"]["s10"]["correct"] == 19
    assert by_id["yuyv_q80_444"]["scores"]["s10"]["correct"] == 20
    assert by_id["mjpg_q80_420_region_s10"]["scores"]["s10"]["correct"] == 19
    assert by_id["yuyv_q80_444_region_s10"]["scores"]["s10"]["correct"] == 20

    comps = report["comparisons"]
    assert len(comps["fourcc_full"]) == 2
    assert len(comps["subsampling_full"]) == 1
    assert len(comps["quality_full"]) == 3
    assert len(comps["fourcc_region"]) == 2
    assert len(comps["full_vs_region"]) == 4

    # 验证 FOURCC 配对（q80 444）增量准确：mjpg=19 -> yuyv=20 => delta=+1
    q80_pair = next(p for p in comps["fourcc_full"] if p["control"]["jpeg_quality"] == 80)
    assert q80_pair["baseline"]["case_id"] == "mjpg_q80_444"
    assert q80_pair["candidate"]["case_id"] == "yuyv_q80_444"
    assert q80_pair["delta"]["s10_correct"] == 1

    # 验证采样配对（MJPG q80）：420=18 -> 444=19 => delta=+1
    sub_pair = comps["subsampling_full"][0]
    assert sub_pair["delta"]["s10_correct"] == 1

    # 验证 region 配对（s10 同框 PNG）：mjpg=19 -> yuyv=20 => delta=+1
    reg_s10_pair = next(p for p in comps["fourcc_region"] if p["control"]["block"] == "s10")
    assert reg_s10_pair["delta"]["correct"] == 1

    # 无效跨变量组合（如 mjpg_q80_420 vs yuyv_q80_444）必须单列
    invalid_pairs = {(c["case_a"], c["case_b"]) for c in report["invalid_combinations"]}
    assert ("mjpg_q80_420", "yuyv_q80_444") in invalid_pairs


@pytest.mark.parametrize(
    "tamper_kind",
    [
        "mixed_seed",
        "cross_split",
        "mixed_source",
        "degraded_status",
        "negotiation_false",
        "sampling_mismatch",
        "mock_mode",
        "duplicate_blind_id_key",
        "duplicate_case_id_key",
        "duplicate_blind_id_trans",
        "missing_transcription",
        "missing_block_trans",
        "empty_block_trans",
        "missing_mjpg_counterpart",
        "missing_region_counterpart",
        "mismatched_region_box",
        "truth_sha_mismatch",
        "model_name_mismatch",
    ],
)
def test_analyzer_rejects_invalid_inputs(
    tmp_path: Path,
    tamper_kind: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    truth_path, key_path, key_data = _build_valid_blind_run(tmp_path, seed=20261208, split="tuning")
    index_data = json.loads(
        (key_path.parent / "blind_pack" / "blind_index.json").read_text(encoding="utf-8")
    )
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    trans = _make_transcriptions_from_key(key_data, truth, model_name="vlm-alpha")

    expected_err_substr = ""
    if tamper_kind == "mixed_seed":
        key_data["entries"][0]["seed"] = 999999
        expected_err_substr = "does not match truth seed"
    elif tamper_kind == "cross_split":
        key_data["entries"][0]["split"] = "holdout"
        expected_err_substr = "Cross-split mixing"
    elif tamper_kind == "mixed_source":
        key_data["entries"][0]["source"] = "1280x720"
        expected_err_substr = "Mixed source resolutions"
    elif tamper_kind == "degraded_status":
        key_data["entries"][0]["status"] = "degraded_low_fps"
        expected_err_substr = "Degraded/failed sample"
    elif tamper_kind == "negotiation_false":
        key_data["entries"][0]["negotiation_ok"] = False
        expected_err_substr = "negotiation_ok=False"
    elif tamper_kind == "sampling_mismatch":
        full_entry = next(e for e in key_data["entries"] if e["sample_kind"] == "full")
        full_entry["actual_jpeg_sampling"] = 0 if full_entry["jpeg_subsampling"] == "420" else 2
        expected_err_substr = "sampling mismatch"
    elif tamper_kind == "mock_mode":
        key_data["mode"] = "mock"
        key_data["hardware_eligible"] = False
        expected_err_substr = "not eligible for hardware A/B analysis"
    elif tamper_kind == "duplicate_blind_id_key":
        key_data["entries"][1]["blind_id"] = key_data["entries"][0]["blind_id"]
        expected_err_substr = "Duplicate blind_id in blind_key"
    elif tamper_kind == "duplicate_case_id_key":
        key_data["entries"][1]["case_id"] = key_data["entries"][0]["case_id"]
        expected_err_substr = "Duplicate case_id in blind_key"
    elif tamper_kind == "duplicate_blind_id_trans":
        trans["transcriptions"].append(dict(trans["transcriptions"][0]))
        expected_err_substr = "Duplicate blind_id in transcriptions"
    elif tamper_kind == "missing_transcription":
        trans["transcriptions"].pop()
        expected_err_substr = "Missing transcriptions for blind_id"
    elif tamper_kind == "missing_block_trans":
        full_entry = next(e for e in key_data["entries"] if e["sample_kind"] == "full")
        target = next(t for t in trans["transcriptions"] if t["blind_id"] == full_entry["blind_id"])
        del target["s10"]
        expected_err_substr = "Missing or invalid transcription block 's10'"
    elif tamper_kind == "empty_block_trans":
        full_entry = next(e for e in key_data["entries"] if e["sample_kind"] == "full")
        target = next(t for t in trans["transcriptions"] if t["blind_id"] == full_entry["blind_id"])
        target["s12"] = []
        expected_err_substr = "Missing or invalid transcription block 's12'"
    elif tamper_kind == "missing_mjpg_counterpart":
        # 删掉 mjpg_q80_444，导致 yuyv_q80_444 缺少同质量同采样 MJPG 对照侧
        removed = next(e for e in key_data["entries"] if e["case_id"] == "mjpg_q80_444")
        key_data["entries"] = [e for e in key_data["entries"] if e["case_id"] != "mjpg_q80_444"]
        index_data["items"] = [i for i in index_data["items"] if i["blind_id"] != removed["blind_id"]]
        trans["transcriptions"] = [
            t for t in trans["transcriptions"] if t["blind_id"] != removed["blind_id"]
        ]
        expected_err_substr = "Missing side(s) ['mjpg_q80_444']"
    elif tamper_kind == "missing_region_counterpart":
        removed = next(e for e in key_data["entries"] if e["case_id"] == "yuyv_q80_444_region_s12")
        key_data["entries"] = [
            e for e in key_data["entries"] if e["case_id"] != "yuyv_q80_444_region_s12"
        ]
        index_data["items"] = [i for i in index_data["items"] if i["blind_id"] != removed["blind_id"]]
        trans["transcriptions"] = [
            t for t in trans["transcriptions"] if t["blind_id"] != removed["blind_id"]
        ]
        expected_err_substr = "Missing side(s) ['yuyv_q80_444_region_s12']"
    elif tamper_kind == "mismatched_region_box":
        reg = next(e for e in key_data["entries"] if e["case_id"] == "yuyv_q80_444_region_s12")
        reg["region"] = [0, 0, 500, 405]
        expected_err_substr = "failed to form a controlled pair"
    elif tamper_kind == "truth_sha_mismatch":
        key_data["truth_sha256"] = "0" * 64
        expected_err_substr = "truth_sha256 mismatch"
    elif tamper_kind == "model_name_mismatch":
        trans["model_name"] = "different-model"
        expected_err_substr = "model_name mismatch"

    tampered_key = tmp_path / f"key_{tamper_kind}.json"
    tampered_index = tmp_path / f"index_{tamper_kind}.json"
    tampered_trans = tmp_path / f"trans_{tamper_kind}.json"
    out_path = tmp_path / f"out_{tamper_kind}.json"
    tampered_key.write_text(json.dumps(key_data, ensure_ascii=False), encoding="utf-8")
    tampered_index.write_text(json.dumps(index_data, ensure_ascii=False), encoding="utf-8")
    tampered_trans.write_text(json.dumps(trans, ensure_ascii=False), encoding="utf-8")

    rc = analyze_mod.main(
        [
            "--transcriptions",
            str(tampered_trans),
            "--blind-key",
            str(tampered_key),
            "--blind-index",
            str(tampered_index),
            "--truth",
            str(truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_path),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert expected_err_substr in captured.err
    assert not out_path.exists()


# ---------------------------------------------------------------------------
# 6. 评审 Must-Fix 回归测试（6 项 Must-Fix + 真实阻塞超时测试）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw_driver_err", "expected_cat"),
    [
        (
            "UVC capture device 4 has no live frame "
            "(Timed out after 1.000s waiting for UVC grab() on device 4 "
            "(capture stream stalled or disconnected))",
            "rpc_timeout",
        ),
        (
            "UVC capture device 4 has no live frame (No such device /dev/video4)",
            "subprocess_disconnected",
        ),
    ],
)
def test_real_driver_timeout_wrapped_in_no_live_frame_aborts_subsequent_cases(
    tmp_path: Path,
    raw_driver_err: str,
    expected_cat: str,
) -> None:
    """Must-Fix 1：真实驱动将超时/节点消失包装在 no live frame 内时，必须优先停机并保留原文。"""
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / f"run_wrapped_{expected_cat}"
    clock = _FakeClock()
    cases = [
        capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"],
        capture_mod.DEFAULT_CASE_MAP["yuyv_q80_444"],
        capture_mod.DEFAULT_CASE_MAP["yuyv_q90_444"],
    ]
    launched: list[_FakeSessionRecord] = []
    active: list[str] = []

    class _WrappedErrorSession(_FakeMcpSession):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> _FakeToolResult:
            if name == "screenshot" and self._case.case_id == "mjpg_q80_444":
                self._tracker.calls.append((name, dict(arguments)))
                return _FakeToolResult([_FakeText(raw_driver_err)], isError=True)
            return await super().call_tool(name, arguments)

    def factory(case: Any, env: dict[str, str]) -> Any:
        rec = _FakeSessionRecord(case_id=case.case_id, env=dict(env))
        launched.append(rec)
        return _WrappedErrorSession(case, env, rec, active, clock=clock)

    cfg = capture_mod.RunConfig(
        mode="real",
        serial_port="/dev/ttyUSB9",
        capture_index=4,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=cases,
        probe_s=2.0,
        min_fps=5.0,
        cooldown_s=0.0,
        confirm_page=True,
    )
    manifest = asyncio.run(
        capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
    )

    assert manifest["aborted"] is True
    # 首项失败即停机，后续 2 项启动数必须为 0
    assert [s.case_id for s in launched] == ["mjpg_q80_444"]
    assert launched[0].closed is True
    rec0 = manifest["records"][0]
    assert rec0["status"] == "failed_disconnected"
    assert rec0["error_category"] == expected_cat
    assert rec0["error"] == raw_driver_err
    assert manifest["blind_pack_count"] == 0


@pytest.mark.parametrize(
    "unhealthy_scenario",
    [
        "ds1_usb_unmounted",
        "ds2_usb_unmounted_grabs_grow",
        "ds2_serial_disconnected_grabs_grow",
    ],
)
def test_overall_unhealthy_device_status_aborts_and_blocks_fps_and_blind_pack(
    tmp_path: Path,
    unhealthy_scenario: str,
) -> None:
    """Must-Fix 2：顶层 ready=false（串口断开或 usb_mounted=false）即使 capture.ready=true 且 grabs 增长，也必须无效并停机。"""
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / f"run_{unhealthy_scenario}"
    clock = _FakeClock()
    cases = [
        capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"],
        capture_mod.DEFAULT_CASE_MAP["yuyv_q80_444"],
    ]
    launched: list[_FakeSessionRecord] = []
    active: list[str] = []

    class _OverallUnhealthySession(_FakeMcpSession):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> _FakeToolResult:
            if name == "device_status":
                self._tracker.calls.append((name, dict(arguments)))
                self._ds_calls += 1
                grabs = 100 if self._ds_calls == 1 else 160
                detail = (
                    f"device={self._env['PERIPHERAL_CAPTURE_INDEX']}, resolution=1920x1080, "
                    f"fourcc_config={self._env['PERIPHERAL_CAPTURE_FOURCC']} "
                    f"fourcc_readback={self._env['PERIPHERAL_CAPTURE_FOURCC']}, grabs={grabs}"
                )
                tx_connected = True
                tx_usb_mounted = True
                tx_detail = "ok"
                if unhealthy_scenario == "ds1_usb_unmounted" and self._ds_calls == 1:
                    tx_usb_mounted = False
                    tx_detail = "hid usb unmounted"
                elif unhealthy_scenario == "ds2_usb_unmounted_grabs_grow" and self._ds_calls == 2:
                    tx_usb_mounted = False
                    tx_detail = "hid usb unmounted mid-probe"
                elif unhealthy_scenario == "ds2_serial_disconnected_grabs_grow" and self._ds_calls == 2:
                    tx_connected = False
                    tx_usb_mounted = False
                    tx_detail = "serial link dropped"

                overall_ready = bool(tx_connected and tx_usb_mounted)
                payload = {
                    "mode": "real",
                    "ready": overall_ready,
                    "capture": {
                        "ready": True,
                        "backend": "opencv",
                        "frame_width": 1920,
                        "frame_height": 1080,
                        "detail": detail,
                    },
                    "transport": {
                        "connected": tx_connected,
                        "backend": "serial",
                        "usb_mounted": tx_usb_mounted,
                        "uptime_ms": 500,
                        "fw_version": "0.1.0",
                        "detail": tx_detail,
                    },
                }
                return _FakeToolResult([_FakeText(json.dumps(payload))])
            return await super().call_tool(name, arguments)

    def factory(case: Any, env: dict[str, str]) -> Any:
        rec = _FakeSessionRecord(case_id=case.case_id, env=dict(env))
        launched.append(rec)
        return _OverallUnhealthySession(case, env, rec, active, clock=clock)

    cfg = capture_mod.RunConfig(
        mode="real",
        serial_port="/dev/ttyUSB9",
        capture_index=4,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=cases,
        probe_s=2.0,
        min_fps=5.0,
        cooldown_s=0.0,
        confirm_page=True,
    )
    manifest = asyncio.run(
        capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
    )

    assert manifest["aborted"] is True
    # 后续配置项启动数必须为 0
    assert [s.case_id for s in launched] == ["mjpg_q80_444"]
    assert launched[0].closed is True
    # 不得调用 screenshot，不得产生有效 FPS 或盲样
    assert all(c[0] != "screenshot" for c in launched[0].calls)
    rec0 = manifest["records"][0]
    assert rec0["status"] == "failed_disconnected"
    assert rec0["error_category"] == "transport_disconnected"
    assert rec0["measured_grab_fps"] is None
    assert rec0["fps_status"] == "fps_invalid"
    assert rec0["hardware_eligible"] is False
    assert isinstance(rec0["health_faults"], dict)
    assert rec0["health_faults"]["ready"] is False
    assert "transport" in rec0["health_faults"]
    assert manifest["blind_pack_count"] == 0
    blind_index = json.loads((outdir / "blind_pack" / "blind_index.json").read_text(encoding="utf-8"))
    assert blind_index["items"] == []


def test_blind_index_hides_seed_independent_randomization_and_private_permissions(
    tmp_path: Path,
) -> None:
    """Must-Fix 3：公开索引不含种子/配置，默认独立随机化无法由公开索引还原，私有文件权限不宽于 0600。"""
    truth_path = _make_truth(tmp_path, seed=20261208)
    keys: list[dict[str, Any]] = []
    indices: list[dict[str, Any]] = []

    for run_no in (1, 2):
        outdir = tmp_path / f"run_blind_priv_{run_no}"
        clock = _FakeClock()
        factory, _launched = _make_fake_factory(clock=clock)
        cfg = capture_mod.RunConfig(
            mode="real",
            serial_port="/dev/ttyUSB9",
            capture_index=4,
            truth_path=truth_path,
            split="tuning",
            outdir=outdir,
            cases=list(capture_mod.DEFAULT_MATRIX_CASES),
            probe_s=2.0,
            min_fps=5.0,
            cooldown_s=0.0,
            confirm_page=True,
        )
        assert cfg.blind_seed is None
        asyncio.run(
            capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
        )

        index_path = outdir / "blind_pack" / "blind_index.json"
        key_path = outdir / "blind_key.json"
        manifest_path = outdir / "manifest.json"
        records_path = outdir / "records.jsonl"

        blind_index = json.loads(index_path.read_text(encoding="utf-8"))
        blind_key = json.loads(key_path.read_text(encoding="utf-8"))
        indices.append(blind_index)
        keys.append(blind_key)

        # 公开索引只含 schema_version / pack_id / split / items，不含种子或任何配置信息
        assert set(blind_index.keys()) == {"schema_version", "pack_id", "split", "items"}
        assert "blind_seed" not in blind_index
        assert "seed" not in blind_index
        raw_index_low = json.dumps(blind_index, ensure_ascii=False).lower()
        for forbidden in ("blind_seed", "20261208", "mjpg", "yuyv", "420", "444", "q80", "q90", "region"):
            assert forbidden not in raw_index_low

        # 私有侧保留复现种子且默认使用独立加密随机源
        assert blind_key["blind_seed_source"] == "random"
        assert isinstance(blind_key["blind_seed"], int)

        # 私有文件权限不宽于 0600（无 group/other/exec 位）
        for priv_file in (key_path, manifest_path, records_path):
            mode = stat.S_IMODE(priv_file.stat().st_mode)
            assert (mode & ~0o600) == 0, f"{priv_file.name} mode {oct(mode)} wider than 0600"

    # 两轮默认运行具有独立随机种子与独立 pack_id，公开索引中无种子信息可重建映射
    assert keys[0]["pack_id"] != keys[1]["pack_id"]
    assert indices[0]["pack_id"] == keys[0]["pack_id"]
    assert indices[1]["pack_id"] == keys[1]["pack_id"]
    assert keys[0]["blind_seed"] != keys[1]["blind_seed"]


@pytest.mark.parametrize(
    "removed_case_id",
    [
        "yuyv_q90_444",
        "mjpg_q90_444",
        "yuyv_q80_444",
        "mjpg_q80_420",
        "mjpg_q80_444",
        "mjpg_q80_420_region_s12",
        "yuyv_q80_444_region_s10",
        "mjpg_q95_420",
    ],
)
def test_analyzer_rejects_missing_side_of_any_planned_comparison(
    tmp_path: Path,
    removed_case_id: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Must-Fix 4：删除本轮计划对照中任一侧（含 Q90 YUYV 侧、采样侧、region 侧等）必须非零退出且不出 A/B。"""
    truth_path, key_path, key_data = _build_valid_blind_run(tmp_path, seed=20261208, split="tuning")
    index_data = json.loads(
        (key_path.parent / "blind_pack" / "blind_index.json").read_text(encoding="utf-8")
    )
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    trans = _make_transcriptions_from_key(key_data, truth, model_name="vlm-alpha")

    removed_entry = next(e for e in key_data["entries"] if e["case_id"] == removed_case_id)
    key_data["entries"] = [e for e in key_data["entries"] if e["case_id"] != removed_case_id]
    index_data["items"] = [i for i in index_data["items"] if i["blind_id"] != removed_entry["blind_id"]]
    trans["transcriptions"] = [
        t for t in trans["transcriptions"] if t["blind_id"] != removed_entry["blind_id"]
    ]

    mod_key = tmp_path / f"key_missing_{removed_case_id}.json"
    mod_index = tmp_path / f"index_missing_{removed_case_id}.json"
    mod_trans = tmp_path / f"trans_missing_{removed_case_id}.json"
    out_path = tmp_path / f"out_missing_{removed_case_id}.json"
    mod_key.write_text(json.dumps(key_data, ensure_ascii=False), encoding="utf-8")
    mod_index.write_text(json.dumps(index_data, ensure_ascii=False), encoding="utf-8")
    mod_trans.write_text(json.dumps(trans, ensure_ascii=False), encoding="utf-8")

    rc = analyze_mod.main(
        [
            "--transcriptions",
            str(mod_trans),
            "--blind-key",
            str(mod_key),
            "--blind-index",
            str(mod_index),
            "--truth",
            str(truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_path),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert removed_case_id in captured.err
    assert "Missing" in captured.err
    assert not out_path.exists()


def test_analyzer_rejects_cross_run_transcriptions_and_missing_pack_id(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Must-Fix 5：跨轮（tuning -> holdout）转写必须被拒，缺 pack_id 被拒，同轮三方一致正常通过。"""
    tuning_truth_path, _tuning_key_path, tuning_key = _build_valid_blind_run(
        tmp_path, seed=20261208, split="tuning"
    )
    holdout_truth_path, holdout_key_path, holdout_key = _build_valid_blind_run(
        tmp_path, seed=20261219, split="holdout"
    )
    # 即使两轮复用相同 blind_seed=1234（块顺序一致），每轮匿名样本 ID 仍独立随机、互不相交
    assert [e["blocks"] for e in tuning_key["entries"]] == [
        e["blocks"] for e in holdout_key["entries"]
    ]
    assert {e["blind_id"] for e in tuning_key["entries"]}.isdisjoint(
        {e["blind_id"] for e in holdout_key["entries"]}
    )
    assert tuning_key["pack_id"] != holdout_key["pack_id"]

    tuning_truth = json.loads(tuning_truth_path.read_text(encoding="utf-8"))
    holdout_truth = json.loads(holdout_truth_path.read_text(encoding="utf-8"))

    # 1) 直接把 tuning 转写交给 holdout key -> 因 pack_id 不一致被拒
    tuning_trans = _make_transcriptions_from_key(tuning_key, tuning_truth, model_name="vlm-alpha")
    tuning_trans_path = tmp_path / "tuning_trans.json"
    tuning_trans_path.write_text(json.dumps(tuning_trans, ensure_ascii=False), encoding="utf-8")
    out_cross = tmp_path / "out_cross.json"
    rc_cross = analyze_mod.main(
        [
            "--transcriptions",
            str(tuning_trans_path),
            "--blind-key",
            str(holdout_key_path),
            "--truth",
            str(holdout_truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_cross),
        ]
    )
    err_cross = capsys.readouterr().err
    assert rc_cross == 2
    assert "pack_id mismatch" in err_cross
    assert not out_cross.exists()

    # 2) 缺 pack_id -> 拒绝
    missing_pack_trans = _make_transcriptions_from_key(holdout_key, holdout_truth, model_name="vlm-alpha")
    del missing_pack_trans["pack_id"]
    missing_pack_path = tmp_path / "missing_pack_trans.json"
    missing_pack_path.write_text(json.dumps(missing_pack_trans, ensure_ascii=False), encoding="utf-8")
    out_missing = tmp_path / "out_missing_pack.json"
    rc_missing = analyze_mod.main(
        [
            "--transcriptions",
            str(missing_pack_path),
            "--blind-key",
            str(holdout_key_path),
            "--truth",
            str(holdout_truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_missing),
        ]
    )
    err_missing = capsys.readouterr().err
    assert rc_missing == 2
    assert "missing required non-empty 'pack_id'" in err_missing
    assert not out_missing.exists()

    # 3) 同轮 holdout 转写携带匹配的 holdout pack_id -> 正常通过
    holdout_trans = _make_transcriptions_from_key(holdout_key, holdout_truth, model_name="vlm-alpha")
    holdout_trans_path = tmp_path / "holdout_trans.json"
    holdout_trans_path.write_text(json.dumps(holdout_trans, ensure_ascii=False), encoding="utf-8")
    out_ok = tmp_path / "out_holdout_ok.json"
    rc_ok = analyze_mod.main(
        [
            "--transcriptions",
            str(holdout_trans_path),
            "--blind-key",
            str(holdout_key_path),
            "--truth",
            str(holdout_truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_ok),
        ]
    )
    assert rc_ok == 0
    report = json.loads(out_ok.read_text(encoding="utf-8"))
    assert report["pack_id"] == holdout_key["pack_id"]
    assert report["split"] == "holdout"
    assert report["not_planned"] == []


@pytest.mark.parametrize("existing_kind", ["records_jsonl", "blind_pack", "manifest_json"])
def test_refuses_reusing_outdir_with_existing_artifacts_without_launching_subprocess(
    tmp_path: Path,
    existing_kind: str,
) -> None:
    """Must-Fix 6：已有 records.jsonl/blind_pack/manifest.json 的目录必须非零退出且不启动子进程，不覆盖旧产物。"""
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / f"dirty_{existing_kind}"
    outdir.mkdir(parents=True)

    sentinel_path: Path
    sentinel_bytes: bytes
    if existing_kind == "records_jsonl":
        sentinel_path = outdir / "records.jsonl"
        sentinel_bytes = b'{"case_id": "old_record"}\n'
        sentinel_path.write_bytes(sentinel_bytes)
    elif existing_kind == "blind_pack":
        (outdir / "blind_pack").mkdir()
        sentinel_path = outdir / "blind_pack" / "img_0001.jpg"
        sentinel_bytes = b"OLD_IMAGE_BYTES"
        sentinel_path.write_bytes(sentinel_bytes)
    else:
        sentinel_path = outdir / "manifest.json"
        sentinel_bytes = b'{"old": true}'
        sentinel_path.write_bytes(sentinel_bytes)

    clock = _FakeClock()
    factory, launched = _make_fake_factory(clock=clock)
    cfg = capture_mod.RunConfig(
        mode="real",
        serial_port="/dev/ttyUSB9",
        capture_index=4,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=[capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"]],
        probe_s=2.0,
        min_fps=5.0,
        cooldown_s=0.0,
        confirm_page=True,
    )
    with pytest.raises(capture_mod.ConfigValidationError):
        asyncio.run(
            capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
        )
    assert launched == []
    assert sentinel_path.read_bytes() == sentinel_bytes

    # CLI 入口也必须非零退出且保留旧产物
    rc = capture_mod.main(
        [
            "--mode",
            "mock",
            "--truth",
            str(truth_path),
            "--split",
            "tuning",
            "--outdir",
            str(outdir),
            "--probe-s",
            "0",
            "--cooldown-s",
            "0",
        ]
    )
    assert rc != 0
    assert sentinel_path.read_bytes() == sentinel_bytes

    # 新目录与空目录均可正常执行
    empty_dir = tmp_path / f"empty_ok_{existing_kind}"
    empty_dir.mkdir()
    cfg_ok = capture_mod.RunConfig(
        mode="mock",
        serial_port=None,
        capture_index=0,
        truth_path=truth_path,
        split="tuning",
        outdir=empty_dir,
        cases=[capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"]],
        probe_s=0.0,
        cooldown_s=0.0,
        confirm_page=False,
    )
    factory_ok, launched_ok = _make_fake_factory(clock=clock)
    manifest_ok = asyncio.run(
        capture_mod.run_matrix(cfg_ok, session_factory=factory_ok, clock=clock, sleeper=clock.sleep)
    )
    assert manifest_ok["aborted"] is False
    assert len(launched_ok) == 1


def test_real_blocking_init_timeout_enforces_deadline_and_stops_subsequent_cases(
    tmp_path: Path,
) -> None:
    """建议修复：假会话真实阻塞到初始化截止时间，验证截止时间生效、会话被取消关闭且后续项不启动。"""
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / "blocking_init_timeout"
    cases = [
        capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"],
        capture_mod.DEFAULT_CASE_MAP["yuyv_q80_444"],
    ]
    launched_ids: list[str] = []
    state = {"init_cancelled": False, "closed": False}

    class _BlockingInitSession:
        def __init__(self, case_id: str) -> None:
            self._case_id = case_id
            self._gate = asyncio.Event()

        async def initialize(self) -> None:
            try:
                await self._gate.wait()
            except asyncio.CancelledError:
                state["init_cancelled"] = True
                raise

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            raise AssertionError("call_tool must not run when initialize times out")

        async def close(self) -> None:
            state["closed"] = True

    def factory(case: Any, env: dict[str, str]) -> Any:
        launched_ids.append(case.case_id)
        return _BlockingInitSession(case.case_id)

    cfg = capture_mod.RunConfig(
        mode="real",
        serial_port="/dev/ttyUSB9",
        capture_index=4,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=cases,
        probe_s=0.05,
        init_timeout_s=0.06,
        call_timeout_s=0.5,
        case_timeout_s=1.0,
        exit_timeout_s=0.5,
        cooldown_s=0.0,
        confirm_page=True,
    )
    t0 = time.monotonic()
    manifest = asyncio.run(capture_mod.run_matrix(cfg, session_factory=factory))
    elapsed = time.monotonic() - t0

    assert 0.045 <= elapsed < 1.0
    assert state["init_cancelled"] is True
    assert state["closed"] is True
    assert manifest["aborted"] is True
    assert launched_ids == ["mjpg_q80_444"]
    assert manifest["records"][0]["status"] == "failed_disconnected"
    assert manifest["records"][0]["error_category"] == "rpc_timeout"
    assert manifest["blind_pack_count"] == 0


def test_real_blocking_exit_timeout_enforces_deadline_and_stops_subsequent_cases(
    tmp_path: Path,
) -> None:
    """建议修复：假会话真实阻塞到退出截止时间，验证退出截止时间生效、close 被取消且后续项不启动。"""
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / "blocking_exit_timeout"
    cases = [
        capture_mod.DEFAULT_CASE_MAP["mjpg_q80_420"],
        capture_mod.DEFAULT_CASE_MAP["yuyv_q80_444"],
    ]
    launched: list[_FakeSessionRecord] = []
    active: list[str] = []
    state = {"close_cancelled": False}

    class _BlockingExitSession(_FakeMcpSession):
        async def close(self) -> None:
            gate = asyncio.Event()
            try:
                await gate.wait()
            except asyncio.CancelledError:
                state["close_cancelled"] = True
                if self._case.case_id in self._active:
                    self._active.remove(self._case.case_id)
                self._tracker.closed = True
                raise

    def factory(case: Any, env: dict[str, str]) -> Any:
        rec = _FakeSessionRecord(case_id=case.case_id, env=dict(env))
        launched.append(rec)
        return _BlockingExitSession(case, env, rec, active)

    cfg = capture_mod.RunConfig(
        mode="real",
        serial_port="/dev/ttyUSB9",
        capture_index=4,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=cases,
        probe_s=0.05,
        min_fps=5.0,
        init_timeout_s=0.5,
        call_timeout_s=0.5,
        case_timeout_s=1.0,
        exit_timeout_s=0.06,
        cooldown_s=0.0,
        confirm_page=True,
    )
    t0 = time.monotonic()
    manifest = asyncio.run(capture_mod.run_matrix(cfg, session_factory=factory))
    elapsed = time.monotonic() - t0

    assert 0.045 <= elapsed < 1.0
    assert state["close_cancelled"] is True
    assert manifest["aborted"] is True
    assert [s.case_id for s in launched] == ["mjpg_q80_420"]
    assert all(r["status"] == "failed_disconnected" for r in manifest["records"])
    assert all(r["error_category"] == "rpc_timeout" for r in manifest["records"])
    assert manifest["blind_pack_count"] == 0


# ---------------------------------------------------------------------------
# 7. 第二轮评审 5 项 Must-Fix 回归测试
# ---------------------------------------------------------------------------

def test_round2_m1_umask022_private_dirs_and_files_block_content_matching(tmp_path: Path) -> None:
    """Round2 Must-Fix 1：umask 022 下目录 0700、原图/日志/私钥/锁 0600，阻断非所有者遍历与字节匹配还原。"""
    truth_path = _make_truth(tmp_path, seed=20261208)

    # 构造每张帧颜色/字节均互异的假会话（共 11 张不同 SHA256），若 raw/ 可读将可 11/11 字节匹配还原
    frame_counter = {"n": 0}
    launched: list[_FakeSessionRecord] = []
    active: list[str] = []

    class _DistinctContentSession(_FakeMcpSession):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> _FakeToolResult:
            if name == "screenshot":
                self._tracker.calls.append((name, dict(arguments)))
                frame_counter["n"] += 1
                n = frame_counter["n"]
                color = ((n * 19) % 250, (n * 53) % 250, (n * 97) % 250)
                region = arguments.get("region")
                if region is None:
                    quality = int(self._env["PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY"])
                    sub_str = self._env["PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"]
                    sub = capture_mod.SUBSAMPLING_TO_PILLOW[sub_str]
                    raw = _encode_image_bytes(1920, 1080, fmt="JPEG", quality=quality, subsampling=sub, color=color)
                    meta = (
                        "mode=full_screen | timestamp=2026-12-08T04:00:00+00:00 | "
                        "source=1920x1080 | output=1920x1080 (image/jpeg) | coord_space=0..1000"
                    )
                    return _FakeToolResult(
                        [_FakeImage(base64.b64encode(raw).decode("ascii"), "image/jpeg"), _FakeText(meta)]
                    )
                left, top, right, bottom = capture_mod.region_to_pixel_box(tuple(region), 1920, 1080)
                rw, rh = right - left, bottom - top
                raw = _encode_image_bytes(rw, rh, fmt="PNG", color=color)
                meta = (
                    f"mode=region_crop | timestamp=2026-12-08T04:00:01+00:00 | "
                    f"region={list(region)} | source=1920x1080 | output={rw}x{rh} (image/png) | coord_space=0..1000"
                )
                return _FakeToolResult(
                    [_FakeImage(base64.b64encode(raw).decode("ascii"), "image/png"), _FakeText(meta)]
                )
            return await super().call_tool(name, arguments)

    old_umask = os.umask(0o022)
    try:
        # 同时覆盖：新创建目录 + 预先存在的 0755 空目录
        preexisting_empty = tmp_path / "run_m1_preexisting_0755"
        os.mkdir(preexisting_empty, 0o755)
        os.chmod(preexisting_empty, 0o755)
        assert stat.S_IMODE(preexisting_empty.stat().st_mode) == 0o755

        for outdir in (tmp_path / "run_m1_fresh", preexisting_empty):
            clock = _FakeClock()

            def factory(case: Any, env: dict[str, str]) -> Any:
                rec = _FakeSessionRecord(case_id=case.case_id, env=dict(env))
                launched.append(rec)
                return _DistinctContentSession(case, env, rec, active, clock=clock)

            cfg = capture_mod.RunConfig(
                mode="real",
                serial_port="/dev/ttyUSB9",
                capture_index=4,
                truth_path=truth_path,
                split="tuning",
                outdir=outdir,
                cases=list(capture_mod.DEFAULT_MATRIX_CASES),
                probe_s=2.0,
                min_fps=5.0,
                cooldown_s=0.0,
                confirm_page=True,
            )
            manifest = asyncio.run(
                capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
            )
            assert manifest["blind_pack_count"] == 11

            # 1) outdir / raw / logs 目录均不宽于 0700（无 group/other 权限）
            for priv_dir in (outdir, outdir / "raw", outdir / "logs"):
                dmode = stat.S_IMODE(priv_dir.stat().st_mode)
                assert (dmode & ~0o700) == 0, f"{priv_dir} mode {oct(dmode)} wider than 0700"
                assert (dmode & 0o077) == 0, f"{priv_dir} exposes group/other bits: {oct(dmode)}"

            # 2) 私钥/manifest/JSONL/锁文件/全部 raw 原图/全部 logs 日志均不宽于 0600
            raw_files = sorted((outdir / "raw").iterdir())
            log_files = sorted((outdir / "logs").iterdir())
            assert len(raw_files) == 11
            assert len(log_files) == 7
            private_files = [
                outdir / "blind_key.json",
                outdir / "manifest.json",
                outdir / "records.jsonl",
                outdir / capture_mod.LOCK_FILENAME,
                *raw_files,
                *log_files,
            ]
            for pf in private_files:
                fmode = stat.S_IMODE(pf.stat().st_mode)
                assert (fmode & ~0o600) == 0, f"{pf} mode {oct(fmode)} wider than 0600"
                assert (fmode & 0o077) == 0, f"{pf} exposes group/other bits: {oct(fmode)}"

            # 确认 11 张盲图字节确实互异（如果攻击者能读 raw/ 本可 11/11 字节匹配还原）
            blind_hashes = {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (outdir / "blind_pack").iterdir()
                if p.suffix in (".jpg", ".png")
            }
            assert len(blind_hashes) == 11
            assert len(set(blind_hashes.values())) == 11

            # 3) 模拟非所有者攻击者（仅有公开侧读权限，尝试按 group/other 权限遍历 outdir/raw 并匹配字节）
            def _attacker_can_traverse(dir_path: Path) -> bool:
                return bool(stat.S_IMODE(dir_path.stat().st_mode) & 0o011)

            def _attacker_can_read(file_path: Path) -> bool:
                return bool(stat.S_IMODE(file_path.stat().st_mode) & 0o044)

            recovered = 0
            if _attacker_can_traverse(outdir) and _attacker_can_traverse(outdir / "raw"):
                for rf in raw_files:
                    if _attacker_can_read(rf):
                        h = hashlib.sha256(rf.read_bytes()).hexdigest()
                        if h in blind_hashes.values():
                            recovered += 1
            assert recovered == 0, f"Attacker recovered {recovered}/11 blind mappings via raw/ traversal!"
            # 即使攻击者已知 raw 文件名并尝试直读，每个 raw 文件自身亦阻断非所有者读取
            assert all(not _attacker_can_read(rf) for rf in raw_files)
            assert not _attacker_can_traverse(outdir / "logs")
            assert all(not _attacker_can_read(lf) for lf in log_files)
    finally:
        os.umask(old_umask)


def test_round2_m1_real_mock_subprocess_log_permissions_under_umask022(tmp_path: Path) -> None:
    """Round2 Must-Fix 1：真实 ai-peripheral-mcp 子进程在 umask 022 下写出的日志与目录权限同样收紧。"""
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / "real_mock_perms"
    old_umask = os.umask(0o022)
    try:
        cfg = capture_mod.RunConfig(
            mode="mock",
            serial_port=None,
            capture_index=0,
            truth_path=truth_path,
            split="tuning",
            outdir=outdir,
            cases=[capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"]],
            probe_s=0.0,
            cooldown_s=0.0,
            confirm_page=False,
        )
        manifest = asyncio.run(capture_mod.run_matrix(cfg))
        assert manifest["aborted"] is False
        assert manifest["valid_count"] == 1

        for d in (outdir, outdir / "raw", outdir / "logs"):
            dmode = stat.S_IMODE(d.stat().st_mode)
            assert (dmode & ~0o700) == 0, f"{d} mode {oct(dmode)} wider than 0700"

        log_file = outdir / "logs" / "mjpg_q80_444.log"
        assert log_file.exists()
        raw_file = outdir / "raw" / "mjpg_q80_444.jpg"
        assert raw_file.exists()
        for f in (
            log_file,
            raw_file,
            outdir / "blind_key.json",
            outdir / "manifest.json",
            outdir / "records.jsonl",
            outdir / capture_mod.LOCK_FILENAME,
        ):
            fmode = stat.S_IMODE(f.stat().st_mode)
            assert (fmode & ~0o600) == 0, f"{f} mode {oct(fmode)} wider than 0600"
    finally:
        os.umask(old_umask)


def test_round2_m2_three_way_pack_id_public_index_and_per_run_random_blind_ids(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Round2 Must-Fix 2：三方 pack_id + 公开 blind_index 校验 + 每轮独立随机匿名 ID。"""
    t_truth_path, t_key_path, t_key = _build_valid_blind_run(tmp_path, seed=20261208, split="tuning")
    h_truth_path, h_key_path, h_key = _build_valid_blind_run(tmp_path, seed=20261219, split="holdout")
    h_index_path = h_key_path.parent / "blind_pack" / "blind_index.json"
    h_index = json.loads(h_index_path.read_text(encoding="utf-8"))

    # 每轮匿名 ID 带独立随机成分（不再固定 img_0001.. 序列），即使同 blind_seed 也完全不相交
    t_ids = [e["blind_id"] for e in t_key["entries"]]
    h_ids = [e["blind_id"] for e in h_key["entries"]]
    assert "img_0001" not in t_ids and "img_0001" not in h_ids
    assert set(t_ids).isdisjoint(set(h_ids))

    t_truth = json.loads(t_truth_path.read_text(encoding="utf-8"))
    h_truth = json.loads(h_truth_path.read_text(encoding="utf-8"))
    h_trans = _make_transcriptions_from_key(h_key, h_truth, model_name="vlm-alpha")
    h_trans_path = tmp_path / "h_trans.json"
    h_trans_path.write_text(json.dumps(h_trans, ensure_ascii=False), encoding="utf-8")

    # 1) 只改公开 blind_index.json 的 pack_id（私钥与转写保持一致）-> 必须拒绝，不写报告
    tampered_idx = dict(h_index)
    tampered_idx["pack_id"] = "pack_deadbeefcafebabe123456"
    tampered_idx_path = tmp_path / "tampered_public_index.json"
    tampered_idx_path.write_text(json.dumps(tampered_idx, ensure_ascii=False), encoding="utf-8")
    out_tampered_idx = tmp_path / "out_tampered_idx.json"
    rc1 = analyze_mod.main(
        [
            "--transcriptions",
            str(h_trans_path),
            "--blind-key",
            str(h_key_path),
            "--blind-index",
            str(tampered_idx_path),
            "--truth",
            str(h_truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_tampered_idx),
        ]
    )
    err1 = capsys.readouterr().err
    assert rc1 == 2
    assert "pack_id mismatch" in err1 and "blind_index" in err1
    assert not out_tampered_idx.exists()

    # 2) 复制旧轮（tuning）整批转写行、只替换顶层 pack_id 为 holdout 新表头 -> 必须因盲 ID 不在公开索引被拒
    swapped_header_trans = _make_transcriptions_from_key(t_key, t_truth, model_name="vlm-alpha")
    swapped_header_trans["pack_id"] = h_key["pack_id"]
    swapped_path = tmp_path / "swapped_header_trans.json"
    swapped_path.write_text(json.dumps(swapped_header_trans, ensure_ascii=False), encoding="utf-8")
    out_swapped = tmp_path / "out_swapped.json"
    rc2 = analyze_mod.main(
        [
            "--transcriptions",
            str(swapped_path),
            "--blind-key",
            str(h_key_path),
            "--blind-index",
            str(h_index_path),
            "--truth",
            str(h_truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_swapped),
        ]
    )
    err2 = capsys.readouterr().err
    assert rc2 == 2
    assert "Unknown blind_id" in err2 and "blind_index" in err2
    assert not out_swapped.exists()

    # 3) 公开索引中某条块布局与私钥/转写不一致 -> 拒绝
    bad_layout_idx = json.loads(json.dumps(h_index))
    full_item = next(it for it in bad_layout_idx["items"] if len(it["blocks"]) == 2)
    full_item["blocks"] = ["s12"]
    bad_layout_path = tmp_path / "bad_layout_index.json"
    bad_layout_path.write_text(json.dumps(bad_layout_idx, ensure_ascii=False), encoding="utf-8")
    out_bad_layout = tmp_path / "out_bad_layout.json"
    rc3 = analyze_mod.main(
        [
            "--transcriptions",
            str(h_trans_path),
            "--blind-key",
            str(h_key_path),
            "--blind-index",
            str(bad_layout_path),
            "--truth",
            str(h_truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_bad_layout),
        ]
    )
    err3 = capsys.readouterr().err
    assert rc3 == 2
    assert "Block layout mismatch" in err3
    assert not out_bad_layout.exists()

    # 4) 缺失公开索引（显式指定不存在路径，或默认同目录无 blind_pack/blind_index.json）-> 拒绝
    out_missing_idx = tmp_path / "out_missing_idx.json"
    rc4a = analyze_mod.main(
        [
            "--transcriptions",
            str(h_trans_path),
            "--blind-key",
            str(h_key_path),
            "--blind-index",
            str(tmp_path / "nonexistent_blind_index.json"),
            "--truth",
            str(h_truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_missing_idx),
        ]
    )
    err4a = capsys.readouterr().err
    assert rc4a == 2
    assert "blind_index file does not exist" in err4a
    assert not out_missing_idx.exists()

    orphan_key_path = tmp_path / "orphan_dir" / "blind_key.json"
    orphan_key_path.parent.mkdir(parents=True)
    orphan_key_path.write_text(h_key_path.read_text(encoding="utf-8"), encoding="utf-8")
    rc4b = analyze_mod.main(
        [
            "--transcriptions",
            str(h_trans_path),
            "--blind-key",
            str(orphan_key_path),
            "--truth",
            str(h_truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_missing_idx),
        ]
    )
    err4b = capsys.readouterr().err
    assert rc4b == 2
    assert "blind_index file does not exist" in err4b
    assert not out_missing_idx.exists()

    # 5) 同轮三方一致（显式 --blind-index 与默认自动定位均通过）
    out_ok = tmp_path / "out_three_way_ok.json"
    rc5 = analyze_mod.main(
        [
            "--transcriptions",
            str(h_trans_path),
            "--blind-key",
            str(h_key_path),
            "--blind-index",
            str(h_index_path),
            "--truth",
            str(h_truth_path),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out_ok),
        ]
    )
    assert rc5 == 0
    assert out_ok.exists()
    rep = json.loads(out_ok.read_text(encoding="utf-8"))
    assert rep["pack_id"] == h_key["pack_id"] == h_index["pack_id"] == h_trans["pack_id"]


def _write_faulty_mock_mcp_stdio_script(tmp_path: Path, *, name: str) -> Path:
    """生成一个真实运行的 mock MCP stdio 服务子进程脚本，用于复现初始化阻塞与延迟退出。"""
    script = tmp_path / name
    script.write_text(
        '''#!/usr/bin/env python3
import base64
import io
import json
import os
import signal
import sys
import time
from PIL import Image

behavior = os.environ.get("FAKE_MCP_BEHAVIOR", "delay_exit")
pid_file = os.environ["FAKE_MCP_PID_FILE"]
trap_sigterm = os.environ.get("FAKE_MCP_TRAP_SIGTERM", "0") == "1"

with open(pid_file, "a", encoding="utf-8") as fh:
    fh.write(f"{os.getpid()}\\n")
    fh.flush()

if trap_sigterm:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

def make_jpeg():
    img = Image.new("RGB", (1920, 1080), color=(220, 220, 220))
    buf = io.BytesIO()
    sub = 0 if os.environ.get("PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING") == "444" else 2
    q = int(os.environ.get("PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY", "80"))
    img.save(buf, format="JPEG", quality=q, subsampling=sub)
    return base64.b64encode(buf.getvalue()).decode("ascii")

if behavior == "block_init":
    # 永远不响应 initialize，忽略 stdin，保持存活等待被父进程终止回收
    time.sleep(15.0)
    sys.exit(0)

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        proto = (msg.get("params") or {}).get("protocolVersion", "2025-03-26")
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "faulty-mock-mcp", "version": "0.1.0"},
            },
        })
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "device_status",
                        "description": "status",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "screenshot",
                        "description": "shot",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            },
        })
    elif method == "tools/call":
        params = msg.get("params") or {}
        tool = params.get("name")
        if tool == "device_status":
            payload = {
                "mode": "mock",
                "ready": True,
                "capture": {
                    "ready": True,
                    "backend": "mock",
                    "frame_width": 1920,
                    "frame_height": 1080,
                    "detail": "synthetic:1920x1080",
                },
                "transport": {
                    "connected": True,
                    "backend": "mock",
                    "usb_mounted": True,
                    "uptime_ms": 100,
                    "fw_version": "0.1.0",
                    "detail": "mock",
                },
            }
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                    "isError": False,
                },
            })
        elif tool == "screenshot":
            meta = (
                "mode=full_screen | timestamp=2026-12-08T04:00:00+00:00 | "
                "source=1920x1080 | output=1920x1080 (image/jpeg) | coord_space=0..1000"
            )
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "image", "data": make_jpeg(), "mimeType": "image/jpeg"},
                        {"type": "text", "text": meta},
                    ],
                    "isError": False,
                },
            })

# stdin 关闭后故意延迟退出（模拟卡死在退出阶段）
time.sleep(15.0)
''',
        encoding="utf-8",
    )
    os.chmod(script, 0o755)
    return script


def _assert_pid_gone(pid: int) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    proc_path = Path(f"/proc/{pid}")
    assert not proc_path.exists(), f"/proc/{pid} still exists after run_matrix returned"


@pytest.mark.parametrize("trap_sigterm", [False, True])
def test_round2_m3_real_subprocess_delayed_exit_is_terminated_and_reaped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trap_sigterm: bool,
) -> None:
    """Round2 Must-Fix 3：真实 mock stdio 子进程响应后延迟退出（含忽略 SIGTERM 场景）必须被终止并回收，不留存活 PID。"""
    truth_path = _make_truth(tmp_path)
    script = _write_faulty_mock_mcp_stdio_script(tmp_path, name=f"delay_exit_{trap_sigterm}.py")
    pid_file = tmp_path / f"delay_pids_{trap_sigterm}.txt"
    outdir = tmp_path / f"run_delay_exit_{trap_sigterm}"

    monkeypatch.setenv("FAKE_MCP_BEHAVIOR", "delay_exit")
    monkeypatch.setenv("FAKE_MCP_PID_FILE", str(pid_file))
    monkeypatch.setenv("FAKE_MCP_TRAP_SIGTERM", "1" if trap_sigterm else "0")

    cfg = capture_mod.RunConfig(
        mode="mock",
        serial_port=None,
        capture_index=0,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=[
            capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"],
            capture_mod.DEFAULT_CASE_MAP["yuyv_q80_444"],
        ],
        probe_s=0.0,
        init_timeout_s=3.0,
        call_timeout_s=3.0,
        case_timeout_s=5.0,
        exit_timeout_s=0.1,
        cooldown_s=0.0,
        confirm_page=False,
        server_command=Path(sys.executable),
        server_args=(str(script),),
        server_cwd=tmp_path,
    )

    t0 = time.monotonic()
    manifest = asyncio.run(capture_mod.run_matrix(cfg))
    elapsed = time.monotonic() - t0

    pids = [int(x) for x in pid_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(pids) == 1, f"Expected only 1 subprocess launched before abort, got {pids}"
    child_pid = pids[0]

    # 返回瞬间即确认 PID 已终止并回收，不留存活进程
    _assert_pid_gone(child_pid)

    assert manifest["aborted"] is True
    assert len(manifest["records"]) == 1
    # 确认子进程在退出前已正常响应 device_status 与 screenshot，超时发生在退出阶段
    assert [c["tool"] for c in manifest["tool_calls"]] == ["device_status", "screenshot"]
    assert all(c["is_error"] is False for c in manifest["tool_calls"])
    rec0 = manifest["records"][0]
    assert rec0["status"] == "failed_disconnected"
    assert rec0["error_category"] == "rpc_timeout"
    assert "did not exit within exit_timeout_s" in rec0["error"]
    assert rec0["subprocess_pid"] == child_pid
    cleanup = rec0["subprocess_cleanup"]
    assert isinstance(cleanup, dict)
    assert cleanup["pid"] == child_pid
    assert cleanup["graceful_exit"] is False
    assert cleanup["terminated"] is True
    assert cleanup["reaped"] is True
    if trap_sigterm:
        assert cleanup["killed"] is True
    assert manifest["blind_pack_count"] == 0
    # 耗时应接近设定上限而非 2s+ 级
    assert elapsed < 1.5, f"Delayed-exit cleanup took too long: {elapsed:.3f}s"


def test_round2_m3_real_subprocess_blocking_init_is_terminated_and_reaped_promptly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round2 Must-Fix 3：真实 mock stdio 子进程初始化阻塞时，init_timeout_s=0.1/exit_timeout_s=0.1 及时终止回收（非 2.11s）。"""
    truth_path = _make_truth(tmp_path)
    script = _write_faulty_mock_mcp_stdio_script(tmp_path, name="block_init.py")
    pid_file = tmp_path / "block_init_pids.txt"
    outdir = tmp_path / "run_block_init"

    monkeypatch.setenv("FAKE_MCP_BEHAVIOR", "block_init")
    monkeypatch.setenv("FAKE_MCP_PID_FILE", str(pid_file))
    monkeypatch.setenv("FAKE_MCP_TRAP_SIGTERM", "0")

    cfg = capture_mod.RunConfig(
        mode="mock",
        serial_port=None,
        capture_index=0,
        truth_path=truth_path,
        split="tuning",
        outdir=outdir,
        cases=[
            capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"],
            capture_mod.DEFAULT_CASE_MAP["yuyv_q80_444"],
        ],
        probe_s=0.0,
        init_timeout_s=0.1,
        call_timeout_s=1.0,
        case_timeout_s=2.0,
        exit_timeout_s=0.1,
        cooldown_s=0.0,
        confirm_page=False,
        server_command=Path(sys.executable),
        server_args=(str(script),),
        server_cwd=tmp_path,
    )

    t0 = time.monotonic()
    manifest = asyncio.run(capture_mod.run_matrix(cfg))
    elapsed = time.monotonic() - t0

    pids = [int(x) for x in pid_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(pids) == 1
    child_pid = pids[0]

    _assert_pid_gone(child_pid)

    assert manifest["aborted"] is True
    assert len(manifest["records"]) == 1
    assert manifest["tool_calls"] == []
    rec0 = manifest["records"][0]
    assert rec0["status"] == "failed_disconnected"
    assert rec0["error_category"] == "rpc_timeout"
    assert rec0["subprocess_pid"] == child_pid
    assert rec0["subprocess_cleanup"]["reaped"] is True
    assert rec0["subprocess_cleanup"]["graceful_exit"] is False
    assert manifest["blind_pack_count"] == 0
    # 之前因 mcp.client.stdio 硬编码 2s 宽限耗时 2.11s；修复后应远低于 1.0s
    assert elapsed < 1.0, f"Blocking-init timeout took too long: {elapsed:.3f}s"


def test_round2_m4_plan_driven_subset_and_not_planned_reporting(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Round2 Must-Fix 4：子集计划不误判 region 配对、未计划默认对照显式列为 not_planned、计划内缺侧必非零。"""
    # 场景 1：子集 --cases mjpg_q80_420,mjpg_q80_444（4 个有效样本：1 个完整采样对照，0 个 region FOURCC 对照）
    sub2_cases = [
        capture_mod.DEFAULT_CASE_MAP["mjpg_q80_420"],
        capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"],
    ]
    t1, k1_path, k1 = _build_valid_blind_run(
        tmp_path, seed=20261208, split="tuning", cases=sub2_cases, outdir_name="subset_2cases"
    )
    assert len(k1["entries"]) == 4
    truth1 = json.loads(t1.read_text(encoding="utf-8"))
    trans1 = _make_transcriptions_from_key(k1, truth1, model_name="vlm-alpha")
    trans1_path = tmp_path / "trans_sub2.json"
    trans1_path.write_text(json.dumps(trans1, ensure_ascii=False), encoding="utf-8")
    out1 = tmp_path / "report_sub2.json"

    rc1 = analyze_mod.main(
        [
            "--transcriptions",
            str(trans1_path),
            "--blind-key",
            str(k1_path),
            "--truth",
            str(t1),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out1),
        ]
    )
    out1_text = capsys.readouterr().out
    assert rc1 == 0
    rep1 = json.loads(out1.read_text(encoding="utf-8"))
    assert len(rep1["comparisons"]["subsampling_full"]) == 1
    assert rep1["comparisons"]["fourcc_full"] == []
    assert rep1["comparisons"]["quality_full"] == []
    assert rep1["comparisons"]["fourcc_region"] == []
    assert len(rep1["comparisons"]["full_vs_region"]) == 2
    not_planned_1 = rep1["not_planned"]
    assert all(item["status"] == "not_planned" for item in not_planned_1)
    np1_types = {(item["pair_type"], item.get("baseline_case_id"), item.get("candidate_case_id")) for item in not_planned_1}
    assert ("fourcc_region", "mjpg_q80_420_region_s12", "yuyv_q80_444_region_s12") in np1_types
    assert ("fourcc_region", "mjpg_q80_420_region_s10", "yuyv_q80_444_region_s10") in np1_types
    assert ("fourcc_full", "mjpg_q80_444", "yuyv_q80_444") in np1_types
    assert ("fourcc_full", "mjpg_q90_444", "yuyv_q90_444") in np1_types
    assert "NOT_PLANNED" in out1_text

    # 场景 2：6 项子集（默认矩阵除 yuyv_q90_444 外）-> 返回 0 且报告显式标明 Q90 FOURCC 与 YUYV 质量对照为 not_planned
    sub6_cases = [c for c in capture_mod.DEFAULT_MATRIX_CASES if c.case_id != "yuyv_q90_444"]
    t2, k2_path, k2 = _build_valid_blind_run(
        tmp_path, seed=20261209, split="tuning", cases=sub6_cases, outdir_name="subset_6cases"
    )
    truth2 = json.loads(t2.read_text(encoding="utf-8"))
    trans2 = _make_transcriptions_from_key(k2, truth2, model_name="vlm-alpha")
    trans2_path = tmp_path / "trans_sub6.json"
    trans2_path.write_text(json.dumps(trans2, ensure_ascii=False), encoding="utf-8")
    out2 = tmp_path / "report_sub6.json"

    rc2 = analyze_mod.main(
        [
            "--transcriptions",
            str(trans2_path),
            "--blind-key",
            str(k2_path),
            "--truth",
            str(t2),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out2),
        ]
    )
    out2_text = capsys.readouterr().out
    assert rc2 == 0
    rep2 = json.loads(out2.read_text(encoding="utf-8"))
    assert len(rep2["comparisons"]["fourcc_full"]) == 1
    assert len(rep2["comparisons"]["fourcc_region"]) == 2
    not_planned_2 = rep2["not_planned"]
    assert len(not_planned_2) == 2
    assert any(
        it["status"] == "not_planned"
        and it["pair_type"] == "fourcc_full"
        and it["baseline_case_id"] == "mjpg_q90_444"
        and it["candidate_case_id"] == "yuyv_q90_444"
        for it in not_planned_2
    )
    assert any(
        it["status"] == "not_planned"
        and it["pair_type"] == "quality_full"
        and it["case_ids"] == ["yuyv_q80_444", "yuyv_q90_444"]
        for it in not_planned_2
    )
    assert "NOT_PLANNED fourcc_full" in out2_text and "yuyv_q90_444" in out2_text

    # 场景 3：子集计划选了两侧（mjpg_q80_420, mjpg_q80_444）但丢了一侧（mjpg_q80_444）-> 非零
    k1_idx = json.loads((k1_path.parent / "blind_pack" / "blind_index.json").read_text(encoding="utf-8"))
    dropped = next(e for e in k1["entries"] if e["case_id"] == "mjpg_q80_444")
    k1_drop = json.loads(json.dumps(k1))
    k1_drop["entries"] = [e for e in k1_drop["entries"] if e["case_id"] != "mjpg_q80_444"]
    k1_idx_drop = json.loads(json.dumps(k1_idx))
    k1_idx_drop["items"] = [i for i in k1_idx_drop["items"] if i["blind_id"] != dropped["blind_id"]]
    t1_drop = json.loads(json.dumps(trans1))
    t1_drop["transcriptions"] = [t for t in t1_drop["transcriptions"] if t["blind_id"] != dropped["blind_id"]]

    k1_drop_path = tmp_path / "k1_drop.json"
    i1_drop_path = tmp_path / "i1_drop.json"
    t1_drop_path = tmp_path / "t1_drop.json"
    out3 = tmp_path / "report_sub2_drop.json"
    k1_drop_path.write_text(json.dumps(k1_drop, ensure_ascii=False), encoding="utf-8")
    i1_drop_path.write_text(json.dumps(k1_idx_drop, ensure_ascii=False), encoding="utf-8")
    t1_drop_path.write_text(json.dumps(t1_drop, ensure_ascii=False), encoding="utf-8")

    rc3 = analyze_mod.main(
        [
            "--transcriptions",
            str(t1_drop_path),
            "--blind-key",
            str(k1_drop_path),
            "--blind-index",
            str(i1_drop_path),
            "--truth",
            str(t1),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out3),
        ]
    )
    err3 = capsys.readouterr().err
    assert rc3 == 2
    assert "mjpg_q80_444" in err3 and "planned subsampling_full comparison" in err3
    assert not out3.exists()

    # 场景 4：默认完整 7 项矩阵计划内缺 yuyv_q90_444 -> 计划内缺侧 -> 非零
    t4, k4_path, k4 = _build_valid_blind_run(
        tmp_path, seed=20261210, split="tuning", outdir_name="full7_missing_yuyv_q90"
    )
    truth4 = json.loads(t4.read_text(encoding="utf-8"))
    trans4 = _make_transcriptions_from_key(k4, truth4, model_name="vlm-alpha")
    k4_idx = json.loads((k4_path.parent / "blind_pack" / "blind_index.json").read_text(encoding="utf-8"))
    dropped4 = next(e for e in k4["entries"] if e["case_id"] == "yuyv_q90_444")
    k4["entries"] = [e for e in k4["entries"] if e["case_id"] != "yuyv_q90_444"]
    k4_idx["items"] = [i for i in k4_idx["items"] if i["blind_id"] != dropped4["blind_id"]]
    trans4["transcriptions"] = [t for t in trans4["transcriptions"] if t["blind_id"] != dropped4["blind_id"]]

    k4_mod = tmp_path / "k4_drop.json"
    i4_mod = tmp_path / "i4_drop.json"
    t4_mod = tmp_path / "t4_drop.json"
    out4 = tmp_path / "report_full7_drop.json"
    k4_mod.write_text(json.dumps(k4, ensure_ascii=False), encoding="utf-8")
    i4_mod.write_text(json.dumps(k4_idx, ensure_ascii=False), encoding="utf-8")
    t4_mod.write_text(json.dumps(trans4, ensure_ascii=False), encoding="utf-8")

    rc4 = analyze_mod.main(
        [
            "--transcriptions",
            str(t4_mod),
            "--blind-key",
            str(k4_mod),
            "--blind-index",
            str(i4_mod),
            "--truth",
            str(t4),
            "--model-name",
            "vlm-alpha",
            "--out",
            str(out4),
        ]
    )
    err4 = capsys.readouterr().err
    assert rc4 == 2
    assert "yuyv_q90_444" in err4 and "planned fourcc_full comparison" in err4
    assert not out4.exists()


def test_round2_m5_concurrent_outdir_atomic_lock_allows_only_one_run(tmp_path: Path) -> None:
    """Round2 Must-Fix 5：两个并发调用竞争同一空目录时，原子锁保证仅 1 个启动会话、另 1 个拒绝且产物一致。"""
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / "concurrent_empty_dir"
    outdir.mkdir()

    barrier = threading.Barrier(2)
    results: list[tuple[str, Any]] = []
    launched_total: list[str] = []
    list_lock = threading.Lock()

    def _worker(worker_id: int) -> None:
        clock = _FakeClock()

        class _SlowFakeSession(_FakeMcpSession):
            async def initialize(self) -> None:
                with list_lock:
                    launched_total.append(f"w{worker_id}:{self._case.case_id}")
                await asyncio.sleep(0.05)
                await super().initialize()

        active: list[str] = []

        def factory(case: Any, env: dict[str, str]) -> Any:
            rec = _FakeSessionRecord(case_id=case.case_id, env=dict(env))
            return _SlowFakeSession(case, env, rec, active, clock=clock)

        cfg = capture_mod.RunConfig(
            mode="mock",
            serial_port=None,
            capture_index=0,
            truth_path=truth_path,
            split="tuning",
            outdir=outdir,
            cases=[capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"]],
            probe_s=0.0,
            cooldown_s=0.0,
            confirm_page=False,
        )
        barrier.wait()
        try:
            manifest = asyncio.run(
                capture_mod.run_matrix(cfg, session_factory=factory, clock=clock, sleeper=clock.sleep)
            )
            with list_lock:
                results.append(("ok", manifest))
        except capture_mod.ConfigValidationError as exc:
            with list_lock:
                results.append(("rejected", str(exc)))

    threads = [threading.Thread(target=_worker, args=(i,)) for i in (1, 2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10.0)
        assert not th.is_alive()

    ok_results = [r for r in results if r[0] == "ok"]
    rej_results = [r for r in results if r[0] == "rejected"]
    assert len(ok_results) == 1, f"Expected exactly 1 winner, got {results}"
    assert len(rej_results) == 1, f"Expected exactly 1 loser, got {results}"
    assert (
        capture_mod.LOCK_FILENAME in rej_results[0][1]
        or "already claimed" in rej_results[0][1]
        or "already contains existing files" in rej_results[0][1]
    )
    # 仅胜出者启动了 1 次会话，失败者 0 次
    assert len(launched_total) == 1

    # 落盘产物严格一致：JSONL 1 条、manifest 1 条、锁文件 0600
    jsonl_lines = [
        json.loads(line)
        for line in (outdir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest_disk = json.loads((outdir / "manifest.json").read_text(encoding="utf-8"))
    assert len(jsonl_lines) == 1
    assert manifest_disk["records_count"] == 1
    assert len(manifest_disk["records"]) == 1

    lock_file = outdir / capture_mod.LOCK_FILENAME
    assert lock_file.exists()
    lock_mode = stat.S_IMODE(lock_file.stat().st_mode)
    assert (lock_mode & ~0o600) == 0, f"Lock file mode {oct(lock_mode)} wider than 0600"

    # 仅有锁文件的目录再次被复用也必须被拒绝且不启动任何子进程
    lock_only_dir = tmp_path / "lock_only_dir"
    lock_only_dir.mkdir()
    (lock_only_dir / capture_mod.LOCK_FILENAME).write_text('{"pid": 99999}\n', encoding="utf-8")
    factory2, launched2 = _make_fake_factory()
    cfg_lock_only = capture_mod.RunConfig(
        mode="mock",
        serial_port=None,
        capture_index=0,
        truth_path=truth_path,
        split="tuning",
        outdir=lock_only_dir,
        cases=[capture_mod.DEFAULT_CASE_MAP["mjpg_q80_444"]],
        probe_s=0.0,
        cooldown_s=0.0,
        confirm_page=False,
    )
    with pytest.raises(capture_mod.ConfigValidationError, match=r"lock|existing files"):
        asyncio.run(capture_mod.run_matrix(cfg_lock_only, session_factory=factory2))
    assert launched2 == []


def test_round2_m5_concurrent_subprocesses_cli_atomic_lock(tmp_path: Path) -> None:
    """Round2 Must-Fix 5：两个真实并发子进程同时调用 CLI 指向同一目录，仅 1 个退出 0，另 1 个非零退出。"""
    truth_path = _make_truth(tmp_path)
    outdir = tmp_path / "concurrent_cli_dir"
    outdir.mkdir()

    cmd = [
        sys.executable,
        str(CAPTURE_SCRIPT),
        "--mode",
        "mock",
        "--truth",
        str(truth_path),
        "--split",
        "tuning",
        "--outdir",
        str(outdir),
        "--cases",
        "mjpg_q80_444",
        "--probe-s",
        "0",
        "--cooldown-s",
        "0",
    ]
    p1 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p2 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out1, err1 = p1.communicate(timeout=30)
    out2, err2 = p2.communicate(timeout=30)

    rcs = sorted([p1.returncode, p2.returncode])
    assert rcs == [0, 2], f"Expected [0, 2], got {rcs}; err1={err1!r}, err2={err2!r}"
    loser_err = err1 if p1.returncode != 0 else err2
    assert (
        capture_mod.LOCK_FILENAME in loser_err
        or "already claimed" in loser_err
        or "already contains existing files" in loser_err
    )

    jsonl_lines = [
        json.loads(line)
        for line in (outdir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest_disk = json.loads((outdir / "manifest.json").read_text(encoding="utf-8"))
    assert len(jsonl_lines) == 1
    assert manifest_disk["records_count"] == 1
