#!/usr/bin/env python3
"""YUYV / MJPG 与全屏 JPEG 质量/色度采样对照实验矩阵采集驱动（仅测试用）。

安全边界：
- 客户端工具白名单仅允许 `device_status` 与 `screenshot`，代码级拒绝任何 HID 键鼠工具；
- 仅通过逐项独立启停 MCP stdio 子进程驱动 `ai-peripheral-mcp`（环境变量进程级生效）；
- 上一个子进程确认退出后才启动下一项，`--cooldown-s` 仅为退出确认后的附加间隔；
- 真机与 Mock 有效记录严格隔离：Mock 不伪造 FPS/协商字段，且标记 `hardware_eligible=false`。
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import codecs
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import signal
import stat
import sys
import time
from typing import Any, Literal, Protocol

import anyio
from mcp import ClientSession
from mcp.client.stdio import get_default_environment
from mcp.shared.message import SessionMessage
import mcp_types as types
from PIL import Image, JpegImagePlugin

ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = ROOT / "mcp_server"
DEFAULT_SERVER_COMMAND = SERVER_DIR / ".venv" / "bin" / "ai-peripheral-mcp"

EXPECTED_CAPTURE_WIDTH = 1920
EXPECTED_CAPTURE_HEIGHT = 1080
EXPECTED_SOURCE_STR = f"{EXPECTED_CAPTURE_WIDTH}x{EXPECTED_CAPTURE_HEIGHT}"
HID_ABS_COORD_MAX = 32767
NORM_COORD_MAX = 1000

# 按 stage8_pages_gen.py 在 1920×1080 / 100% 缩放页面布局推导的默认无重叠裁剪框（可经 CLI 覆盖）：
# s12（12px 块 20 行）约位于 y=54..416px -> [0, 0, 450, 405] (0..865px, 0..438px)
# s10（10px 块 20 行）约位于 y=451..734px -> [0, 405, 450, 720] (0..865px, 437..778px)
DEFAULT_REGION_12: tuple[int, int, int, int] = (0, 0, 450, 405)
DEFAULT_REGION_10: tuple[int, int, int, int] = (0, 405, 450, 720)

ALLOWED_TOOLS: frozenset[str] = frozenset({"device_status", "screenshot"})
FORBIDDEN_HID_TOOLS: frozenset[str] = frozenset(
    {
        "mouse_move",
        "mouse_click",
        "mouse_drag",
        "mouse_scroll",
        "type_text",
        "key_press",
        "release_all",
    }
)

SUBSAMPLING_TO_PILLOW: dict[str, int] = {"420": 2, "444": 0}
VALID_SPLITS: frozenset[str] = frozenset({"tuning", "holdout"})
VALID_MODES: frozenset[str] = frozenset({"real", "mock"})

FRAME_TIMESTAMP_NOTE = "host_capture_time_not_device_frame_time"


class DisallowedToolError(PermissionError):
    """尝试调用非白名单工具（如任何 HID 工具）时抛出。"""


class ConfigValidationError(ValueError):
    """CLI 参数或真值文件校验失败。"""


@dataclass(frozen=True)
class MatrixCase:
    """单个全屏配置项（对应一个独立的 MCP stdio 子进程生命周期）。"""

    case_id: str
    fourcc: str
    jpeg_quality: int
    jpeg_subsampling: Literal["420", "444"]
    capture_regions: bool = False


DEFAULT_MATRIX_CASES: tuple[MatrixCase, ...] = (
    MatrixCase("mjpg_q80_420", "MJPG", 80, "420", capture_regions=True),
    MatrixCase("mjpg_q80_444", "MJPG", 80, "444", capture_regions=False),
    MatrixCase("mjpg_q95_420", "MJPG", 95, "420", capture_regions=False),
    MatrixCase("mjpg_q85_444", "MJPG", 85, "444", capture_regions=False),
    MatrixCase("mjpg_q90_444", "MJPG", 90, "444", capture_regions=False),
    MatrixCase("yuyv_q80_444", "YUYV", 80, "444", capture_regions=True),
    MatrixCase("yuyv_q90_444", "YUYV", 90, "444", capture_regions=False),
)

DEFAULT_CASE_MAP: dict[str, MatrixCase] = {c.case_id: c for c in DEFAULT_MATRIX_CASES}


class McpSessionProtocol(Protocol):
    """可注入的 MCP 会话协议（供真实 stdio 子进程与无硬件测试桩共用）。"""

    async def initialize(self) -> None: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...

    async def close(self) -> None: ...


SessionFactory = Callable[[MatrixCase, dict[str, str]], McpSessionProtocol]


def _parse_jsonrpc_line(line: str) -> SessionMessage | Exception:
    try:
        message = types.jsonrpc_message_adapter.validate_json(line, by_name=False)
    except ValueError as exc:
        return exc
    return SessionMessage(message)


class StdioMcpSession:
    """单次 MCP stdio 子进程会话封装，显式管控子进程 PID、初始化/退出上限与强制回收。"""

    has_managed_exit_timeout: bool = True

    def __init__(
        self,
        *,
        command: str | Path,
        args: tuple[str, ...] | list[str] = (),
        env: dict[str, str],
        cwd: str | Path,
        exit_timeout_s: float = 10.0,
        terminate_timeout_s: float | None = None,
        kill_reap_timeout_s: float | None = None,
    ) -> None:
        self._command = str(command)
        self._args = [str(a) for a in args]
        self._env = dict(env)
        self._cwd = str(cwd)
        self._exit_timeout_s = float(exit_timeout_s)
        self._terminate_timeout_s = (
            float(terminate_timeout_s)
            if terminate_timeout_s is not None
            else min(0.25, max(0.05, self._exit_timeout_s))
        )
        self._kill_reap_timeout_s = (
            float(kill_reap_timeout_s)
            if kill_reap_timeout_s is not None
            else min(1.0, max(0.2, self._exit_timeout_s))
        )
        self._process: asyncio.subprocess.Process | None = None
        self._pid: int | None = None
        self._session_stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._streams: tuple[Any, Any, Any, Any] | None = None
        self._closed = False
        self.cleanup_info: dict[str, Any] | None = None

    @property
    def pid(self) -> int | None:
        return self._pid

    @property
    def max_close_budget_s(self) -> float:
        return self._exit_timeout_s + self._terminate_timeout_s + self._kill_reap_timeout_s + 0.5

    def _signal_subprocess(self, sig: int) -> bool:
        """仅向本会话派生出的子进程（或其独立进程组）发送信号，严禁波及无关进程。"""
        proc = self._process
        pid = self._pid
        if proc is None or pid is None or pid <= 0 or pid == os.getpid():
            return False
        if proc.returncode is not None:
            return False
        if sys.platform != "win32":
            try:
                pgid = os.getpgid(pid)
            except ProcessLookupError:
                return False
            except OSError:
                pgid = -1
            try:
                if pgid == pid and pgid != os.getpgrp():
                    os.killpg(pgid, sig)
                else:
                    os.kill(pid, sig)
                return True
            except ProcessLookupError:
                return False
            except PermissionError:
                with suppress(ProcessLookupError, OSError):
                    os.kill(pid, sig)
                    return True
                return False
        with suppress(ProcessLookupError, OSError):
            if sig == signal.SIGTERM:
                proc.terminate()
            else:
                proc.kill()
            return True
        return False

    async def initialize(self) -> None:
        merged_env = get_default_environment() | self._env
        spawn_kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": None,
            "env": merged_env,
            "cwd": self._cwd,
        }
        if sys.platform != "win32":
            spawn_kwargs["start_new_session"] = True

        proc = await asyncio.create_subprocess_exec(
            self._command,
            *self._args,
            **spawn_kwargs,
        )
        self._process = proc
        self._pid = proc.pid

        read_stream_writer, read_stream = anyio.create_memory_object_stream[
            SessionMessage | Exception
        ](0)
        write_stream, write_stream_reader = anyio.create_memory_object_stream[SessionMessage](0)
        self._streams = (read_stream_writer, read_stream, write_stream, write_stream_reader)

        async def _stdout_reader() -> None:
            assert proc.stdout is not None
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            buf = ""
            try:
                async with read_stream_writer:
                    while True:
                        chunk = await proc.stdout.read(65536)
                        if not chunk:
                            buf += decoder.decode(b"", final=True)
                            if buf.strip():
                                await read_stream_writer.send(_parse_jsonrpc_line(buf))
                            break
                        buf += decoder.decode(chunk)
                        lines = buf.split("\n")
                        buf = lines.pop()
                        for line in lines:
                            if not line.strip():
                                continue
                            await read_stream_writer.send(_parse_jsonrpc_line(line))
            except (
                asyncio.CancelledError,
                anyio.ClosedResourceError,
                anyio.BrokenResourceError,
            ):
                return
            except Exception:
                return

        async def _stdin_writer() -> None:
            assert proc.stdin is not None
            try:
                async with write_stream_reader:
                    async for session_message in write_stream_reader:
                        payload = (
                            session_message.message.model_dump_json(
                                by_alias=True, exclude_unset=True
                            )
                            + "\n"
                        ).encode("utf-8")
                        proc.stdin.write(payload)
                        await proc.stdin.drain()
            except (
                asyncio.CancelledError,
                anyio.ClosedResourceError,
                anyio.BrokenResourceError,
                BrokenPipeError,
                ConnectionResetError,
                OSError,
            ):
                with suppress(Exception):
                    await read_stream_writer.aclose()

        self._reader_task = asyncio.create_task(_stdout_reader())
        self._writer_task = asyncio.create_task(_stdin_writer())

        stack = AsyncExitStack()
        self._session_stack = stack
        try:
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
            self._session = session
        except BaseException:
            self._closed = True
            await self._shutdown(graceful=False)
            raise

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if self._session is None:
            raise ConnectionError("MCP stdio session is not initialized or already closed")
        return await self._session.call_tool(name, arguments)

    async def _shutdown(self, *, graceful: bool) -> dict[str, Any]:
        t0 = time.monotonic()
        self._session = None

        # 1) 有界关闭内存流、读写协程与 ClientSession
        streams = self._streams
        self._streams = None
        if streams is not None:
            _rsw, rs, ws, _wsr = streams
            with suppress(Exception):
                ws.close()
            with suppress(Exception):
                rs.close()

        for task_attr in ("_writer_task", "_reader_task"):
            task = getattr(self, task_attr)
            setattr(self, task_attr, None)
            if task is not None and not task.done():
                task.cancel()
                with suppress(BaseException):
                    await asyncio.wait_for(task, timeout=0.05)

        stack = self._session_stack
        self._session_stack = None
        if stack is not None:
            with suppress(BaseException):
                await asyncio.wait_for(stack.aclose(), timeout=0.05)

        if streams is not None:
            for stream in streams:
                with suppress(Exception):
                    await stream.aclose()

        # 2) 关闭子进程 stdin，按 graceful/terminate/kill 阶段有界等待并回收子进程
        proc = self._process
        graceful_exit = False
        terminated = False
        killed = False

        if proc is not None:
            if proc.stdin is not None:
                with suppress(Exception):
                    proc.stdin.close()

            if proc.returncode is not None:
                graceful_exit = graceful
            elif graceful:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=self._exit_timeout_s)
                    graceful_exit = True
                except (asyncio.TimeoutError, TimeoutError):
                    graceful_exit = False

            if proc.returncode is None:
                terminated = self._signal_subprocess(signal.SIGTERM)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=self._terminate_timeout_s)
                except (asyncio.TimeoutError, TimeoutError):
                    pass

            if proc.returncode is None:
                killed = self._signal_subprocess(signal.SIGKILL)
                if not killed:
                    with suppress(ProcessLookupError, OSError):
                        proc.kill()
                        killed = True
                try:
                    await asyncio.wait_for(proc.wait(), timeout=self._kill_reap_timeout_s)
                except (asyncio.TimeoutError, TimeoutError):
                    pass

            transport = getattr(proc, "_transport", None)
            if transport is not None:
                with suppress(Exception):
                    transport.close()

        reaped = (proc is None) or (proc.returncode is not None)
        info: dict[str, Any] = {
            "pid": self._pid,
            "exit_code": proc.returncode if proc is not None else None,
            "graceful_exit": graceful_exit,
            "terminated": terminated,
            "killed": killed,
            "reaped": reaped,
            "cleanup_wall_s": round(max(0.0, time.monotonic() - t0), 4),
        }
        self.cleanup_info = info
        return info

    async def force_cleanup(self) -> dict[str, Any]:
        """外部异常或取消后的兜底强制终止与回收（若进程已回收则保留既有 cleanup_info）。"""
        self._closed = True
        if (self._process is None or self._process.returncode is not None) and self.cleanup_info is not None:
            return self.cleanup_info
        return await self._shutdown(graceful=False)

    async def close(self) -> None:
        if self._closed:
            # 初始化被取消时，_shutdown 可能在记录 cleanup_info 前被中断；
            # 即使子进程已回收，也补一次 _shutdown 以留下可审计的清理结果。
            if self.cleanup_info is None or (
                self._process is not None and self._process.returncode is None
            ):
                await self._shutdown(graceful=False)
            return
        self._closed = True
        info = await self._shutdown(graceful=True)
        if not info["graceful_exit"]:
            raise TimeoutError(
                f"MCP subprocess pid={info['pid']} did not exit within "
                f"exit_timeout_s={self._exit_timeout_s:.3f}s; forced cleanup: "
                f"terminated={info['terminated']}, killed={info['killed']}, "
                f"reaped={info['reaped']}, exit_code={info['exit_code']}"
            )


def _is_tool_error(res: Any) -> bool:
    """兼容 MCP SDK v2 (`is_error`) 与 v1 (`isError`)，优先读取 `is_error` 避免触发弃用告警。"""
    if hasattr(res, "is_error"):
        return bool(res.is_error)
    return bool(getattr(res, "isError", False))


class SafeToolClient:
    """代码级工具白名单守卫：仅放行 device_status 与 screenshot，拒绝一切 HID 与未知工具。"""

    def __init__(
        self,
        session: McpSessionProtocol,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._session = session
        self._clock = clock
        self.call_log: list[dict[str, Any]] = []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout_s: float,
    ) -> tuple[Any, float]:
        if name not in ALLOWED_TOOLS:
            raise DisallowedToolError(
                f"Tool {name!r} is blocked by safety whitelist; "
                f"only {sorted(ALLOWED_TOOLS)} are permitted"
            )
        payload = dict(arguments or {})
        t0 = self._clock()
        try:
            res = await asyncio.wait_for(
                self._session.call_tool(name, payload),
                timeout=timeout_s,
            )
        except BaseException as exc:
            dt = max(0.0, self._clock() - t0)
            self.call_log.append(
                {
                    "tool": name,
                    "args": payload,
                    "wall_s": round(dt, 4),
                    "is_error": True,
                    "exception": f"{type(exc).__name__}: {exc}",
                }
            )
            raise
        dt = max(0.0, self._clock() - t0)
        self.call_log.append(
            {
                "tool": name,
                "args": payload,
                "wall_s": round(dt, 4),
                "is_error": _is_tool_error(res),
            }
        )
        return res, dt


def norm_to_hid(x: int, y: int) -> tuple[int, int]:
    """与 ai_peripheral_mcp.protocol.norm_to_hid 完全一致的坐标换算。"""
    cx = min(max(x, 0), NORM_COORD_MAX)
    cy = min(max(y, 0), NORM_COORD_MAX)
    return (
        round((cx / NORM_COORD_MAX) * HID_ABS_COORD_MAX),
        round((cy / NORM_COORD_MAX) * HID_ABS_COORD_MAX),
    )


def region_to_pixel_box(
    region: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """与 ai_peripheral_mcp.protocol.region_to_pixel_box 逐像素一致。"""
    x1, y1, x2, y2 = region
    hx1, hy1 = norm_to_hid(x1, y1)
    hx2, hy2 = norm_to_hid(x2, y2)
    left = 0 if width == 1 else round((hx1 / HID_ABS_COORD_MAX) * (width - 1))
    top = 0 if height == 1 else round((hy1 / HID_ABS_COORD_MAX) * (height - 1))
    right_inc = 0 if width == 1 else round((hx2 / HID_ABS_COORD_MAX) * (width - 1))
    bottom_inc = 0 if height == 1 else round((hy2 / HID_ABS_COORD_MAX) * (height - 1))
    return (left, top, right_inc + 1, bottom_inc + 1)


def parse_region_arg(raw: str, name: str) -> tuple[int, int, int, int]:
    """解析 `x1,y1,x2,y2` 归一化坐标（0..1000，严格整数且 x1<x2、y1<y2）。"""
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ConfigValidationError(
            f"{name} must be 'x1,y1,x2,y2' with 4 integers in 0..1000, got {raw!r}"
        )
    vals: list[int] = []
    for p in parts:
        if not p or not re.fullmatch(r"-?\d+", p):
            raise ConfigValidationError(
                f"{name} must contain base-10 integers, got {raw!r}"
            )
        v = int(p, 10)
        if v < 0 or v > NORM_COORD_MAX:
            raise ConfigValidationError(
                f"{name} coordinates must be in 0..{NORM_COORD_MAX}, got {raw!r}"
            )
        vals.append(v)
    x1, y1, x2, y2 = vals
    if x1 >= x2 or y1 >= y2:
        raise ConfigValidationError(
            f"{name} must satisfy x1 < x2 and y1 < y2, got {raw!r}"
        )
    return (x1, y1, x2, y2)


def validate_positive_finite(value: float, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigValidationError(f"{name} must be a finite number, got {value!r}")
    if allow_zero:
        if value < 0.0:
            raise ConfigValidationError(f"{name} must be >= 0, got {value!r}")
    else:
        if value <= 0.0:
            raise ConfigValidationError(f"{name} must be > 0, got {value!r}")
    return float(value)


def load_truth_file(truth_path: Path) -> tuple[dict[str, Any], str]:
    """读取并校验 text_ground_truth.json，返回 (parsed_dict, file_sha256)。"""
    if not truth_path.exists() or not truth_path.is_file():
        raise ConfigValidationError(f"Truth file does not exist: {truth_path}")
    raw_bytes = truth_path.read_bytes()
    truth_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ConfigValidationError(f"Invalid JSON in truth file {truth_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigValidationError("Truth JSON root must be an object")
    seed = data.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ConfigValidationError(f"Truth JSON missing integer 'seed', got {seed!r}")
    for blk in ("s12", "s10"):
        lines = data.get(blk)
        if (
            not isinstance(lines, list)
            or len(lines) != 20
            or not all(isinstance(x, str) for x in lines)
        ):
            raise ConfigValidationError(
                f"Truth JSON block {blk!r} must be a list of 20 strings"
            )
    return data, truth_sha256


def resolve_serial_port(
    mode: str,
    cli_serial_port: str | None,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """real 模式解析串口：优先 --serial-port，其次 PERIPHERAL_SERIAL_PORT，严禁硬编码默认串口。"""
    if mode != "real":
        return None
    env = os.environ if environ is None else environ
    candidate = (cli_serial_port or "").strip()
    if not candidate:
        candidate = str(env.get("PERIPHERAL_SERIAL_PORT", "")).strip()
    if not candidate:
        raise ConfigValidationError(
            "real mode requires --serial-port or environment variable PERIPHERAL_SERIAL_PORT "
            "(no hardcoded serial port default)"
        )
    return candidate


def select_cases(cases_arg: str | None) -> list[MatrixCase]:
    """根据 --cases 过滤矩阵配置（保留默认顺序或按指定顺序）。"""
    if not cases_arg or not cases_arg.strip():
        return list(DEFAULT_MATRIX_CASES)
    requested = [item.strip() for item in cases_arg.split(",") if item.strip()]
    if not requested:
        raise ConfigValidationError("--cases must specify at least one valid case_id")
    seen: set[str] = set()
    selected: list[MatrixCase] = []
    for cid in requested:
        if cid not in DEFAULT_CASE_MAP:
            raise ConfigValidationError(
                f"Unknown case_id {cid!r}; valid cases: {list(DEFAULT_CASE_MAP.keys())}"
            )
        if cid in seen:
            raise ConfigValidationError(f"Duplicate case_id in --cases: {cid!r}")
        seen.add(cid)
        selected.append(DEFAULT_CASE_MAP[cid])
    return selected


def build_case_env(
    *,
    mode: str,
    serial_port: str | None,
    capture_index: int,
    case: MatrixCase,
    log_file: Path,
    mock_image: Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """为单个配置子进程构建独立环境变量。"""
    env = dict(os.environ if base_env is None else base_env)
    env["PERIPHERAL_MODE"] = mode
    if mode == "real":
        assert serial_port is not None
        env["PERIPHERAL_SERIAL_PORT"] = serial_port
    else:
        env.pop("PERIPHERAL_SERIAL_PORT", None)
        if mock_image is not None:
            env["PERIPHERAL_MOCK_IMAGE"] = str(mock_image)
    env["PERIPHERAL_CAPTURE_INDEX"] = str(capture_index)
    env["PERIPHERAL_CAPTURE_FOURCC"] = case.fourcc
    env["PERIPHERAL_CAPTURE_WIDTH"] = str(EXPECTED_CAPTURE_WIDTH)
    env["PERIPHERAL_CAPTURE_HEIGHT"] = str(EXPECTED_CAPTURE_HEIGHT)
    env["PERIPHERAL_FULL_SCREENSHOT_WIDTH"] = str(EXPECTED_CAPTURE_WIDTH)
    env["PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY"] = str(case.jpeg_quality)
    env["PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"] = case.jpeg_subsampling
    env["PERIPHERAL_LOG_FILE"] = str(log_file)
    return env


def _extract_texts(res: Any) -> list[str]:
    texts: list[str] = []
    for item in getattr(res, "content", None) or []:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            texts.append(text)
    return texts


def _extract_image(res: Any) -> tuple[bytes | None, str | None]:
    for item in getattr(res, "content", None) or []:
        data = getattr(item, "data", None)
        if data:
            mime = getattr(item, "mime_type", None) or getattr(item, "mimeType", None)
            return base64.b64decode(data), str(mime) if mime else None
    return None, None


def parse_capture_detail(detail: str) -> dict[str, Any]:
    """解析 device_status.capture.detail 中的 FOURCC 读回、grabs 计数、分辨率与协商告警。"""
    text = detail or ""
    fourcc_match = re.search(r"\bfourcc_readback=([A-Za-z0-9_]+)", text)
    fourcc_rb: str | None = None
    if fourcc_match:
        val = fourcc_match.group(1)
        fourcc_rb = None if val.lower() == "unknown" else val

    grabs_match = re.search(r"\bgrabs=(-?\d+)", text)
    grabs: int | None = int(grabs_match.group(1)) if grabs_match else None

    res_match = re.search(r"\bresolution=(\d+)x(\d+)", text)
    res_tuple: tuple[int, int] | None = (
        (int(res_match.group(1)), int(res_match.group(2))) if res_match else None
    )

    warnings: list[str] = []
    for m in re.finditer(r"negotiation_(?:mismatch|error)\([^)]*\)", text):
        warnings.append(m.group(0))
    if not warnings:
        for kw in ("negotiation_mismatch", "negotiation_error"):
            if kw in text:
                warnings.append(kw)

    return {
        "fourcc_readback": fourcc_rb,
        "grabs": grabs,
        "resolution": res_tuple,
        "negotiation_warnings": warnings,
    }


def parse_screenshot_meta(meta_text: str) -> dict[str, str | None]:
    """解析 screenshot 返回的文本元数据（timestamp 为主机取帧时间，非设备帧时间）。"""
    text = meta_text or ""
    ts_m = re.search(r"\btimestamp=([^\s|]+)", text)
    src_m = re.search(r"\bsource=(\d+x\d+)", text)
    out_m = re.search(r"\boutput=(\d+x\d+)", text)
    return {
        "frame_timestamp_iso": ts_m.group(1) if ts_m else None,
        "source": src_m.group(1) if src_m else None,
        "output": out_m.group(1) if out_m else None,
    }


def inspect_saved_image(path: Path) -> dict[str, Any]:
    """直接从落盘原始字节读取图片格式、真实尺寸与 JPEG 色度采样头（convert 之前）。"""
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as opened:
        fmt = (opened.format or "").upper()
        width, height = opened.size
        actual_sampling: int | None = None
        if fmt == "JPEG":
            actual_sampling = int(JpegImagePlugin.get_sampling(opened))
    return {
        "image_bytes": len(raw),
        "sha256": sha,
        "actual_format": fmt,
        "width": int(width),
        "height": int(height),
        "actual_jpeg_sampling": actual_sampling,
    }


def classify_screenshot_error(raw_error: str) -> tuple[str, str, bool]:
    """按证据文本区分 screenshot / device_status 故障根因。

    返回 `(status, error_category, should_abort_subsequent)`。
    明确的超时、节点消失、断开线索优先于外层 `no live frame` 包装，保留原始错误文本。
    """
    low = (raw_error or "").lower()
    if (
        "timeout" in low
        or "timed out" in low
        or "stalled" in low
    ):
        return ("failed_disconnected", "rpc_timeout", True)
    if (
        "disconnected" in low
        or "broken pipe" in low
        or "device closed" in low
        or "not opened" in low
        or "failed to open" in low
        or "no such" in low
        or "grab thread stopped" in low
        or "enodev" in low
        or "eof" in low
        or "connection" in low
        or "not started" in low
    ):
        return ("failed_disconnected", "subprocess_disconnected", True)
    if "negotiation_mismatch" in low or "negotiation_error" in low:
        return ("degraded_mismatch", "negotiation_degraded", False)
    if (
        "no live frame" in low
        or "capture stream is unhealthy" in low
        or "grab() returned false" in low
    ):
        return ("failed_no_live_frame", "no_live_frame", False)
    return ("failed_tool_error", "tool_error", False)


def _is_disconnect_detail(detail: str) -> bool:
    low = (detail or "").lower()
    return any(
        token in low
        for token in (
            "device closed",
            "grab thread stopped",
            "stalled",
            "timeout",
            "timed out",
            "start failed",
            "failed to open",
            "no such",
            "enodev",
            "disconnected",
            "not started",
            "closed",
        )
    )


@dataclass(frozen=True)
class DeviceHealthResult:
    """`device_status` 整体健康判定结果（统一覆盖顶层 ready、capture 与 transport）。"""

    healthy: bool
    status: str
    error_category: str | None
    should_abort: bool
    error: str | None
    fault_sides: dict[str, Any]


def _evaluate_device_health(
    ds_data: dict[str, Any],
    *,
    mode: str,
    phase: str,
) -> DeviceHealthResult:
    """统一校验 device_status 整体健康：顶层 ready、capture.ready、transport.connected 与 usb_mounted。"""
    overall_ready = ds_data.get("ready")
    overall_ok = overall_ready is True

    cap = ds_data.get("capture") if isinstance(ds_data.get("capture"), dict) else None
    cap_ready = (cap is not None) and (cap.get("ready") is True)
    cap_detail = str(cap.get("detail") or "") if cap is not None else "missing capture section"

    tx = ds_data.get("transport") if isinstance(ds_data.get("transport"), dict) else None
    tx_connected = (tx is not None) and (tx.get("connected") is True)
    tx_usb_mounted = (tx is not None) and (tx.get("usb_mounted") is True)
    tx_detail = str(tx.get("detail") or "") if tx is not None else "missing transport section"

    if overall_ok and cap_ready and tx_connected and tx_usb_mounted:
        return DeviceHealthResult(
            healthy=True,
            status="ok",
            error_category=None,
            should_abort=False,
            error=None,
            fault_sides={},
        )

    fault_sides: dict[str, Any] = {}
    reasons: list[str] = []
    if not overall_ok:
        fault_sides["ready"] = overall_ready
        reasons.append(f"ready={overall_ready!r}")
    if not cap_ready:
        fault_sides["capture"] = {
            "ready": cap.get("ready") if cap is not None else None,
            "detail": cap_detail,
        }
        reasons.append(
            f"capture.ready={fault_sides['capture']['ready']!r} (detail={cap_detail!r})"
        )
    if tx is None:
        fault_sides["transport"] = {"missing": True, "detail": tx_detail}
        reasons.append("transport section missing")
    elif not (tx_connected and tx_usb_mounted):
        fault_sides["transport"] = {
            "connected": tx.get("connected"),
            "usb_mounted": tx.get("usb_mounted"),
            "detail": tx_detail,
        }
        tx_parts: list[str] = []
        if not tx_connected:
            tx_parts.append(f"connected={tx.get('connected')!r}")
        if not tx_usb_mounted:
            tx_parts.append(f"usb_mounted={tx.get('usb_mounted')!r}")
        if tx_detail:
            tx_parts.append(f"detail={tx_detail!r}")
        reasons.append(f"transport unhealthy ({', '.join(tx_parts)})")

    error_msg = f"device_status unhealthy at {phase}: " + "; ".join(reasons)

    if mode != "real":
        return DeviceHealthResult(
            healthy=False,
            status="failed_disconnected",
            error_category="subprocess_disconnected",
            should_abort=True,
            error=error_msg,
            fault_sides=fault_sides,
        )

    if tx is None or not tx_connected or not tx_usb_mounted:
        return DeviceHealthResult(
            healthy=False,
            status="failed_disconnected",
            error_category="transport_disconnected",
            should_abort=True,
            error=error_msg,
            fault_sides=fault_sides,
        )

    if not cap_ready:
        cap_low = cap_detail.lower()
        if "timeout" in cap_low or "timed out" in cap_low or "stalled" in cap_low:
            return DeviceHealthResult(
                healthy=False,
                status="failed_disconnected",
                error_category="rpc_timeout",
                should_abort=True,
                error=error_msg,
                fault_sides=fault_sides,
            )
        if _is_disconnect_detail(cap_detail):
            return DeviceHealthResult(
                healthy=False,
                status="failed_disconnected",
                error_category="subprocess_disconnected",
                should_abort=True,
                error=error_msg,
                fault_sides=fault_sides,
            )
        return DeviceHealthResult(
            healthy=False,
            status="failed_no_live_frame",
            error_category="no_live_frame",
            should_abort=False,
            error=error_msg,
            fault_sides=fault_sides,
        )

    return DeviceHealthResult(
        healthy=False,
        status="failed_disconnected",
        error_category="device_unhealthy",
        should_abort=True,
        error=error_msg,
        fault_sides=fault_sides,
    )


def _is_disconnect_exception(exc: BaseException) -> tuple[bool, str]:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return (True, "rpc_timeout")
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if isinstance(exc, (ConnectionError, BrokenPipeError, EOFError, OSError)):
        return (True, "subprocess_disconnected")
    if any(
        tok in name or tok in msg
        for tok in ("closedresource", "brokenresource", "endofstream", "timeout", "disconnected", "eof")
    ):
        return (True, "rpc_timeout" if "timeout" in name or "timeout" in msg else "subprocess_disconnected")
    return (True, "subprocess_disconnected")


def _parse_device_status_response(res: Any) -> tuple[dict[str, Any] | None, str | None]:
    texts = _extract_texts(res)
    joined = " | ".join(texts)
    if _is_tool_error(res):
        return (None, joined or "device_status returned isError=True")
    if not texts:
        return (None, "device_status returned empty content")
    try:
        parsed = json.loads(texts[0])
    except Exception as exc:
        return (None, f"device_status returned non-JSON payload: {exc} ({texts[0][:200]!r})")
    if not isinstance(parsed, dict) or not isinstance(parsed.get("capture"), dict):
        return (None, f"device_status payload missing 'capture' dict: {parsed!r}")
    return (parsed, None)


def _base_record(
    *,
    case: MatrixCase,
    record_case_id: str,
    sample_kind: Literal["full", "region"],
    blocks: list[str],
    region: list[int] | None,
    mode: str,
    seed: int,
    split: str,
    truth_sha256: str,
    page_confirm: dict[str, Any],
    log_relpath: str,
) -> dict[str, Any]:
    is_real = mode == "real"
    return {
        "case_id": record_case_id,
        "parent_case_id": case.case_id,
        "sample_kind": sample_kind,
        "blocks": list(blocks),
        "mode": mode,
        "hardware_eligible": False,
        "seed": seed,
        "split": split,
        "fourcc_config": case.fourcc,
        "fourcc_readback": None,
        "negotiation_applicable": is_real,
        "negotiation_warnings": [],
        "negotiation_ok": None if not is_real else False,
        "negotiation_status": "not_applicable" if not is_real else "pending",
        "jpeg_quality": case.jpeg_quality if sample_kind == "full" else None,
        "jpeg_subsampling": case.jpeg_subsampling if sample_kind == "full" else None,
        "source": None,
        "output": None,
        "width": None,
        "height": None,
        "mime_type": None,
        "actual_jpeg_sampling": None,
        "image_bytes": None,
        "call_wall_s": None,
        "frame_timestamp_iso": None,
        "frame_timestamp_note": FRAME_TIMESTAMP_NOTE,
        "sha256": None,
        "fps_applicable": is_real,
        "fps_status": "not_applicable" if not is_real else "pending",
        "grab_count_start": None,
        "grab_count_end": None,
        "probe_s": None,
        "measured_grab_fps": None,
        "device_status_wall_s": None,
        "device_status_end_wall_s": None,
        "status": "pending",
        "error_category": None,
        "error": None,
        "health_faults": None,
        "region": region,
        "page_confirm": page_confirm,
        "truth_sha256": truth_sha256,
        "image_relpath": None,
        "log_relpath": log_relpath,
        "subprocess_pid": None,
        "subprocess_cleanup": None,
    }


def _evaluate_real_negotiation(
    case: MatrixCase,
    ds_payload: dict[str, Any],
) -> tuple[bool, str | None, list[str], tuple[int, int] | None, list[str]]:
    cap = ds_payload.get("capture") or {}
    detail = str(cap.get("detail") or "")
    parsed = parse_capture_detail(detail)
    fourcc_rb = parsed["fourcc_readback"]
    warnings = list(parsed["negotiation_warnings"])
    fw = cap.get("frame_width")
    fh = cap.get("frame_height")
    res_tuple: tuple[int, int] | None = None
    if isinstance(fw, int) and isinstance(fh, int) and fw > 0 and fh > 0:
        res_tuple = (fw, fh)
    elif parsed["resolution"] is not None:
        res_tuple = parsed["resolution"]

    reasons: list[str] = []
    if warnings:
        reasons.append(f"warnings={'; '.join(warnings)}")
    if fourcc_rb != case.fourcc:
        reasons.append(f"fourcc_config={case.fourcc} != fourcc_readback={fourcc_rb}")
    if res_tuple != (EXPECTED_CAPTURE_WIDTH, EXPECTED_CAPTURE_HEIGHT):
        reasons.append(
            f"resolution readback={res_tuple} != expected={(EXPECTED_CAPTURE_WIDTH, EXPECTED_CAPTURE_HEIGHT)}"
        )
    ok = len(reasons) == 0
    return (ok, fourcc_rb, warnings, res_tuple, reasons)


LOCK_FILENAME = ".yuyv_matrix_capture.lock"

EXISTING_ARTIFACT_NAMES: frozenset[str] = frozenset(
    {"records.jsonl", "manifest.json", "blind_key.json", "blind_pack", "raw", "logs", LOCK_FILENAME}
)


def _tighten_private_dir(path: Path) -> None:
    """将私有目录权限收紧至不宽于 0700（尊重更严格 umask，移除所有 group/other 位）。"""
    st_mode = stat.S_IMODE(path.stat().st_mode)
    if st_mode & ~0o700:
        os.chmod(path, st_mode & 0o700)


def _ensure_private_dir(path: Path) -> None:
    """以 0700 创建私有目录并收紧已有空目录权限（不修改上级公共父目录权限）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        if not path.is_dir():
            raise ConfigValidationError(f"Path exists and is not a directory: {path}")
    _tighten_private_dir(path)


def _tighten_private_file(path: Path) -> None:
    """将私有文件权限收紧至不宽于 0600。"""
    if path.exists() and path.is_file():
        st_mode = stat.S_IMODE(path.stat().st_mode)
        if st_mode & ~0o600:
            os.chmod(path, st_mode & 0o600)


def _create_private_file_if_missing(path: Path) -> None:
    """以 0600 预创建私有文件（如供子进程追加的日志文件），避免默认 0644 窗口。"""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        st_mode = stat.S_IMODE(os.fstat(fd).st_mode)
        if st_mode & ~0o600:
            os.fchmod(fd, st_mode & 0o600)
    finally:
        os.close(fd)


def _write_private_bytes(path: Path, data: bytes) -> None:
    """按仅所有者可读写（0600，尊重 umask 且不得更宽）写入私有二进制文件（如 raw 原图）。"""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        st_mode = stat.S_IMODE(os.fstat(fd).st_mode)
        if st_mode & ~0o600:
            os.fchmod(fd, st_mode & 0o600)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(data)
            fh.flush()
    finally:
        if fd >= 0:
            os.close(fd)


def _validate_fresh_outdir(
    outdir: Path,
    *,
    ignore_names: frozenset[str] = frozenset(),
) -> None:
    """启动子进程前拒绝已有实验产物、锁文件或非空的输出目录，防止丢弃旧记录或混入旧图片。"""
    if not outdir.exists():
        return
    if not outdir.is_dir():
        raise ConfigValidationError(f"--outdir exists and is not a directory: {outdir}")
    existing = sorted(p.name for p in outdir.iterdir() if p.name not in ignore_names)
    if existing:
        artifacts = [name for name in existing if name in EXISTING_ARTIFACT_NAMES]
        shown = artifacts if artifacts else existing[:5]
        raise ConfigValidationError(
            f"Output directory {outdir} already contains existing files/artifacts "
            f"({', '.join(shown)}); refusing to overwrite or mix runs. "
            "Specify a new empty --outdir."
        )


def _acquire_outdir_ownership(outdir: Path) -> Path:
    """启动任何子进程前原子取得输出目录独占所有权（0700 目录 + O_CREAT|O_EXCL 0600 锁文件）。"""
    _validate_fresh_outdir(outdir)
    _ensure_private_dir(outdir)

    lock_path = outdir / LOCK_FILENAME
    try:
        fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise ConfigValidationError(
            f"Output directory {outdir} is already claimed by another run "
            f"(lock file {LOCK_FILENAME} exists); refusing concurrent or duplicate run."
        ) from exc

    try:
        st_mode = stat.S_IMODE(os.fstat(fd).st_mode)
        if st_mode & ~0o600:
            os.fchmod(fd, st_mode & 0o600)
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "acquired_at_iso": datetime.now(timezone.utc).isoformat(),
            },
            ensure_ascii=False,
        )
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            fh.write(payload + "\n")
            fh.flush()
    finally:
        if fd >= 0:
            os.close(fd)

    # 持锁后再核验一次目录（仅允许本轮锁文件存在），彻底消除空目录检查与建锁之间的竞态窗口
    try:
        _validate_fresh_outdir(outdir, ignore_names=frozenset({LOCK_FILENAME}))
    except ConfigValidationError:
        with suppress(OSError):
            lock_path.unlink()
        raise

    return lock_path


def _write_private_text(path: Path, content: str) -> None:
    """按仅所有者可读写（0600，尊重 umask 且不得更宽）写入私有文件。"""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        st_mode = stat.S_IMODE(os.fstat(fd).st_mode)
        if st_mode & ~0o600:
            os.fchmod(fd, st_mode & 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            fh.write(content)
            fh.flush()
    finally:
        if fd >= 0:
            os.close(fd)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        st_mode = stat.S_IMODE(os.fstat(fd).st_mode)
        if st_mode & ~0o600:
            os.fchmod(fd, st_mode & 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fd = -1
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
    finally:
        if fd >= 0:
            os.close(fd)


def _generate_pack_id(seed: int | None = None) -> str:
    """生成无配置含义的唯一盲包标识（96 位加密随机十六进制）。"""
    forbidden: list[str] = ["420", "444"]
    if seed is not None:
        seed_str = str(seed)
        if len(seed_str) >= 4:
            forbidden.append(seed_str)
    while True:
        tok = secrets.token_hex(12)
        if any(bad in tok for bad in forbidden):
            continue
        return f"pack_{tok}"


def _generate_blind_id(
    used_ids: set[str],
    *,
    forbidden_substrings: tuple[str, ...] = ("420", "444"),
) -> str:
    """生成每轮独立随机的匿名样本 ID（不再固定 img_0001 序列），防跨轮复制转写行只换表头。"""
    while True:
        tok = secrets.token_hex(6)
        if any(bad and bad in tok for bad in forbidden_substrings):
            continue
        bid = f"img_{tok}"
        if bid not in used_ids:
            used_ids.add(bid)
            return bid


def build_planned_comparisons(
    cases: list[MatrixCase],
    *,
    region_12: tuple[int, int, int, int],
    region_10: tuple[int, int, int, int],
) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    """根据本轮计划的矩阵配置推导计划样本清单与全部受控对照计划。"""
    planned_samples: list[str] = []
    full_specs: list[dict[str, Any]] = []
    region_specs: list[dict[str, Any]] = []

    for c in cases:
        planned_samples.append(c.case_id)
        full_specs.append(
            {
                "case_id": c.case_id,
                "fourcc": c.fourcc,
                "jpeg_quality": c.jpeg_quality,
                "jpeg_subsampling": c.jpeg_subsampling,
                "mime_type": "image/jpeg",
            }
        )
        if c.capture_regions:
            for blk, box in (("s12", region_12), ("s10", region_10)):
                rcid = f"{c.case_id}_region_{blk}"
                planned_samples.append(rcid)
                region_specs.append(
                    {
                        "case_id": rcid,
                        "fourcc": c.fourcc,
                        "block": blk,
                        "region": list(box),
                        "mime_type": "image/png",
                        "jpeg_quality": None,
                        "jpeg_subsampling": None,
                    }
                )

    fourcc_full_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for sp in full_specs:
        fourcc_full_groups[(sp["jpeg_quality"], sp["jpeg_subsampling"], sp["mime_type"])].append(sp)
    planned_fourcc_full: list[dict[str, Any]] = []
    for (q, sub, mime), group in sorted(fourcc_full_groups.items()):
        by_fcc = {sp["fourcc"]: sp for sp in group}
        if len(by_fcc) >= 2:
            ordered_fccs = sorted(by_fcc.keys())
            base_fcc = "MJPG" if "MJPG" in by_fcc else ordered_fccs[0]
            for other_fcc in ordered_fccs:
                if other_fcc == base_fcc:
                    continue
                planned_fourcc_full.append(
                    {
                        "control": {
                            "jpeg_quality": q,
                            "jpeg_subsampling": sub,
                            "mime_type": mime,
                        },
                        "baseline_case_id": by_fcc[base_fcc]["case_id"],
                        "candidate_case_id": by_fcc[other_fcc]["case_id"],
                    }
                )

    sub_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for sp in full_specs:
        sub_groups[(sp["fourcc"], sp["jpeg_quality"], sp["mime_type"])].append(sp)
    planned_subsampling_full: list[dict[str, Any]] = []
    for (fcc, q, mime), group in sorted(sub_groups.items()):
        by_sub = {sp["jpeg_subsampling"]: sp for sp in group}
        if "420" in by_sub and "444" in by_sub:
            planned_subsampling_full.append(
                {
                    "control": {"fourcc": fcc, "jpeg_quality": q, "mime_type": mime},
                    "baseline_case_id": by_sub["420"]["case_id"],
                    "candidate_case_id": by_sub["444"]["case_id"],
                }
            )

    qual_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for sp in full_specs:
        qual_groups[(sp["fourcc"], sp["jpeg_subsampling"], sp["mime_type"])].append(sp)
    planned_quality_full: list[dict[str, Any]] = []
    for (fcc, sub, mime), group in sorted(qual_groups.items()):
        if len(group) >= 2:
            ordered = sorted(group, key=lambda x: x["jpeg_quality"])
            planned_quality_full.append(
                {
                    "control": {"fourcc": fcc, "jpeg_subsampling": sub, "mime_type": mime},
                    "case_ids": [sp["case_id"] for sp in ordered],
                }
            )

    reg_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for sp in region_specs:
        key = (sp["block"], tuple(sp["region"]), sp["mime_type"], sp["jpeg_quality"], sp["jpeg_subsampling"])
        reg_groups[key].append(sp)
    planned_fourcc_region: list[dict[str, Any]] = []
    for (blk, box, mime, q, sub), group in sorted(reg_groups.items()):
        by_fcc = {sp["fourcc"]: sp for sp in group}
        if len(by_fcc) >= 2:
            ordered_fccs = sorted(by_fcc.keys())
            base_fcc = "MJPG" if "MJPG" in by_fcc else ordered_fccs[0]
            for other_fcc in ordered_fccs:
                if other_fcc == base_fcc:
                    continue
                planned_fourcc_region.append(
                    {
                        "control": {
                            "block": blk,
                            "region": list(box),
                            "mime_type": mime,
                            "jpeg_quality": q,
                            "jpeg_subsampling": sub,
                        },
                        "baseline_case_id": by_fcc[base_fcc]["case_id"],
                        "candidate_case_id": by_fcc[other_fcc]["case_id"],
                    }
                )

    return planned_samples, {
        "fourcc_full": planned_fourcc_full,
        "subsampling_full": planned_subsampling_full,
        "quality_full": planned_quality_full,
        "fourcc_region": planned_fourcc_region,
    }


def _build_blind_pack(
    *,
    outdir: Path,
    records: list[dict[str, Any]],
    pack_id: str,
    blind_seed: int | None,
    mode: str,
    split: str,
    seed: int,
    truth_path: Path,
    truth_sha256: str,
    planned_samples: list[str],
    planned_comparisons: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """只将 status=='ok' 的有效样本独立随机洗牌打包进 blind_pack/，公开索引不含任何种子与配置。"""
    blind_dir = outdir / "blind_pack"
    blind_dir.mkdir(parents=True, exist_ok=True)

    valid_records = [r for r in records if r.get("status") == "ok" and r.get("image_relpath")]
    shuffled = list(valid_records)
    resolved_blind_seed = blind_seed if blind_seed is not None else secrets.randbits(128)
    blind_seed_source = "explicit" if blind_seed is not None else "random"
    rng = random.Random(resolved_blind_seed)
    rng.shuffle(shuffled)

    index_items: list[dict[str, Any]] = []
    key_entries: list[dict[str, Any]] = []
    hardware_eligible = mode == "real"
    used_blind_ids: set[str] = set()
    seed_str = str(seed)
    forbidden_id_tokens: tuple[str, ...] = (
        ("420", "444", seed_str) if len(seed_str) >= 4 else ("420", "444")
    )

    for rec in shuffled:
        blind_id = _generate_blind_id(used_blind_ids, forbidden_substrings=forbidden_id_tokens)
        mime = rec.get("mime_type")
        ext = ".png" if mime == "image/png" else ".jpg"
        filename = f"{blind_id}{ext}"
        src_path = outdir / str(rec["image_relpath"])
        dst_path = blind_dir / filename
        dst_path.write_bytes(src_path.read_bytes())

        index_items.append(
            {
                "blind_id": blind_id,
                "file": filename,
                "blocks": list(rec["blocks"]),
                "width": rec["width"],
                "height": rec["height"],
            }
        )
        key_entries.append(
            {
                "blind_id": blind_id,
                "file": filename,
                "case_id": rec["case_id"],
                "parent_case_id": rec["parent_case_id"],
                "sample_kind": rec["sample_kind"],
                "blocks": list(rec["blocks"]),
                "mode": rec["mode"],
                "hardware_eligible": bool(rec["hardware_eligible"]),
                "split": rec["split"],
                "seed": rec["seed"],
                "truth_path": str(truth_path.resolve()),
                "truth_sha256": truth_sha256,
                "fourcc_config": rec["fourcc_config"],
                "fourcc_readback": rec["fourcc_readback"],
                "negotiation_applicable": rec["negotiation_applicable"],
                "negotiation_ok": rec["negotiation_ok"],
                "negotiation_warnings": list(rec["negotiation_warnings"]),
                "fps_applicable": rec["fps_applicable"],
                "jpeg_quality": rec["jpeg_quality"],
                "jpeg_subsampling": rec["jpeg_subsampling"],
                "actual_jpeg_sampling": rec["actual_jpeg_sampling"],
                "mime_type": rec["mime_type"],
                "source": rec["source"],
                "output": rec["output"],
                "width": rec["width"],
                "height": rec["height"],
                "image_bytes": rec["image_bytes"],
                "call_wall_s": rec["call_wall_s"],
                "measured_grab_fps": rec["measured_grab_fps"],
                "device_status_wall_s": rec["device_status_wall_s"],
                "region": rec["region"],
                "sha256": rec["sha256"],
                "status": rec["status"],
            }
        )

    blind_index = {
        "schema_version": "1.1",
        "pack_id": pack_id,
        "split": split,
        "items": index_items,
    }
    blind_key = {
        "schema_version": "1.1",
        "pack_id": pack_id,
        "mode": mode,
        "hardware_eligible": hardware_eligible,
        "split": split,
        "seed": seed,
        "blind_seed": resolved_blind_seed,
        "blind_seed_source": blind_seed_source,
        "truth_path": str(truth_path.resolve()),
        "truth_sha256": truth_sha256,
        "planned_samples": list(planned_samples),
        "planned_comparisons": planned_comparisons,
        "entries": key_entries,
    }
    (blind_dir / "blind_index.json").write_text(
        json.dumps(blind_index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_private_text(
        outdir / "blind_key.json",
        json.dumps(blind_key, ensure_ascii=False, indent=2),
    )
    return blind_index, blind_key


@dataclass
class RunConfig:
    mode: Literal["real", "mock"]
    serial_port: str | None
    capture_index: int
    truth_path: Path
    split: Literal["tuning", "holdout"]
    outdir: Path
    cases: list[MatrixCase]
    probe_s: float = 2.0
    min_fps: float = 5.0
    region_12: tuple[int, int, int, int] = DEFAULT_REGION_12
    region_10: tuple[int, int, int, int] = DEFAULT_REGION_10
    blind_seed: int | None = None
    init_timeout_s: float = 15.0
    call_timeout_s: float = 15.0
    case_timeout_s: float = 60.0
    exit_timeout_s: float = 10.0
    cooldown_s: float = 0.5
    confirm_page: bool = False
    mock_image: Path | None = None
    server_command: Path = DEFAULT_SERVER_COMMAND
    server_args: tuple[str, ...] = ()
    server_cwd: Path = SERVER_DIR


def default_session_factory(
    server_command: Path = DEFAULT_SERVER_COMMAND,
    server_cwd: Path = SERVER_DIR,
    *,
    server_args: tuple[str, ...] = (),
    exit_timeout_s: float = 10.0,
) -> SessionFactory:
    def _factory(case: MatrixCase, env: dict[str, str]) -> McpSessionProtocol:
        return StdioMcpSession(
            command=server_command,
            args=server_args,
            env=env,
            cwd=server_cwd,
            exit_timeout_s=exit_timeout_s,
        )

    return _factory


async def run_matrix(
    cfg: RunConfig,
    *,
    session_factory: SessionFactory | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """执行矩阵采集、失败状态机判定、落盘记录与匿名盲包生成。"""
    if cfg.mode not in VALID_MODES:
        raise ConfigValidationError(f"Unsupported mode: {cfg.mode!r}")
    if cfg.split not in VALID_SPLITS:
        raise ConfigValidationError(f"Unsupported split: {cfg.split!r}")
    if cfg.capture_index < 0:
        raise ConfigValidationError(f"capture_index must be >= 0, got {cfg.capture_index!r}")

    validate_positive_finite(cfg.min_fps, "--min-fps")
    validate_positive_finite(cfg.init_timeout_s, "--init-timeout-s")
    validate_positive_finite(cfg.call_timeout_s, "--call-timeout-s")
    validate_positive_finite(cfg.case_timeout_s, "--case-timeout-s")
    validate_positive_finite(cfg.exit_timeout_s, "--exit-timeout-s")
    validate_positive_finite(cfg.cooldown_s, "--cooldown-s", allow_zero=True)
    if cfg.mode == "real":
        validate_positive_finite(cfg.probe_s, "--probe-s", allow_zero=False)
        if not cfg.serial_port or not cfg.serial_port.strip():
            raise ConfigValidationError("real mode requires a non-empty serial_port")
        if not cfg.confirm_page:
            raise ConfigValidationError(
                "real mode requires --confirm-page after operator verifies F11 fullscreen, "
                "100% zoom, both region boxes cover all 20 lines, and page matches --truth"
            )
    else:
        validate_positive_finite(cfg.probe_s, "--probe-s", allow_zero=True)

    truth_data, truth_sha256 = load_truth_file(cfg.truth_path)
    seed: int = truth_data["seed"]

    page_confirm = {
        "confirmed": True,
        "auto_mock": cfg.mode == "mock",
        "checklist": (
            "F11 fullscreen, 100% zoom, s12/s10 boxes cover all 20 lines, page matches truth_sha256"
        ),
    }

    outdir = cfg.outdir
    _acquire_outdir_ownership(outdir)
    raw_dir = outdir / "raw"
    logs_dir = outdir / "logs"
    _ensure_private_dir(raw_dir)
    _ensure_private_dir(logs_dir)
    records_path = outdir / "records.jsonl"

    pack_id = _generate_pack_id(seed=seed)
    planned_samples, planned_comparisons = build_planned_comparisons(
        cfg.cases,
        region_12=cfg.region_12,
        region_10=cfg.region_10,
    )

    factory = session_factory or default_session_factory(
        cfg.server_command,
        cfg.server_cwd,
        server_args=cfg.server_args,
        exit_timeout_s=cfg.exit_timeout_s,
    )
    all_records: list[dict[str, Any]] = []
    all_tool_calls: list[dict[str, Any]] = []
    aborted = False
    abort_reason: str | None = None

    def _remaining(deadline: float) -> float:
        rem = deadline - clock()
        if rem <= 0:
            raise asyncio.TimeoutError("case_timeout_s exceeded")
        return rem

    try:
        for case_idx, case in enumerate(cfg.cases):
            case_log = logs_dir / f"{case.case_id}.log"
            _create_private_file_if_missing(case_log)
            log_rel = str(case_log.relative_to(outdir))
            env = build_case_env(
                mode=cfg.mode,
                serial_port=cfg.serial_port,
                capture_index=cfg.capture_index,
                case=case,
                log_file=case_log,
                mock_image=cfg.mock_image,
            )

            full_rec = _base_record(
                case=case,
                record_case_id=case.case_id,
                sample_kind="full",
                blocks=["s12", "s10"],
                region=None,
                mode=cfg.mode,
                seed=seed,
                split=cfg.split,
                truth_sha256=truth_sha256,
                page_confirm=page_confirm,
                log_relpath=log_rel,
            )

            case_deadline = clock() + cfg.case_timeout_s
            session: McpSessionProtocol | None = None
            client: SafeToolClient | None = None
            case_disconnect = False
            case_records: list[dict[str, Any]] = [full_rec]

            try:
                session = factory(case, env)
                await asyncio.wait_for(
                    session.initialize(),
                    timeout=min(cfg.init_timeout_s, _remaining(case_deadline)),
                )
                client = SafeToolClient(session, clock=clock)

                # --- 1) 首次 device_status ---
                ds1_res, ds1_wall = await client.call_tool(
                    "device_status",
                    {},
                    timeout_s=min(cfg.call_timeout_s, _remaining(case_deadline)),
                )
                t_ds1 = clock()
                full_rec["device_status_wall_s"] = round(ds1_wall, 4)

                ds1_data, ds1_err = _parse_device_status_response(ds1_res)
                if ds1_err is not None or ds1_data is None:
                    st, cat, should_abort = classify_screenshot_error(ds1_err or "device_status error")
                    full_rec["status"] = st
                    full_rec["error_category"] = cat
                    full_rec["error"] = ds1_err
                    if should_abort:
                        case_disconnect = True
                        abort_reason = f"{case.case_id}: device_status error: {ds1_err}"
                else:
                    health1 = _evaluate_device_health(ds1_data, mode=cfg.mode, phase="initial_device_status")
                    if not health1.healthy:
                        full_rec["status"] = health1.status
                        full_rec["error_category"] = health1.error_category
                        full_rec["error"] = health1.error
                        full_rec["health_faults"] = health1.fault_sides
                        if cfg.mode == "real":
                            full_rec["fps_status"] = "fps_invalid"
                            full_rec["measured_grab_fps"] = None
                        if health1.should_abort:
                            case_disconnect = True
                            abort_reason = f"{case.case_id}: {health1.error}"
                    elif cfg.mode == "real":
                        cap1 = ds1_data["capture"]
                        cap1_detail = str(cap1.get("detail") or "")
                        parsed1 = parse_capture_detail(cap1_detail)
                        neg1_ok, fcc1, warns1, _res1, neg1_reasons = _evaluate_real_negotiation(
                            case, ds1_data
                        )
                        full_rec["fourcc_readback"] = fcc1
                        full_rec["negotiation_warnings"] = list(warns1)
                        full_rec["negotiation_ok"] = neg1_ok
                        full_rec["negotiation_status"] = "ok" if neg1_ok else "degraded_mismatch"
                        full_rec["grab_count_start"] = parsed1["grabs"]

                        # --- 2) real 模式同一子进程内二次 device_status 测量 grab FPS ---
                        sleep_rem = _remaining(case_deadline)
                        if cfg.probe_s > sleep_rem:
                            raise asyncio.TimeoutError("case_timeout_s exceeded during FPS probe")
                        await sleeper(cfg.probe_s)
                        ds2_res, ds2_wall = await client.call_tool(
                            "device_status",
                            {},
                            timeout_s=min(cfg.call_timeout_s, _remaining(case_deadline)),
                        )
                        t_ds2 = clock()
                        full_rec["device_status_end_wall_s"] = round(ds2_wall, 4)
                        dt_probe = t_ds2 - t_ds1
                        full_rec["probe_s"] = round(dt_probe, 4)

                        ds2_data, ds2_err = _parse_device_status_response(ds2_res)
                        if ds2_err is not None or ds2_data is None:
                            st, cat, should_abort = classify_screenshot_error(
                                ds2_err or "second device_status error"
                            )
                            full_rec["status"] = st
                            full_rec["error_category"] = cat
                            full_rec["error"] = ds2_err
                            full_rec["fps_status"] = "fps_invalid"
                            full_rec["measured_grab_fps"] = None
                            if should_abort:
                                case_disconnect = True
                                abort_reason = f"{case.case_id}: second device_status error: {ds2_err}"
                        else:
                            health2 = _evaluate_device_health(
                                ds2_data, mode=cfg.mode, phase="probe_end_device_status"
                            )
                            if not health2.healthy:
                                full_rec["status"] = health2.status
                                full_rec["error_category"] = health2.error_category
                                full_rec["error"] = health2.error
                                full_rec["health_faults"] = health2.fault_sides
                                full_rec["fps_status"] = "fps_invalid"
                                full_rec["measured_grab_fps"] = None
                                if health2.should_abort:
                                    case_disconnect = True
                                    abort_reason = f"{case.case_id}: {health2.error}"
                            else:
                                cap2 = ds2_data["capture"]
                                cap2_detail = str(cap2.get("detail") or "")
                                parsed2 = parse_capture_detail(cap2_detail)
                                neg2_ok, fcc2, warns2, _res2, neg2_reasons = (
                                    _evaluate_real_negotiation(case, ds2_data)
                                )
                                if fcc2 is not None:
                                    full_rec["fourcc_readback"] = fcc2
                                merged_warns = list(dict.fromkeys(warns1 + warns2))
                                full_rec["negotiation_warnings"] = merged_warns
                                combined_neg_ok = neg1_ok and neg2_ok
                                full_rec["negotiation_ok"] = combined_neg_ok
                                full_rec["negotiation_status"] = (
                                    "ok" if combined_neg_ok else "degraded_mismatch"
                                )
                                if not combined_neg_ok:
                                    all_neg_reasons = list(dict.fromkeys(neg1_reasons + neg2_reasons))
                                    full_rec["error"] = "; ".join(all_neg_reasons)

                                g_start = full_rec["grab_count_start"]
                                g_end = parsed2["grabs"]
                                full_rec["grab_count_end"] = g_end
                                if g_start is None or g_end is None:
                                    full_rec["measured_grab_fps"] = None
                                    full_rec["fps_status"] = "fps_invalid"
                                    if not full_rec["error"]:
                                        full_rec["error"] = "missing grabs counter in capture.detail"
                                elif dt_probe <= 0.0:
                                    full_rec["measured_grab_fps"] = None
                                    full_rec["fps_status"] = "fps_invalid"
                                    if not full_rec["error"]:
                                        full_rec["error"] = f"non-positive probe interval dt={dt_probe}"
                                elif g_end < g_start:
                                    full_rec["measured_grab_fps"] = None
                                    full_rec["fps_status"] = "fps_invalid"
                                    if not full_rec["error"]:
                                        full_rec["error"] = (
                                            f"grabs counter regressed: start={g_start} end={g_end}"
                                        )
                                else:
                                    fps = (g_end - g_start) / dt_probe
                                    full_rec["measured_grab_fps"] = round(fps, 3)
                                    if fps < cfg.min_fps:
                                        full_rec["fps_status"] = "degraded_low_fps"
                                        if not full_rec["error"]:
                                            full_rec["error"] = (
                                                f"measured_grab_fps={fps:.3f} < min_fps={cfg.min_fps:.3f}"
                                            )
                                    else:
                                        full_rec["fps_status"] = "ok"
                    else:
                        # mock 模式：已通过整体健康检查；不伪造 grabs / FPS / 协商成功
                        full_rec["probe_s"] = 0.0 if cfg.probe_s == 0 else round(cfg.probe_s, 4)

                # --- 3) 全屏 screenshot ---
                if full_rec["status"] == "pending":
                    shot_res, shot_wall = await client.call_tool(
                        "screenshot",
                        {},
                        timeout_s=min(cfg.call_timeout_s, _remaining(case_deadline)),
                    )
                    full_rec["call_wall_s"] = round(shot_wall, 4)
                    if _is_tool_error(shot_res):
                        raw_err = " | ".join(_extract_texts(shot_res)) or "screenshot returned isError=True"
                        st, cat, should_abort = classify_screenshot_error(raw_err)
                        full_rec["status"] = st
                        full_rec["error_category"] = cat
                        full_rec["error"] = raw_err
                        if st == "degraded_mismatch" and cfg.mode == "real":
                            full_rec["negotiation_ok"] = False
                            full_rec["negotiation_status"] = "degraded_mismatch"
                        if should_abort:
                            case_disconnect = True
                            abort_reason = f"{case.case_id}: screenshot failed ({cat}): {raw_err}"
                    else:
                        img_bytes, mime_type = _extract_image(shot_res)
                        meta_texts = _extract_texts(shot_res)
                        meta = parse_screenshot_meta(" | ".join(meta_texts))
                        full_rec["mime_type"] = mime_type
                        full_rec["frame_timestamp_iso"] = meta["frame_timestamp_iso"]
                        full_rec["source"] = meta["source"]
                        full_rec["output"] = meta["output"]

                        if not img_bytes:
                            full_rec["status"] = "failed_tool_error"
                            full_rec["error_category"] = "tool_error"
                            full_rec["error"] = "screenshot returned no image bytes"
                        else:
                            ext = ".png" if mime_type == "image/png" else ".jpg"
                            raw_file = raw_dir / f"{case.case_id}{ext}"
                            _write_private_bytes(raw_file, img_bytes)
                            full_rec["image_relpath"] = str(raw_file.relative_to(outdir))
                            inspected = inspect_saved_image(raw_file)
                            full_rec["image_bytes"] = inspected["image_bytes"]
                            full_rec["sha256"] = inspected["sha256"]
                            full_rec["width"] = inspected["width"]
                            full_rec["height"] = inspected["height"]
                            full_rec["actual_jpeg_sampling"] = inspected["actual_jpeg_sampling"]

                            expected_sampling = SUBSAMPLING_TO_PILLOW[case.jpeg_subsampling]
                            mismatch_reasons: list[str] = []
                            if mime_type != "image/jpeg" or inspected["actual_format"] != "JPEG":
                                mismatch_reasons.append(
                                    f"expected JPEG, got mime={mime_type!r} format={inspected['actual_format']!r}"
                                )
                            if meta["source"] != EXPECTED_SOURCE_STR:
                                mismatch_reasons.append(
                                    f"expected source={EXPECTED_SOURCE_STR}, got {meta['source']!r}"
                                )
                            if (
                                meta["output"] != EXPECTED_SOURCE_STR
                                or (inspected["width"], inspected["height"])
                                != (EXPECTED_CAPTURE_WIDTH, EXPECTED_CAPTURE_HEIGHT)
                            ):
                                mismatch_reasons.append(
                                    f"expected output={EXPECTED_SOURCE_STR}, got meta={meta['output']!r} "
                                    f"decoded={inspected['width']}x{inspected['height']}"
                                )
                            if inspected["actual_jpeg_sampling"] != expected_sampling:
                                mismatch_reasons.append(
                                    f"expected jpeg_sampling={expected_sampling} ({case.jpeg_subsampling}), "
                                    f"got {inspected['actual_jpeg_sampling']!r}"
                                )

                            if cfg.mode == "real" and full_rec["negotiation_ok"] is not True:
                                full_rec["status"] = "degraded_mismatch"
                                full_rec["error_category"] = "negotiation_degraded"
                                if mismatch_reasons:
                                    prev = full_rec["error"] or ""
                                    extra = "; ".join(mismatch_reasons)
                                    full_rec["error"] = f"{prev}; {extra}" if prev else extra
                            elif mismatch_reasons:
                                full_rec["status"] = "degraded_mismatch"
                                full_rec["error_category"] = "output_mismatch"
                                full_rec["error"] = "; ".join(mismatch_reasons)
                                if cfg.mode == "real":
                                    full_rec["negotiation_ok"] = False
                                    full_rec["negotiation_status"] = "degraded_mismatch"
                            elif cfg.mode == "real" and full_rec["fps_status"] == "fps_invalid":
                                full_rec["status"] = "fps_invalid"
                                full_rec["error_category"] = "fps_invalid"
                            elif cfg.mode == "real" and full_rec["fps_status"] == "degraded_low_fps":
                                full_rec["status"] = "degraded_low_fps"
                                full_rec["error_category"] = "low_fps"
                            else:
                                full_rec["status"] = "ok"
                                full_rec["hardware_eligible"] = cfg.mode == "real"

                # --- 4) 同一子进程内顺带采 region PNG（仅在全屏有效时） ---
                if case.capture_regions and full_rec["status"] == "ok" and not case_disconnect:
                    region_specs: tuple[tuple[str, tuple[int, int, int, int]], ...] = (
                        ("s12", cfg.region_12),
                        ("s10", cfg.region_10),
                    )
                    for block_name, box in region_specs:
                        reg_case_id = f"{case.case_id}_region_{block_name}"
                        reg_rec = _base_record(
                            case=case,
                            record_case_id=reg_case_id,
                            sample_kind="region",
                            blocks=[block_name],
                            region=list(box),
                            mode=cfg.mode,
                            seed=seed,
                            split=cfg.split,
                            truth_sha256=truth_sha256,
                            page_confirm=page_confirm,
                            log_relpath=log_rel,
                        )
                        # 继承同一子进程测得的协商与 FPS 观测值
                        for k in (
                            "fourcc_readback",
                            "negotiation_warnings",
                            "negotiation_ok",
                            "negotiation_status",
                            "fps_status",
                            "grab_count_start",
                            "grab_count_end",
                            "probe_s",
                            "measured_grab_fps",
                            "device_status_wall_s",
                            "device_status_end_wall_s",
                        ):
                            reg_rec[k] = (
                                list(full_rec[k]) if isinstance(full_rec[k], list) else full_rec[k]
                            )
                        case_records.append(reg_rec)

                        reg_res, reg_wall = await client.call_tool(
                            "screenshot",
                            {"region": list(box)},
                            timeout_s=min(cfg.call_timeout_s, _remaining(case_deadline)),
                        )
                        reg_rec["call_wall_s"] = round(reg_wall, 4)
                        if _is_tool_error(reg_res):
                            raw_err = (
                                " | ".join(_extract_texts(reg_res))
                                or "region screenshot returned isError=True"
                            )
                            st, cat, should_abort = classify_screenshot_error(raw_err)
                            reg_rec["status"] = st
                            reg_rec["error_category"] = cat
                            reg_rec["error"] = raw_err
                            if st == "degraded_mismatch" and cfg.mode == "real":
                                reg_rec["negotiation_ok"] = False
                                reg_rec["negotiation_status"] = "degraded_mismatch"
                            if should_abort:
                                case_disconnect = True
                                abort_reason = f"{reg_case_id}: screenshot failed ({cat}): {raw_err}"
                                break
                            continue

                        reg_bytes, reg_mime = _extract_image(reg_res)
                        reg_meta = parse_screenshot_meta(" | ".join(_extract_texts(reg_res)))
                        reg_rec["mime_type"] = reg_mime
                        reg_rec["frame_timestamp_iso"] = reg_meta["frame_timestamp_iso"]
                        reg_rec["source"] = reg_meta["source"]
                        reg_rec["output"] = reg_meta["output"]
                        if not reg_bytes:
                            reg_rec["status"] = "failed_tool_error"
                            reg_rec["error_category"] = "tool_error"
                            reg_rec["error"] = "region screenshot returned no image bytes"
                            continue

                        reg_ext = ".png" if reg_mime == "image/png" else ".jpg"
                        reg_file = raw_dir / f"{reg_case_id}{reg_ext}"
                        _write_private_bytes(reg_file, reg_bytes)
                        reg_rec["image_relpath"] = str(reg_file.relative_to(outdir))
                        reg_insp = inspect_saved_image(reg_file)
                        reg_rec["image_bytes"] = reg_insp["image_bytes"]
                        reg_rec["sha256"] = reg_insp["sha256"]
                        reg_rec["width"] = reg_insp["width"]
                        reg_rec["height"] = reg_insp["height"]
                        reg_rec["actual_jpeg_sampling"] = reg_insp["actual_jpeg_sampling"]

                        left, top, right, bottom = region_to_pixel_box(
                            box, EXPECTED_CAPTURE_WIDTH, EXPECTED_CAPTURE_HEIGHT
                        )
                        exp_w, exp_h = right - left, bottom - top
                        reg_mismatches: list[str] = []
                        if reg_mime != "image/png" or reg_insp["actual_format"] != "PNG":
                            reg_mismatches.append(
                                f"expected PNG for region, got mime={reg_mime!r} format={reg_insp['actual_format']!r}"
                            )
                        if reg_insp["actual_jpeg_sampling"] is not None:
                            reg_mismatches.append(
                                f"expected actual_jpeg_sampling=None for PNG, got {reg_insp['actual_jpeg_sampling']!r}"
                            )
                        if reg_meta["source"] != EXPECTED_SOURCE_STR:
                            reg_mismatches.append(
                                f"expected source={EXPECTED_SOURCE_STR}, got {reg_meta['source']!r}"
                            )
                        if (
                            reg_meta["output"] != f"{exp_w}x{exp_h}"
                            or (reg_insp["width"], reg_insp["height"]) != (exp_w, exp_h)
                        ):
                            reg_mismatches.append(
                                f"expected region output={exp_w}x{exp_h}, got meta={reg_meta['output']!r} "
                                f"decoded={reg_insp['width']}x{reg_insp['height']}"
                            )
                        if reg_mismatches:
                            reg_rec["status"] = "degraded_mismatch"
                            reg_rec["error_category"] = "output_mismatch"
                            reg_rec["error"] = "; ".join(reg_mismatches)
                            if cfg.mode == "real":
                                reg_rec["negotiation_ok"] = False
                                reg_rec["negotiation_status"] = "degraded_mismatch"
                        else:
                            reg_rec["status"] = "ok"
                            reg_rec["hardware_eligible"] = cfg.mode == "real"

            except DisallowedToolError:
                raise
            except Exception as exc:
                _is_disc, cat = _is_disconnect_exception(exc)
                target_rec = case_records[-1]
                if target_rec["status"] == "pending":
                    target_rec["status"] = "failed_disconnected"
                    target_rec["error_category"] = cat
                    target_rec["error"] = f"{type(exc).__name__}: {exc}"
                case_disconnect = True
                abort_reason = f"{target_rec['case_id']}: {cat}: {type(exc).__name__}: {exc}"
            finally:
                # 必须确认当前子进程安全退出并回收后再继续下一项；退出超时亦视为故障并停止后续项
                if session is not None:
                    managed_exit = bool(getattr(session, "has_managed_exit_timeout", False))
                    close_timeout = (
                        float(getattr(session, "max_close_budget_s", cfg.exit_timeout_s + 1.5))
                        if managed_exit
                        else cfg.exit_timeout_s
                    )
                    try:
                        await asyncio.wait_for(session.close(), timeout=close_timeout)
                    except Exception as close_exc:
                        if managed_exit and hasattr(session, "force_cleanup"):
                            with suppress(BaseException):
                                await session.force_cleanup()
                        case_disconnect = True
                        if abort_reason is None:
                            abort_reason = (
                                f"{case.case_id}: exit timeout/error: "
                                f"{type(close_exc).__name__}: {close_exc}"
                            )
                        for rec in case_records:
                            if rec["status"] in ("pending", "ok"):
                                rec["status"] = "failed_disconnected"
                                rec["hardware_eligible"] = False
                                rec["error_category"] = "rpc_timeout"
                                rec["error"] = (
                                    f"subprocess exit timeout/error: {type(close_exc).__name__}: {close_exc}"
                                )
                    except BaseException:
                        if managed_exit and hasattr(session, "force_cleanup"):
                            with suppress(BaseException):
                                await session.force_cleanup()
                        raise

                    session_pid = getattr(session, "pid", None)
                    session_cleanup = getattr(session, "cleanup_info", None)
                    for rec in case_records:
                        rec["subprocess_pid"] = session_pid
                        rec["subprocess_cleanup"] = (
                            dict(session_cleanup) if isinstance(session_cleanup, dict) else None
                        )

                # 收紧子进程可能创建的私有日志权限，防止出现 0644
                _tighten_private_file(case_log)
                for log_entry in logs_dir.iterdir():
                    _tighten_private_file(log_entry)

                if client is not None:
                    for entry in client.call_log:
                        all_tool_calls.append({"case_id": case.case_id, **entry})

                for rec in case_records:
                    all_records.append(rec)
                    _append_jsonl(records_path, rec)

            if case_disconnect:
                aborted = True
                break

            # 仅在确认上一子进程退出之后执行附加冷却间隔
            if case_idx + 1 < len(cfg.cases) and cfg.cooldown_s > 0.0:
                await sleeper(cfg.cooldown_s)
    finally:
        blind_index, blind_key = _build_blind_pack(
            outdir=outdir,
            records=all_records,
            pack_id=pack_id,
            blind_seed=cfg.blind_seed,
            mode=cfg.mode,
            split=cfg.split,
            seed=seed,
            truth_path=cfg.truth_path,
            truth_sha256=truth_sha256,
            planned_samples=planned_samples,
            planned_comparisons=planned_comparisons,
        )
        manifest = {
            "schema_version": "1.1",
            "pack_id": pack_id,
            "created_at_iso": datetime.now(timezone.utc).isoformat(),
            "mode": cfg.mode,
            "hardware_eligible": cfg.mode == "real",
            "split": cfg.split,
            "seed": seed,
            "truth_path": str(cfg.truth_path.resolve()),
            "truth_sha256": truth_sha256,
            "blind_seed": blind_key["blind_seed"],
            "blind_seed_source": blind_key["blind_seed_source"],
            "page_confirm": page_confirm,
            "capture_index": cfg.capture_index,
            "probe_s": cfg.probe_s,
            "min_fps": cfg.min_fps,
            "cooldown_s": cfg.cooldown_s,
            "timeouts": {
                "init_timeout_s": cfg.init_timeout_s,
                "call_timeout_s": cfg.call_timeout_s,
                "case_timeout_s": cfg.case_timeout_s,
                "exit_timeout_s": cfg.exit_timeout_s,
            },
            "region_12": list(cfg.region_12),
            "region_10": list(cfg.region_10),
            "selected_cases": [c.case_id for c in cfg.cases],
            "planned_samples": list(planned_samples),
            "planned_comparisons": planned_comparisons,
            "aborted": aborted,
            "abort_reason": abort_reason,
            "records_count": len(all_records),
            "valid_count": sum(1 for r in all_records if r["status"] == "ok"),
            "blind_pack_count": len(blind_index["items"]),
            "blind_index_path": "blind_pack/blind_index.json",
            "blind_key_path": "blind_key.json",
            "records_jsonl_path": "records.jsonl",
            "tool_calls": all_tool_calls,
            "records": all_records,
        }
        _write_private_text(
            outdir / "manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )

    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="YUYV / MJPG 对照实验矩阵采集驱动（仅调用 device_status 与 screenshot）"
    )
    ap.add_argument("--mode", choices=["real", "mock"], default="mock")
    ap.add_argument(
        "--serial-port",
        default=None,
        help="real 模式串口路径；未传时回退 PERIPHERAL_SERIAL_PORT，两者均无则非零退出",
    )
    ap.add_argument("--index", type=int, default=0, help="采集卡设备索引（非负整数）")
    ap.add_argument("--truth", required=True, help="text_ground_truth.json 路径（必填）")
    ap.add_argument(
        "--split",
        required=True,
        choices=["tuning", "holdout"],
        help="数据集划分（tuning 或 holdout，必填）",
    )
    ap.add_argument("--outdir", required=True, help="输出目录")
    ap.add_argument(
        "--cases",
        default=None,
        help="逗号分隔的配置子集（默认跑全 7 项）",
    )
    ap.add_argument(
        "--probe-s",
        type=float,
        default=2.0,
        help="FPS 探测窗口秒数（默认 2.0；0 仅限 mock 模式跳过探测）",
    )
    ap.add_argument("--min-fps", type=float, default=5.0, help="最低有效抓取帧率阈值（默认 5.0）")
    ap.add_argument(
        "--region-12",
        default=",".join(str(x) for x in DEFAULT_REGION_12),
        help="12px 块 0..1000 归一化框 x1,y1,x2,y2",
    )
    ap.add_argument(
        "--region-10",
        default=",".join(str(x) for x in DEFAULT_REGION_10),
        help="10px 块 0..1000 归一化框 x1,y1,x2,y2",
    )
    ap.add_argument(
        "--blind-seed",
        type=int,
        default=None,
        help="可选匿名盲包洗牌随机种子（默认每轮独立加密随机化，且仅存私有侧，不写入 blind_index.json）",
    )
    ap.add_argument("--init-timeout-s", type=float, default=15.0)
    ap.add_argument("--call-timeout-s", type=float, default=15.0)
    ap.add_argument("--case-timeout-s", type=float, default=60.0)
    ap.add_argument("--exit-timeout-s", type=float, default=10.0)
    ap.add_argument("--cooldown-s", type=float, default=0.5, help="子进程退出确认后的附加冷却秒数")
    ap.add_argument(
        "--confirm-page",
        action="store_true",
        help="real 模式必填：操作者确认页面 F11 全屏、100%% 缩放、两框含完整 20 行且匹配 --truth",
    )
    ap.add_argument(
        "--mock-image",
        default=None,
        help="mock 模式可选测试底图路径（透传至 PERIPHERAL_MOCK_IMAGE）",
    )
    return ap


def parse_run_config(
    argv: list[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> RunConfig:
    ap = build_arg_parser()
    ns = ap.parse_args(argv)
    serial_port = resolve_serial_port(ns.mode, ns.serial_port, environ=environ)
    cases = select_cases(ns.cases)
    reg12 = parse_region_arg(ns.region_12, "--region-12")
    reg10 = parse_region_arg(ns.region_10, "--region-10")
    if ns.index < 0:
        raise ConfigValidationError(f"--index must be >= 0, got {ns.index}")
    if ns.mode == "real":
        validate_positive_finite(ns.probe_s, "--probe-s", allow_zero=False)
        if not ns.confirm_page:
            raise ConfigValidationError(
                "real mode requires --confirm-page (verify F11 fullscreen, 100% zoom, "
                "both 20-line boxes visible, and page matches --truth)"
            )
    else:
        validate_positive_finite(ns.probe_s, "--probe-s", allow_zero=True)
    validate_positive_finite(ns.min_fps, "--min-fps")
    validate_positive_finite(ns.init_timeout_s, "--init-timeout-s")
    validate_positive_finite(ns.call_timeout_s, "--call-timeout-s")
    validate_positive_finite(ns.case_timeout_s, "--case-timeout-s")
    validate_positive_finite(ns.exit_timeout_s, "--exit-timeout-s")
    validate_positive_finite(ns.cooldown_s, "--cooldown-s", allow_zero=True)

    return RunConfig(
        mode=ns.mode,
        serial_port=serial_port,
        capture_index=ns.index,
        truth_path=Path(ns.truth),
        split=ns.split,
        outdir=Path(ns.outdir),
        cases=cases,
        probe_s=ns.probe_s,
        min_fps=ns.min_fps,
        region_12=reg12,
        region_10=reg10,
        blind_seed=ns.blind_seed,
        init_timeout_s=ns.init_timeout_s,
        call_timeout_s=ns.call_timeout_s,
        case_timeout_s=ns.case_timeout_s,
        exit_timeout_s=ns.exit_timeout_s,
        cooldown_s=ns.cooldown_s,
        confirm_page=bool(ns.confirm_page),
        mock_image=Path(ns.mock_image) if ns.mock_image else None,
    )


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        cfg = parse_run_config(argv)
    except ConfigValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        manifest = asyncio.run(run_matrix(cfg))
    except ConfigValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(
        f"done mode={manifest['mode']} split={manifest['split']} "
        f"valid={manifest['valid_count']}/{manifest['records_count']} "
        f"blind={manifest['blind_pack_count']} aborted={manifest['aborted']} "
        f"out={cfg.outdir}"
    )
    if manifest["aborted"]:
        print(f"ABORTED: {manifest['abort_reason']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
