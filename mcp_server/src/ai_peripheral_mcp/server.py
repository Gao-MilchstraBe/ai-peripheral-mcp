"""FastMCP (stdio) 服务入口、9 个核心外设工具定义、文件日志与生命周期管理。

详见docs/design-v0.1.md 第 4、5 节：
- 传输模式：v0.1 默认 stdio（严禁向 stdout 输出普通日志或启动横幅，防止污染 JSON-RPC 协议流）；
- 核心工具（9 个）：
  screenshot, mouse_move, mouse_click, mouse_drag, mouse_scroll,
  type_text, key_press, device_status, release_all；
- 生命周期兜底：服务启动时、退出前均自动尽最大努力下发 ``release_all``（Mock 模式走同一路径）；
- 默认日志落盘约定：未显式自定义日志路径时，默认哨兵 ``logs/ai_peripheral_mcp.log`` 锚定到用户状态目录
  （Linux 为 ``$XDG_STATE_HOME/ai-peripheral-mcp/logs/ai_peripheral_mcp.log``，若未设置
  ``XDG_STATE_HOME`` 或其值为相对路径则忽略并回退到
  ``~/.local/state/ai-peripheral-mcp/logs/ai_peripheral_mcp.log``；macOS 为
  ``~/Library/Application Support/ai-peripheral-mcp/logs/ai_peripheral_mcp.log``；
  Windows 为 ``%LOCALAPPDATA%\\ai-peripheral-mcp\\logs\\ai_peripheral_mcp.log``，
  若 ``LOCALAPPDATA`` 为空则回退到 ``~/AppData/Local/ai-peripheral-mcp/logs/ai_peripheral_mcp.log``），
  避免宿主以只读或任意工作目录拉起 stdio 子进程时失败；用户经 ``PERIPHERAL_LOG_FILE``、
  ``Settings(log_file=...)`` 或 ``configure_logging(...)`` 显式传入自定义路径时，先展开 ``~``，
  绝对路径原样使用，自定义相对路径按 ``Path.cwd()`` 解析；同一哨兵字符串被
  ``PERIPHERAL_LOG_FILE`` 显式设置为该相对路径时，按工作目录解析（有意区分）；
- 防卡键分层约定（第 4、5 项传输层与编排层协同落地）：
  1. 编排层 ``mouse_drag``（拆分为 ``move(x1,y1) -> mouse_down -> 步进 move -> mouse_up``）
     在中途任一步（含步进 ``move`` 与 ``mouse_up``）抛异常或收到 ``ok=false`` 时，**绝不自动重发原指令**；
     若传输层尚未补发释放（``not exc.release_all_attempted``），立即由本编排层调用
     ``release_all_best_effort()`` 补发释放（传输层本身不会在 ``move`` / ``mouse_up`` 失败或
     ``ok=false`` 时自动释放）。
  2. 单帧 ``PRESS_STATE_COMMANDS``（``click`` / ``type`` / ``hotkey`` / ``mouse_down``）超时或串口异常时，
     由传输层（``SerialTransport`` 与 ``MockTransport``）立即在当前锁内执行有限次重试的
     ``release_all`` 并将 ``TransportError.release_all_attempted`` 置为 ``True``；``server.py`` 不对
     单帧指令重复叠加一层释放，在 ``mouse_drag`` 中通过 ``if not exc.release_all_attempted`` 衔接防重试叠加。
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import datetime, timezone
import errno
import json
import logging
import math
import os
from pathlib import Path
import selectors
import signal
import sys
import threading
import time
from typing import Any, cast

if sys.platform != "win32":
    import fcntl

from fastmcp import FastMCP
from fastmcp.server.lifespan import lifespan
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
import mcp.types as mcp_types

from ai_peripheral_mcp import __version__
from ai_peripheral_mcp.capture.base import ScreenCapture
from ai_peripheral_mcp.capture.mock_cap import MockCapture
from ai_peripheral_mcp.capture.opencv_cap import OpenCVCapture
from ai_peripheral_mcp.config import (
    DEFAULT_LOG_FILE,
    DEFAULT_TEMPLATES_DIR,
    ENV_LOG_FILE,
    ENV_TEMPLATES_DIR,
    JPEG_SUBSAMPLING_TO_PILLOW,
    ConfigError,
    Settings,
    load_settings,
)
from ai_peripheral_mcp.protocol import (
    NORM_COORD_MAX,
    NORM_COORD_MIN,
    SCROLL_DELTA_MAX,
    SCROLL_DELTA_MIN,
    DragButton,
    ErrorCode,
    MouseButton,
    ProtocolError,
    TransportError,
    TransportResponse,
    chunk_ascii_text,
    norm_to_hid,
    validate_hotkey,
)
from ai_peripheral_mcp.sequence import (
    DEFAULT_MAX_FRAME_AGE_S,
    DEFAULT_WAIT_POLL_MS,
    DEFAULT_WAIT_TIMEOUT_MS,
    execute_sequence,
    parse_wait_spec,
    run_wait_for_condition,
    validate_sequence_steps,
)
from ai_peripheral_mcp.transport.base import (
    RELEASE_ALL_UNCONFIRMED_HINT,
    SCREENSHOT_CONFIRM_HINT,
    HidTransport,
    format_safety_transport_error,
)
from ai_peripheral_mcp.transport.mock_tx import MockTransport
from ai_peripheral_mcp.transport.serial_tx import SerialTransport
from ai_peripheral_mcp.vision import (
    DEFAULT_AMBIGUITY_MARGIN,
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_PIXEL_DIFF_THRESHOLD,
    TemplateStore,
    match_template,
)

LOGGER_NAME = "ai_peripheral_mcp"
APP_STATE_DIR_NAME = "ai-peripheral-mcp"

CORE_TOOL_NAMES: tuple[str, ...] = (
    "screenshot",
    "mouse_move",
    "mouse_click",
    "mouse_drag",
    "mouse_scroll",
    "type_text",
    "key_press",
    "device_status",
    "release_all",
)

TOOL_NAMES: tuple[str, ...] = CORE_TOOL_NAMES + (
    "capture_template",
    "locate_template",
    "wait_for_condition",
    "run_sequence",
)

_VALID_CLICK_BUTTONS: frozenset[str] = frozenset({"left", "right", "middle"})
_VALID_DRAG_BUTTONS: frozenset[str] = frozenset({"left", "right"})

# type_text 单分片动态放宽超时系数（第 4.1 节：在默认超时基础上按分片字符数线性放宽）
_TYPE_PER_CHAR_TIMEOUT_S = 0.04

_SCREENSHOT_GUIDANCE = SCREENSHOT_CONFIRM_HINT
_RELEASE_ALL_UNCONFIRMED_GUIDANCE = RELEASE_ALL_UNCONFIRMED_HINT

_LOGGING_LOCK = threading.Lock()


class _OperationFileHandler(logging.FileHandler):
    """带已解析绝对路径元数据的本地操作日志文件 Handler。"""

    def __init__(self, resolved_path: Path, *, explicit_custom: bool) -> None:
        super().__init__(resolved_path, mode="a", encoding="utf-8")
        self.resolved_path = resolved_path
        self.explicit_custom = explicit_custom


def _is_strict_int(value: Any) -> bool:
    """判断是否为严格整数（排除 bool 子类）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _clamp_norm(value: int) -> int:
    return min(max(value, NORM_COORD_MIN), NORM_COORD_MAX)


def _default_user_state_dir() -> Path:
    """返回跨平台用户状态目录（用于锚定未显式自定义时的默认相对日志路径）。

    - Windows：``%LOCALAPPDATA%\\ai-peripheral-mcp``，若 ``LOCALAPPDATA`` 为空则回退到
      ``~/AppData/Local/ai-peripheral-mcp``；
    - macOS：``~/Library/Application Support/ai-peripheral-mcp``；
    - 其他（Linux）：``$XDG_STATE_HOME/ai-peripheral-mcp``；若未设置 ``XDG_STATE_HOME``
      或其值不是绝对路径，则忽略并回退到 ``~/.local/state/ai-peripheral-mcp``。
    """
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        base = (
            Path(local_app_data)
            if local_app_data
            else (Path.home() / "AppData" / "Local")
        )
        return base / APP_STATE_DIR_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_STATE_DIR_NAME
    xdg_state = os.environ.get("XDG_STATE_HOME", "").strip()
    if xdg_state and Path(xdg_state).is_absolute():
        return Path(xdg_state) / APP_STATE_DIR_NAME
    return Path.home() / ".local" / "state" / APP_STATE_DIR_NAME


def _resolve_log_path(log_file: Path, *, explicit_custom: bool = False) -> Path:
    """校验并将日志文件路径解析为绝对路径。

    - 当未显式自定义且 ``log_file == DEFAULT_LOG_FILE``（默认哨兵
      ``logs/ai_peripheral_mcp.log``）时，锚定到用户状态目录下的同一相对文件
      （例如 Linux 默认 ``~/.local/state/ai-peripheral-mcp/logs/ai_peripheral_mcp.log``）；
    - 当 ``explicit_custom=True``（用户经 ``PERIPHERAL_LOG_FILE``、``Settings(log_file=...)``
      或 ``configure_logging(...)`` 显式传入与哨兵不同的路径，或 CLI 检测到
      ``PERIPHERAL_LOG_FILE`` 已设置）时，先展开 ``~``，绝对路径原样使用，
      自定义相对路径按进程 ``Path.cwd()`` 解析。同一哨兵字符串若被环境变量显式设置
      （例如 ``PERIPHERAL_LOG_FILE=logs/ai_peripheral_mcp.log``），也按工作目录解析。
    """
    if not isinstance(log_file, Path):
        raise ConfigError(
            f"{ENV_LOG_FILE} must be a pathlib.Path, got {log_file!r}"
        )
    raw_str = str(log_file)
    if "\x00" in raw_str:
        raise ConfigError(f"{ENV_LOG_FILE} must not contain NUL bytes")
    if raw_str.endswith(("/", "\\")):
        raise ConfigError(
            f"{ENV_LOG_FILE} must point to a file rather than a directory, got {raw_str!r}"
        )
    if (
        not raw_str.strip()
        or not log_file.name
        or not log_file.name.strip()
        or log_file.name in {".", ".."}
    ):
        raise ConfigError(
            f"{ENV_LOG_FILE} must be a valid file path, got {raw_str!r}"
        )

    if not explicit_custom and log_file == DEFAULT_LOG_FILE:
        candidate = _default_user_state_dir() / log_file
    else:
        expanded = log_file.expanduser()
        candidate = expanded if expanded.is_absolute() else (Path.cwd() / expanded)

    resolved = Path(os.path.abspath(candidate))
    if resolved.exists() and resolved.is_dir():
        raise ConfigError(
            f"{ENV_LOG_FILE} must point to a file rather than an existing directory: "
            f"{resolved}"
        )
    return resolved


def _resolve_templates_dir(templates_dir: Path, *, explicit_custom: bool = False) -> Path:
    """校验并将受控模板根目录解析为绝对路径（默认哨兵锚定到用户状态目录）。"""
    if not isinstance(templates_dir, Path):
        raise ConfigError(
            f"{ENV_TEMPLATES_DIR} must be a pathlib.Path, got {templates_dir!r}"
        )
    raw_str = str(templates_dir)
    if "\x00" in raw_str or not raw_str.strip():
        raise ConfigError(
            f"{ENV_TEMPLATES_DIR} must be a valid directory path, got {raw_str!r}"
        )
    if not explicit_custom and templates_dir == DEFAULT_TEMPLATES_DIR:
        candidate = _default_user_state_dir() / templates_dir
    else:
        expanded = templates_dir.expanduser()
        candidate = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
    resolved = Path(os.path.abspath(candidate))
    if resolved.exists() and not resolved.is_dir():
        raise ConfigError(
            f"{ENV_TEMPLATES_DIR} must point to a directory rather than an existing file: "
            f"{resolved}"
        )
    return resolved


def _configure_logging_internal(
    log_file: Path,
    *,
    explicit_custom: bool,
) -> None:
    resolved_path = _resolve_log_path(log_file, explicit_custom=explicit_custom)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    with _LOGGING_LOCK:
        logger = logging.getLogger(LOGGER_NAME)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        new_handler = _OperationFileHandler(
            resolved_path, explicit_custom=explicit_custom
        )
        new_handler.setLevel(logging.INFO)
        new_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        )

        old_handlers = list(logger.handlers)
        for handler in old_handlers:
            logger.removeHandler(handler)
            with suppress(Exception):
                handler.close()

        logger.addHandler(new_handler)


def configure_logging(log_file: Path) -> None:
    """配置仅输出到本地文件的操作日志（严禁向 stdout 打印，避免污染 MCP stdio）。

    传入默认哨兵 ``DEFAULT_LOG_FILE``（``logs/ai_peripheral_mcp.log``）时锚定到用户状态目录；
    传入与哨兵不同的自定义路径时，展开 ``~`` 后绝对路径原样使用、相对路径按 ``Path.cwd()`` 解析。
    本函数以路径值是否等于哨兵判断是否自定义，无法单独表达「显式指定了与哨兵相同的相对路径」；
    该有意区分由 CLI ``main()`` 根据 ``PERIPHERAL_LOG_FILE`` 是否已设置来落实。
    """
    _configure_logging_internal(
        log_file,
        explicit_custom=(log_file != DEFAULT_LOG_FILE),
    )


def _ensure_operation_logger(explicit_log_file: Path | None) -> logging.Logger:
    """确保操作日志器已挂载纯本地文件 Handler 且绝不向 root/stdout 传播。"""
    with _LOGGING_LOCK:
        logger = logging.getLogger(LOGGER_NAME)
        logger.propagate = False
        logger.setLevel(logging.INFO)

        # 清理任何外部误挂载的非文件 Handler（如 StreamHandler）
        for handler in list(logger.handlers):
            if not isinstance(handler, _OperationFileHandler):
                logger.removeHandler(handler)

        active_file_handlers = [
            h for h in logger.handlers if isinstance(h, _OperationFileHandler)
        ]

    if explicit_log_file is not None:
        is_custom = explicit_log_file != DEFAULT_LOG_FILE
        if (
            not is_custom
            and len(active_file_handlers) == 1
            and active_file_handlers[0].explicit_custom
        ):
            # 保留 main() 中显式设置 PERIPHERAL_LOG_FILE=logs/ai_peripheral_mcp.log 的自定义路径
            return logging.getLogger(LOGGER_NAME)
        desired = _resolve_log_path(explicit_log_file, explicit_custom=is_custom)
        if (
            len(active_file_handlers) != 1
            or active_file_handlers[0].resolved_path != desired
        ):
            _configure_logging_internal(
                explicit_log_file,
                explicit_custom=is_custom,
            )
    elif not active_file_handlers:
        _configure_logging_internal(DEFAULT_LOG_FILE, explicit_custom=False)

    return logging.getLogger(LOGGER_NAME)


def _log_operation_event(
    logger: logging.Logger,
    payload: dict[str, Any],
    *,
    level: int = logging.INFO,
) -> None:
    """将结构化单行 JSON 事件写入本地日志文件并立即刷新缓冲。"""
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        default=repr,
        separators=(",", ":"),
    )
    logger.log(level, "%s", serialized)
    for handler in list(logger.handlers):
        with suppress(Exception):
            handler.flush()


def _redact_logged_params(tool_name: str, params: dict[str, Any]) -> dict[str, Any]:
    """对输入文本等敏感参数做脱敏摘要，避免明文落盘同时保留既有原子工具参数形态。"""
    if tool_name == "type_text" and isinstance(params.get("text"), str):
        redacted = dict(params)
        redacted["text"] = f"<redacted len={len(params['text'])}>"
        return redacted
    if tool_name == "run_sequence" and isinstance(params.get("steps"), list):
        redacted = dict(params)
        cleaned_steps: list[Any] = []
        for step in params["steps"]:
            if (
                isinstance(step, dict)
                and step.get("action") == "type"
                and isinstance(step.get("text"), str)
            ):
                s_copy = dict(step)
                s_copy["text"] = f"<redacted len={len(step['text'])}>"
                cleaned_steps.append(s_copy)
            else:
                cleaned_steps.append(step)
        redacted["steps"] = cleaned_steps
        return redacted
    return params


def _summarize_tool_result(result: ToolResult) -> Any:
    """提取适合落盘的工具结果摘要（避免将整幅 base64 图像写入日志文件）。"""
    if result.structured_content is not None:
        return result.structured_content

    summarized_blocks: list[Any] = []
    for block in result.content:
        if isinstance(block, mcp_types.ImageContent):
            summarized_blocks.append(
                {
                    "type": "image",
                    "mime_type": block.mime_type,
                    "base64_chars": len(block.data),
                }
            )
        elif isinstance(block, mcp_types.TextContent):
            summarized_blocks.append(block.text)
        else:
            summarized_blocks.append(
                {"type": getattr(block, "type", type(block).__name__)}
            )
    return summarized_blocks


class _OperationLogMiddleware(Middleware):
    """拦截全部 MCP tools/call 调用，将时间、参数、耗时与结果/错误记录到本地日志文件。"""

    def __init__(self, explicit_log_file: Path | None) -> None:
        self._explicit_log_file = explicit_log_file

    async def on_call_tool(
        self,
        context: MiddlewareContext[mcp_types.CallToolRequestParams],
        call_next: CallNext[mcp_types.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        logger = _ensure_operation_logger(self._explicit_log_file)
        started_iso = datetime.now(timezone.utc).isoformat()
        start_perf = time.perf_counter()
        tool_name = context.message.name
        raw_params = dict(context.message.arguments or {})
        logged_params = _redact_logged_params(tool_name, raw_params)

        try:
            result = await call_next(context)
        except Exception as exc:
            duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
            cause = exc.__cause__
            domain_exc = (
                exc
                if isinstance(exc, (ProtocolError, TransportError))
                else (
                    cause
                    if isinstance(cause, (ProtocolError, TransportError))
                    else None
                )
            )
            err_code = (
                domain_exc.code.value
                if domain_exc is not None
                else type(exc).__name__
            )
            _log_operation_event(
                logger,
                {
                    "event": "tool_call",
                    "timestamp": started_iso,
                    "tool": tool_name,
                    "params": logged_params,
                    "duration_ms": duration_ms,
                    "ok": False,
                    "error_code": err_code,
                    "error": str(exc),
                },
                level=logging.WARNING,
            )
            raise

        duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
        structured = (
            result.structured_content
            if isinstance(result.structured_content, dict)
            else None
        )
        call_ok = True
        err_code_val: str | None = None
        if structured is not None and structured.get("ok") is False:
            call_ok = False
            raw_err = structured.get("error_code")
            if isinstance(raw_err, str):
                err_code_val = raw_err

        event_payload: dict[str, Any] = {
            "event": "tool_call",
            "timestamp": started_iso,
            "tool": tool_name,
            "params": logged_params,
            "duration_ms": duration_ms,
            "ok": call_ok,
            "result": _summarize_tool_result(result),
        }
        if err_code_val is not None:
            event_payload["error_code"] = err_code_val
        _log_operation_event(
            logger,
            event_payload,
            level=logging.INFO if call_ok else logging.WARNING,
        )
        return result


def _enrich_transport_error(
    exc: TransportError,
    *,
    force_screenshot_hint: bool = False,
    extra_context: str | None = None,
) -> TransportError:
    """在保持错误码与原始消息可匹配的前提下，补齐第 4.1 节要求的截屏确认与释放状态提示。"""
    return format_safety_transport_error(
        exc,
        force_screenshot_hint=force_screenshot_hint,
        extra_context=extra_context,
    )


def _ensure_response_ok(resp: TransportResponse, cmd: str) -> None:
    if not resp.ok:
        code = resp.err or ErrorCode.INVALID_ARG
        base_msg = resp.msg or f"Device rejected command {cmd!r}"
        raise TransportError(code, f"[{code.value}] {base_msg}")


def _send_single_command(
    transport: HidTransport,
    cmd: str,
    params: dict[str, Any] | None = None,
    *,
    timeout_s: float | None = None,
) -> TransportResponse:
    """发送单条非重发串口指令并统一规整异常提示（绝不在超时/异常时重发原指令）。"""
    try:
        resp = transport.send_command(cmd, params, timeout_s=timeout_s)
    except TransportError as exc:
        raise _enrich_transport_error(exc) from exc
    _ensure_response_ok(resp, cmd)
    return resp


def _best_effort_release_all(
    transport: HidTransport,
    logger: logging.Logger,
    *,
    phase: str,
) -> bool:
    """在启动/退出/编排兜底时尽最大努力下发 release_all，任何异常均记录日志而不中断调用链。"""
    try:
        resp = transport.release_all_best_effort()
    except Exception as exc:
        _log_operation_event(
            logger,
            {
                "event": "release_all_best_effort",
                "phase": phase,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "ok": False,
                "error": str(exc),
            },
            level=logging.WARNING,
        )
        return False

    ok = bool(resp is not None and resp.ok)
    _log_operation_event(
        logger,
        {
            "event": "release_all_best_effort",
            "phase": phase,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ok": ok,
        },
        level=logging.INFO if ok else logging.WARNING,
    )
    return ok


def create_server(
    settings: Settings | None = None,
    *,
    capture: ScreenCapture | None = None,
    transport: HidTransport | None = None,
) -> FastMCP:
    """构建并注册核心及控制地图 Phase 1 MCP 工具与防卡键生命周期的 FastMCP 实例。"""
    explicit_log_file: Path | None = settings.log_file if settings is not None else None
    resolved_settings = settings if settings is not None else Settings()
    templates_root = _resolve_templates_dir(
        resolved_settings.templates_dir,
        explicit_custom=(resolved_settings.templates_dir != DEFAULT_TEMPLATES_DIR),
    )
    template_store = TemplateStore(templates_root)

    # 编排级 HID 执行锁与取消叶锁：防并发工具穿插进序列/定位-点击/拖拽，且支持 release_all 立即打断序列
    hid_exec_lock = threading.Lock()
    control_lock = threading.Lock()
    active_cancel_event: threading.Event | None = None

    owns_capture = capture is None
    owns_transport = transport is None
    owns_mock_capture = owns_capture and resolved_settings.mode == "mock"
    owns_mock_transport = owns_transport and resolved_settings.mode == "mock"

    if capture is not None:
        active_capture = capture
    elif resolved_settings.mode == "mock":
        active_capture = MockCapture(resolved_settings.mock_image_path)
    else:
        active_capture = OpenCVCapture(
            resolved_settings.capture_device_index,
            capture_width=resolved_settings.capture_width,
            capture_height=resolved_settings.capture_height,
            capture_fourcc=resolved_settings.capture_fourcc,
        )

    if transport is not None:
        active_transport = transport
    elif resolved_settings.mode == "mock":
        active_transport = MockTransport(
            active_capture if isinstance(active_capture, MockCapture) else None
        )
    else:
        active_transport = SerialTransport(
            resolved_settings.serial_port or "",
            baud_rate=resolved_settings.baud_rate,
            default_timeout_s=resolved_settings.command_timeout_s,
            release_all_retries=resolved_settings.release_all_retries,
        )

    def _ensure_owned_mock_ready() -> None:
        """兜底惰性初始化（供绕过 FastMCP lifespan 直接调用工具函数的测试路径使用）。"""
        if (
            owns_mock_capture
            and isinstance(active_capture, MockCapture)
            and not active_capture.status().ready
        ):
            active_capture.start()
        if (
            owns_mock_transport
            and isinstance(active_transport, MockTransport)
            and not active_transport.connected
        ):
            active_transport.connect()

    @lifespan
    async def _server_lifespan(_srv: FastMCP[Any]) -> AsyncIterator[dict[str, Any]]:
        op_logger = _ensure_operation_logger(explicit_log_file)
        capture_started_here = False
        transport_connected_here = False
        try:
            if owns_capture and not active_capture.status().ready:
                active_capture.start()
                capture_started_here = True
            if owns_transport:
                active_transport.connect()
                transport_connected_here = True

            startup_released = _best_effort_release_all(
                active_transport, op_logger, phase="startup"
            )
            _log_operation_event(
                op_logger,
                {
                    "event": "server_startup",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "mode": resolved_settings.mode,
                    "release_all_ok": startup_released,
                },
            )
            yield {}
        finally:
            shutdown_released = _best_effort_release_all(
                active_transport, op_logger, phase="shutdown"
            )
            if transport_connected_here:
                try:
                    active_transport.close()
                except Exception as close_tx_exc:
                    _log_operation_event(
                        op_logger,
                        {
                            "event": "transport_close_error",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "error": str(close_tx_exc),
                        },
                        level=logging.WARNING,
                    )
            if capture_started_here:
                try:
                    active_capture.close()
                except Exception as close_cap_exc:
                    _log_operation_event(
                        op_logger,
                        {
                            "event": "capture_close_error",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "error": str(close_cap_exc),
                        },
                        level=logging.WARNING,
                    )
            _log_operation_event(
                op_logger,
                {
                    "event": "server_shutdown",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "mode": resolved_settings.mode,
                    "release_all_ok": shutdown_released,
                },
            )

    mcp = FastMCP(
        "ai-peripheral-mcp",
        version=__version__,
        lifespan=_server_lifespan,
        middleware=[_OperationLogMiddleware(explicit_log_file)],
        strict_input_validation=True,
    )

    @mcp.tool()
    def screenshot(region: list[int] | None = None) -> Any:
        """获取采集卡最新画面：无参数返回全屏 JPEG（最大宽 1920px、只缩小不放大）；传入 region=[x1,y1,x2,y2]（0..1000）从原帧无损裁剪 PNG，不受全屏宽度上限限制。小字、数字核对或小控件优先用紧凑 region 框住目标文字/控件并留足上下文，按返回元数据中的 output=宽×高 核实服务端实际输出尺寸，必要时缩小框；指针工具仍使用全局 0..1000 坐标。额外一次 region 调用有往返成本，按需使用。"""
        _ensure_owned_mock_ready()
        captured = active_capture.capture_screenshot(
            region=cast(tuple[int, int, int, int] | None, region),
            full_width=resolved_settings.full_screenshot_width,
            jpeg_quality=resolved_settings.full_screenshot_jpeg_quality,
            jpeg_subsampling=JPEG_SUBSAMPLING_TO_PILLOW[
                resolved_settings.full_screenshot_jpeg_subsampling
            ],
        )
        encoded_b64 = base64.b64encode(captured.data).decode("ascii")
        image_content = mcp_types.ImageContent(
            type="image",
            data=encoded_b64,
            mime_type=captured.mime_type,
        )
        if captured.region is None:
            meta_text = (
                f"mode=full_screen | timestamp={captured.timestamp_iso} | "
                f"source={captured.source_width}x{captured.source_height} | "
                f"output={captured.width}x{captured.height} ({captured.mime_type}) | "
                "coord_space=0..1000 ((0,0)=top-left, (1000,1000)=bottom-right)"
            )
        else:
            rx1, ry1, rx2, ry2 = captured.region
            meta_text = (
                f"mode=region_crop | timestamp={captured.timestamp_iso} | "
                f"region=[{rx1}, {ry1}, {rx2}, {ry2}] | "
                f"source={captured.source_width}x{captured.source_height} | "
                f"output={captured.width}x{captured.height} ({captured.mime_type}) | "
                f"coord_space=0..1000 (cropped from normalized bounds [{rx1}..{rx2}, {ry1}..{ry2}]; "
                "pointer tools still use global 0..1000 coordinates)"
            )
        return [image_content, mcp_types.TextContent(type="text", text=meta_text)]

    @mcp.tool()
    def mouse_move(x: int, y: int) -> dict[str, Any]:
        """将光标移动到归一化坐标 (x, y)（范围 0..1000，越界自动 clamp）。"""
        hid_x, hid_y = norm_to_hid(x, y)
        _ensure_owned_mock_ready()
        with hid_exec_lock:
            _send_single_command(active_transport, "move", {"x": hid_x, "y": hid_y})
        return {
            "ok": True,
            "x": _clamp_norm(x),
            "y": _clamp_norm(y),
            "hid_x": hid_x,
            "hid_y": hid_y,
        }

    @mcp.tool()
    def mouse_click(
        x: int,
        y: int,
        button: MouseButton = "left",
        clicks: int = 1,
    ) -> dict[str, Any]:
        """移动到归一化坐标 (x, y) 并执行单击或双击。"""
        if not isinstance(button, str) or button not in _VALID_CLICK_BUTTONS:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"button must be 'left', 'right', or 'middle', got {button!r}",
            )
        if not _is_strict_int(clicks) or clicks not in (1, 2):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"clicks must be 1 or 2, got {clicks!r}",
            )
        hid_x, hid_y = norm_to_hid(x, y)
        _ensure_owned_mock_ready()
        with hid_exec_lock:
            _send_single_command(
                active_transport,
                "click",
                {"x": hid_x, "y": hid_y, "btn": button, "clicks": clicks},
            )
        return {
            "ok": True,
            "x": _clamp_norm(x),
            "y": _clamp_norm(y),
            "hid_x": hid_x,
            "hid_y": hid_y,
            "button": button,
            "clicks": clicks,
        }

    @mcp.tool()
    def mouse_drag(
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        button: DragButton = "left",
    ) -> dict[str, Any]:
        """从 (x1, y1) 按住平滑拖拽至 (x2, y2) 后释放。

        编排与防卡键分层约定：
        - 严格按 ``move(x1,y1) -> mouse_down(button) -> 线性步进 move -> mouse_up(button)`` 下发；
        - 传输层不会因 ``move`` / ``mouse_up`` 失败或 ``ok=false`` 而自动释放鼠标键，故中途任一步失败时
          若传输层尚未尝试释放（``not exc.release_all_attempted``），均由本编排层立即调用
          ``release_all_best_effort()``，且绝不自动重发原指令；
        - 当 ``mouse_down`` 超时或串口异常已由传输层完成有限次 ``release_all`` 重试并置
          ``exc.release_all_attempted=True`` 时，本编排层不再重复叠加重试。
        """
        if not isinstance(button, str) or button not in _VALID_DRAG_BUTTONS:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"drag button must be 'left' or 'right', got {button!r}",
            )
        hid_x1, hid_y1 = norm_to_hid(x1, y1)
        hid_x2, hid_y2 = norm_to_hid(x2, y2)

        cx1, cy1 = _clamp_norm(x1), _clamp_norm(y1)
        cx2, cy2 = _clamp_norm(x2), _clamp_norm(y2)
        dist_norm = math.hypot(cx2 - cx1, cy2 - cy1)
        steps = (
            1
            if (hid_x1 == hid_x2 and hid_y1 == hid_y2)
            else min(12, max(4, math.ceil(dist_norm / 80.0)))
        )

        _ensure_owned_mock_ready()
        drag_started = False
        with hid_exec_lock:
            try:
                resp = active_transport.send_command("move", {"x": hid_x1, "y": hid_y1})
                _ensure_response_ok(resp, "move")

                drag_started = True
                resp = active_transport.send_command("mouse_down", {"btn": button})
                _ensure_response_ok(resp, "mouse_down")

                for step_idx in range(1, steps + 1):
                    ratio = step_idx / steps
                    step_x = round(hid_x1 + (hid_x2 - hid_x1) * ratio)
                    step_y = round(hid_y1 + (hid_y2 - hid_y1) * ratio)
                    resp = active_transport.send_command(
                        "move", {"x": step_x, "y": step_y}
                    )
                    _ensure_response_ok(resp, "move")

                resp = active_transport.send_command("mouse_up", {"btn": button})
                _ensure_response_ok(resp, "mouse_up")
            except TransportError as exc:
                if not exc.release_all_attempted:
                    op_logger = _ensure_operation_logger(explicit_log_file)
                    rel_ok = _best_effort_release_all(
                        active_transport, op_logger, phase="mouse_drag_error"
                    )
                    exc = TransportError(
                        exc.code,
                        exc.message,
                        may_have_taken_effect=exc.may_have_taken_effect or drag_started,
                        release_all_attempted=True,
                        release_all_succeeded=rel_ok,
                    )
                drag_unmounted_ctx = (
                    "拖拽中途 OTG 可能已断开，release_all 成功仅确认固件按当时挂载状态完成本地清理及/或释放报告发送，"
                    "不证明目标机已释放按键或拖拽捕获（失败时也不能据此认定目标机状态）；"
                    "请先调用 device_status 与 screenshot 确认状态，切勿重发原拖拽，确认重挂载后由操作者或视觉确认并接受点击副作用后显式执行受控点击解卡"
                    if (drag_started and exc.code == ErrorCode.USB_NOT_MOUNTED)
                    else None
                )
                raise _enrich_transport_error(
                    exc,
                    force_screenshot_hint=drag_started or exc.may_have_taken_effect,
                    extra_context=drag_unmounted_ctx,
                ) from exc
            except Exception:
                op_logger = _ensure_operation_logger(explicit_log_file)
                _best_effort_release_all(
                    active_transport, op_logger, phase="mouse_drag_error"
                )
                raise

        return {
            "ok": True,
            "x1": cx1,
            "y1": cy1,
            "x2": cx2,
            "y2": cy2,
            "hid_x1": hid_x1,
            "hid_y1": hid_y1,
            "hid_x2": hid_x2,
            "hid_y2": hid_y2,
            "button": button,
            "steps": steps,
        }

    @mcp.tool()
    def mouse_scroll(
        delta: int,
        x: int | None = None,
        y: int | None = None,
    ) -> dict[str, Any]:
        """可选先移动到 (x, y)，再滚动滚轮（delta 范围 -127..127，正数向上、负数向下）。"""
        if (
            not _is_strict_int(delta)
            or delta < SCROLL_DELTA_MIN
            or delta > SCROLL_DELTA_MAX
        ):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"delta must be an integer in {SCROLL_DELTA_MIN}..{SCROLL_DELTA_MAX}, "
                f"got {delta!r}",
            )
        if (x is None) != (y is None):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"x and y must be provided together or both omitted, got x={x!r}, y={y!r}",
            )

        hid_coords: tuple[int, int] | None = None
        if x is not None and y is not None:
            hid_coords = norm_to_hid(x, y)

        _ensure_owned_mock_ready()
        with hid_exec_lock:
            if hid_coords is not None:
                _send_single_command(
                    active_transport,
                    "move",
                    {"x": hid_coords[0], "y": hid_coords[1]},
                )

            try:
                resp = active_transport.send_command("scroll", {"delta": delta})
                _ensure_response_ok(resp, "scroll")
            except TransportError as exc:
                raise _enrich_transport_error(
                    exc,
                    force_screenshot_hint=(hid_coords is not None)
                    or exc.may_have_taken_effect,
                ) from exc

        result: dict[str, Any] = {
            "ok": True,
            "delta": delta,
            "moved": hid_coords is not None,
        }
        if hid_coords is not None and x is not None and y is not None:
            result["x"] = _clamp_norm(x)
            result["y"] = _clamp_norm(y)
            result["hid_x"] = hid_coords[0]
            result["hid_y"] = hid_coords[1]
        return result

    @mcp.tool()
    def type_text(text: str) -> dict[str, Any]:
        """输入可打印 ASCII 文本（超 128 字符自动分片发送；含非 ASCII 字符明确报错）。"""
        chunks = chunk_ascii_text(text)
        _ensure_owned_mock_ready()

        sent_chunks = 0
        sent_chars = 0
        with hid_exec_lock:
            for chunk in chunks:
                chunk_timeout_s = (
                    resolved_settings.command_timeout_s
                    + len(chunk) * _TYPE_PER_CHAR_TIMEOUT_S
                )
                try:
                    resp = active_transport.send_command(
                        "type",
                        {"text": chunk},
                        timeout_s=chunk_timeout_s,
                    )
                    _ensure_response_ok(resp, "type")
                except TransportError as exc:
                    partial_ctx = (
                        f"已完成前 {sent_chunks}/{len(chunks)} 个分片（{sent_chars}/{len(text)} 字符）"
                        if sent_chunks > 0
                        else None
                    )
                    raise _enrich_transport_error(
                        exc,
                        force_screenshot_hint=(sent_chunks > 0)
                        or exc.may_have_taken_effect,
                        extra_context=partial_ctx,
                    ) from exc
                sent_chunks += 1
                sent_chars += len(chunk)

        return {
            "ok": True,
            "length": len(text),
            "chunks": len(chunks),
        }

    @mcp.tool()
    def key_press(keys: list[str]) -> dict[str, Any]:
        """按下并释放单个键或组合键（最多 6 键，如 ['enter']、['ctrl', 'c']、['meta', 'r']）。"""
        validated_keys = validate_hotkey(keys)
        _ensure_owned_mock_ready()
        with hid_exec_lock:
            _send_single_command(active_transport, "hotkey", {"keys": validated_keys})
        return {
            "ok": True,
            "keys": validated_keys,
        }

    @mcp.tool()
    def device_status() -> dict[str, Any]:
        """查询采集卡状态、串口连接状态、ESP32 usb_mounted 状态与固件版本。"""
        _ensure_owned_mock_ready()
        cap_st = active_capture.status()
        tx_st = active_transport.status()
        return {
            "mode": resolved_settings.mode,
            "ready": bool(
                cap_st.ready
                and tx_st.connected
                and (tx_st.usb_mounted is True)
            ),
            "capture": {
                "ready": cap_st.ready,
                "backend": cap_st.backend,
                "frame_width": cap_st.frame_width,
                "frame_height": cap_st.frame_height,
                "detail": cap_st.detail,
            },
            "transport": {
                "connected": tx_st.connected,
                "backend": tx_st.backend,
                "usb_mounted": tx_st.usb_mounted,
                "uptime_ms": tx_st.uptime_ms,
                "fw_version": tx_st.fw_version,
                "detail": tx_st.detail,
            },
        }

    @mcp.tool()
    def release_all() -> dict[str, Any]:
        """紧急释放所有键盘与鼠标按键（异常卡键兜底；成功仅确认固件按当时挂载状态完成本地清理及/或释放报告发送，不证明目标机已释放按键或拖拽捕获；失败时也不能据此认定目标机状态）。"""
        _ensure_owned_mock_ready()
        with control_lock:
            if active_cancel_event is not None:
                active_cancel_event.set()
        with hid_exec_lock:
            resp = active_transport.release_all_best_effort()
        if resp is None or not resp.ok:
            code = (
                resp.err
                if (resp is not None and resp.err is not None)
                else ErrorCode.SERIAL_DISCONNECTED
            )
            raise TransportError(
                code,
                f"[{code.value}] Failed to confirm release_all delivery to device "
                f"({_RELEASE_ALL_UNCONFIRMED_GUIDANCE})",
                release_all_attempted=True,
                release_all_succeeded=False,
            )
        return {"ok": True}

    def _capture_diagnostic_image(region: list[int] | None = None) -> mcp_types.ImageContent | None:
        """尽力截取一张诊断截图（抓图失败时返回 None，绝不掩盖原始失败原因）。"""
        try:
            captured = active_capture.capture_screenshot(
                region=cast(tuple[int, int, int, int] | None, region),
                full_width=resolved_settings.full_screenshot_width,
                jpeg_quality=resolved_settings.full_screenshot_jpeg_quality,
                jpeg_subsampling=JPEG_SUBSAMPLING_TO_PILLOW[
                    resolved_settings.full_screenshot_jpeg_subsampling
                ],
            )
            return mcp_types.ImageContent(
                type="image",
                data=base64.b64encode(captured.data).decode("ascii"),
                mime_type=captured.mime_type,
            )
        except Exception:
            return None

    @mcp.tool()
    def capture_template(
        template_id: str,
        region: list[int],
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """从当前采集原帧无损裁剪 region=[x1,y1,x2,y2] 并保存为受控模板 template_id（自动拦截纯色低方差区域）。"""
        _ensure_owned_mock_ready()
        frame_meta = active_capture.get_latest_frame_meta()
        saved = template_store.save_from_frame(
            template_id,
            frame_meta.frame,
            region,
            overwrite=overwrite,
        )
        return {
            "ok": True,
            "template_id": saved.template_id,
            "size": [saved.width, saved.height],
            "frame_size": [saved.frame_width, saved.frame_height],
            "region": list(saved.region),
            "std": round(saved.std, 3),
            "frame_meta": {
                "session_gen": frame_meta.session_gen,
                "grab_seq": frame_meta.grab_seq,
                "captured_monotonic": round(frame_meta.captured_monotonic, 6),
            },
        }

    @mcp.tool()
    def locate_template(
        template_id: str,
        search_region: list[int] | None = None,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
        ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
    ) -> dict[str, Any]:
        """在当前原帧或 search_region 内只读匹配受控模板 template_id，返回 found/not_found/ambiguous 与全局 0..1000 坐标。"""
        loaded = template_store.load_template(template_id)
        _ensure_owned_mock_ready()
        frame_meta = active_capture.get_latest_frame_meta()
        mres = match_template(
            frame_meta.frame,
            loaded.image_bgr,
            search_region=search_region,
            threshold=threshold,
            ambiguity_margin=ambiguity_margin,
        )
        return {
            "ok": mres.status == "found",
            "status": mres.status,
            "template_id": loaded.template_id,
            "score": round(mres.score, 5),
            "second_best_score": (
                round(mres.second_best_score, 5)
                if mres.second_best_score is not None
                else None
            ),
            "center_norm": list(mres.center_norm) if mres.center_norm is not None else None,
            "center_pixel": list(mres.center_pixel) if mres.center_pixel is not None else None,
            "bbox_pixel": list(mres.bbox_pixel) if mres.bbox_pixel is not None else None,
            "frame_size": [mres.frame_width, mres.frame_height],
            "template_size": [mres.template_width, mres.template_height],
            "frame_meta": {
                "session_gen": frame_meta.session_gen,
                "grab_seq": frame_meta.grab_seq,
                "captured_monotonic": round(frame_meta.captured_monotonic, 6),
            },
        }

    @mcp.tool()
    def wait_for_condition(
        mode: str,
        region: list[int] | None = None,
        search_region: list[int] | None = None,
        template_id: str | None = None,
        timeout_ms: int = DEFAULT_WAIT_TIMEOUT_MS,
        poll_ms: int = DEFAULT_WAIT_POLL_MS,
        settle_delay_ms: int = 0,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
        ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
        pixel_diff_threshold: int = DEFAULT_PIXEL_DIFF_THRESHOLD,
        min_changed_ratio: float = 0.01,
        max_changed_ratio: float = 0.005,
        stable_frames: int = 3,
        stable_ms: int = 300,
        require_initial_change: bool = False,
        include_screenshot_on_failure: bool = False,
    ) -> Any:
        """无大模型轮询屏幕条件：screen_stable / region_changed / template_present / template_absent（不持有串口锁，仅计新 grab_seq 帧）。"""
        if not isinstance(include_screenshot_on_failure, bool):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"include_screenshot_on_failure must be a bool, got {include_screenshot_on_failure!r}",
            )
        spec = parse_wait_spec(
            {
                "mode": mode,
                "region": region,
                "search_region": search_region,
                "template_id": template_id,
                "timeout_ms": timeout_ms,
                "poll_ms": poll_ms,
                "settle_delay_ms": settle_delay_ms,
                "threshold": threshold,
                "ambiguity_margin": ambiguity_margin,
                "pixel_diff_threshold": pixel_diff_threshold,
                "min_changed_ratio": min_changed_ratio,
                "max_changed_ratio": max_changed_ratio,
                "stable_frames": stable_frames,
                "stable_ms": stable_ms,
                "require_initial_change": require_initial_change,
            },
            template_store=template_store,
        )
        _ensure_owned_mock_ready()
        wres = run_wait_for_condition(active_capture, spec)
        payload = wres.to_public_dict()
        if not wres.ok and include_screenshot_on_failure:
            diag_img = _capture_diagnostic_image(
                list(spec.region) if spec.region is not None else None
            )
            if diag_img is not None:
                return ToolResult(
                    content=[
                        mcp_types.TextContent(
                            type="text",
                            text=json.dumps(payload, ensure_ascii=False),
                        ),
                        diag_img,
                    ],
                    structured_content=payload,
                )
        return payload

    @mcp.tool()
    def run_sequence(
        steps: list[dict[str, Any]],
        max_duration_s: float | None = None,
        expected_resolution: list[int] | None = None,
        max_frame_age_s: float = DEFAULT_MAX_FRAME_AGE_S,
        include_screenshot_on_failure: bool = True,
    ) -> Any:
        """在编排级 HID 锁内执行有界线性微宏（严格坐标 0..1000、单调截止时间、失败即停且绝不重发）。"""
        if not isinstance(include_screenshot_on_failure, bool):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"include_screenshot_on_failure must be a bool, got {include_screenshot_on_failure!r}",
            )
        effective_max_duration = resolved_settings.max_sequence_duration_s
        if max_duration_s is not None:
            if (
                isinstance(max_duration_s, bool)
                or not isinstance(max_duration_s, (int, float))
                or not math.isfinite(max_duration_s)
                or max_duration_s <= 0.0
            ):
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"max_duration_s must be a finite positive number, got {max_duration_s!r}",
                )
            effective_max_duration = min(
                float(max_duration_s), resolved_settings.max_sequence_duration_s
            )

        if (
            isinstance(max_frame_age_s, bool)
            or not isinstance(max_frame_age_s, (int, float))
            or not math.isfinite(max_frame_age_s)
            or max_frame_age_s <= 0.0
        ):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"max_frame_age_s must be a finite positive number, got {max_frame_age_s!r}",
            )

        parsed_res: tuple[int, int] | None = None
        if expected_resolution is not None:
            if (
                not isinstance(expected_resolution, list)
                or len(expected_resolution) != 2
                or not _is_strict_int(expected_resolution[0])
                or not _is_strict_int(expected_resolution[1])
                or expected_resolution[0] <= 0
                or expected_resolution[1] <= 0
            ):
                raise ProtocolError(
                    ErrorCode.INVALID_ARG,
                    f"expected_resolution must be [width, height] of positive integers, got {expected_resolution!r}",
                )
            parsed_res = (expected_resolution[0], expected_resolution[1])

        validated_steps = validate_sequence_steps(
            steps,
            template_store=template_store,
            max_steps=resolved_settings.max_sequence_steps,
        )
        _ensure_owned_mock_ready()

        t_queued = time.monotonic()
        cancel_event = threading.Event()
        op_logger = _ensure_operation_logger(explicit_log_file)
        with hid_exec_lock:
            nonlocal active_cancel_event
            with control_lock:
                active_cancel_event = cancel_event
            try:
                outcome = execute_sequence(
                    validated_steps,
                    capture=active_capture,
                    transport=active_transport,
                    command_timeout_s=resolved_settings.command_timeout_s,
                    max_duration_s=effective_max_duration,
                    expected_resolution=parsed_res,
                    max_frame_age_s=float(max_frame_age_s),
                    stop_event=cancel_event,
                    release_all_fn=lambda: _best_effort_release_all(
                        active_transport, op_logger, phase="run_sequence_error"
                    ),
                    started_monotonic=t_queued,
                )
            finally:
                with control_lock:
                    if active_cancel_event is cancel_event:
                        active_cancel_event = None

        payload = outcome.to_public_dict()
        if not outcome.ok and include_screenshot_on_failure:
            diag_img = _capture_diagnostic_image(None)
            if diag_img is not None:
                return ToolResult(
                    content=[
                        mcp_types.TextContent(
                            type="text",
                            text=json.dumps(payload, ensure_ascii=False),
                        ),
                        diag_img,
                    ],
                    structured_content=payload,
                )
        return payload

    return mcp


class _InterruptibleStdinRelay:
    """在 POSIX 下桥接真实 stdin 与 fd 0，使 SIGINT/SIGTERM 可立即向 stdio_server 投递 EOF。

    背景：``mcp.server.stdio.stdio_server`` 内部通过 ``anyio.wrap_file`` 在后台线程调用阻塞式
    ``readline()``（``abandon_on_cancel=False``），且 ``FastMCP.run_stdio_async`` 将
    ``stdio_server()`` 嵌套在 ``_lifespan_manager()`` 之内。若客户端保持 stdin 打开时收到
    ``SIGTERM``，单纯 ``task.cancel()`` 会永久卡死在等待 ``readline()`` 线程返回上，导致
    lifespan 的 ``finally``（退出前 ``release_all`` 与 ``server_shutdown`` 日志）无法执行。

    通过自唤醒管道 + 转发管道接管 ``fd 0``：信号到达时唤醒转发线程并关闭唯一写端 ``relay_w``，
    ``stdio_server`` 立即读到 OS 级 EOF 自然退出，从而在有限时间内完整执行 lifespan 清理且无残留挂起线程。

    已知能力边界（不影响 POSIX 常规退出路径）：
    - Windows 下 ``selectors`` 不支持匿名管道，本转发器退化为空操作，Windows 信号退出待后续独立验证；
    - 若启动前 ``fd 0`` 不可复制或建管失败，静默退回原生 ``stdin``（此时仍受底层阻塞读限制）；
    - 单次 ``SIGTERM`` 优雅跑完清理并以 ``0`` 退出；若清理中途再次收到未被事件循环拦截的强制信号，可能按信号退出码终止。
    """

    def __init__(self) -> None:
        self._active = False
        self._stop_event = threading.Event()
        self._upstream_fd: int | None = None
        self._relay_w: int | None = None
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._thread: threading.Thread | None = None
        self._close_lock = threading.Lock()

    def __enter__(self) -> _InterruptibleStdinRelay:
        if sys.platform == "win32":
            return self
        try:
            os.fstat(0)
            upstream_fd = fcntl.fcntl(0, fcntl.F_DUPFD_CLOEXEC, 3)
        except OSError:
            return self

        relay_r = -1
        relay_w = -1
        wake_r = -1
        wake_w = -1
        try:
            relay_r, relay_w = os.pipe()
            wake_r, wake_w = os.pipe()
            os.set_blocking(upstream_fd, False)
            os.set_blocking(relay_w, False)
            os.set_blocking(wake_r, False)
            os.set_blocking(wake_w, False)
            os.dup2(relay_r, 0)
            os.close(relay_r)
            relay_r = -1
        except OSError:
            for fd in (relay_r, relay_w, wake_r, wake_w, upstream_fd):
                if fd >= 0:
                    with suppress(OSError):
                        os.close(fd)
            return self

        self._upstream_fd = upstream_fd
        self._relay_w = relay_w
        self._wake_r = wake_r
        self._wake_w = wake_w
        self._active = True
        self._thread = threading.Thread(
            target=self._pump_loop,
            name="ai-peripheral-stdin-relay",
            daemon=True,
        )
        self._thread.start()
        return self

    def _close_relay_w(self) -> None:
        with self._close_lock:
            if self._relay_w is not None:
                fd = self._relay_w
                self._relay_w = None
                with suppress(OSError):
                    os.close(fd)

    def request_stop(self) -> None:
        """从信号回调或退出路径触发：立即唤醒转发循环并关闭 relay_w 投递 EOF。"""
        self._stop_event.set()
        if not self._active:
            return
        wake_w = self._wake_w
        if wake_w is not None:
            with suppress(OSError):
                os.write(wake_w, b"\x01")

    def _pump_loop(self) -> None:
        assert self._upstream_fd is not None
        assert self._wake_r is not None
        upstream_fd = self._upstream_fd
        wake_r = self._wake_r

        sel = selectors.DefaultSelector()
        try:
            sel.register(wake_r, selectors.EVENT_READ)
            sel.register(upstream_fd, selectors.EVENT_READ)

            while not self._stop_event.is_set():
                ready = sel.select()
                upstream_readable = False
                for key, _mask in ready:
                    if key.fd == wake_r:
                        return
                    if key.fd == upstream_fd:
                        upstream_readable = True

                if not upstream_readable:
                    continue

                try:
                    chunk = os.read(upstream_fd, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    return

                if not chunk:
                    return

                if not self._write_all_or_stop(chunk, wake_r):
                    return
        finally:
            with suppress(Exception):
                sel.close()
            self._close_relay_w()

    def _write_all_or_stop(self, data: bytes, wake_r: int) -> bool:
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            if self._stop_event.is_set():
                return False
            relay_w = self._relay_w
            if relay_w is None:
                return False
            try:
                written = os.write(relay_w, view[offset:])
                if written <= 0:
                    return False
                offset += written
            except BlockingIOError:
                wsel = selectors.DefaultSelector()
                try:
                    wsel.register(wake_r, selectors.EVENT_READ)
                    wsel.register(relay_w, selectors.EVENT_WRITE)
                    events = wsel.select()
                    if any(k.fd == wake_r for k, _ in events):
                        return False
                except OSError:
                    return False
                finally:
                    with suppress(Exception):
                        wsel.close()
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                return False
        return True

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._active:
            return
        self.request_stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._close_relay_w()

        if self._upstream_fd is not None:
            with suppress(OSError):
                os.dup2(self._upstream_fd, 0)
            with suppress(OSError):
                os.close(self._upstream_fd)
            self._upstream_fd = None

        for attr in ("_wake_r", "_wake_w"):
            fd = getattr(self, attr)
            if fd is not None:
                setattr(self, attr, None)
                with suppress(OSError):
                    os.close(fd)
        self._active = False


def main() -> None:
    """CLI 入口：加载环境变量配置、初始化本地文件日志并启动 FastMCP stdio 服务。

    未设置 ``PERIPHERAL_LOG_FILE`` 时，默认日志锚定到用户状态目录；若该环境变量已显式设置
    （包括设为与默认哨兵相同的 ``logs/ai_peripheral_mcp.log``），则按用户指定路径解析。
    """
    raw_log_env = os.environ.get(ENV_LOG_FILE, "")
    explicit_custom_log = bool(isinstance(raw_log_env, str) and raw_log_env.strip())

    settings = load_settings()
    _configure_logging_internal(
        settings.log_file,
        explicit_custom=explicit_custom_log,
    )
    server = create_server(settings)

    with _InterruptibleStdinRelay() as stdin_relay:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        main_task = loop.create_task(server.run_stdio_async(show_banner=False))
        fallback_cancel_handle: asyncio.TimerHandle | None = None

        if threading.current_thread() is threading.main_thread():

            def _initiate_graceful_stop() -> None:
                nonlocal fallback_cancel_handle
                # 1. 先关闭桥接 stdin 写端投递真实 EOF，解除 stdio_server 的阻塞 readline()
                stdin_relay.request_stop()
                # 2. 若仍有慢速工具调用未随 EOF 立即结束，短暂宽限后取消主任务（此时 stdin 已 EOF，不会卡死）
                if fallback_cancel_handle is None and not main_task.done():
                    fallback_cancel_handle = loop.call_later(
                        0.5,
                        lambda: None if main_task.done() else main_task.cancel(),
                    )

            for sig_name in ("SIGINT", "SIGTERM"):
                sig = getattr(signal, sig_name, None)
                if sig is None:
                    continue
                with suppress(NotImplementedError, RuntimeError):
                    loop.add_signal_handler(sig, _initiate_graceful_stop)

        try:
            loop.run_until_complete(main_task)
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
        finally:
            if fallback_cancel_handle is not None:
                fallback_cancel_handle.cancel()
            with suppress(Exception):
                loop.run_until_complete(loop.shutdown_asyncgens())
            with suppress(Exception):
                loop.run_until_complete(loop.shutdown_default_executor())
            asyncio.set_event_loop(None)
            loop.close()


if __name__ == "__main__":
    main()
