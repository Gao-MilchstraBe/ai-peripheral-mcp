"""HidTransport 抽象接口与第 4.1 节安全语义公共约束。

详见docs/design-v0.1.md 第 4.1 节：
1. 严格互斥、禁止自动重发：发生 ``SERIAL_TIMEOUT`` 或串口/协议异常时，绝不自动重发非幂等原指令，
   并向调用方附带禁止重发原指令、先调用 ``screenshot`` 确认画面状态及仅允许走受控恢复路径的提示；
2. 分层防卡键补释放：
   - **传输层职责**：单帧可能在中途留下按下态的指令集合 ``PRESS_STATE_COMMANDS``
     （``click`` / ``type`` / ``hotkey`` / ``mouse_down``）发生超时或传输异常时，
     传输层立即在当前同步会话内尽最大努力补发 ``release_all``（允许 ``0..5`` 次有限重试），
     并在抛出的 ``TransportError`` 上标记 ``release_all_attempted=True`` 与
     ``release_all_succeeded=True/False``；``move`` / ``mouse_up`` / ``scroll`` / ``ping``
     等单帧指令不在传输层自动补释放；
   - **编排层职责**：``mouse_drag`` 等多步组合动作中途任一步失败（含 ``mouse_down`` 之后的步进
     ``move``、最后的 ``mouse_up`` 以及固件返回 ``ok=false``）时，若传输层尚未尝试补释放
     （``not exc.release_all_attempted``），由 ``server.py`` 编排层立即补发 ``release_all``，
     避免两层叠加重试；
3. 严禁跨调用同 ``id`` 幂等去重：串口 ``id`` 仅由 Python 桥在每次物理发送时单调递增生成，仅用于匹配单次应答。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

from ai_peripheral_mcp.config import MAX_RELEASE_ALL_RETRIES
from ai_peripheral_mcp.protocol import (
    ErrorCode,
    ProtocolError,
    TransportError,
    TransportResponse,
)

# 可能在单条指令执行中途留下按下态的底层串口指令集合（传输层自动补释放边界）
PRESS_STATE_COMMANDS: frozenset[str] = frozenset(
    {"click", "type", "hotkey", "mouse_down"}
)

# 第 4.1 节规定的标准安全提示文案
SCREENSHOT_CONFIRM_HINT = (
    "原动作可能已生效，禁止重发原指令；请先调用 screenshot 确认当前画面状态，"
    "如需解除残留按键或拖拽捕获，仅允许走受控恢复路径（如先调用 release_all 清理固件态，"
    "再在视觉确认并接受点击副作用后执行一次受控点击，无法判断时交人工处理）"
)
RELEASE_ALL_UNCONFIRMED_HINT = (
    "补发 release_all 未确认送达，已停止重试并交由固件看门狗兜底"
)

# 可测失败注入钩子签名：接收已编码发送的请求帧字典（含递增 id 与 cmd），
# 可返回 None（走正常收发）、bytes（模拟底层串口读回的原始行/残帧/空超时 b""）或异常实例（或直接 raise）。
FaultInjector = Callable[[dict[str, Any]], BaseException | bytes | None]


def should_auto_release_on_error(cmd: str) -> bool:
    """判断单帧指令在超时或串口异常时是否应由传输层立即自动补发 ``release_all``。"""
    return cmd in PRESS_STATE_COMMANDS


def validate_release_all_retries(retries: Any) -> int:
    """校验 ``release_all`` 异常补发最大重试次数（严格整数 ``0..MAX_RELEASE_ALL_RETRIES``）。"""
    if (
        not isinstance(retries, int)
        or isinstance(retries, bool)
        or retries < 0
        or retries > MAX_RELEASE_ALL_RETRIES
    ):
        raise ValueError(
            f"release_all_retries must be an integer in 0..{MAX_RELEASE_ALL_RETRIES}, "
            f"got {retries!r}"
        )
    return retries


def validate_command_envelope(
    cmd: str,
    params: dict[str, Any] | None,
    timeout_s: float | None,
) -> None:
    """统一校验 ``send_command`` 入参合法性（禁止外部传入保留字段 ``id`` / ``cmd``）。"""
    if not isinstance(cmd, str) or not cmd.strip():
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"cmd must be a non-empty string, got {cmd!r}",
        )
    if params is not None:
        if not isinstance(params, dict):
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"params must be a dict or None, got {type(params).__name__}",
            )
        if "id" in params or "cmd" in params:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                "params must not override reserved 'id' or 'cmd' fields",
            )
    if timeout_s is not None and (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0.0
    ):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"timeout_s must be a finite positive number or None, got {timeout_s!r}",
        )


def format_safety_transport_error(
    exc: TransportError,
    *,
    force_screenshot_hint: bool = False,
    extra_context: str | None = None,
) -> TransportError:
    """在保留错误码与原始消息可匹配性的前提下，幂等补齐截屏确认与释放未送达提示。"""
    if exc.write_started is False:
        effective_may_have_taken_effect = False
    else:
        effective_may_have_taken_effect = (
            exc.may_have_taken_effect
            or force_screenshot_hint
            or exc.code == ErrorCode.SERIAL_TIMEOUT
        )

    notes: list[str] = []
    if extra_context and extra_context not in exc.message:
        notes.append(extra_context)
    if (
        effective_may_have_taken_effect
        and SCREENSHOT_CONFIRM_HINT not in exc.message
    ):
        notes.append(SCREENSHOT_CONFIRM_HINT)
    if (
        exc.release_all_attempted
        and exc.release_all_succeeded is False
        and RELEASE_ALL_UNCONFIRMED_HINT not in exc.message
    ):
        notes.append(RELEASE_ALL_UNCONFIRMED_HINT)

    if not notes and effective_may_have_taken_effect == exc.may_have_taken_effect:
        return exc

    enriched_msg = (
        f"{exc.message}（{'；'.join(notes)}）" if notes else exc.message
    )
    return TransportError(
        exc.code,
        enriched_msg,
        may_have_taken_effect=effective_may_have_taken_effect,
        release_all_attempted=exc.release_all_attempted,
        release_all_succeeded=exc.release_all_succeeded,
        write_started=exc.write_started,
    )


@dataclass(frozen=True)
class TransportStatus:
    """传输层与固件状态（供 device_status 工具查询）。"""

    connected: bool
    backend: str
    usb_mounted: bool | None = None
    uptime_ms: int | None = None
    fw_version: str | None = None
    detail: str = ""


class HidTransport(ABC):
    """控制机到 ESP32-S3 的指令传输抽象。"""

    # 仅在实现确实于真正写出底层字节之前调用 pre_write_check 时设为 True（不可逆边门禁依赖）
    supports_pre_write_check: bool = False

    @abstractmethod
    def connect(self) -> None:
        """建立连接（real 模式须先设 DTR/RTS=False 再 open，且连上后补发 release_all）。"""

    @abstractmethod
    def close(self) -> None:
        """关闭连接（退出前尽最大努力补发 release_all）。"""

    @abstractmethod
    def send_command(
        self,
        cmd: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        pre_write_check: Callable[[], None] | None = None,
        deadline_monotonic: float | None = None,
        final_write_guard: Callable[[], None] | None = None,
    ) -> TransportResponse:
        """发送单条 JSONL 指令并同步等待回执。

        注意：非幂等指令超时或异常时绝不可自动重发；
        若 cmd 属于 PRESS_STATE_COMMANDS，异常后立即触发有限次重试的 release_all。
        可选 ``pre_write_check`` 在所有写前准备/重连完成后调用（可阻塞）；
        可选 ``deadline_monotonic`` 用于在 hook 完成后重新按绝对截止时间收紧读写超时；
        可选 ``final_write_guard`` 在最后一次串口超时配置之后、真正写出字节之前做轻量复检。
        """

    @abstractmethod
    def release_all_best_effort(self) -> TransportResponse | None:
        """尽最大努力发送 release_all（允许有限次重试），全部失败返回 None。"""

    @abstractmethod
    def status(self) -> TransportStatus:
        """查询连接状态，并在已连接时通过 ping 获取 usb_mounted / uptime_ms / fw。"""
