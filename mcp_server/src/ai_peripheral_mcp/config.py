"""运行配置加载（Mock 驱动 vs 真实硬件驱动）。

详见docs/design-v0.1.md 第 3、4.1、5、6 节。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Literal, TypeGuard, cast

PeripheralMode = Literal["mock", "real"]
JpegSubsampling = Literal["420", "444"]

VALID_MODES: frozenset[str] = frozenset({"mock", "real"})
VALID_JPEG_SUBSAMPLINGS: frozenset[str] = frozenset({"420", "444"})
JPEG_SUBSAMPLING_TO_PILLOW: dict[JpegSubsampling, int] = {"420": 2, "444": 0}

# 默认配置与边界常量（对照设计文档第 4.1、5、6 节）
DEFAULT_MODE: PeripheralMode = "mock"
DEFAULT_BAUD_RATE = 115200
DEFAULT_COMMAND_TIMEOUT_S = 3.0
DEFAULT_RELEASE_ALL_RETRIES = 2
MAX_RELEASE_ALL_RETRIES = 5
DEFAULT_CAPTURE_DEVICE_INDEX = 0
DEFAULT_CAPTURE_WIDTH = 1920
DEFAULT_CAPTURE_HEIGHT = 1080
# 当前本机采集卡的实测默认起点（兼顾 USB2/USB3 采集卡高分辨率带宽），非通用最优；可通过环境变量切换（如 YUYV）
DEFAULT_CAPTURE_FOURCC = "MJPG"
DEFAULT_FULL_SCREENSHOT_WIDTH = 1920
DEFAULT_FULL_SCREENSHOT_JPEG_QUALITY = 80
DEFAULT_FULL_SCREENSHOT_JPEG_SUBSAMPLING: JpegSubsampling = "420"
# 默认日志相对子路径（哨兵）。config 层保持该相对 Path 不变；未显式自定义时，
# 由运行期日志层锚定到用户状态目录下的同一相对文件，见系统设计第 5 节。
# Linux: $XDG_STATE_HOME/ai-peripheral-mcp/logs/ai_peripheral_mcp.log
#   （未设置或相对的 XDG_STATE_HOME 回退到 ~/.local/state/ai-peripheral-mcp/logs/ai_peripheral_mcp.log）；
# macOS: ~/Library/Application Support/ai-peripheral-mcp/logs/ai_peripheral_mcp.log；
# Windows: %LOCALAPPDATA%\ai-peripheral-mcp\logs\ai_peripheral_mcp.log。
DEFAULT_LOG_FILE = Path("logs/ai_peripheral_mcp.log")
DEFAULT_TEMPLATES_DIR = Path("templates")
DEFAULT_MAX_SEQUENCE_STEPS = 20
HARD_MAX_SEQUENCE_STEPS = 100
DEFAULT_MAX_SEQUENCE_DURATION_S = 20.0
HARD_MAX_SEQUENCE_DURATION_S = 60.0
# 控制地图（Phase 2）：受控地图资产根目录与单次 map_run 允许的最大边数。
DEFAULT_MAPS_DIR = Path("maps")
DEFAULT_MAX_MAP_EDGES = 5
HARD_MAX_MAP_EDGES = 10

# 环境变量名常量
ENV_MODE = "PERIPHERAL_MODE"
ENV_SERIAL_PORT = "PERIPHERAL_SERIAL_PORT"
ENV_BAUD_RATE = "PERIPHERAL_BAUD_RATE"
ENV_COMMAND_TIMEOUT_S = "PERIPHERAL_COMMAND_TIMEOUT_S"
ENV_RELEASE_ALL_RETRIES = "PERIPHERAL_RELEASE_ALL_RETRIES"
ENV_CAPTURE_INDEX = "PERIPHERAL_CAPTURE_INDEX"
ENV_CAPTURE_WIDTH = "PERIPHERAL_CAPTURE_WIDTH"
ENV_CAPTURE_HEIGHT = "PERIPHERAL_CAPTURE_HEIGHT"
ENV_CAPTURE_FOURCC = "PERIPHERAL_CAPTURE_FOURCC"
ENV_FULL_SCREENSHOT_WIDTH = "PERIPHERAL_FULL_SCREENSHOT_WIDTH"
ENV_FULL_SCREENSHOT_JPEG_QUALITY = "PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY"
ENV_FULL_SCREENSHOT_JPEG_SUBSAMPLING = "PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"
ENV_MOCK_IMAGE = "PERIPHERAL_MOCK_IMAGE"
ENV_LOG_FILE = "PERIPHERAL_LOG_FILE"
ENV_TEMPLATES_DIR = "PERIPHERAL_TEMPLATES_DIR"
ENV_MAX_SEQUENCE_STEPS = "PERIPHERAL_MAX_SEQUENCE_STEPS"
ENV_MAX_SEQUENCE_DURATION_S = "PERIPHERAL_MAX_SEQUENCE_DURATION_S"
ENV_MAPS_DIR = "PERIPHERAL_MAPS_DIR"
ENV_MAX_MAP_EDGES = "PERIPHERAL_MAX_MAP_EDGES"

_ASCII_UPPER_ALNUM: frozenset[str] = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


class ConfigError(ValueError):
    """运行配置解析或合法性校验错误。"""


def _is_strict_int(value: Any) -> TypeGuard[int]:
    """判断是否为严格整数（排除 bool 子类）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_file_path(
    path: Path,
    field_name: str,
    *,
    raw_hint: str | None = None,
) -> None:
    """校验路径对象指向合法文件路径表示（非空、无 NUL 字节、非纯目录指代）。

    注：配置层仅做纯语法与语义合法性校验，不触碰真实文件系统或创建目录。
    """
    raw_str = str(path)
    display = raw_hint if raw_hint is not None else raw_str
    if "\x00" in raw_str or (raw_hint is not None and "\x00" in raw_hint):
        raise ConfigError(f"{field_name} must not contain NUL bytes")
    if raw_hint is not None and raw_hint.endswith(("/", "\\")):
        raise ConfigError(
            f"{field_name} must point to a file rather than a directory, got {display!r}"
        )
    if not raw_str.strip() or not path.name or not path.name.strip() or path.name in {".", ".."}:
        raise ConfigError(
            f"{field_name} must be a valid file path, got {display!r}"
        )


def _validate_dir_path(path: Path, field_name: str) -> None:
    """校验目录路径表示合法（非空、非裸 '.'/''、无 NUL 字节）。"""
    raw_str = str(path)
    if "\x00" in raw_str:
        raise ConfigError(f"{field_name} must not contain NUL bytes")
    if not raw_str.strip() or path == Path("."):
        raise ConfigError(f"{field_name} must be a valid directory path, got {raw_str!r}")


def _get_non_empty_env(env: Mapping[str, str], name: str) -> str | None:
    """读取非模式类可选环境变量。

    未设置、空串或纯空白均按“未设置”返回 ``None``（兼容 MCP 客户端配置模板将未用变量留空的习惯；
    代价是空串与未设置不再区分，直接回退默认值）；非字符串或含 NUL 字节则报 ``ConfigError``。
    """
    if name not in env:
        return None
    raw = env[name]
    if not isinstance(raw, str):
        raise ConfigError(f"{name} must be a string, got {type(raw).__name__}")
    if "\x00" in raw:
        raise ConfigError(f"{name} must not contain NUL bytes")
    stripped = raw.strip()
    if not stripped:
        return None
    return stripped


def _parse_int_env(env: Mapping[str, str], name: str, default: int) -> int:
    """解析十进制整数环境变量（拒绝布尔、浮点、下划线分隔与非 ASCII 数字）。"""
    stripped = _get_non_empty_env(env, name)
    if stripped is None:
        return default
    raw = env[name]
    if not stripped.isascii() or "_" in stripped:
        raise ConfigError(f"{name} must be a base-10 integer, got {raw!r}")
    try:
        return int(stripped, 10)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _parse_float_env(env: Mapping[str, str], name: str, default: float) -> float:
    """解析有限浮点数环境变量（拒绝 NaN / Infinity、下划线分隔与非 ASCII 数字）。"""
    stripped = _get_non_empty_env(env, name)
    if stripped is None:
        return default
    raw = env[name]
    if not stripped.isascii() or "_" in stripped:
        raise ConfigError(f"{name} must be a finite number, got {raw!r}")
    try:
        value = float(stripped)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ConfigError(f"{name} must be a finite number, got {raw!r}")
    return value


def _parse_path_env(env: Mapping[str, str], name: str) -> Path | None:
    """解析文件路径环境变量；未设置或空串/纯空白返回 None，目录指代或非法路径明确报错。"""
    stripped = _get_non_empty_env(env, name)
    if stripped is None:
        return None
    path = Path(stripped)
    _validate_file_path(path, name, raw_hint=stripped)
    return path


def _validate_capture_fourcc(value: Any, field_name: str) -> str:
    """校验 4 位大写 ASCII 字母/数字 FourCC（如 'MJPG'、'YUYV'）。"""
    if (
        not isinstance(value, str)
        or len(value) != 4
        or not value.isascii()
        or any(ch not in _ASCII_UPPER_ALNUM for ch in value)
    ):
        raise ConfigError(
            f"{field_name} must be a 4-character uppercase ASCII FourCC "
            f"(e.g. 'MJPG', 'YUYV'), got {value!r}"
        )
    return value


@dataclass(frozen=True)
class Settings:
    """MCP 桥运行配置。"""

    mode: PeripheralMode = DEFAULT_MODE

    # 串口配置（real 模式）
    serial_port: str | None = None
    baud_rate: int = DEFAULT_BAUD_RATE
    command_timeout_s: float = DEFAULT_COMMAND_TIMEOUT_S
    release_all_retries: int = DEFAULT_RELEASE_ALL_RETRIES

    # 采集卡与截图配置（capture_width/height/fourcc 仅用于服务端默认采集路径的初始协商）
    capture_device_index: int = DEFAULT_CAPTURE_DEVICE_INDEX
    capture_width: int = DEFAULT_CAPTURE_WIDTH
    capture_height: int = DEFAULT_CAPTURE_HEIGHT
    capture_fourcc: str = DEFAULT_CAPTURE_FOURCC
    full_screenshot_width: int = DEFAULT_FULL_SCREENSHOT_WIDTH
    full_screenshot_jpeg_quality: int = DEFAULT_FULL_SCREENSHOT_JPEG_QUALITY
    mock_image_path: Path | None = None

    # 日志配置（绝不向 stdout 打印）。未自定义时本字段保持默认相对哨兵
    # logs/ai_peripheral_mcp.log，由运行期日志层锚定到用户状态目录；
    # 显式传入与哨兵不同的路径时，展开 ~ 后绝对路径原样使用、相对路径按 Path.cwd() 解析。
    # 直接构造 Settings(log_file=DEFAULT_LOG_FILE) 与默认值无法区分，仍按未自定义处理；
    # 若要把同一相对路径按工作目录解析，须通过环境变量 PERIPHERAL_LOG_FILE 显式设置（见 server.main()）。
    log_file: Path = DEFAULT_LOG_FILE
    # 全屏 JPEG 色度采样实验开关（追加在末位，保持既有 13 个字段的位置参数兼容）
    full_screenshot_jpeg_subsampling: JpegSubsampling = (
        DEFAULT_FULL_SCREENSHOT_JPEG_SUBSAMPLING
    )
    templates_dir: Path = DEFAULT_TEMPLATES_DIR
    max_sequence_steps: int = DEFAULT_MAX_SEQUENCE_STEPS
    max_sequence_duration_s: float = DEFAULT_MAX_SEQUENCE_DURATION_S
    # 控制地图资产根目录（未自定义时与 templates_dir 一样锚定到用户状态目录）
    maps_dir: Path = DEFAULT_MAPS_DIR
    max_map_edges: int = DEFAULT_MAX_MAP_EDGES

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in VALID_MODES:
            raise ConfigError(
                f"{ENV_MODE} must be 'mock' or 'real', got {self.mode!r}"
            )

        if self.serial_port is not None:
            if not isinstance(self.serial_port, str):
                raise ConfigError(
                    f"{ENV_SERIAL_PORT} must be a string or None, got {self.serial_port!r}"
                )
            if "\x00" in self.serial_port or not self.serial_port.strip():
                raise ConfigError(
                    f"{ENV_SERIAL_PORT} must be a non-empty serial device path, "
                    f"got {self.serial_port!r}"
                )
            object.__setattr__(self, "serial_port", self.serial_port.strip())
        if self.mode == "real" and self.serial_port is None:
            raise ConfigError(
                f"{ENV_SERIAL_PORT} is required when {ENV_MODE}='real'"
            )

        if not _is_strict_int(self.baud_rate) or self.baud_rate <= 0:
            raise ConfigError(
                f"{ENV_BAUD_RATE} must be a positive integer, got {self.baud_rate!r}"
            )

        if (
            isinstance(self.command_timeout_s, bool)
            or not isinstance(self.command_timeout_s, (int, float))
            or not math.isfinite(self.command_timeout_s)
            or self.command_timeout_s <= 0.0
        ):
            raise ConfigError(
                f"{ENV_COMMAND_TIMEOUT_S} must be a finite positive number, "
                f"got {self.command_timeout_s!r}"
            )
        object.__setattr__(self, "command_timeout_s", float(self.command_timeout_s))

        # 限制串口无响应时桥在互斥锁内阻塞重试 release_all 的最坏时长（落实 4.1 节“有限次重试，失败就停”）
        if (
            not _is_strict_int(self.release_all_retries)
            or self.release_all_retries < 0
            or self.release_all_retries > MAX_RELEASE_ALL_RETRIES
        ):
            raise ConfigError(
                f"{ENV_RELEASE_ALL_RETRIES} must be an integer in "
                f"0..{MAX_RELEASE_ALL_RETRIES}, got {self.release_all_retries!r}"
            )

        if (
            not _is_strict_int(self.capture_device_index)
            or self.capture_device_index < 0
        ):
            raise ConfigError(
                f"{ENV_CAPTURE_INDEX} must be a non-negative integer, "
                f"got {self.capture_device_index!r}"
            )

        if (
            not _is_strict_int(self.capture_width)
            or self.capture_width <= 0
        ):
            raise ConfigError(
                f"{ENV_CAPTURE_WIDTH} must be a positive integer, "
                f"got {self.capture_width!r}"
            )

        if (
            not _is_strict_int(self.capture_height)
            or self.capture_height <= 0
        ):
            raise ConfigError(
                f"{ENV_CAPTURE_HEIGHT} must be a positive integer, "
                f"got {self.capture_height!r}"
            )

        _validate_capture_fourcc(self.capture_fourcc, ENV_CAPTURE_FOURCC)

        if (
            not _is_strict_int(self.full_screenshot_width)
            or self.full_screenshot_width <= 0
        ):
            raise ConfigError(
                f"{ENV_FULL_SCREENSHOT_WIDTH} must be a positive integer, "
                f"got {self.full_screenshot_width!r}"
            )

        if (
            not _is_strict_int(self.full_screenshot_jpeg_quality)
            or self.full_screenshot_jpeg_quality < 1
            or self.full_screenshot_jpeg_quality > 100
        ):
            raise ConfigError(
                f"{ENV_FULL_SCREENSHOT_JPEG_QUALITY} must be an integer in 1..100, "
                f"got {self.full_screenshot_jpeg_quality!r}"
            )

        if self.mock_image_path is not None:
            if not isinstance(self.mock_image_path, Path):
                raise ConfigError(
                    f"{ENV_MOCK_IMAGE} must be a pathlib.Path or None, "
                    f"got {self.mock_image_path!r}"
                )
            _validate_file_path(self.mock_image_path, ENV_MOCK_IMAGE)

        if not isinstance(self.log_file, Path):
            raise ConfigError(
                f"{ENV_LOG_FILE} must be a pathlib.Path, got {self.log_file!r}"
            )
        _validate_file_path(self.log_file, ENV_LOG_FILE)

        if (
            not isinstance(self.full_screenshot_jpeg_subsampling, str)
            or self.full_screenshot_jpeg_subsampling not in VALID_JPEG_SUBSAMPLINGS
        ):
            raise ConfigError(
                f"{ENV_FULL_SCREENSHOT_JPEG_SUBSAMPLING} must be '420' or '444', "
                f"got {self.full_screenshot_jpeg_subsampling!r}"
            )

        if not isinstance(self.templates_dir, Path):
            raise ConfigError(
                f"{ENV_TEMPLATES_DIR} must be a pathlib.Path, got {self.templates_dir!r}"
            )
        _validate_dir_path(self.templates_dir, ENV_TEMPLATES_DIR)

        if (
            not _is_strict_int(self.max_sequence_steps)
            or self.max_sequence_steps < 1
            or self.max_sequence_steps > HARD_MAX_SEQUENCE_STEPS
        ):
            raise ConfigError(
                f"{ENV_MAX_SEQUENCE_STEPS} must be an integer in 1..{HARD_MAX_SEQUENCE_STEPS}, "
                f"got {self.max_sequence_steps!r}"
            )

        if (
            isinstance(self.max_sequence_duration_s, bool)
            or not isinstance(self.max_sequence_duration_s, (int, float))
            or not math.isfinite(self.max_sequence_duration_s)
            or self.max_sequence_duration_s <= 0.0
            or self.max_sequence_duration_s > HARD_MAX_SEQUENCE_DURATION_S
        ):
            raise ConfigError(
                f"{ENV_MAX_SEQUENCE_DURATION_S} must be a finite number in "
                f"(0, {HARD_MAX_SEQUENCE_DURATION_S}], got {self.max_sequence_duration_s!r}"
            )
        object.__setattr__(
            self, "max_sequence_duration_s", float(self.max_sequence_duration_s)
        )

        if not isinstance(self.maps_dir, Path):
            raise ConfigError(
                f"{ENV_MAPS_DIR} must be a pathlib.Path, got {self.maps_dir!r}"
            )
        _validate_dir_path(self.maps_dir, ENV_MAPS_DIR)

        if (
            not _is_strict_int(self.max_map_edges)
            or self.max_map_edges < 1
            or self.max_map_edges > HARD_MAX_MAP_EDGES
        ):
            raise ConfigError(
                f"{ENV_MAX_MAP_EDGES} must be an integer in 1..{HARD_MAX_MAP_EDGES}, "
                f"got {self.max_map_edges!r}"
            )


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """从环境变量映射（默认 ``os.environ``）加载并校验运行配置。

    支持的环境变量：
    - ``PERIPHERAL_MODE``: ``"mock"`` | ``"real"``（默认 ``"mock"``，严格区分大小写且拒绝空串）
    - ``PERIPHERAL_SERIAL_PORT``: 串口设备路径（如 ``/dev/ttyUSB0``、``COM3``；``real`` 模式下必填）
    - ``PERIPHERAL_BAUD_RATE``: 波特率正整数（默认 ``115200``）
    - ``PERIPHERAL_COMMAND_TIMEOUT_S``: 单条指令默认超时秒数，有限正浮点数（默认 ``3.0``）
    - ``PERIPHERAL_RELEASE_ALL_RETRIES``: 异常补发 ``release_all`` 最大重试次数 ``0..5``（默认 ``2``）
    - ``PERIPHERAL_CAPTURE_INDEX``: 采集卡设备索引，非负整数（默认 ``0``）
    - ``PERIPHERAL_CAPTURE_WIDTH``: 服务端默认采集路径请求宽度像素，正整数（默认 ``1920``）
    - ``PERIPHERAL_CAPTURE_HEIGHT``: 服务端默认采集路径请求高度像素，正整数（默认 ``1080``）
    - ``PERIPHERAL_CAPTURE_FOURCC``: 服务端默认采集路径请求 FourCC，4 位大写 ASCII（默认 ``"MJPG"``，为当前本机实测起点而非通用最优，可按需切 ``"YUYV"`` 等）
    - ``PERIPHERAL_FULL_SCREENSHOT_WIDTH``: 全屏截图最大宽度像素上限（只缩小不放大，正整数，默认 ``1920``）
    - ``PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY``: 全屏截图 JPEG 质量 ``1..100``（默认 ``80``）
    - ``PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING``: 全屏截图 JPEG 色度采样 ``"420"`` | ``"444"``（默认 ``"420"``，``"444"`` 为默认关闭的实验开关）
    - ``PERIPHERAL_MOCK_IMAGE``: Mock 模式背景测试图路径（可选，默认 ``None``）
    - ``PERIPHERAL_LOG_FILE``: 本地日志文件路径。未设置时保持默认相对哨兵
      ``logs/ai_peripheral_mcp.log``，由运行期日志层锚定到用户状态目录
      （Linux：``$XDG_STATE_HOME/ai-peripheral-mcp/logs/ai_peripheral_mcp.log``，
      未设置或相对的 ``XDG_STATE_HOME`` 回退到
      ``~/.local/state/ai-peripheral-mcp/logs/ai_peripheral_mcp.log``；
      macOS：``~/Library/Application Support/ai-peripheral-mcp/logs/ai_peripheral_mcp.log``；
      Windows：``%LOCALAPPDATA%\\ai-peripheral-mcp\\logs\\ai_peripheral_mcp.log``）。
      显式设置时先展开 ``~``，绝对路径原样使用，自定义相对路径按进程 ``Path.cwd()`` 解析；
      即使显式设为与哨兵相同的 ``logs/ai_peripheral_mcp.log``，也按工作目录解析（有意区分）。
      本函数只保存该路径值，不在此处创建文件或解析到状态目录。
    - ``PERIPHERAL_MAPS_DIR``: 控制地图资产根目录，默认相对哨兵 ``maps``，解析规则与
      ``PERIPHERAL_TEMPLATES_DIR`` 一致（未设置时由服务端锚定到用户状态目录）。
    - ``PERIPHERAL_MAX_MAP_EDGES``: 单次 ``map_run`` 允许的最大边数 ``1..10``（默认 ``5``）。

    约束：
    - ``PERIPHERAL_MODE`` 未设置时默认 ``"mock"``，一旦显式设置则只接受 ``"mock"`` / ``"real"``（空串仍报错）。
    - 其余环境变量若未设置或为空串/纯空白，均按“未设置”回退默认值（在 ``real`` 模式下空串串口归一为
      ``None`` 后仍会因缺失串口报错；直接构造 ``Settings(...)`` 传入空串串口或 ``Path("")`` 仍报错）。
    - 本函数仅负责配置解析与校验，不打开串口、采集卡或创建日志文件。
    """
    source: Mapping[str, str] = os.environ if env is None else env
    if not isinstance(source, Mapping):
        raise ConfigError(
            f"env must be a Mapping[str, str] or None, got {type(source).__name__}"
        )

    if ENV_MODE in source:
        raw_mode = source[ENV_MODE]
        if not isinstance(raw_mode, str) or raw_mode not in VALID_MODES:
            raise ConfigError(
                f"{ENV_MODE} must be 'mock' or 'real', got {raw_mode!r}"
            )
        mode = cast(PeripheralMode, raw_mode)
    else:
        mode = DEFAULT_MODE

    serial_port = _get_non_empty_env(source, ENV_SERIAL_PORT)
    baud_rate = _parse_int_env(source, ENV_BAUD_RATE, DEFAULT_BAUD_RATE)
    command_timeout_s = _parse_float_env(
        source, ENV_COMMAND_TIMEOUT_S, DEFAULT_COMMAND_TIMEOUT_S
    )
    release_all_retries = _parse_int_env(
        source, ENV_RELEASE_ALL_RETRIES, DEFAULT_RELEASE_ALL_RETRIES
    )
    capture_device_index = _parse_int_env(
        source, ENV_CAPTURE_INDEX, DEFAULT_CAPTURE_DEVICE_INDEX
    )
    capture_width = _parse_int_env(
        source, ENV_CAPTURE_WIDTH, DEFAULT_CAPTURE_WIDTH
    )
    capture_height = _parse_int_env(
        source, ENV_CAPTURE_HEIGHT, DEFAULT_CAPTURE_HEIGHT
    )
    parsed_capture_fourcc = _get_non_empty_env(source, ENV_CAPTURE_FOURCC)
    capture_fourcc = (
        DEFAULT_CAPTURE_FOURCC
        if parsed_capture_fourcc is None
        else parsed_capture_fourcc
    )
    full_screenshot_width = _parse_int_env(
        source, ENV_FULL_SCREENSHOT_WIDTH, DEFAULT_FULL_SCREENSHOT_WIDTH
    )
    full_screenshot_jpeg_quality = _parse_int_env(
        source,
        ENV_FULL_SCREENSHOT_JPEG_QUALITY,
        DEFAULT_FULL_SCREENSHOT_JPEG_QUALITY,
    )
    parsed_jpeg_subsampling = _get_non_empty_env(
        source, ENV_FULL_SCREENSHOT_JPEG_SUBSAMPLING
    )
    full_screenshot_jpeg_subsampling = cast(
        JpegSubsampling,
        DEFAULT_FULL_SCREENSHOT_JPEG_SUBSAMPLING
        if parsed_jpeg_subsampling is None
        else parsed_jpeg_subsampling,
    )
    mock_image_path = _parse_path_env(source, ENV_MOCK_IMAGE)
    parsed_log_file = _parse_path_env(source, ENV_LOG_FILE)
    log_file = DEFAULT_LOG_FILE if parsed_log_file is None else parsed_log_file
    parsed_templates_dir = _parse_path_env(source, ENV_TEMPLATES_DIR)
    templates_dir = (
        DEFAULT_TEMPLATES_DIR if parsed_templates_dir is None else parsed_templates_dir
    )
    max_sequence_steps = _parse_int_env(
        source, ENV_MAX_SEQUENCE_STEPS, DEFAULT_MAX_SEQUENCE_STEPS
    )
    max_sequence_duration_s = _parse_float_env(
        source, ENV_MAX_SEQUENCE_DURATION_S, DEFAULT_MAX_SEQUENCE_DURATION_S
    )
    parsed_maps_dir = _parse_path_env(source, ENV_MAPS_DIR)
    maps_dir = DEFAULT_MAPS_DIR if parsed_maps_dir is None else parsed_maps_dir
    max_map_edges = _parse_int_env(
        source, ENV_MAX_MAP_EDGES, DEFAULT_MAX_MAP_EDGES
    )

    return Settings(
        mode=mode,
        serial_port=serial_port,
        baud_rate=baud_rate,
        command_timeout_s=command_timeout_s,
        release_all_retries=release_all_retries,
        capture_device_index=capture_device_index,
        capture_width=capture_width,
        capture_height=capture_height,
        capture_fourcc=capture_fourcc,
        full_screenshot_width=full_screenshot_width,
        full_screenshot_jpeg_quality=full_screenshot_jpeg_quality,
        mock_image_path=mock_image_path,
        log_file=log_file,
        full_screenshot_jpeg_subsampling=full_screenshot_jpeg_subsampling,
        templates_dir=templates_dir,
        max_sequence_steps=max_sequence_steps,
        max_sequence_duration_s=max_sequence_duration_s,
        maps_dir=maps_dir,
        max_map_edges=max_map_edges,
    )
