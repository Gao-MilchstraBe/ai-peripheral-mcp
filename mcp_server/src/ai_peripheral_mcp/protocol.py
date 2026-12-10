"""串口 JSONL v0.1 协议模型、坐标换算与参数校验。

详见docs/design-v0.1.md 第 2 节与第 4 节。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import json
from typing import Any, Literal, TypeGuard

# 坐标系常量（第 2 节）
NORM_COORD_MIN = 0
NORM_COORD_MAX = 1000
HID_ABS_COORD_MIN = 0
HID_ABS_COORD_MAX = 32767

# 串口帧与输入约束（第 4.1 / 4.2 节）
MAX_JSONL_BYTES = 512
MAX_TYPE_CHUNK_LEN = 128
MAX_HOTKEY_KEYS = 6
SCROLL_DELTA_MIN = -127
SCROLL_DELTA_MAX = 127

MouseButton = Literal["left", "right", "middle"]
DragButton = Literal["left", "right"]


class ErrorCode(StrEnum):
    """标准错误码（第 4.3 节）。"""

    INVALID_JSON = "INVALID_JSON"
    UNKNOWN_CMD = "UNKNOWN_CMD"
    INVALID_ARG = "INVALID_ARG"
    USB_NOT_MOUNTED = "USB_NOT_MOUNTED"
    SERIAL_TIMEOUT = "SERIAL_TIMEOUT"
    SERIAL_DISCONNECTED = "SERIAL_DISCONNECTED"


# 支持的标准键名（第 4.2 节，全小写）
MODIFIER_KEYS: frozenset[str] = frozenset({"ctrl", "shift", "alt", "meta"})
CONTROL_KEYS: frozenset[str] = frozenset(
    {
        "enter",
        "esc",
        "tab",
        "backspace",
        "delete",
        "space",
        "insert",
        "home",
        "end",
        "pageup",
        "pagedown",
        "up",
        "down",
        "left",
        "right",
        "capslock",
        "printscreen",
    }
)
FUNCTION_KEYS: frozenset[str] = frozenset(f"f{i}" for i in range(1, 13))
CHAR_KEYS: frozenset[str] = frozenset(
    list("abcdefghijklmnopqrstuvwxyz0123456789-=[]\\;',./`")
)
VALID_KEYS: frozenset[str] = MODIFIER_KEYS | CONTROL_KEYS | FUNCTION_KEYS | CHAR_KEYS


class ProtocolError(ValueError):
    """协议参数校验或编解码错误。"""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class TransportError(RuntimeError):
    """串口/传输层执行失败异常。"""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        may_have_taken_effect: bool = False,
        release_all_attempted: bool = False,
        release_all_succeeded: bool | None = None,
        write_started: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.may_have_taken_effect = may_have_taken_effect
        self.release_all_attempted = release_all_attempted
        self.release_all_succeeded = release_all_succeeded
        self.write_started = write_started


@dataclass(frozen=True)
class TransportResponse:
    """ESP32-S3 单条 JSONL 回执。"""

    id: int | None
    ok: bool
    err: ErrorCode | None = None
    msg: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


_PRINTABLE_ASCII_MIN = 0x20
_PRINTABLE_ASCII_MAX = 0x7E
_RESERVED_RESPONSE_FIELDS: frozenset[str] = frozenset({"id", "ok", "err", "msg"})


def _is_strict_int(value: Any) -> TypeGuard[int]:
    """判断是否为严格整数（排除 bool 子类）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _clamp_and_scale(value: int) -> int:
    """将单个归一化坐标 clamp 到 0..1000 后线性换算到 0..32767。"""
    clamped = min(max(value, NORM_COORD_MIN), NORM_COORD_MAX)
    return round((clamped / NORM_COORD_MAX) * HID_ABS_COORD_MAX)


def _reject_json_constant(constant: str) -> Any:
    """拒绝 NaN / Infinity 等非标准 JSON 常量。"""
    raise ValueError(f"Non-standard JSON constant is not allowed: {constant}")


def norm_to_hid(x: int, y: int) -> tuple[int, int]:
    """将 0..1000 归一化坐标线性换算为 0..32767 HID 绝对坐标。

    越界输入先 clamp 至 0..1000，非整数（含 bool）抛出 ProtocolError(INVALID_ARG)。
    """
    if not _is_strict_int(x) or not _is_strict_int(y):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Coordinates x and y must be integers, got x={x!r}, y={y!r}",
        )
    return (_clamp_and_scale(x), _clamp_and_scale(y))


def _validate_frame_dimensions(width: int, height: int) -> None:
    """校验画面宽高均为严格正整数。"""
    if (
        not _is_strict_int(width)
        or not _is_strict_int(height)
        or width <= 0
        or height <= 0
    ):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"Frame dimensions width and height must be positive integers, "
            f"got width={width!r}, height={height!r}",
        )


def hid_to_pixel(
    hid_x: int,
    hid_y: int,
    width: int,
    height: int,
) -> tuple[int, int]:
    """将 0..32767 HID 绝对坐标映射到 (0..width-1, 0..height-1) 像素下标。"""
    _validate_frame_dimensions(width, height)
    if (
        not _is_strict_int(hid_x)
        or not _is_strict_int(hid_y)
        or hid_x < HID_ABS_COORD_MIN
        or hid_x > HID_ABS_COORD_MAX
        or hid_y < HID_ABS_COORD_MIN
        or hid_y > HID_ABS_COORD_MAX
    ):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"HID coordinates out of range ({HID_ABS_COORD_MIN}..{HID_ABS_COORD_MAX}): "
            f"({hid_x!r}, {hid_y!r})",
        )
    px = 0 if width == 1 else round((hid_x / HID_ABS_COORD_MAX) * (width - 1))
    py = 0 if height == 1 else round((hid_y / HID_ABS_COORD_MAX) * (height - 1))
    return (px, py)


def norm_to_pixel(
    x: int,
    y: int,
    width: int,
    height: int,
) -> tuple[int, int]:
    """将 0..1000 归一化坐标经统一 norm_to_hid -> hid_to_pixel 链路映射为像素下标。"""
    _validate_frame_dimensions(width, height)
    hid_x, hid_y = norm_to_hid(x, y)
    return hid_to_pixel(hid_x, hid_y, width, height)


def region_to_pixel_box(
    region: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """将 [x1, y1, x2, y2] 归一化区域映射为半开像素裁剪框 (left, top, right, bottom)。

    统一走 norm_to_pixel 闭区间像素端点并对右/下边界 +1 转为半开区间，确保：
    - 点击左/上边界 (x1, y1) 的落点恒位于裁剪图 (0, 0)；
    - 点击右/下边界 (x2, y2) 的落点恒位于裁剪图 (crop_w - 1, crop_h - 1)；
    - (0, 0, 1000, 1000) 精确对应整帧 (0, 0, width, height)。
    """
    _validate_frame_dimensions(width, height)
    x1, y1, x2, y2 = validate_region(region)
    left, top = norm_to_pixel(x1, y1, width, height)
    right_inclusive, bottom_inclusive = norm_to_pixel(x2, y2, width, height)
    return (left, top, right_inclusive + 1, bottom_inclusive + 1)


def validate_region(
    region: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """校验 screenshot 的局部裁剪区域 [x1, y1, x2, y2]。

    要求 4 个严格整数均位于 0..1000 内，且满足 x1 < x2、y1 < y2。
    """
    if not isinstance(region, (tuple, list)) or len(region) != 4:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            "region must be a 4-element tuple/list [x1, y1, x2, y2]",
        )
    x1, y1, x2, y2 = region
    if not (
        _is_strict_int(x1)
        and _is_strict_int(y1)
        and _is_strict_int(x2)
        and _is_strict_int(y2)
    ):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"region coordinates must be integers, got {region!r}",
        )
    for name, coord in (("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2)):
        if coord < NORM_COORD_MIN or coord > NORM_COORD_MAX:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"region {name}={coord} out of bounds ({NORM_COORD_MIN}..{NORM_COORD_MAX})",
            )
    if x1 >= x2 or y1 >= y2:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"region must satisfy x1 < x2 and y1 < y2, got ({x1}, {y1}, {x2}, {y2})",
        )
    return (x1, y1, x2, y2)


def validate_hotkey(keys: list[str]) -> list[str]:
    """校验并标准化组合键列表（最多 6 键，全部位于 VALID_KEYS 内）。

    要求非空列表/元组、长度 <= MAX_HOTKEY_KEYS、键名全小写且属于第 4.2 节标准键名集合。
    """
    if not isinstance(keys, (list, tuple)):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            "hotkey keys must be a list of standard key names",
        )
    if len(keys) == 0:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            "hotkey keys must not be empty",
        )
    if len(keys) > MAX_HOTKEY_KEYS:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"hotkey supports at most {MAX_HOTKEY_KEYS} keys, got {len(keys)}",
        )
    validated: list[str] = []
    for idx, key in enumerate(keys):
        if not isinstance(key, str) or key not in VALID_KEYS:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Invalid hotkey key at index {idx}: {key!r} "
                "(must be a lowercase standard key name from section 4.2)",
            )
        validated.append(key)
    return validated


def chunk_ascii_text(text: str, max_len: int = MAX_TYPE_CHUNK_LEN) -> list[str]:
    """校验可打印 ASCII 文本并按单帧长度上限自动分片。

    1. 文本必须为非空 str，且仅包含可打印 ASCII（0x20..0x7E，含空格、英文字母、数字、英文符号）；
       若含中文、全角符号、控制字符（如 \\n / \\t）等非可打印 ASCII，抛出 ProtocolError(INVALID_ARG)；
    2. 按 max_len（默认 128）顺序切分为字符串列表。
    """
    if not isinstance(text, str):
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"type text must be a string, got {type(text).__name__}",
        )
    if not _is_strict_int(max_len) or max_len <= 0:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            f"max_len must be a positive integer, got {max_len!r}",
        )
    if not text:
        raise ProtocolError(
            ErrorCode.INVALID_ARG,
            "type text must not be empty",
        )
    for idx, ch in enumerate(text):
        code = ord(ch)
        if code < _PRINTABLE_ASCII_MIN or code > _PRINTABLE_ASCII_MAX:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Unsupported character {ch!r} (U+{code:04X}) at index {idx}: "
                "HID 仅支持英文/符号（可打印 ASCII 0x20..0x7E）",
            )
    return [text[i : i + max_len] for i in range(0, len(text), max_len)]


def encode_jsonl(payload: dict[str, Any]) -> bytes:
    """将请求字典编码为以 '\\n' 结尾的 UTF-8 JSONL 字节串，并校验 <= 512 字节。"""
    if not isinstance(payload, dict):
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            f"JSONL payload must be a dict, got {type(payload).__name__}",
        )
    if not all(isinstance(k, str) for k in payload):
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            "JSONL payload keys must all be strings",
        )
    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        encoded = (serialized + "\n").encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            f"Failed to serialize JSONL payload: {exc}",
        ) from exc

    if len(encoded) > MAX_JSONL_BYTES:
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            f"JSONL frame size {len(encoded)} bytes exceeds limit of {MAX_JSONL_BYTES} bytes",
        )
    return encoded


def decode_jsonl(raw_line: bytes) -> TransportResponse:
    """解析固件返回的单行 JSONL 回执。

    成帧与长度约束：
    - 按原始串口字节流总长度（含末尾 ``\\n`` 或 ``\\r\\n``）校验 ``<= MAX_JSONL_BYTES``（512 字节）；
    - 必须以 ``\\n``（LF）结尾（防串口超时半截残帧被误判为完整消息）；兼容剥离紧邻 ``\\n`` 前的单个 ``\\r``，
      但正文中出现任何 ``\\r`` 或 ``\\n`` 均按 ``INVALID_JSON`` 拒绝；
    - ``err`` 字段按 ``ErrorCode`` 枚举全集解析，并与 ``ok`` 布尔值保持自洽。
    """
    if not isinstance(raw_line, (bytes, bytearray)):
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            f"raw_line must be bytes, got {type(raw_line).__name__}",
        )
    raw_bytes = bytes(raw_line)
    if len(raw_bytes) > MAX_JSONL_BYTES:
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            f"JSONL response size {len(raw_bytes)} bytes exceeds limit of {MAX_JSONL_BYTES} bytes",
        )
    if not raw_bytes.endswith(b"\n"):
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            "JSONL response must end with '\\n' (LF)",
        )

    line_bytes = raw_bytes[:-2] if raw_bytes.endswith(b"\r\n") else raw_bytes[:-1]

    if b"\n" in line_bytes or b"\r" in line_bytes:
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            "JSONL response must be a single line without embedded CR/LF",
        )
    if not line_bytes.strip():
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            "JSONL response line is empty",
        )

    try:
        text = line_bytes.decode("utf-8")
        data = json.loads(text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            f"Malformed JSONL response: {exc}",
        ) from exc

    if not isinstance(data, dict):
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            "JSONL response root must be a JSON object",
        )

    if "ok" not in data or not isinstance(data["ok"], bool):
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            "JSONL response must contain a boolean 'ok' field",
        )
    ok: bool = data["ok"]

    raw_id = data.get("id", None)
    if raw_id is not None and not _is_strict_int(raw_id):
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            f"JSONL response 'id' must be an integer or null, got {raw_id!r}",
        )

    raw_err = data.get("err", None)
    err: ErrorCode | None = None
    if raw_err is not None:
        if not isinstance(raw_err, str):
            raise ProtocolError(
                ErrorCode.INVALID_JSON,
                f"JSONL response 'err' must be a string, got {raw_err!r}",
            )
        try:
            err = ErrorCode(raw_err)
        except ValueError as exc:
            raise ProtocolError(
                ErrorCode.INVALID_JSON,
                f"Unknown error code in JSONL response: {raw_err!r}",
            ) from exc

    if ok and err is not None:
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            "JSONL response with ok=true must not carry an 'err' code",
        )
    if not ok and err is None:
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            "JSONL failure response (ok=false) must include a valid 'err' code",
        )

    raw_msg = data.get("msg", None)
    if raw_msg is not None and not isinstance(raw_msg, str):
        raise ProtocolError(
            ErrorCode.INVALID_JSON,
            f"JSONL response 'msg' must be a string, got {raw_msg!r}",
        )

    extra = {k: v for k, v in data.items() if k not in _RESERVED_RESPONSE_FIELDS}
    return TransportResponse(
        id=raw_id,
        ok=ok,
        err=err,
        msg=raw_msg,
        extra=extra,
    )
