"""控制地图（Phase 2）数据模型、受控资产库与边编译器。

本模块只做**无副作用**的资产读写、Schema/图校验与步骤编译，不执行 HID：

- ``MapStore``：不可变地图目录（``<map_id>/map.json`` + ``anchors/*.png``）的
  保存/加载/列表；所有读取先验路径、字节上限、``sha256`` 与图像守卫；
- ``MapSnapshot``：一次读取得到的同一份内存快照，实现 ``TemplateProvider``，
  供 ``validate_sequence_steps`` 与后续执行共用，避免“校验旧图、执行新图”；
- ``compile_edge`` / ``compile_path``：把地图边的 ``anchor_id`` / ``text_param``
  翻译为 Phase 1 步骤，并复用现有白名单、坐标、预算与模板守卫。

设计依据见 docs/design-control-map-phase2.md。首版不支持覆写、自动寻路与全局模板导入。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import uuid
from typing import Any

from ai_peripheral_mcp.config import (
    DEFAULT_MAX_SEQUENCE_STEPS,
    HARD_MAX_SEQUENCE_STEPS,
)
from ai_peripheral_mcp.protocol import (
    ErrorCode,
    ProtocolError,
    region_to_pixel_box,
    validate_region,
)
from ai_peripheral_mcp.sequence import (
    SEQUENCE_ACTIONS,
    ValidatedStep,
    count_validated_steps_budget,
    validate_sequence_steps,
)
from ai_peripheral_mcp.vision import (
    DEFAULT_AMBIGUITY_MARGIN,
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_MAX_TEMPLATE_BYTES,
    DEFAULT_MAX_TEMPLATE_PIXELS,
    MIN_TEMPLATE_STD,
    LoadedTemplate,
    decode_template_bytes,
    encode_template_png,
)

SCHEMA_VERSION = 1
MAX_MAP_JSON_BYTES = 512 * 1024
MAX_MAP_ANCHORS = 64
MAX_MAP_NODES = 64
MAX_MAP_EDGES = 128
MAX_MAP_PARAMS_PER_EDGE = 16
MAX_MAP_ALL_OF = 8
MAX_MAP_NONE_OF = 8
MAX_MAP_DESCRIPTION_CHARS = 2000
MAX_ANCHOR_ID_LEN = 64
MAX_TOTAL_ANCHOR_BYTES = 64 * 1024 * 1024

DEFAULT_POST_CHECK_TIMEOUT_MS = 3000
DEFAULT_POST_CHECK_POLL_MS = 80
DEFAULT_POST_CHECK_SETTLE_MS = 150
MIN_POST_CHECK_TIMEOUT_MS = 50
MAX_POST_CHECK_TIMEOUT_MS = 30000
MIN_POST_CHECK_POLL_MS = 10
MAX_POST_CHECK_POLL_MS = 2000
MAX_POST_CHECK_SETTLE_MS = 10000

WAIT_MODES: frozenset[str] = frozenset(
    {"screen_stable", "region_changed", "template_present", "template_absent"}
)
TEMPLATE_WAIT_MODES: frozenset[str] = frozenset(
    {"template_present", "template_absent"}
)
_WAIT_KEYS: frozenset[str] = frozenset(
    {
        "mode",
        "region",
        "search_region",
        "anchor_id",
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
    }
)
_STEP_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "move": frozenset({"action", "x", "y", "verify"}),
    "click": frozenset({"action", "x", "y", "button", "clicks", "verify"}),
    "scroll": frozenset({"action", "delta", "x", "y", "verify"}),
    "type": frozenset({"action", "text", "text_param", "verify"}),
    "key_press": frozenset({"action", "keys", "verify"}),
    "sleep": frozenset({"action", "ms"}),
    "wait_for_condition": frozenset({"action"}) | _WAIT_KEYS,
    "locate_and_click": frozenset(
        {
            "action",
            "anchor_id",
            "search_region",
            "threshold",
            "ambiguity_margin",
            "offset_px_x",
            "offset_px_y",
            "button",
            "clicks",
            "park_cursor",
            "park_settle_ms",
            "verify",
        }
    ),
}

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_PARAM_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class MapErrorCode(StrEnum):
    """Phase 2 地图资产与执行错误码（与 MCP 返回的 ``error_code`` 对应）。"""

    INVALID_ARG = "INVALID_ARG"
    MAP_NOT_FOUND = "MAP_NOT_FOUND"
    MAP_ALREADY_EXISTS = "MAP_ALREADY_EXISTS"
    MAP_CORRUPTED = "MAP_CORRUPTED"
    ANCHOR_MISSING = "ANCHOR_MISSING"
    ANCHOR_INTEGRITY_ERROR = "ANCHOR_INTEGRITY_ERROR"
    RESOLUTION_MISMATCH = "RESOLUTION_MISMATCH"
    RESOLUTION_CHANGED = "RESOLUTION_CHANGED"
    STALE_MATCH_FRAME = "STALE_MATCH_FRAME"
    START_NODE_MISMATCH = "START_NODE_MISMATCH"
    CURRENT_NODE_UNKNOWN = "CURRENT_NODE_UNKNOWN"
    CURRENT_NODE_AMBIGUOUS = "CURRENT_NODE_AMBIGUOUS"
    IRREVERSIBLE_GATE_BLOCKED = "IRREVERSIBLE_GATE_BLOCKED"
    IRREVERSIBLE_NOT_TERMINAL = "IRREVERSIBLE_NOT_TERMINAL"
    MAP_REVISION_MISMATCH = "MAP_REVISION_MISMATCH"
    NODE_TRANSITION_FAILED = "NODE_TRANSITION_FAILED"
    WRONG_NODE_REACHED = "WRONG_NODE_REACHED"


class ControlMapError(ValueError):
    """地图资产/Schema/编译错误，携带稳定的结构化错误码。"""

    def __init__(self, code: MapErrorCode | str, message: str) -> None:
        code_str = code.value if isinstance(code, MapErrorCode) else str(code)
        super().__init__(f"[{code_str}] {message}")
        self.code = code_str
        self.message = message


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _require_identifier(value: Any, *, kind: str) -> str:
    if not isinstance(value, str) or not value:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{kind} must be a non-empty string, got {value!r}",
        )
    if len(value) > MAX_ANCHOR_ID_LEN or not _ID_RE.match(value):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{kind} must match {_ID_RE.pattern} and be at most "
            f"{MAX_ANCHOR_ID_LEN} chars, got {value!r}",
        )
    return value


def validate_map_id(map_id: Any) -> str:
    return _require_identifier(map_id, kind="map_id")


def validate_anchor_id(anchor_id: Any) -> str:
    clean = _require_identifier(anchor_id, kind="anchor_id")
    if clean.lower().endswith(".png"):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"anchor_id must not include '.png' suffix: {anchor_id!r}",
        )
    return clean


def validate_node_id(node_id: Any) -> str:
    return _require_identifier(node_id, kind="node_id")


def validate_edge_id(edge_id: Any) -> str:
    return _require_identifier(edge_id, kind="edge_id")


def validate_param_name(name: Any) -> str:
    if not isinstance(name, str) or not _PARAM_RE.match(name):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"param name must match {_PARAM_RE.pattern}, got {name!r}",
        )
    return name


def _require_description(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"{field} must be a string, got {value!r}"
        )
    if len(value) > MAX_MAP_DESCRIPTION_CHARS:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{field} exceeds {MAX_MAP_DESCRIPTION_CHARS} chars",
        )
    return value


def _require_region(value: Any, *, field: str) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{field} must be [x1, y1, x2, y2], got {value!r}",
        )
    try:
        return validate_region(tuple(value))
    except ProtocolError as exc:
        raise ControlMapError(MapErrorCode.INVALID_ARG, f"{field}: {exc.message}") from exc


def _require_threshold(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"{field} must be a finite number, got {value!r}"
        )
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0 or fval > 1.0:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{field} must satisfy 0 < value <= 1, got {value!r}",
        )
    return fval


def _require_ambiguity_margin(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"{field} must be a finite number, got {value!r}"
        )
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{field} must satisfy 0 <= value <= 1, got {value!r}",
        )
    return fval


def _require_positive_dim(value: Any, *, field: str) -> int:
    if not _is_strict_int(value) or value <= 0:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{field} must be a positive integer, got {value!r}",
        )
    return value


def _require_int_range(
    value: Any, *, field: str, minimum: int, maximum: int
) -> int:
    if not _is_strict_int(value) or value < minimum or value > maximum:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{field} must be an integer in {minimum}..{maximum}, got {value!r}",
        )
    return value


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON constant is not allowed: {constant}")


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, f"Duplicate JSON key: {key!r}"
            )
        result[key] = value
    return result


def _loads_strict_json(raw: str) -> Any:
    try:
        return json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_json_constant,
        )
    except ControlMapError:
        raise
    except (ValueError, TypeError) as exc:
        raise ControlMapError(MapErrorCode.MAP_CORRUPTED, f"Invalid JSON: {exc}") from exc


def canonical_json(payload: Mapping[str, Any]) -> str:
    """生成用于 revision 的规范化 JSON（键排序、紧凑、拒绝非有限数）。"""
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ControlMapError(
            MapErrorCode.MAP_CORRUPTED, f"Map content is not canonical JSON: {exc}"
        ) from exc


def compute_revision(map_document_without_revision: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        canonical_json(map_document_without_revision).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnchorDraft:
    """保存时的锚点元数据；``source_region`` 仅用于校验本次裁剪尺寸。"""

    anchor_id: str
    search_region: tuple[int, int, int, int] | None = None
    threshold: float = DEFAULT_MATCH_THRESHOLD
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN
    description: str = ""
    source_region: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class AnchorSpec:
    """持久化的锚点元数据。"""

    anchor_id: str
    file: str
    size_px: tuple[int, int]
    sha256: str
    search_region: tuple[int, int, int, int] | None
    threshold: float
    ambiguity_margin: float
    description: str


@dataclass(frozen=True)
class NodeAnchorRef:
    anchor_id: str
    search_region: tuple[int, int, int, int] | None = None
    threshold: float | None = None
    ambiguity_margin: float | None = None


@dataclass(frozen=True)
class NodeSpec:
    node_id: str
    title: str
    description: str
    irreversible: bool
    all_of: tuple[NodeAnchorRef, ...]
    none_of: tuple[NodeAnchorRef, ...]


@dataclass(frozen=True)
class ParamSpec:
    name: str
    max_len: int
    required: bool


@dataclass(frozen=True)
class PostCheckSpec:
    timeout_ms: int = DEFAULT_POST_CHECK_TIMEOUT_MS
    poll_ms: int = DEFAULT_POST_CHECK_POLL_MS
    settle_delay_ms: int = DEFAULT_POST_CHECK_SETTLE_MS


@dataclass(frozen=True)
class EdgeSpec:
    edge_id: str
    from_node: str
    to_node: str
    description: str
    irreversible: bool
    params: Mapping[str, ParamSpec]
    steps: tuple[dict[str, Any], ...]
    post_check: PostCheckSpec


@dataclass(frozen=True)
class MapDraft:
    map_id: str
    title: str
    description: str
    app_name: str
    source_width: int
    source_height: int
    anchors: Mapping[str, AnchorDraft]
    nodes: Mapping[str, NodeSpec]
    edges: Mapping[str, EdgeSpec]


@dataclass(frozen=True)
class ControlMap:
    schema_version: int
    map_id: str
    title: str
    description: str
    app_name: str
    source_width: int
    source_height: int
    created_at: str
    updated_at: str
    revision: str
    anchors: Mapping[str, AnchorSpec]
    nodes: Mapping[str, NodeSpec]
    edges: Mapping[str, EdgeSpec]


@dataclass(frozen=True)
class MapSnapshot:
    """一次读取的同一份内存快照；实现 ``TemplateProvider``。"""

    map_id: str
    source_width: int
    source_height: int
    anchor_specs: Mapping[str, AnchorSpec]
    anchors: Mapping[str, LoadedTemplate]
    anchor_png_bytes: Mapping[str, bytes]
    revision: str | None = None
    control_map: ControlMap | None = None

    def load_template(self, template_id: str) -> LoadedTemplate:
        try:
            return self.anchors[template_id]
        except KeyError as exc:
            raise ProtocolError(
                ErrorCode.INVALID_ARG,
                f"Anchor {template_id!r} not found in map snapshot",
            ) from exc


@dataclass(frozen=True)
class CompiledEdge:
    edge: EdgeSpec
    steps: tuple[ValidatedStep, ...]
    step_count: int
    hid_cmds: int
    total_chars: int


@dataclass(frozen=True)
class SavedMapInfo:
    map_id: str
    revision: str
    schema_version: int
    source_width: int
    source_height: int
    anchor_count: int
    node_count: int
    edge_count: int
    irreversible_edges: tuple[str, ...]
    updated_at: str
    path: Path | None
    dry_run: bool


@dataclass(frozen=True)
class MapSummary:
    map_id: str
    title: str
    app_name: str
    source_width: int | None
    source_height: int | None
    anchor_count: int
    node_count: int
    edge_count: int
    irreversible_edge_count: int
    updated_at: str | None
    revision: str | None
    valid: bool
    error_code: str | None
    error: str | None


# ---------------------------------------------------------------------------
# Schema 解析
# ---------------------------------------------------------------------------


def _allowed_keys(payload: Mapping[str, Any], allowed: Sequence[str], *, context: str) -> None:
    unknown = [key for key in payload if key not in allowed]
    if unknown:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{context}: unsupported field(s): {sorted(str(key) for key in unknown)}",
        )


def _parse_anchor_draft(anchor_id: str, raw: Any) -> AnchorDraft:
    clean_id = validate_anchor_id(anchor_id)
    if not isinstance(raw, Mapping):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"anchors[{clean_id!r}] must be an object"
        )
    _allowed_keys(
        raw,
        ("source", "search_region", "threshold", "ambiguity_margin", "description"),
        context=f"anchors[{clean_id!r}]",
    )
    source_region: tuple[int, int, int, int] | None = None
    source = raw.get("source")
    if source is not None:
        if not isinstance(source, Mapping):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"anchors[{clean_id!r}].source must be an object",
            )
        _allowed_keys(
            source,
            ("kind", "region"),
            context=f"anchors[{clean_id!r}].source",
        )
        if source.get("kind") != "capture_region":
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                "source.kind must be 'capture_region' in Phase 2 v1 "
                "(global template import is deferred)",
            )
        source_region = _require_region(
            source.get("region"), field=f"anchors[{clean_id!r}].source.region"
        )
        if source_region is None:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"anchors[{clean_id!r}].source.region is required",
            )
    return AnchorDraft(
        anchor_id=clean_id,
        search_region=_require_region(
            raw.get("search_region"), field=f"anchors[{clean_id!r}].search_region"
        ),
        threshold=_require_threshold(
            raw.get("threshold", DEFAULT_MATCH_THRESHOLD),
            field=f"anchors[{clean_id!r}].threshold",
        ),
        ambiguity_margin=_require_ambiguity_margin(
            raw.get("ambiguity_margin", DEFAULT_AMBIGUITY_MARGIN),
            field=f"anchors[{clean_id!r}].ambiguity_margin",
        ),
        description=_require_description(
            raw.get("description", ""), field=f"anchors[{clean_id!r}].description"
        ),
        source_region=source_region,
    )


def _parse_anchor_spec(anchor_id: str, raw: Any) -> AnchorSpec:
    clean_id = validate_anchor_id(anchor_id)
    if not isinstance(raw, Mapping):
        raise ControlMapError(
            MapErrorCode.MAP_CORRUPTED, f"anchors[{clean_id!r}] must be an object"
        )
    _allowed_keys(
        raw,
        (
            "file",
            "size_px",
            "sha256",
            "search_region",
            "threshold",
            "ambiguity_margin",
            "description",
        ),
        context=f"anchors[{clean_id!r}]",
    )
    expected_file = f"anchors/{clean_id}.png"
    if raw.get("file") != expected_file:
        raise ControlMapError(
            MapErrorCode.MAP_CORRUPTED,
            f"anchors[{clean_id!r}].file must be {expected_file!r}, got {raw.get('file')!r}",
        )
    size_raw = raw.get("size_px")
    if not isinstance(size_raw, (list, tuple)) or len(size_raw) != 2:
        raise ControlMapError(
            MapErrorCode.MAP_CORRUPTED,
            f"anchors[{clean_id!r}].size_px must be [width, height]",
        )
    width = _require_positive_dim(size_raw[0], field=f"anchors[{clean_id!r}].size_px[0]")
    height = _require_positive_dim(size_raw[1], field=f"anchors[{clean_id!r}].size_px[1]")
    sha = raw.get("sha256")
    if not isinstance(sha, str) or not _SHA256_RE.match(sha):
        raise ControlMapError(
            MapErrorCode.MAP_CORRUPTED,
            f"anchors[{clean_id!r}].sha256 must be 64 lowercase hex chars",
        )
    return AnchorSpec(
        anchor_id=clean_id,
        file=expected_file,
        size_px=(width, height),
        sha256=sha,
        search_region=_require_region(
            raw.get("search_region"), field=f"anchors[{clean_id!r}].search_region"
        ),
        threshold=_require_threshold(
            raw.get("threshold", DEFAULT_MATCH_THRESHOLD),
            field=f"anchors[{clean_id!r}].threshold",
        ),
        ambiguity_margin=_require_ambiguity_margin(
            raw.get("ambiguity_margin", DEFAULT_AMBIGUITY_MARGIN),
            field=f"anchors[{clean_id!r}].ambiguity_margin",
        ),
        description=_require_description(
            raw.get("description", ""), field=f"anchors[{clean_id!r}].description"
        ),
    )


def _parse_node_ref(raw: Any, *, context: str) -> NodeAnchorRef:
    if isinstance(raw, str):
        return NodeAnchorRef(anchor_id=validate_anchor_id(raw))
    if not isinstance(raw, Mapping):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{context} must be an anchor_id string or object",
        )
    _allowed_keys(
        raw,
        ("anchor_id", "search_region", "threshold", "ambiguity_margin"),
        context=context,
    )
    anchor_id = validate_anchor_id(raw.get("anchor_id"))
    threshold_raw = raw.get("threshold")
    margin_raw = raw.get("ambiguity_margin")
    return NodeAnchorRef(
        anchor_id=anchor_id,
        search_region=_require_region(
            raw.get("search_region"), field=f"{context}.search_region"
        ),
        threshold=(
            None
            if threshold_raw is None
            else _require_threshold(threshold_raw, field=f"{context}.threshold")
        ),
        ambiguity_margin=(
            None
            if margin_raw is None
            else _require_ambiguity_margin(
                margin_raw, field=f"{context}.ambiguity_margin"
            )
        ),
    )


def _parse_node(node_id: str, raw: Any) -> NodeSpec:
    clean_id = validate_node_id(node_id)
    if not isinstance(raw, Mapping):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"nodes[{clean_id!r}] must be an object"
        )
    _allowed_keys(
        raw,
        ("title", "description", "irreversible", "anchors"),
        context=f"nodes[{clean_id!r}]",
    )
    anchors_raw = raw.get("anchors")
    if not isinstance(anchors_raw, Mapping):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"nodes[{clean_id!r}].anchors must be an object",
        )
    _allowed_keys(
        anchors_raw,
        ("all_of", "none_of"),
        context=f"nodes[{clean_id!r}].anchors",
    )
    all_raw = anchors_raw.get("all_of")
    none_raw = anchors_raw.get("none_of", [])
    if not isinstance(all_raw, list) or not (1 <= len(all_raw) <= MAX_MAP_ALL_OF):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"nodes[{clean_id!r}].anchors.all_of must be a list of 1..{MAX_MAP_ALL_OF}",
        )
    if not isinstance(none_raw, list) or len(none_raw) > MAX_MAP_NONE_OF:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"nodes[{clean_id!r}].anchors.none_of must be a list of 0..{MAX_MAP_NONE_OF}",
        )
    all_refs = tuple(
        _parse_node_ref(item, context=f"nodes[{clean_id!r}].anchors.all_of[{idx}]")
        for idx, item in enumerate(all_raw)
    )
    none_refs = tuple(
        _parse_node_ref(item, context=f"nodes[{clean_id!r}].anchors.none_of[{idx}]")
        for idx, item in enumerate(none_raw)
    )
    all_ids = [ref.anchor_id for ref in all_refs]
    none_ids = [ref.anchor_id for ref in none_refs]
    if len(set(all_ids)) != len(all_ids):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"nodes[{clean_id!r}].anchors.all_of contains duplicate anchor references",
        )
    if len(set(none_ids)) != len(none_ids):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"nodes[{clean_id!r}].anchors.none_of contains duplicate anchor references",
        )
    overlap = set(all_ids) & set(none_ids)
    if overlap:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"nodes[{clean_id!r}] references {sorted(overlap)} in both all_of and none_of",
        )
    irreversible = raw.get("irreversible", False)
    if not _is_strict_bool(irreversible):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"nodes[{clean_id!r}].irreversible must be a bool",
        )
    return NodeSpec(
        node_id=clean_id,
        title=_require_description(
            raw.get("title", ""), field=f"nodes[{clean_id!r}].title"
        ),
        description=_require_description(
            raw.get("description", ""), field=f"nodes[{clean_id!r}].description"
        ),
        irreversible=irreversible,
        all_of=all_refs,
        none_of=none_refs,
    )


def _validate_wait_shape(raw: Any, *, context: str) -> None:
    if not isinstance(raw, Mapping):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"{context} must be an object"
        )
    unknown = set(raw) - _WAIT_KEYS
    if unknown:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{context}: unsupported field(s): {sorted(unknown)}",
        )
    mode = raw.get("mode")
    if not isinstance(mode, str) or mode not in WAIT_MODES:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{context}.mode must be one of {sorted(WAIT_MODES)}, got {mode!r}",
        )
    if mode in TEMPLATE_WAIT_MODES:
        if "anchor_id" not in raw:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"{context}.anchor_id is required for mode={mode!r}",
            )
        validate_anchor_id(raw.get("anchor_id"))
    elif "anchor_id" in raw:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{context}.anchor_id is only valid for template modes",
        )


def _parse_steps(
    raw_steps: Any,
    *,
    edge_id: str,
    params: Mapping[str, ParamSpec],
) -> tuple[dict[str, Any], ...]:
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{edge_id!r}].steps must be a non-empty list",
        )
    if len(raw_steps) > HARD_MAX_SEQUENCE_STEPS:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{edge_id!r}].steps exceeds {HARD_MAX_SEQUENCE_STEPS}",
        )
    used_params: set[str] = set()
    parsed: list[dict[str, Any]] = []
    for idx, raw_step in enumerate(raw_steps):
        context = f"edges[{edge_id!r}].steps[{idx}]"
        if not isinstance(raw_step, Mapping):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG, f"{context} must be an object"
            )
        action = raw_step.get("action")
        if not isinstance(action, str) or action not in SEQUENCE_ACTIONS:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"{context}.action must be one of {sorted(SEQUENCE_ACTIONS)}, got {action!r}",
            )
        _allowed_keys(raw_step, _STEP_ALLOWED_KEYS[action], context=context)
        if action == "type":
            has_text = "text" in raw_step
            has_param = "text_param" in raw_step
            if has_text == has_param:
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    f"{context} requires exactly one of 'text' or 'text_param'",
                )
            if has_param:
                param_name = raw_step.get("text_param")
                if not isinstance(param_name, str) or param_name not in params:
                    raise ControlMapError(
                        MapErrorCode.INVALID_ARG,
                        f"{context}.text_param references undeclared param {param_name!r}",
                    )
                used_params.add(param_name)
        if action == "locate_and_click":
            anchor_id = raw_step.get("anchor_id")
            if not isinstance(anchor_id, str) or not anchor_id:
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    f"{context}.anchor_id is required",
                )
            validate_anchor_id(anchor_id)
        if action == "wait_for_condition":
            wait_payload = {k: v for k, v in raw_step.items() if k != "action"}
            _validate_wait_shape(wait_payload, context=context)
        if "verify" in raw_step:
            _validate_wait_shape(raw_step["verify"], context=f"{context}.verify")
        parsed.append(dict(raw_step))
    declared = set(params)
    undeclared_used = used_params - declared
    if undeclared_used:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{edge_id!r}] uses undeclared params {sorted(undeclared_used)}",
        )
    unused = declared - used_params
    if unused:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{edge_id!r}] declares unused params {sorted(unused)}",
        )
    return tuple(parsed)


def _parse_params(raw: Any, *, edge_id: str) -> dict[str, ParamSpec]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{edge_id!r}].params_schema must be an object",
        )
    if len(raw) > MAX_MAP_PARAMS_PER_EDGE:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{edge_id!r}].params_schema exceeds {MAX_MAP_PARAMS_PER_EDGE}",
        )
    params: dict[str, ParamSpec] = {}
    for name, spec in raw.items():
        clean_name = validate_param_name(name)
        if not isinstance(spec, Mapping):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].params_schema[{clean_name!r}] must be an object",
            )
        _allowed_keys(
            spec,
            ("type", "max_len", "required"),
            context=f"edges[{edge_id!r}].params_schema[{clean_name!r}]",
        )
        if spec.get("type") != "ascii":
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].params_schema[{clean_name!r}].type must be 'ascii'",
            )
        max_len = _require_int_range(
            spec.get("max_len"),
            field=f"edges[{edge_id!r}].params_schema[{clean_name!r}].max_len",
            minimum=1,
            maximum=1024,
        )
        required = spec.get("required", True)
        if not _is_strict_bool(required) or not required:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                "Phase 2 v1 only supports required params; "
                f"edges[{edge_id!r}].params_schema[{clean_name!r}].required must be true",
            )
        params[clean_name] = ParamSpec(
            name=clean_name, max_len=max_len, required=True
        )
    return params


def _parse_post_check(raw: Any, *, edge_id: str) -> PostCheckSpec:
    if raw is None:
        return PostCheckSpec()
    if not isinstance(raw, Mapping):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{edge_id!r}].post_check must be an object",
        )
    _allowed_keys(
        raw,
        ("timeout_ms", "poll_ms", "settle_delay_ms"),
        context=f"edges[{edge_id!r}].post_check",
    )
    return PostCheckSpec(
        timeout_ms=_require_int_range(
            raw.get("timeout_ms", DEFAULT_POST_CHECK_TIMEOUT_MS),
            field=f"edges[{edge_id!r}].post_check.timeout_ms",
            minimum=MIN_POST_CHECK_TIMEOUT_MS,
            maximum=MAX_POST_CHECK_TIMEOUT_MS,
        ),
        poll_ms=_require_int_range(
            raw.get("poll_ms", DEFAULT_POST_CHECK_POLL_MS),
            field=f"edges[{edge_id!r}].post_check.poll_ms",
            minimum=MIN_POST_CHECK_POLL_MS,
            maximum=MAX_POST_CHECK_POLL_MS,
        ),
        settle_delay_ms=_require_int_range(
            raw.get("settle_delay_ms", DEFAULT_POST_CHECK_SETTLE_MS),
            field=f"edges[{edge_id!r}].post_check.settle_delay_ms",
            minimum=0,
            maximum=MAX_POST_CHECK_SETTLE_MS,
        ),
    )


def _parse_edge(
    edge_id: str,
    raw: Any,
    *,
    nodes: Mapping[str, NodeSpec],
) -> EdgeSpec:
    clean_id = validate_edge_id(edge_id)
    if not isinstance(raw, Mapping):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"edges[{clean_id!r}] must be an object"
        )
    _allowed_keys(
        raw,
        (
            "from_node",
            "to_node",
            "description",
            "irreversible",
            "params_schema",
            "steps",
            "post_check",
        ),
        context=f"edges[{clean_id!r}]",
    )
    from_node = raw.get("from_node")
    to_node = raw.get("to_node")
    if not isinstance(from_node, str) or not from_node:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{clean_id!r}].from_node is required",
        )
    if not isinstance(to_node, str) or not to_node:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{clean_id!r}].to_node is required",
        )
    if from_node not in nodes:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{clean_id!r}].from_node references unknown node {from_node!r}",
        )
    if to_node not in nodes:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{clean_id!r}].to_node references unknown node {to_node!r}",
        )
    irreversible = raw.get("irreversible", False)
    if not _is_strict_bool(irreversible):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"edges[{clean_id!r}].irreversible must be a bool",
        )
    params = _parse_params(raw.get("params_schema"), edge_id=clean_id)
    steps = _parse_steps(raw.get("steps"), edge_id=clean_id, params=params)
    post_check = _parse_post_check(raw.get("post_check"), edge_id=clean_id)
    edge = EdgeSpec(
        edge_id=clean_id,
        from_node=from_node,
        to_node=to_node,
        description=_require_description(
            raw.get("description", ""), field=f"edges[{clean_id!r}].description"
        ),
        irreversible=irreversible,
        params=params,
        steps=steps,
        post_check=post_check,
    )
    if irreversible or nodes[to_node].irreversible:
        if len(edge.steps) != 1 or edge.steps[0].get("action") != "locate_and_click":
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{clean_id!r}] is irreversible; it must contain exactly one "
                "'locate_and_click' step (move waits into the previous edge)",
            )
        if edge.params:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{clean_id!r}] is irreversible; text params are not allowed",
            )
    return edge


def _collect_anchor_ids(draft: MapDraft) -> set[str]:
    ids: set[str] = set()
    for node in draft.nodes.values():
        ids.update(ref.anchor_id for ref in node.all_of)
        ids.update(ref.anchor_id for ref in node.none_of)
    for edge in draft.edges.values():
        for step in edge.steps:
            anchor_id = step.get("anchor_id")
            if isinstance(anchor_id, str):
                ids.add(anchor_id)
            for verify_key in ("verify",):
                verify = step.get(verify_key)
                if isinstance(verify, Mapping):
                    verify_anchor = verify.get("anchor_id")
                    if isinstance(verify_anchor, str):
                        ids.add(verify_anchor)
    return ids


def validate_map_draft(draft: MapDraft) -> set[str]:
    """校验图结构与引用；返回被引用的锚点集合。"""
    validate_map_id(draft.map_id)
    if not isinstance(draft.title, str) or not draft.title.strip():
        raise ControlMapError(MapErrorCode.INVALID_ARG, "title must be non-empty")
    _require_description(draft.description, field="description")
    _require_description(draft.app_name, field="app_name")
    _require_positive_dim(draft.source_width, field="source_width")
    _require_positive_dim(draft.source_height, field="source_height")
    if len(draft.anchors) > MAX_MAP_ANCHORS:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"anchors exceeds {MAX_MAP_ANCHORS}"
        )
    if not draft.nodes:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, "nodes must contain at least one node"
        )
    if len(draft.nodes) > MAX_MAP_NODES:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"nodes exceeds {MAX_MAP_NODES}"
        )
    if not draft.edges:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, "edges must contain at least one edge"
        )
    if len(draft.edges) > MAX_MAP_EDGES:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"edges exceeds {MAX_MAP_EDGES}"
        )
    for anchor_id, anchor in draft.anchors.items():
        if not isinstance(anchor, AnchorDraft):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG, f"anchors[{anchor_id!r}] must be an AnchorDraft"
            )
        if validate_anchor_id(anchor_id) != anchor.anchor_id:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"anchor key {anchor_id!r} != AnchorDraft.anchor_id",
            )
        _require_region(
            anchor.search_region, field=f"anchors[{anchor_id!r}].search_region"
        )
        _require_threshold(
            anchor.threshold, field=f"anchors[{anchor_id!r}].threshold"
        )
        _require_ambiguity_margin(
            anchor.ambiguity_margin, field=f"anchors[{anchor_id!r}].ambiguity_margin"
        )
        _require_description(
            anchor.description, field=f"anchors[{anchor_id!r}].description"
        )
        _require_region(
            anchor.source_region, field=f"anchors[{anchor_id!r}].source_region"
        )
    for node_id, node in draft.nodes.items():
        if not isinstance(node, NodeSpec):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG, f"nodes[{node_id!r}] must be a NodeSpec"
            )
        validate_node_id(node_id)
        if node_id != node.node_id:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG, f"node key {node_id!r} != node_id"
            )
        _require_description(node.title, field=f"nodes[{node_id!r}].title")
        _require_description(
            node.description, field=f"nodes[{node_id!r}].description"
        )
        if not _is_strict_bool(node.irreversible):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"nodes[{node_id!r}].irreversible must be a bool",
            )
        if not node.all_of or len(node.all_of) > MAX_MAP_ALL_OF:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"nodes[{node_id!r}].all_of must contain 1..{MAX_MAP_ALL_OF} refs",
            )
        if len(node.none_of) > MAX_MAP_NONE_OF:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"nodes[{node_id!r}].none_of exceeds {MAX_MAP_NONE_OF}",
            )
        all_ids: list[str] = []
        none_ids: list[str] = []
        for refs, collected, label in (
            (node.all_of, all_ids, "all_of"),
            (node.none_of, none_ids, "none_of"),
        ):
            for ref in refs:
                if not isinstance(ref, NodeAnchorRef):
                    raise ControlMapError(
                        MapErrorCode.INVALID_ARG,
                        f"nodes[{node_id!r}].{label} refs must be NodeAnchorRef",
                    )
                collected.append(validate_anchor_id(ref.anchor_id))
                _require_region(
                    ref.search_region,
                    field=f"nodes[{node_id!r}].{label}.search_region",
                )
                if ref.threshold is not None:
                    _require_threshold(
                        ref.threshold,
                        field=f"nodes[{node_id!r}].{label}.threshold",
                    )
                if ref.ambiguity_margin is not None:
                    _require_ambiguity_margin(
                        ref.ambiguity_margin,
                        field=f"nodes[{node_id!r}].{label}.ambiguity_margin",
                    )
        if len(set(all_ids)) != len(all_ids) or len(set(none_ids)) != len(none_ids):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"nodes[{node_id!r}] contains duplicate anchor references",
            )
        if set(all_ids) & set(none_ids):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"nodes[{node_id!r}] references anchors in both all_of and none_of",
            )
    for edge_id, edge in draft.edges.items():
        if not isinstance(edge, EdgeSpec):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG, f"edges[{edge_id!r}] must be an EdgeSpec"
            )
        validate_edge_id(edge_id)
        if edge_id != edge.edge_id:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG, f"edge key {edge_id!r} != edge_id"
            )
        if not isinstance(edge.from_node, str) or edge.from_node not in draft.nodes:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].from_node is unknown: {edge.from_node!r}",
            )
        if not isinstance(edge.to_node, str) or edge.to_node not in draft.nodes:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].to_node is unknown: {edge.to_node!r}",
            )
        _require_description(
            edge.description, field=f"edges[{edge_id!r}].description"
        )
        if not _is_strict_bool(edge.irreversible):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].irreversible must be a bool",
            )
        if not isinstance(edge.params, Mapping):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].params must be a mapping",
            )
        _validate_params_mapping(edge.params, edge_id=edge_id)
        _parse_steps(list(edge.steps), edge_id=edge_id, params=edge.params)
        if not isinstance(edge.post_check, PostCheckSpec):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].post_check must be a PostCheckSpec",
            )
        _require_int_range(
            edge.post_check.timeout_ms,
            field=f"edges[{edge_id!r}].post_check.timeout_ms",
            minimum=MIN_POST_CHECK_TIMEOUT_MS,
            maximum=MAX_POST_CHECK_TIMEOUT_MS,
        )
        _require_int_range(
            edge.post_check.poll_ms,
            field=f"edges[{edge_id!r}].post_check.poll_ms",
            minimum=MIN_POST_CHECK_POLL_MS,
            maximum=MAX_POST_CHECK_POLL_MS,
        )
        _require_int_range(
            edge.post_check.settle_delay_ms,
            field=f"edges[{edge_id!r}].post_check.settle_delay_ms",
            minimum=0,
            maximum=MAX_POST_CHECK_SETTLE_MS,
        )
        if edge.irreversible or draft.nodes[edge.to_node].irreversible:
            if len(edge.steps) != 1 or edge.steps[0].get("action") != "locate_and_click":
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    f"edges[{edge_id!r}] is irreversible; it must contain exactly "
                    "one 'locate_and_click' step",
                )
            if edge.params:
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    f"edges[{edge_id!r}] is irreversible; text params are not allowed",
                )
    referenced = _collect_anchor_ids(draft)
    unused = set(draft.anchors) - referenced
    if unused:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"declared but unreferenced anchor(s): {sorted(unused)}",
        )
    for anchor_id in referenced:
        if anchor_id not in draft.anchors:
            # 继承自 base_map_id 的锚点在保存时解析；此处只做语法提示。
            validate_anchor_id(anchor_id)
    return referenced


def parse_map_draft(data: Mapping[str, Any]) -> MapDraft:
    """从 MCP/JSON 形状的保存请求解析 ``MapDraft``（不做锚点裁剪）。"""
    if not isinstance(data, Mapping):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, "map_save payload must be an object"
        )
    _allowed_keys(
        data,
        (
            "map_id",
            "title",
            "description",
            "app_name",
            "source_width",
            "source_height",
            "anchors",
            "nodes",
            "edges",
        ),
        context="map_save",
    )
    anchors_raw = data.get("anchors")
    nodes_raw = data.get("nodes")
    edges_raw = data.get("edges")
    if not isinstance(anchors_raw, Mapping):
        raise ControlMapError(MapErrorCode.INVALID_ARG, "anchors must be an object")
    if not isinstance(nodes_raw, Mapping):
        raise ControlMapError(MapErrorCode.INVALID_ARG, "nodes must be an object")
    if not isinstance(edges_raw, Mapping):
        raise ControlMapError(MapErrorCode.INVALID_ARG, "edges must be an object")
    anchors = {
        anchor_id: _parse_anchor_draft(anchor_id, raw)
        for anchor_id, raw in anchors_raw.items()
    }
    nodes = {
        node_id: _parse_node(node_id, raw) for node_id, raw in nodes_raw.items()
    }
    edges = {
        edge_id: _parse_edge(edge_id, raw, nodes=nodes)
        for edge_id, raw in edges_raw.items()
    }
    draft = MapDraft(
        map_id=validate_map_id(data.get("map_id")),
        title=data.get("title", ""),
        description=data.get("description", ""),
        app_name=data.get("app_name", ""),
        source_width=_require_positive_dim(
            data.get("source_width"), field="source_width"
        ),
        source_height=_require_positive_dim(
            data.get("source_height"), field="source_height"
        ),
        anchors=anchors,
        nodes=nodes,
        edges=edges,
    )
    validate_map_draft(draft)
    return draft


def parse_map_document(data: Mapping[str, Any]) -> ControlMap:
    """解析持久化 ``map.json`` 形状，校验 Schema 与引用（不读取锚点文件）。"""
    if not isinstance(data, Mapping):
        raise ControlMapError(MapErrorCode.MAP_CORRUPTED, "map.json must be an object")
    _allowed_keys(
        data,
        (
            "schema_version",
            "map_id",
            "title",
            "description",
            "app_name",
            "source_width",
            "source_height",
            "created_at",
            "updated_at",
            "revision",
            "anchors",
            "nodes",
            "edges",
        ),
        context="map.json",
    )
    if data.get("schema_version") != SCHEMA_VERSION or isinstance(
        data.get("schema_version"), bool
    ):
        raise ControlMapError(
            MapErrorCode.MAP_CORRUPTED,
            f"schema_version must be {SCHEMA_VERSION}, got {data.get('schema_version')!r}",
        )
    for field in ("created_at", "updated_at"):
        value = data.get(field)
        if not isinstance(value, str) or not value or len(value) > 64:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, f"{field} must be a timestamp string"
            )
    revision = data.get("revision")
    if not isinstance(revision, str) or not _SHA256_RE.match(revision):
        raise ControlMapError(
            MapErrorCode.MAP_CORRUPTED, "revision must be 64 lowercase hex chars"
        )
    anchors_raw = data.get("anchors")
    nodes_raw = data.get("nodes")
    edges_raw = data.get("edges")
    if not isinstance(anchors_raw, Mapping):
        raise ControlMapError(MapErrorCode.MAP_CORRUPTED, "anchors must be an object")
    if not isinstance(nodes_raw, Mapping):
        raise ControlMapError(MapErrorCode.MAP_CORRUPTED, "nodes must be an object")
    if not isinstance(edges_raw, Mapping):
        raise ControlMapError(MapErrorCode.MAP_CORRUPTED, "edges must be an object")
    anchors = {
        anchor_id: _parse_anchor_spec(anchor_id, raw)
        for anchor_id, raw in anchors_raw.items()
    }
    nodes = {
        node_id: _parse_node(node_id, raw) for node_id, raw in nodes_raw.items()
    }
    edges = {
        edge_id: _parse_edge(edge_id, raw, nodes=nodes)
        for edge_id, raw in edges_raw.items()
    }
    for node in nodes.values():
        for ref in (*node.all_of, *node.none_of):
            if ref.anchor_id not in anchors:
                raise ControlMapError(
                    MapErrorCode.MAP_CORRUPTED,
                    f"node {node.node_id!r} references missing anchor {ref.anchor_id!r}",
                )
    for edge in edges.values():
        for step in edge.steps:
            anchor_id = step.get("anchor_id")
            if isinstance(anchor_id, str) and anchor_id not in anchors:
                raise ControlMapError(
                    MapErrorCode.MAP_CORRUPTED,
                    f"edge {edge.edge_id!r} references missing anchor {anchor_id!r}",
                )
            verify = step.get("verify")
            if isinstance(verify, Mapping):
                verify_anchor = verify.get("anchor_id")
                if isinstance(verify_anchor, str) and verify_anchor not in anchors:
                    raise ControlMapError(
                        MapErrorCode.MAP_CORRUPTED,
                        f"edge {edge.edge_id!r} verify references missing anchor "
                        f"{verify_anchor!r}",
                    )
    return ControlMap(
        schema_version=SCHEMA_VERSION,
        map_id=validate_map_id(data.get("map_id")),
        title=_require_description(data.get("title", ""), field="title"),
        description=_require_description(
            data.get("description", ""), field="description"
        ),
        app_name=_require_description(data.get("app_name", ""), field="app_name"),
        source_width=_require_positive_dim(
            data.get("source_width"), field="source_width"
        ),
        source_height=_require_positive_dim(
            data.get("source_height"), field="source_height"
        ),
        created_at=str(data["created_at"]),
        updated_at=str(data["updated_at"]),
        revision=revision,
        anchors=anchors,
        nodes=nodes,
        edges=edges,
    )


# ---------------------------------------------------------------------------
# 序列化
# ---------------------------------------------------------------------------


def _node_ref_to_document(ref: NodeAnchorRef) -> Any:
    if (
        ref.search_region is None
        and ref.threshold is None
        and ref.ambiguity_margin is None
    ):
        return ref.anchor_id
    payload: dict[str, Any] = {"anchor_id": ref.anchor_id}
    if ref.search_region is not None:
        payload["search_region"] = list(ref.search_region)
    if ref.threshold is not None:
        payload["threshold"] = ref.threshold
    if ref.ambiguity_margin is not None:
        payload["ambiguity_margin"] = ref.ambiguity_margin
    return payload


def map_to_document(control_map: ControlMap) -> dict[str, Any]:
    """序列化为持久化 ``map.json`` 形状（含 revision）。"""
    return {
        "schema_version": control_map.schema_version,
        "map_id": control_map.map_id,
        "title": control_map.title,
        "description": control_map.description,
        "app_name": control_map.app_name,
        "source_width": control_map.source_width,
        "source_height": control_map.source_height,
        "created_at": control_map.created_at,
        "updated_at": control_map.updated_at,
        "revision": control_map.revision,
        "anchors": {
            anchor_id: {
                "file": anchor.file,
                "size_px": list(anchor.size_px),
                "sha256": anchor.sha256,
                "search_region": (
                    list(anchor.search_region)
                    if anchor.search_region is not None
                    else None
                ),
                "threshold": anchor.threshold,
                "ambiguity_margin": anchor.ambiguity_margin,
                "description": anchor.description,
            }
            for anchor_id, anchor in control_map.anchors.items()
        },
        "nodes": {
            node_id: {
                "title": node.title,
                "description": node.description,
                "irreversible": node.irreversible,
                "anchors": {
                    "all_of": [_node_ref_to_document(ref) for ref in node.all_of],
                    "none_of": [_node_ref_to_document(ref) for ref in node.none_of],
                },
            }
            for node_id, node in control_map.nodes.items()
        },
        "edges": {
            edge_id: {
                "from_node": edge.from_node,
                "to_node": edge.to_node,
                "description": edge.description,
                "irreversible": edge.irreversible,
                "params_schema": {
                    name: {
                        "type": "ascii",
                        "max_len": spec.max_len,
                        "required": spec.required,
                    }
                    for name, spec in edge.params.items()
                },
                "steps": [dict(step) for step in edge.steps],
                "post_check": {
                    "timeout_ms": edge.post_check.timeout_ms,
                    "poll_ms": edge.post_check.poll_ms,
                    "settle_delay_ms": edge.post_check.settle_delay_ms,
                },
            }
            for edge_id, edge in control_map.edges.items()
        },
    }


def map_to_document_without_revision(control_map: ControlMap) -> dict[str, Any]:
    document = map_to_document(control_map)
    document.pop("revision", None)
    return document


# ---------------------------------------------------------------------------
# 编译器
# ---------------------------------------------------------------------------


def _anchor_spec(snapshot: MapSnapshot, anchor_id: str) -> AnchorSpec:
    try:
        return snapshot.anchor_specs[anchor_id]
    except KeyError as exc:
        raise ControlMapError(
            MapErrorCode.ANCHOR_MISSING,
            f"Anchor {anchor_id!r} is not present in the map snapshot",
        ) from exc


def _template_size(snapshot: MapSnapshot, anchor_id: str) -> tuple[int, int]:
    loaded = snapshot.load_template(anchor_id)
    return (loaded.width, loaded.height)


def _validate_roi_fits(
    snapshot: MapSnapshot,
    anchor_id: str,
    region: tuple[int, int, int, int] | None,
    *,
    context: str,
) -> None:
    if region is None:
        return
    left, top, right, bottom = region_to_pixel_box(
        region, snapshot.source_width, snapshot.source_height
    )
    roi_w, roi_h = right - left, bottom - top
    tpl_w, tpl_h = _template_size(snapshot, anchor_id)
    if tpl_w > roi_w or tpl_h > roi_h:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{context}: template {tpl_w}x{tpl_h} exceeds ROI {roi_w}x{roi_h} "
            f"for anchor {anchor_id!r}",
        )


def _translate_wait_spec(
    raw: Mapping[str, Any],
    *,
    snapshot: MapSnapshot,
    context: str,
) -> dict[str, Any]:
    out = dict(raw)
    mode = out.get("mode")
    if not isinstance(mode, str) or mode not in WAIT_MODES:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{context}.mode must be one of {sorted(WAIT_MODES)}",
        )
    if mode in TEMPLATE_WAIT_MODES:
        anchor_id = out.pop("anchor_id", None)
        if not isinstance(anchor_id, str):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"{context}.anchor_id is required for mode={mode!r}",
            )
        anchor_id = validate_anchor_id(anchor_id)
        spec = _anchor_spec(snapshot, anchor_id)
        out["template_id"] = anchor_id
        if "region" not in out and out.get("search_region") is None:
            if spec.search_region is not None:
                out["search_region"] = list(spec.search_region)
        if out.get("threshold") is None:
            out["threshold"] = spec.threshold
        if out.get("ambiguity_margin") is None:
            out["ambiguity_margin"] = spec.ambiguity_margin
        effective_region = out.get("search_region")
        if effective_region is None:
            effective_region = out.get("region")
        _validate_roi_fits(
            snapshot,
            anchor_id,
            _require_region(effective_region, field=f"{context}.search_region"),
            context=context,
        )
    else:
        if "anchor_id" in out:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"{context}.anchor_id is only valid for template modes",
            )
    return out


def _validate_params_mapping(
    params: Mapping[str, Any], *, edge_id: str
) -> None:
    for name, spec in params.items():
        clean_name = validate_param_name(name)
        if not isinstance(spec, ParamSpec):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].params[{clean_name!r}] must be a ParamSpec",
            )
        if not _is_strict_int(spec.max_len) or not (1 <= spec.max_len <= 1024):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].params[{clean_name!r}].max_len must be 1..1024",
            )
        if not _is_strict_bool(spec.required) or not spec.required:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].params[{clean_name!r}].required must be true",
            )
        if spec.name != clean_name:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{edge_id!r}].params[{clean_name!r}].name is inconsistent",
            )


def compile_edge(
    edge: EdgeSpec,
    snapshot: MapSnapshot,
    *,
    params: Mapping[str, str] | None = None,
    placeholder: bool = False,
    max_steps: int = DEFAULT_MAX_SEQUENCE_STEPS,
) -> CompiledEdge:
    """把地图边编译为 Phase 1 ``ValidatedStep``；``placeholder=True`` 用于保存预检。"""
    _validate_params_mapping(edge.params, edge_id=edge.edge_id)
    # 对直接构造的 EdgeSpec 也强制走同一套步骤形状校验，防止绕过
    # parse_map_draft 注入 raw template_id 或未声明参数。
    checked_steps = _parse_steps(
        list(edge.steps), edge_id=edge.edge_id, params=edge.params
    )
    if placeholder and params:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            "placeholder compilation must not receive runtime params",
        )
    if not placeholder:
        provided_params = params or {}
        missing = set(edge.params) - set(provided_params)
        if missing:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edge {edge.edge_id!r} missing required params {sorted(missing)}",
            )
        unknown = set(provided_params) - set(edge.params)
        if unknown:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edge {edge.edge_id!r} received undeclared params {sorted(unknown)}",
            )
    translated: list[dict[str, Any]] = []
    for idx, step in enumerate(checked_steps):
        context = f"edges[{edge.edge_id!r}].steps[{idx}]"
        if "text_param" in step:
            param_name = step["text_param"]
            if not isinstance(param_name, str) or param_name not in edge.params:
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    f"{context}.text_param references undeclared param {param_name!r}",
                )
            param_spec = edge.params[param_name]
            if placeholder:
                step_text = "A" * param_spec.max_len
            else:
                raw_value = (params or {}).get(param_name)
                if not isinstance(raw_value, str) or not raw_value:
                    raise ControlMapError(
                        MapErrorCode.INVALID_ARG,
                        f"{context}.text_param {param_name!r} is required and must be "
                        "a non-empty string",
                    )
                if len(raw_value) > param_spec.max_len:
                    raise ControlMapError(
                        MapErrorCode.INVALID_ARG,
                        f"{context}.text_param {param_name!r} length {len(raw_value)} "
                        f"exceeds max_len {param_spec.max_len}",
                    )
                step_text = raw_value
            translated_step = dict(step)
            translated_step.pop("text_param", None)
            translated_step["text"] = step_text
        else:
            translated_step = dict(step)
        if translated_step.get("action") == "locate_and_click":
            anchor_id = translated_step.pop("anchor_id", None)
            if not isinstance(anchor_id, str):
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG, f"{context}.anchor_id is required"
                )
            anchor_id = validate_anchor_id(anchor_id)
            spec = _anchor_spec(snapshot, anchor_id)
            translated_step["template_id"] = anchor_id
            if translated_step.get("search_region") is None:
                translated_step["search_region"] = (
                    list(spec.search_region) if spec.search_region else None
                )
            if translated_step.get("threshold") is None:
                translated_step["threshold"] = spec.threshold
            if translated_step.get("ambiguity_margin") is None:
                translated_step["ambiguity_margin"] = spec.ambiguity_margin
            _validate_roi_fits(
                snapshot,
                anchor_id,
                _require_region(
                    translated_step.get("search_region"),
                    field=f"{context}.search_region",
                ),
                context=context,
            )
        elif translated_step.get("action") == "wait_for_condition":
            translated_step = _translate_wait_spec(
                {k: v for k, v in translated_step.items() if k != "action"},
                snapshot=snapshot,
                context=context,
            )
            translated_step["action"] = "wait_for_condition"
        if "verify" in translated_step:
            translated_step["verify"] = _translate_wait_spec(
                translated_step["verify"],
                snapshot=snapshot,
                context=f"{context}.verify",
            )
        translated.append(translated_step)

    try:
        validated = validate_sequence_steps(
            translated,
            template_store=snapshot,
            max_steps=max_steps,
        )
    except ProtocolError as exc:
        raise ControlMapError(MapErrorCode.INVALID_ARG, exc.message) from exc
    step_count, hid_cmds, total_chars = count_validated_steps_budget(validated)
    return CompiledEdge(
        edge=edge,
        steps=tuple(validated),
        step_count=step_count,
        hid_cmds=hid_cmds,
        total_chars=total_chars,
    )


def compile_path(
    edges: Sequence[EdgeSpec],
    snapshot: MapSnapshot,
    *,
    params: Mapping[str, str] | None = None,
    max_edges: int = 5,
    max_steps: int = DEFAULT_MAX_SEQUENCE_STEPS,
    max_hid_cmds: int = 60,
    max_total_chars: int = 2048,
) -> tuple[CompiledEdge, ...]:
    """按显式边序列编译并做跨边预算/连通性校验（执行前调用）。"""
    if not edges:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, "edges must be a non-empty list"
        )
    if len(edges) > max_edges:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"path edge count {len(edges)} exceeds max_map_edges {max_edges}",
        )
    for idx in range(1, len(edges)):
        if edges[idx - 1].to_node != edges[idx].from_node:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edges[{idx - 1}] -> edges[{idx}] are not connected: "
                f"{edges[idx - 1].to_node!r} != {edges[idx].from_node!r}",
            )
    declarations: dict[str, ParamSpec] = {}
    for edge in edges:
        for name, spec in edge.params.items():
            previous = declarations.get(name)
            if previous is not None and (
                previous.max_len != spec.max_len or previous.required != spec.required
            ):
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    f"param {name!r} has inconsistent declarations across the path",
                )
            declarations[name] = spec
    provided = set(params or {})
    unknown = provided - set(declarations)
    if unknown:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"params contain keys not declared by this path: {sorted(unknown)}",
        )
    compiled: list[CompiledEdge] = []
    total_steps = 0
    total_hid = 0
    total_chars = 0
    for edge in edges:
        edge_params = {
            name: value
            for name, value in (params or {}).items()
            if name in edge.params
        }
        compiled_edge = compile_edge(
            edge,
            snapshot,
            params=edge_params,
            placeholder=False,
            max_steps=max_steps,
        )
        compiled.append(compiled_edge)
        total_steps += compiled_edge.step_count
        total_hid += compiled_edge.hid_cmds
        total_chars += compiled_edge.total_chars
    if total_steps > max_steps:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"path expanded steps {total_steps} exceeds max_sequence_steps {max_steps}",
        )
    if total_hid > max_hid_cmds:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"path HID command count {total_hid} exceeds limit {max_hid_cmds}",
        )
    if total_chars > max_total_chars:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"path typed ASCII characters {total_chars} exceeds limit {max_total_chars}",
        )
    return tuple(compiled)


# ---------------------------------------------------------------------------
# 受控存储
# ---------------------------------------------------------------------------


class MapStore:
    """不可变控制地图资产库（``<root>/<map_id>/map.json`` + ``anchors/*.png``）。"""

    def __init__(
        self,
        root_dir: Path,
        *,
        max_json_bytes: int = MAX_MAP_JSON_BYTES,
        max_anchors: int = MAX_MAP_ANCHORS,
        max_nodes: int = MAX_MAP_NODES,
        max_edges: int = MAX_MAP_EDGES,
        max_total_anchor_bytes: int = MAX_TOTAL_ANCHOR_BYTES,
        max_file_bytes: int = DEFAULT_MAX_TEMPLATE_BYTES,
        max_pixels: int = DEFAULT_MAX_TEMPLATE_PIXELS,
        min_template_std: float = MIN_TEMPLATE_STD,
        max_steps_per_edge: int = DEFAULT_MAX_SEQUENCE_STEPS,
    ) -> None:
        if not isinstance(root_dir, Path):
            raise ValueError(f"root_dir must be a pathlib.Path, got {root_dir!r}")
        if not _is_strict_int(max_json_bytes) or max_json_bytes <= 0:
            raise ValueError("max_json_bytes must be a positive int")
        if not _is_strict_int(max_total_anchor_bytes) or max_total_anchor_bytes <= 0:
            raise ValueError("max_total_anchor_bytes must be a positive int")
        if not _is_strict_int(max_steps_per_edge) or max_steps_per_edge < 1:
            raise ValueError("max_steps_per_edge must be a positive int")
        for name, value in (
            ("max_anchors", max_anchors),
            ("max_nodes", max_nodes),
            ("max_edges", max_edges),
        ):
            if not _is_strict_int(value) or value < 1:
                raise ValueError(f"{name} must be a positive int")
        if not _is_strict_int(max_file_bytes) or max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be a positive int")
        if not _is_strict_int(max_pixels) or max_pixels <= 0:
            raise ValueError("max_pixels must be a positive int")
        self._root_input = Path(os.path.abspath(root_dir.expanduser()))
        self._root_resolved = self._root_input.resolve()
        self._max_json_bytes = max_json_bytes
        self._max_anchors = max_anchors
        self._max_nodes = max_nodes
        self._max_edges = max_edges
        self._max_total_anchor_bytes = max_total_anchor_bytes
        self._max_file_bytes = max_file_bytes
        self._max_pixels = max_pixels
        self._min_template_std = min_template_std
        self._max_steps_per_edge = max_steps_per_edge

    @property
    def root_dir(self) -> Path:
        return self._root_resolved

    def _check_root_not_symlink(self) -> None:
        if self._root_input.is_symlink():
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"Maps root directory must not be a symlink: {self._root_input}",
            )

    def _resolve_map_dir(self, map_id: str, *, for_write: bool) -> Path:
        clean_id = validate_map_id(map_id)
        self._check_root_not_symlink()
        target = self._root_resolved / clean_id
        if target.is_symlink():
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"Map directory must not be a symlink: {clean_id!r}",
            )
        if for_write:
            if target.exists():
                raise ControlMapError(
                    MapErrorCode.MAP_ALREADY_EXISTS,
                    f"Map {clean_id!r} already exists; Phase 2 v1 does not overwrite",
                )
            if not self._root_resolved.exists():
                # 调用方负责在正式写入时创建根目录；dry_run 不会走到这里。
                raise ControlMapError(
                    MapErrorCode.MAP_NOT_FOUND,
                    f"Maps root directory does not exist: {self._root_resolved}",
                )
            return target
        if not target.exists() or not target.is_dir():
            raise ControlMapError(
                MapErrorCode.MAP_NOT_FOUND, f"Map {clean_id!r} not found"
            )
        try:
            resolved = target.resolve()
        except OSError as exc:
            raise ControlMapError(
                MapErrorCode.MAP_NOT_FOUND, f"Map {clean_id!r} is not accessible"
            ) from exc
        if not resolved.is_relative_to(self._root_resolved):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"Map path escapes root directory: {clean_id!r}",
            )
        return resolved

    def _map_json_path(self, map_dir: Path) -> Path:
        return map_dir / "map.json"

    def _anchor_path(self, map_dir: Path, anchor_id: str) -> Path:
        anchors_dir = map_dir / "anchors"
        if anchors_dir.is_symlink():
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"anchors directory must not be a symlink for map {map_dir.name!r}",
            )
        target = anchors_dir / f"{anchor_id}.png"
        if target.is_symlink():
            raise ControlMapError(
                MapErrorCode.ANCHOR_INTEGRITY_ERROR,
                f"Anchor file must not be a symlink: {anchor_id!r}",
            )
        return target

    def _read_map_json(self, map_dir: Path) -> tuple[bytes, dict[str, Any]]:
        path = self._map_json_path(map_dir)
        if path.is_symlink():
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, "map.json must not be a symlink"
            )
        if not path.exists() or not path.is_file():
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, "map.json is missing"
            )
        try:
            stat = path.stat()
        except OSError as exc:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, "map.json is not readable"
            ) from exc
        if stat.st_size <= 0 or stat.st_size > self._max_json_bytes:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED,
                f"map.json size {stat.st_size} is outside limit "
                f"(1..{self._max_json_bytes})",
            )
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, "map.json is not readable"
            ) from exc
        if len(raw_bytes) > self._max_json_bytes:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, "map.json exceeds byte limit"
            )
        try:
            decoded = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, f"map.json is not UTF-8: {exc}"
            ) from exc
        data = _loads_strict_json(decoded)
        if not isinstance(data, dict):
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, "map.json root must be an object"
            )
        return raw_bytes, data

    def _read_anchor(
        self, map_dir: Path, spec: AnchorSpec
    ) -> tuple[bytes, LoadedTemplate]:
        path = self._anchor_path(map_dir, spec.anchor_id)
        if not path.exists() or not path.is_file():
            raise ControlMapError(
                MapErrorCode.ANCHOR_MISSING,
                f"Anchor {spec.anchor_id!r} file is missing",
            )
        try:
            stat = path.stat()
        except OSError as exc:
            raise ControlMapError(
                MapErrorCode.ANCHOR_INTEGRITY_ERROR,
                f"Anchor {spec.anchor_id!r} is not readable",
            ) from exc
        if stat.st_size <= 0 or stat.st_size > self._max_file_bytes:
            raise ControlMapError(
                MapErrorCode.ANCHOR_INTEGRITY_ERROR,
                f"Anchor {spec.anchor_id!r} size {stat.st_size} is outside limit "
                f"(1..{self._max_file_bytes})",
            )
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise ControlMapError(
                MapErrorCode.ANCHOR_INTEGRITY_ERROR,
                f"Anchor {spec.anchor_id!r} is not readable",
            ) from exc
        if len(raw_bytes) > self._max_file_bytes:
            raise ControlMapError(
                MapErrorCode.ANCHOR_INTEGRITY_ERROR,
                f"Anchor {spec.anchor_id!r} exceeds byte limit",
            )
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest != spec.sha256:
            raise ControlMapError(
                MapErrorCode.ANCHOR_INTEGRITY_ERROR,
                f"Anchor {spec.anchor_id!r} sha256 mismatch",
            )
        try:
            loaded = decode_template_bytes(
                spec.anchor_id,
                raw_bytes,
                path=path,
                max_file_bytes=self._max_file_bytes,
                max_pixels=self._max_pixels,
                min_std=self._min_template_std,
            )
        except ProtocolError as exc:
            raise ControlMapError(
                MapErrorCode.ANCHOR_INTEGRITY_ERROR,
                f"Anchor {spec.anchor_id!r} failed validation: {exc.message}",
            ) from exc
        if (loaded.width, loaded.height) != spec.size_px:
            raise ControlMapError(
                MapErrorCode.ANCHOR_INTEGRITY_ERROR,
                f"Anchor {spec.anchor_id!r} decoded size "
                f"{loaded.width}x{loaded.height} != map size {spec.size_px}",
            )
        return raw_bytes, loaded

    def load_snapshot(self, map_id: str) -> MapSnapshot:
        """完整校验并加载地图快照；任何不一致都不返回可用快照。"""
        clean_id = validate_map_id(map_id)
        map_dir = self._resolve_map_dir(clean_id, for_write=False)
        _, data = self._read_map_json(map_dir)
        try:
            control_map = parse_map_document(data)
        except ControlMapError as exc:
            if exc.code == MapErrorCode.MAP_CORRUPTED:
                raise
            raise ControlMapError(MapErrorCode.MAP_CORRUPTED, exc.message) from exc
        if control_map.map_id != clean_id:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED,
                f"map.json map_id {control_map.map_id!r} != directory {clean_id!r}",
            )
        without_revision = dict(data)
        embedded_revision = without_revision.pop("revision", None)
        computed = compute_revision(without_revision)
        if embedded_revision != computed or computed != control_map.revision:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED,
                "map.json revision does not match its canonical content",
            )
        if len(control_map.anchors) > self._max_anchors:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, "anchors exceed configured maximum"
            )
        if len(control_map.nodes) > self._max_nodes:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, "nodes exceed configured maximum"
            )
        if len(control_map.edges) > self._max_edges:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED, "edges exceed configured maximum"
            )
        png_bytes: dict[str, bytes] = {}
        loaded_templates: dict[str, LoadedTemplate] = {}
        total_bytes = 0
        for anchor_id in sorted(control_map.anchors):
            spec = control_map.anchors[anchor_id]
            raw_bytes, loaded = self._read_anchor(map_dir, spec)
            total_bytes += len(raw_bytes)
            if total_bytes > self._max_total_anchor_bytes:
                raise ControlMapError(
                    MapErrorCode.ANCHOR_INTEGRITY_ERROR,
                    "Total anchor bytes exceed configured maximum",
                )
            png_bytes[anchor_id] = raw_bytes
            loaded_templates[anchor_id] = loaded
        snapshot = MapSnapshot(
            map_id=clean_id,
            source_width=control_map.source_width,
            source_height=control_map.source_height,
            anchor_specs=control_map.anchors,
            anchors=loaded_templates,
            anchor_png_bytes=png_bytes,
            revision=control_map.revision,
            control_map=control_map,
        )
        self._validate_snapshot_layout(snapshot)
        for edge in control_map.edges.values():
            compile_edge(
                edge,
                snapshot,
                placeholder=True,
                max_steps=self._max_steps_per_edge,
            )
        return snapshot

    def _validate_snapshot_layout(self, snapshot: MapSnapshot) -> None:
        control_map = snapshot.control_map
        if control_map is None:
            raise ControlMapError(
                MapErrorCode.MAP_CORRUPTED,
                "Map snapshot is missing its control_map metadata",
            )
        for anchor_id, spec in control_map.anchors.items():
            width, height = spec.size_px
            if width > snapshot.source_width or height > snapshot.source_height:
                raise ControlMapError(
                    MapErrorCode.MAP_CORRUPTED,
                    f"Anchor {anchor_id!r} size {width}x{height} exceeds map "
                    f"{snapshot.source_width}x{snapshot.source_height}",
                )
            _validate_roi_fits(
                snapshot,
                anchor_id,
                spec.search_region,
                context=f"anchors[{anchor_id!r}].search_region",
            )
        for node in control_map.nodes.values():
            for ref in (*node.all_of, *node.none_of):
                spec = snapshot.anchor_specs[ref.anchor_id]
                region = ref.search_region if ref.search_region is not None else spec.search_region
                _validate_roi_fits(
                    snapshot,
                    ref.anchor_id,
                    region,
                    context=f"nodes[{node.node_id!r}]",
                )

    def _resolve_anchors(
        self,
        draft: MapDraft,
        *,
        new_anchor_images: Mapping[str, Any],
        base_snapshot: MapSnapshot | None,
        capture_frame_size: tuple[int, int] | None,
    ) -> tuple[dict[str, AnchorSpec], dict[str, bytes], dict[str, LoadedTemplate]]:
        referenced = _collect_anchor_ids(draft)
        if len(referenced) > self._max_anchors:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"referenced anchors exceed {self._max_anchors}",
            )
        for anchor_id, image in new_anchor_images.items():
            if not isinstance(anchor_id, str):
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    f"new_anchor_images keys must be strings, got {anchor_id!r}",
                )
            validate_anchor_id(anchor_id)
            if anchor_id not in referenced:
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    f"new anchor image {anchor_id!r} is not referenced by the map",
                )
            if image is None:
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    f"new anchor image {anchor_id!r} must not be None",
                )
        if new_anchor_images:
            if capture_frame_size is None:
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    "capture_frame_size is required when saving new capture_region anchors",
                )
            if (
                not isinstance(capture_frame_size, (tuple, list))
                or len(capture_frame_size) != 2
                or not all(_is_strict_int(v) and v > 0 for v in capture_frame_size)
            ):
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    "capture_frame_size must be (width, height) positive ints",
                )
            if tuple(capture_frame_size) != (draft.source_width, draft.source_height):
                raise ControlMapError(
                    MapErrorCode.RESOLUTION_MISMATCH,
                    f"capture frame {capture_frame_size[0]}x{capture_frame_size[1]} "
                    f"!= map {draft.source_width}x{draft.source_height}",
                )
        base_specs = base_snapshot.anchor_specs if base_snapshot is not None else {}
        base_bytes = base_snapshot.anchor_png_bytes if base_snapshot is not None else {}
        specs: dict[str, AnchorSpec] = {}
        png_bytes: dict[str, bytes] = {}
        loaded_templates: dict[str, LoadedTemplate] = {}
        for anchor_id in sorted(referenced):
            draft_anchor = draft.anchors.get(anchor_id)
            base_spec = base_specs.get(anchor_id)
            image = new_anchor_images.get(anchor_id)
            if image is not None:
                if draft_anchor is None or draft_anchor.source_region is None:
                    raise ControlMapError(
                        MapErrorCode.INVALID_ARG,
                        f"Anchor {anchor_id!r} has a new image but no "
                        "anchors[...].source.kind='capture_region' declaration",
                    )
                try:
                    png_data, width, height, _std = encode_template_png(
                        image,
                        max_file_bytes=self._max_file_bytes,
                        max_pixels=self._max_pixels,
                        min_std=self._min_template_std,
                    )
                except ProtocolError as exc:
                    raise ControlMapError(
                        MapErrorCode.INVALID_ARG,
                        f"Anchor {anchor_id!r} image is invalid: {exc.message}",
                    ) from exc
                if draft_anchor is not None and draft_anchor.source_region is not None:
                    left, top, right, bottom = region_to_pixel_box(
                        draft_anchor.source_region,
                        draft.source_width,
                        draft.source_height,
                    )
                    expected = (right - left, bottom - top)
                    if (width, height) != expected:
                        raise ControlMapError(
                            MapErrorCode.INVALID_ARG,
                            f"Anchor {anchor_id!r} crop size {width}x{height} != "
                            f"source region pixel size {expected[0]}x{expected[1]}",
                        )
                try:
                    loaded = decode_template_bytes(
                        anchor_id,
                        png_data,
                        path=self._root_resolved
                        / draft.map_id
                        / "anchors"
                        / f"{anchor_id}.png",
                        max_file_bytes=self._max_file_bytes,
                        max_pixels=self._max_pixels,
                        min_std=self._min_template_std,
                    )
                except ProtocolError as exc:
                    raise ControlMapError(
                        MapErrorCode.INVALID_ARG,
                        f"Anchor {anchor_id!r} encoded PNG failed validation: "
                        f"{exc.message}",
                    ) from exc
            elif base_snapshot is not None and anchor_id in base_snapshot.anchors:
                if draft_anchor is not None and draft_anchor.source_region is not None:
                    raise ControlMapError(
                        MapErrorCode.ANCHOR_MISSING,
                        f"Anchor {anchor_id!r} declares source_region but no capture "
                        "image was provided",
                    )
                png_data = base_bytes[anchor_id]
                base_loaded = base_snapshot.anchors[anchor_id]
                loaded = replace(
                    base_loaded,
                    template_id=anchor_id,
                    path=self._root_resolved
                    / draft.map_id
                    / "anchors"
                    / f"{anchor_id}.png",
                )
                width, height = base_loaded.width, base_loaded.height
            else:
                raise ControlMapError(
                    MapErrorCode.ANCHOR_MISSING,
                    f"Anchor {anchor_id!r} has no capture image and no base_map_id source",
                )
            if draft_anchor is not None:
                search_region = draft_anchor.search_region
                threshold = draft_anchor.threshold
                margin = draft_anchor.ambiguity_margin
                description = draft_anchor.description
            elif base_spec is not None:
                search_region = base_spec.search_region
                threshold = base_spec.threshold
                margin = base_spec.ambiguity_margin
                description = base_spec.description
            else:
                search_region = None
                threshold = DEFAULT_MATCH_THRESHOLD
                margin = DEFAULT_AMBIGUITY_MARGIN
                description = ""
            specs[anchor_id] = AnchorSpec(
                anchor_id=anchor_id,
                file=f"anchors/{anchor_id}.png",
                size_px=(width, height),
                sha256=hashlib.sha256(png_data).hexdigest(),
                search_region=search_region,
                threshold=threshold,
                ambiguity_margin=margin,
                description=description,
            )
            png_bytes[anchor_id] = png_data
            loaded_templates[anchor_id] = loaded
        return specs, png_bytes, loaded_templates

    def _build_snapshot(
        self,
        draft: MapDraft,
        *,
        specs: Mapping[str, AnchorSpec],
        png_bytes: Mapping[str, bytes],
        templates: Mapping[str, LoadedTemplate],
    ) -> MapSnapshot:
        return MapSnapshot(
            map_id=draft.map_id,
            source_width=draft.source_width,
            source_height=draft.source_height,
            anchor_specs=specs,
            anchors=templates,
            anchor_png_bytes=png_bytes,
        )

    def _validate_candidate(
        self,
        draft: MapDraft,
        snapshot: MapSnapshot,
    ) -> None:
        for anchor_id, spec in snapshot.anchor_specs.items():
            width, height = spec.size_px
            if width > draft.source_width or height > draft.source_height:
                raise ControlMapError(
                    MapErrorCode.INVALID_ARG,
                    f"Anchor {anchor_id!r} size {width}x{height} exceeds map "
                    f"{draft.source_width}x{draft.source_height}",
                )
            _validate_roi_fits(
                snapshot,
                anchor_id,
                spec.search_region,
                context=f"anchors[{anchor_id!r}].search_region",
            )
        for node in draft.nodes.values():
            for ref in (*node.all_of, *node.none_of):
                spec = snapshot.anchor_specs.get(ref.anchor_id)
                if spec is None:
                    raise ControlMapError(
                        MapErrorCode.ANCHOR_MISSING,
                        f"node {node.node_id!r} references missing anchor {ref.anchor_id!r}",
                    )
                region = ref.search_region if ref.search_region is not None else spec.search_region
                _validate_roi_fits(
                    snapshot,
                    ref.anchor_id,
                    region,
                    context=f"nodes[{node.node_id!r}]",
                )
        for edge in draft.edges.values():
            compile_edge(
                edge,
                snapshot,
                placeholder=True,
                max_steps=self._max_steps_per_edge,
            )

    def _build_control_map(
        self,
        draft: MapDraft,
        *,
        specs: Mapping[str, AnchorSpec],
        now: datetime | None,
    ) -> ControlMap:
        timestamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
        provisional = ControlMap(
            schema_version=SCHEMA_VERSION,
            map_id=draft.map_id,
            title=draft.title,
            description=draft.description,
            app_name=draft.app_name,
            source_width=draft.source_width,
            source_height=draft.source_height,
            created_at=timestamp,
            updated_at=timestamp,
            revision="0" * 64,
            anchors=dict(sorted(specs.items())),
            nodes=dict(sorted(draft.nodes.items())),
            edges=dict(sorted(draft.edges.items())),
        )
        revision = compute_revision(map_to_document_without_revision(provisional))
        return replace(provisional, revision=revision)

    def _check_new_id_available(self, map_id: str) -> None:
        self._check_root_not_symlink()
        if not self._root_resolved.exists():
            return
        if not self._root_resolved.is_dir():
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"Maps root is not a directory: {self._root_resolved}",
            )
        target = self._root_resolved / validate_map_id(map_id)
        if target.is_symlink():
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"Map directory must not be a symlink: {map_id!r}",
            )
        if target.exists():
            raise ControlMapError(
                MapErrorCode.MAP_ALREADY_EXISTS,
                f"Map {map_id!r} already exists; Phase 2 v1 does not overwrite",
            )

    def _check_output_limits(
        self,
        control_map: ControlMap,
        *,
        png_bytes: Mapping[str, bytes],
    ) -> str:
        if len(png_bytes) > self._max_anchors:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"anchor count {len(png_bytes)} exceeds limit {self._max_anchors}",
            )
        total_anchor_bytes = sum(len(payload) for payload in png_bytes.values())
        if total_anchor_bytes > self._max_total_anchor_bytes:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"total anchor bytes {total_anchor_bytes} exceeds limit "
                f"{self._max_total_anchor_bytes}",
            )
        map_json_text = (
            json.dumps(
                map_to_document(control_map),
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
            + "\n"
        )
        map_json_bytes = map_json_text.encode("utf-8")
        if len(map_json_bytes) > self._max_json_bytes:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"map.json size {len(map_json_bytes)} exceeds limit {self._max_json_bytes}",
            )
        return map_json_text

    def _publish(
        self,
        control_map: ControlMap,
        *,
        png_bytes: Mapping[str, bytes],
    ) -> Path:
        map_json_text = self._check_output_limits(control_map, png_bytes=png_bytes)
        map_json_bytes = map_json_text.encode("utf-8")
        self._check_root_not_symlink()
        try:
            self._root_resolved.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"Failed to create maps root: {exc}",
            ) from exc
        target = self._resolve_map_dir(control_map.map_id, for_write=True)
        staging = self._root_resolved / (
            f".staging-{control_map.map_id}-{os.getpid()}-{uuid.uuid4().hex}"
        )
        try:
            staging.mkdir()
            anchors_dir = staging / "anchors"
            anchors_dir.mkdir()
            for anchor_id in sorted(png_bytes):
                anchor_path = anchors_dir / f"{anchor_id}.png"
                anchor_path.write_bytes(png_bytes[anchor_id])
                _fsync_file(anchor_path)
            map_json = staging / "map.json"
            map_json.write_bytes(map_json_bytes)
            _fsync_file(map_json)
            _fsync_dir(staging)
            if target.exists():
                raise ControlMapError(
                    MapErrorCode.MAP_ALREADY_EXISTS,
                    f"Map {control_map.map_id!r} already exists",
                )
            os.rename(staging, target)
            _fsync_dir(self._root_resolved)
        except ControlMapError:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        except OSError as exc:
            shutil.rmtree(staging, ignore_errors=True)
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"Failed to publish map {control_map.map_id!r}: {exc}",
            ) from exc
        return target

    def save_new(
        self,
        draft: MapDraft,
        new_anchor_images: Mapping[str, Any],
        *,
        base_map_id: str | None = None,
        capture_frame_size: tuple[int, int] | None = None,
        dry_run: bool = False,
        now: datetime | None = None,
    ) -> SavedMapInfo:
        """保存一张**新**地图；``dry_run`` 只做内存校验，不创建任何文件。"""
        validate_map_draft(draft)
        if len(draft.nodes) > self._max_nodes:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"node count {len(draft.nodes)} exceeds limit {self._max_nodes}",
            )
        if len(draft.edges) > self._max_edges:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"edge count {len(draft.edges)} exceeds limit {self._max_edges}",
            )
        self._check_new_id_available(draft.map_id)
        if base_map_id is not None:
            base_snapshot = self.load_snapshot(base_map_id)
            if (
                base_snapshot.source_width,
                base_snapshot.source_height,
            ) != (draft.source_width, draft.source_height):
                raise ControlMapError(
                    MapErrorCode.RESOLUTION_MISMATCH,
                    f"base map {base_map_id!r} is "
                    f"{base_snapshot.source_width}x{base_snapshot.source_height}, "
                    f"candidate is {draft.source_width}x{draft.source_height}",
                )
        else:
            base_snapshot = None
        specs, png_bytes, templates = self._resolve_anchors(
            draft,
            new_anchor_images=new_anchor_images,
            base_snapshot=base_snapshot,
            capture_frame_size=capture_frame_size,
        )
        snapshot = self._build_snapshot(
            draft,
            specs=specs,
            png_bytes=png_bytes,
            templates=templates,
        )
        self._validate_candidate(draft, snapshot)
        control_map = self._build_control_map(draft, specs=specs, now=now)
        self._check_output_limits(control_map, png_bytes=png_bytes)
        irreversible_edges = tuple(
            sorted(
                edge_id
                for edge_id, edge in control_map.edges.items()
                if edge.irreversible
                or control_map.nodes[edge.to_node].irreversible
            )
        )
        if dry_run:
            return SavedMapInfo(
                map_id=control_map.map_id,
                revision=control_map.revision,
                schema_version=control_map.schema_version,
                source_width=control_map.source_width,
                source_height=control_map.source_height,
                anchor_count=len(control_map.anchors),
                node_count=len(control_map.nodes),
                edge_count=len(control_map.edges),
                irreversible_edges=irreversible_edges,
                updated_at=control_map.updated_at,
                path=None,
                dry_run=True,
            )
        target = self._publish(control_map, png_bytes=png_bytes)
        return SavedMapInfo(
            map_id=control_map.map_id,
            revision=control_map.revision,
            schema_version=control_map.schema_version,
            source_width=control_map.source_width,
            source_height=control_map.source_height,
            anchor_count=len(control_map.anchors),
            node_count=len(control_map.nodes),
            edge_count=len(control_map.edges),
            irreversible_edges=irreversible_edges,
            updated_at=control_map.updated_at,
            path=target,
            dry_run=False,
        )

    def list_maps(self, include_invalid: bool = True) -> list[MapSummary]:
        """列出正式地图目录；单张损坏不影响其余地图。"""
        self._check_root_not_symlink()
        if not self._root_resolved.exists():
            return []
        if not self._root_resolved.is_dir():
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"Maps root is not a directory: {self._root_resolved}",
            )
        summaries: list[MapSummary] = []
        try:
            entries = sorted(self._root_resolved.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG, "failed to list maps root"
            ) from exc
        for entry in entries:
            if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
                continue
            try:
                validate_map_id(entry.name)
            except ControlMapError:
                continue
            summary = self._summarize_map_dir(entry)
            if summary.valid or include_invalid:
                summaries.append(summary)
        return summaries

    def _summarize_map_dir(self, map_dir: Path) -> MapSummary:
        try:
            _, data = self._read_map_json(map_dir)
            try:
                control_map = parse_map_document(data)
            except ControlMapError as exc:
                if exc.code == MapErrorCode.MAP_CORRUPTED:
                    raise
                raise ControlMapError(MapErrorCode.MAP_CORRUPTED, exc.message) from exc
            if control_map.map_id != map_dir.name:
                raise ControlMapError(
                    MapErrorCode.MAP_CORRUPTED,
                    f"map_id {control_map.map_id!r} != directory {map_dir.name!r}",
                )
            without_revision = dict(data)
            embedded_revision = without_revision.pop("revision", None)
            if embedded_revision != compute_revision(without_revision):
                raise ControlMapError(
                    MapErrorCode.MAP_CORRUPTED, "revision mismatch"
                )
            for anchor_id, spec in control_map.anchors.items():
                path = self._anchor_path(map_dir, anchor_id)
                if not path.exists() or not path.is_file():
                    raise ControlMapError(
                        MapErrorCode.ANCHOR_MISSING,
                        f"anchor {anchor_id!r} missing",
                    )
            return MapSummary(
                map_id=control_map.map_id,
                title=control_map.title,
                app_name=control_map.app_name,
                source_width=control_map.source_width,
                source_height=control_map.source_height,
                anchor_count=len(control_map.anchors),
                node_count=len(control_map.nodes),
                edge_count=len(control_map.edges),
                irreversible_edge_count=sum(
                    1
                    for edge in control_map.edges.values()
                    if edge.irreversible
                    or control_map.nodes[edge.to_node].irreversible
                ),
                updated_at=control_map.updated_at,
                revision=control_map.revision,
                valid=True,
                error_code=None,
                error=None,
            )
        except ControlMapError as exc:
            return MapSummary(
                map_id=map_dir.name,
                title="",
                app_name="",
                source_width=None,
                source_height=None,
                anchor_count=0,
                node_count=0,
                edge_count=0,
                irreversible_edge_count=0,
                updated_at=None,
                revision=None,
                valid=False,
                error_code=exc.code,
                error=exc.message,
            )
        except (OSError, ValueError):
            return MapSummary(
                map_id=map_dir.name,
                title="",
                app_name="",
                source_width=None,
                source_height=None,
                anchor_count=0,
                node_count=0,
                edge_count=0,
                irreversible_edge_count=0,
                updated_at=None,
                revision=None,
                valid=False,
                error_code=str(MapErrorCode.MAP_CORRUPTED),
                error="failed to read map metadata",
            )


def _fsync_file(path: Path) -> None:
    with open(path, "rb") as handle:
        os.fsync(handle.fileno())


def _fsync_dir(path: Path) -> None:
    if os.name != "posix":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
