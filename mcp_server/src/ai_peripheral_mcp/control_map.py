"""控制地图（Phase 2）数据模型、受控资产库、边编译器与按边执行器。

- ``MapStore``：不可变地图目录（``<map_id>/map.json`` + ``anchors/*.png``）的
  保存/加载/列表；所有读取先验路径、字节上限、``sha256`` 与图像守卫；
- ``MapSnapshot``：一次读取得到的同一份内存快照，实现 ``TemplateProvider``，
  供 ``validate_sequence_steps`` 与执行器共用，避免“校验旧图、执行新图”；
- ``compile_edge`` / ``compile_path``：把地图边的 ``anchor_id`` / ``text_param``
  翻译为 Phase 1 步骤，并复用现有白名单、坐标、预算与模板守卫；
- ``evaluate_node_state`` / ``detect_current_node`` / ``wait_for_node_state`` /
  ``execute_map_run``：单帧原子节点判定、全节点诊断、基于 ``grab_seq`` 的节点等待，
  以及带不可逆门禁、分辨率守卫、急停代次与效果聚合的显式路径执行器。

设计依据见 docs/design-control-map-phase2.md。首版不支持覆写、自动寻路与全局模板导入。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Literal
import uuid

import numpy as np

from ai_peripheral_mcp.capture.base import (
    CapturedFrame,
    CaptureStatus,
    ScreenCapture,
    frame_to_bgr_array,
)
from ai_peripheral_mcp.config import (
    DEFAULT_COMMAND_TIMEOUT_S,
    DEFAULT_MAX_MAP_EDGES,
    DEFAULT_MAX_SEQUENCE_DURATION_S,
    DEFAULT_MAX_SEQUENCE_STEPS,
    HARD_MAX_SEQUENCE_STEPS,
)
from ai_peripheral_mcp.protocol import (
    ErrorCode,
    ProtocolError,
    TransportError,
    TransportResponse,
    norm_to_hid,
    region_to_pixel_box,
    validate_region,
)
from ai_peripheral_mcp.sequence import (
    DEFAULT_MAX_FRAME_AGE_S,
    HARD_MAX_HID_COMMANDS,
    HARD_MAX_TOTAL_CHARS,
    SEQUENCE_ACTIONS,
    SequenceOutcome,
    ValidatedStep,
    _CLEANUP_RESERVE_S,
    _sleep_interruptibly,
    count_validated_steps_budget,
    execute_sequence,
    validate_sequence_steps,
)
from ai_peripheral_mcp.transport.base import HidTransport, TransportStatus
from ai_peripheral_mcp.vision import (
    DEFAULT_AMBIGUITY_MARGIN,
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_MAX_TEMPLATE_BYTES,
    DEFAULT_MAX_TEMPLATE_PIXELS,
    MIN_TEMPLATE_STD,
    LoadedTemplate,
    TemplateMatchResult,
    VisionResolutionError,
    decode_template_bytes,
    encode_template_png,
    match_template,
    pixel_to_norm,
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


# ---------------------------------------------------------------------------
# Phase 2 PR2：节点判定、等待与显式路径执行器
# ---------------------------------------------------------------------------

_NON_BUSINESS_COMMANDS: frozenset[str] = frozenset({"ping", "release_all"})
_DEADLINE_EPSILON_S = 1e-9


def _require_positive_finite_float(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{field} must be a finite positive number, got {value!r}",
        )
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"{field} must be a finite positive number, got {value!r}",
        )
    return fval


def _frame_meta_dict(frame: CapturedFrame | None) -> dict[str, Any] | None:
    if frame is None:
        return None
    return {
        "session_gen": frame.session_gen,
        "grab_seq": frame.grab_seq,
        "captured_monotonic": round(frame.captured_monotonic, 6),
    }


def _is_edge_irreversible(edge: EdgeSpec, control_map: ControlMap) -> bool:
    return bool(edge.irreversible or control_map.nodes[edge.to_node].irreversible)


def _is_stop_triggered(
    stop_event: threading.Event | None,
    expected_stop_generation: int | None,
    stop_generation_getter: Callable[[], int] | None,
) -> bool:
    if stop_event is not None and stop_event.is_set():
        return True
    if (
        stop_generation_getter is not None
        and expected_stop_generation is not None
        and stop_generation_getter() != expected_stop_generation
    ):
        return True
    return False


@dataclass(frozen=True)
class AnchorEvalResult:
    """单个锚点在单帧上的匹配评估结果。"""

    anchor_id: str
    role: Literal["all_of", "none_of"]
    status: str
    score: float
    second_best_score: float | None
    passed: bool
    match: TemplateMatchResult | None = None

    def to_public_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": self.role,
            "status": self.status,
            "score": round(self.score, 5),
            "passed": self.passed,
        }
        if self.second_best_score is not None:
            payload["second_best_score"] = round(self.second_best_score, 5)
        return payload


@dataclass(frozen=True)
class NodeStateEvaluation:
    """单个节点在同一帧上的原子评估结果。"""

    node_id: str
    matched: bool
    all_of_passed: bool
    none_of_passed: bool
    anchor_results: Mapping[str, AnchorEvalResult]
    min_all_of_score: float | None
    max_none_of_score: float | None
    ambiguous_anchors: tuple[str, ...] = ()

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "matched": self.matched,
            "all_of_passed": self.all_of_passed,
            "none_of_passed": self.none_of_passed,
            "min_all_of_score": (
                round(self.min_all_of_score, 5)
                if self.min_all_of_score is not None
                else None
            ),
            "max_none_of_score": (
                round(self.max_none_of_score, 5)
                if self.max_none_of_score is not None
                else None
            ),
            "ambiguous_anchors": list(self.ambiguous_anchors),
            "anchors": {
                aid: res.to_public_dict()
                for aid, res in self.anchor_results.items()
            },
        }


@dataclass(frozen=True)
class NodeDetectionResult:
    """全地图节点在同一帧上的唯一性诊断结果。"""

    status: Literal["matched", "unknown", "ambiguous"]
    node_id: str | None
    matched_nodes: tuple[str, ...]
    evaluations: Mapping[str, NodeStateEvaluation]
    error_code: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status,
            "node_id": self.node_id,
            "matched_nodes": list(self.matched_nodes),
            "node_scores": {
                nid: {
                    "matched": ev.matched,
                    "min_all_of_score": (
                        round(ev.min_all_of_score, 5)
                        if ev.min_all_of_score is not None
                        else None
                    ),
                    "max_none_of_score": (
                        round(ev.max_none_of_score, 5)
                        if ev.max_none_of_score is not None
                        else None
                    ),
                    "ambiguous_anchors": list(ev.ambiguous_anchors),
                }
                for nid, ev in self.evaluations.items()
            },
        }
        if self.error_code is not None:
            payload["error_code"] = self.error_code
        return payload


@dataclass(frozen=True)
class NodeWaitResult:
    """``wait_for_node_state`` 的结构化等待结果（纯观察，不发 HID）。"""

    ok: bool
    status: Literal["satisfied", "timeout", "cancelled", "error"]
    target_node: str
    elapsed_ms: float
    samples: int
    detail: str
    error_code: str | None = None
    evaluation: NodeStateEvaluation | None = None
    observed_node: str | None = None
    detection: NodeDetectionResult | None = None
    last_frame: CapturedFrame | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    may_have_taken_effect: bool = False

    def to_public_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "status": self.status,
            "target_node": self.target_node,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "samples": self.samples,
            "detail": self.detail,
            "may_have_taken_effect": self.may_have_taken_effect,
        }
        if self.error_code is not None:
            payload["error_code"] = self.error_code
        if self.observed_node is not None:
            payload["observed_node"] = self.observed_node
        if self.evaluation is not None:
            payload["evaluation"] = self.evaluation.to_public_dict()
        if self.diagnostics:
            payload["diagnostics"] = dict(self.diagnostics)
        frame_meta = _frame_meta_dict(self.last_frame)
        if frame_meta is not None:
            payload["frame_meta"] = frame_meta
        return payload


@dataclass
class MapRunOutcome:
    """``execute_map_run`` 的结构化执行结果（不携带原始图像/MCP ToolResult）。"""

    ok: bool
    status: Literal[
        "completed", "blocked", "error", "timeout", "cancelled", "verify_failed"
    ]
    run_id: str
    map_id: str
    planned_edges: list[str]
    completed_edges: int
    total_edges: int
    completed_steps: int
    total_steps: int
    elapsed_ms: float
    start_node: str | None
    final_node: str | None
    edge_results: list[dict[str, Any]] = field(default_factory=list)
    business_commands_sent: int = 0
    may_have_taken_effect: bool = False
    failed_edge_index: int | None = None
    failed_edge_id: str | None = None
    failed_step_index: int | None = None
    failure_phase: str | None = None
    failed_step_may_have_taken_effect: bool = False
    error_code: str | None = None
    message: str | None = None
    release_all_attempted: bool = False
    release_all_succeeded: bool | None = None
    blocked_edges: list[str] = field(default_factory=list)
    safe_prefix_edges: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    last_frame: CapturedFrame | None = None

    def to_public_dict(self) -> dict[str, Any]:
        frame_meta = _frame_meta_dict(self.last_frame)
        payload: dict[str, Any] = {
            "ok": self.ok,
            "status": self.status,
            "run_id": self.run_id,
            "map_id": self.map_id,
            "planned_edges": list(self.planned_edges),
            "completed_edges": self.completed_edges,
            "total_edges": self.total_edges,
            "completed_steps": self.completed_steps,
            "total_steps": self.total_steps,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "start_node": self.start_node,
            "final_node": self.final_node,
            "edge_results": list(self.edge_results),
            "business_commands_sent": self.business_commands_sent,
            "may_have_taken_effect": self.may_have_taken_effect,
        }
        if not self.ok:
            payload["failed_edge_index"] = self.failed_edge_index
            payload["failed_edge_id"] = self.failed_edge_id
            payload["failed_step_index"] = self.failed_step_index
            payload["failure_phase"] = self.failure_phase
            payload["failed_step_may_have_taken_effect"] = (
                self.failed_step_may_have_taken_effect
            )
            payload["error_code"] = self.error_code
            payload["message"] = self.message
            payload["release_all_attempted"] = self.release_all_attempted
            payload["release_all_succeeded"] = self.release_all_succeeded
            payload["blocked_edges"] = list(self.blocked_edges)
            payload["safe_prefix_edges"] = list(self.safe_prefix_edges)
            payload["diagnostics"] = dict(self.diagnostics)
            payload["frame_meta"] = frame_meta
        elif frame_meta is not None:
            payload["frame_meta"] = frame_meta
        return payload


def evaluate_node_state(
    frame_bgr: np.ndarray,
    node: NodeSpec,
    snapshot: MapSnapshot,
) -> NodeStateEvaluation:
    """在同一帧 BGR 图像上原子评估节点的 ``all_of`` 与 ``none_of`` 锚点条件。

    - ``NodeAnchorRef`` 覆写字段优先于 ``AnchorSpec`` 默认值；
    - ``all_of`` 全部为 ``found`` 才通过；
    - ``none_of`` 全部为 ``not_found`` 才通过（``found``/``ambiguous`` 均保守判失败）；
    - 快照中模板缺失或解码/校验错误直接抛 ``ControlMapError``/``ProtocolError``，绝不静默当成 ``not_found``。
    """
    if not isinstance(node, NodeSpec):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, f"node must be a NodeSpec, got {type(node).__name__}"
        )
    if not isinstance(snapshot, MapSnapshot):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"snapshot must be a MapSnapshot, got {type(snapshot).__name__}",
        )

    anchor_results: dict[str, AnchorEvalResult] = {}
    all_of_scores: list[float] = []
    none_of_scores: list[float] = []
    ambiguous_anchors: list[str] = []
    all_of_passed = bool(node.all_of)
    none_of_passed = True

    def _eval_ref(ref: NodeAnchorRef, role: Literal["all_of", "none_of"]) -> AnchorEvalResult:
        spec = _anchor_spec(snapshot, ref.anchor_id)
        loaded = snapshot.load_template(ref.anchor_id)
        effective_region = (
            ref.search_region if ref.search_region is not None else spec.search_region
        )
        effective_threshold = (
            ref.threshold if ref.threshold is not None else spec.threshold
        )
        effective_margin = (
            ref.ambiguity_margin
            if ref.ambiguity_margin is not None
            else spec.ambiguity_margin
        )
        mres = match_template(
            frame_bgr,
            loaded.image_bgr,
            search_region=effective_region,
            threshold=effective_threshold,
            ambiguity_margin=effective_margin,
        )
        if role == "all_of":
            passed = mres.status == "found"
        else:
            passed = mres.status == "not_found"
        return AnchorEvalResult(
            anchor_id=ref.anchor_id,
            role=role,
            status=mres.status,
            score=mres.score,
            second_best_score=mres.second_best_score,
            passed=passed,
            match=mres,
        )

    for ref in node.all_of:
        res = _eval_ref(ref, "all_of")
        anchor_results[ref.anchor_id] = res
        all_of_scores.append(res.score)
        if res.status == "ambiguous":
            ambiguous_anchors.append(ref.anchor_id)
        if not res.passed:
            all_of_passed = False

    for ref in node.none_of:
        res = _eval_ref(ref, "none_of")
        anchor_results[ref.anchor_id] = res
        none_of_scores.append(res.score)
        if res.status == "ambiguous":
            ambiguous_anchors.append(ref.anchor_id)
        if not res.passed:
            none_of_passed = False

    return NodeStateEvaluation(
        node_id=node.node_id,
        matched=all_of_passed and none_of_passed,
        all_of_passed=all_of_passed,
        none_of_passed=none_of_passed,
        anchor_results=anchor_results,
        min_all_of_score=min(all_of_scores) if all_of_scores else None,
        max_none_of_score=max(none_of_scores) if none_of_scores else None,
        ambiguous_anchors=tuple(ambiguous_anchors),
    )


def detect_current_node(
    frame_bgr: np.ndarray,
    snapshot: MapSnapshot,
) -> NodeDetectionResult:
    """在同一帧上评估地图内全部节点，执行唯一性诊断。"""
    if not isinstance(snapshot, MapSnapshot) or snapshot.control_map is None:
        raise ControlMapError(
            MapErrorCode.MAP_CORRUPTED,
            "MapSnapshot is missing control_map metadata",
        )
    control_map = snapshot.control_map
    evaluations: dict[str, NodeStateEvaluation] = {}
    matched: list[str] = []
    for node_id in sorted(control_map.nodes):
        ev = evaluate_node_state(frame_bgr, control_map.nodes[node_id], snapshot)
        evaluations[node_id] = ev
        if ev.matched:
            matched.append(node_id)

    if len(matched) == 1:
        return NodeDetectionResult(
            status="matched",
            node_id=matched[0],
            matched_nodes=(matched[0],),
            evaluations=evaluations,
            error_code=None,
        )
    if len(matched) == 0:
        return NodeDetectionResult(
            status="unknown",
            node_id=None,
            matched_nodes=(),
            evaluations=evaluations,
            error_code=MapErrorCode.CURRENT_NODE_UNKNOWN.value,
        )
    return NodeDetectionResult(
        status="ambiguous",
        node_id=None,
        matched_nodes=tuple(matched),
        evaluations=evaluations,
        error_code=MapErrorCode.CURRENT_NODE_AMBIGUOUS.value,
    )


def _anchor_scores_summary(ev: NodeStateEvaluation | None) -> dict[str, dict[str, Any]]:
    if ev is None:
        return {}
    return {
        aid: {
            "role": res.role,
            "status": res.status,
            "score": round(res.score, 5),
        }
        for aid, res in ev.anchor_results.items()
    }


class FrameSeqGuard:
    """运行级共享帧序号高水位守卫，跨边、跨等待与跨派发单调跟踪 ``(session_gen, grab_seq)``。"""

    def __init__(self) -> None:
        self._high_water: tuple[int, int] | None = None

    @property
    def high_water(self) -> tuple[int, int] | None:
        return self._high_water

    def is_regressed(self, seq: tuple[int, int]) -> bool:
        return self._high_water is not None and seq < self._high_water

    def observe(self, seq: tuple[int, int]) -> tuple[int, int]:
        if self._high_water is None or seq > self._high_water:
            self._high_water = seq
        return self._high_water

    def check_and_observe(
        self, seq: tuple[int, int]
    ) -> tuple[bool, tuple[int, int] | None]:
        """检查 ``seq`` 是否低于当前高水位；未倒退则推进高水位并返回 ``(True, prev_hw)``。"""
        prev = self._high_water
        if prev is not None and seq < prev:
            return (False, prev)
        if prev is None or seq > prev:
            self._high_water = seq
        return (True, prev)


def wait_for_node_state(
    capture: ScreenCapture,
    snapshot: MapSnapshot,
    target_node: NodeSpec,
    *,
    expected_resolution: tuple[int, int] | None = None,
    max_frame_age_s: float = DEFAULT_MAX_FRAME_AGE_S,
    baseline_seq: tuple[int, int] | None = None,
    post_check: PostCheckSpec | None = None,
    deadline_monotonic: float | None = None,
    stop_event: threading.Event | None = None,
    stop_generation: int | None = None,
    stop_generation_getter: Callable[[], int] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] | None = None,
    frame_guard: FrameSeqGuard | None = None,
) -> NodeWaitResult:
    """轮询新采集帧等待目标节点条件满足（纯观察，绝不发送 HID）。"""
    if not isinstance(snapshot, MapSnapshot):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, "snapshot must be a MapSnapshot"
        )
    if not isinstance(target_node, NodeSpec):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG, "target_node must be a NodeSpec"
        )
    valid_max_age = _require_positive_finite_float(
        max_frame_age_s, field="max_frame_age_s"
    )
    if expected_resolution is None:
        resolved_res = (snapshot.source_width, snapshot.source_height)
    else:
        if (
            not isinstance(expected_resolution, (tuple, list))
            or len(expected_resolution) != 2
            or not _is_strict_int(expected_resolution[0])
            or not _is_strict_int(expected_resolution[1])
            or expected_resolution[0] <= 0
            or expected_resolution[1] <= 0
        ):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"expected_resolution must be (width, height) positive ints, got {expected_resolution!r}",
            )
        resolved_res = (expected_resolution[0], expected_resolution[1])

    if baseline_seq is not None:
        if (
            not isinstance(baseline_seq, (tuple, list))
            or len(baseline_seq) != 2
            or not _is_strict_int(baseline_seq[0])
            or not _is_strict_int(baseline_seq[1])
        ):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"baseline_seq must be (session_gen, grab_seq) ints, got {baseline_seq!r}",
            )
        effective_baseline: tuple[int, int] | None = (baseline_seq[0], baseline_seq[1])
    else:
        effective_baseline = None

    if stop_generation is not None and not _is_strict_int(stop_generation):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"stop_generation must be an int or None, got {stop_generation!r}",
        )

    effective_post_check = post_check if post_check is not None else PostCheckSpec()
    expected_stop_gen = (
        stop_generation
        if stop_generation is not None
        else (stop_generation_getter() if stop_generation_getter is not None else None)
    )

    t_start = clock()
    local_deadline = t_start + (effective_post_check.timeout_ms / 1000.0)
    effective_deadline = (
        min(local_deadline, deadline_monotonic)
        if deadline_monotonic is not None
        else local_deadline
    )

    if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
        return NodeWaitResult(
            ok=False,
            status="cancelled",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=0,
            detail="Node state wait cancelled before start",
            error_code="CANCELLED",
            may_have_taken_effect=False,
        )

    if effective_deadline - clock() <= _DEADLINE_EPSILON_S:
        return NodeWaitResult(
            ok=False,
            status="timeout",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=0,
            detail=(
                f"Deadline already reached before waiting for node "
                f"{target_node.node_id!r}"
            ),
            error_code="SEQUENCE_TIMEOUT",
            may_have_taken_effect=False,
        )

    last_frame: CapturedFrame | None = None
    if effective_baseline is None:
        try:
            base_frame = capture.get_latest_frame_meta()
            base_bgr = frame_to_bgr_array(base_frame.frame)
        except Exception as exc:
            return NodeWaitResult(
                ok=False,
                status="error",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=0,
                detail=f"Failed to capture baseline frame: {exc}",
                error_code="CAPTURE_ERROR",
                may_have_taken_effect=False,
            )
        last_frame = base_frame
        base_res = (int(base_bgr.shape[1]), int(base_bgr.shape[0]))
        if base_res != resolved_res:
            return NodeWaitResult(
                ok=False,
                status="error",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=0,
                detail=(
                    f"Frame resolution changed to {base_res[0]}x{base_res[1]} "
                    f"(expected {resolved_res[0]}x{resolved_res[1]})"
                ),
                error_code=MapErrorCode.RESOLUTION_CHANGED.value,
                last_frame=base_frame,
                diagnostics={
                    "expected_resolution": list(resolved_res),
                    "actual_resolution": list(base_res),
                },
                may_have_taken_effect=False,
            )
        effective_baseline = (base_frame.session_gen, base_frame.grab_seq)
        if frame_guard is not None:
            frame_guard.observe(effective_baseline)
        if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
            return NodeWaitResult(
                ok=False,
                status="cancelled",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=0,
                detail="Node state wait cancelled after baseline capture",
                error_code="CANCELLED",
                last_frame=base_frame,
                may_have_taken_effect=False,
            )
        if effective_deadline - clock() <= _DEADLINE_EPSILON_S:
            return NodeWaitResult(
                ok=False,
                status="timeout",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=0,
                detail=(
                    f"Deadline reached while capturing baseline for node "
                    f"{target_node.node_id!r}"
                ),
                error_code="SEQUENCE_TIMEOUT",
                last_frame=base_frame,
                may_have_taken_effect=False,
            )

    if effective_post_check.settle_delay_ms > 0:
        settle_s = effective_post_check.settle_delay_ms / 1000.0
        remaining_for_settle = effective_deadline - clock()
        if remaining_for_settle + _DEADLINE_EPSILON_S < settle_s:
            return NodeWaitResult(
                ok=False,
                status="timeout",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=0,
                detail=(
                    f"Remaining time {max(0.0, remaining_for_settle):.3f}s is "
                    f"insufficient for full settle_delay_ms="
                    f"{effective_post_check.settle_delay_ms}"
                ),
                error_code="SEQUENCE_TIMEOUT",
                last_frame=last_frame,
                may_have_taken_effect=False,
            )
        interrupted = _sleep_interruptibly(settle_s, stop_event, sleep_fn)
        if interrupted or _is_stop_triggered(
            stop_event, expected_stop_gen, stop_generation_getter
        ):
            return NodeWaitResult(
                ok=False,
                status="cancelled",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=0,
                detail="Node state wait cancelled during settle delay",
                error_code="CANCELLED",
                last_frame=last_frame,
                may_have_taken_effect=False,
            )
        if effective_deadline - clock() <= _DEADLINE_EPSILON_S:
            return NodeWaitResult(
                ok=False,
                status="timeout",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=0,
                detail=(
                    f"Deadline reached during settle delay for node "
                    f"{target_node.node_id!r}"
                ),
                error_code="SEQUENCE_TIMEOUT",
                last_frame=last_frame,
                may_have_taken_effect=False,
            )

    if frame_guard is not None:
        frame_guard.observe(effective_baseline)
        high_water_seq: tuple[int, int] = frame_guard.high_water or effective_baseline
    else:
        high_water_seq = effective_baseline
    last_eval: NodeStateEvaluation | None = None
    samples = 0
    poll_attempts = 0
    matched_after_deadline = False
    saw_stale_frame = False
    last_stale_age_s: float | None = None

    while True:
        if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
            return NodeWaitResult(
                ok=False,
                status="cancelled",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=samples,
                detail="Node state wait cancelled",
                error_code="CANCELLED",
                evaluation=last_eval,
                last_frame=last_frame,
                may_have_taken_effect=False,
            )

        if effective_deadline - clock() <= _DEADLINE_EPSILON_S:
            break
        poll_attempts += 1

        try:
            current = capture.get_latest_frame_meta()
            current_bgr = frame_to_bgr_array(current.frame)
        except Exception as exc:
            if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
                return NodeWaitResult(
                    ok=False,
                    status="cancelled",
                    target_node=target_node.node_id,
                    elapsed_ms=(clock() - t_start) * 1000.0,
                    samples=samples,
                    detail="Node state wait cancelled during capture",
                    error_code="CANCELLED",
                    evaluation=last_eval,
                    last_frame=last_frame,
                    may_have_taken_effect=False,
                )
            return NodeWaitResult(
                ok=False,
                status="error",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=samples,
                detail=f"Capture error while waiting for node {target_node.node_id!r}: {exc}",
                error_code="CAPTURE_ERROR",
                evaluation=last_eval,
                last_frame=last_frame,
                may_have_taken_effect=False,
            )

        last_frame = current
        actual_res = (int(current_bgr.shape[1]), int(current_bgr.shape[0]))
        if actual_res != resolved_res:
            return NodeWaitResult(
                ok=False,
                status="error",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=samples,
                detail=(
                    f"Frame resolution changed to {actual_res[0]}x{actual_res[1]} "
                    f"while waiting for node {target_node.node_id!r} "
                    f"(expected {resolved_res[0]}x{resolved_res[1]})"
                ),
                error_code=MapErrorCode.RESOLUTION_CHANGED.value,
                evaluation=last_eval,
                last_frame=current,
                diagnostics={
                    "expected_resolution": list(resolved_res),
                    "actual_resolution": list(actual_res),
                },
                may_have_taken_effect=False,
            )

        seq_token = (current.session_gen, current.grab_seq)
        frame_age = clock() - current.captured_monotonic
        if frame_age > valid_max_age:
            saw_stale_frame = True
            last_stale_age_s = frame_age
        effective_hw = high_water_seq
        if (
            frame_guard is not None
            and frame_guard.high_water is not None
            and frame_guard.high_water > effective_hw
        ):
            effective_hw = frame_guard.high_water
        if seq_token > effective_hw:
            high_water_seq = seq_token
            if frame_guard is not None:
                frame_guard.observe(seq_token)
            if frame_age <= valid_max_age:
                samples += 1
                try:
                    ev = evaluate_node_state(current_bgr, target_node, snapshot)
                except ControlMapError as exc:
                    return NodeWaitResult(
                        ok=False,
                        status="error",
                        target_node=target_node.node_id,
                        elapsed_ms=(clock() - t_start) * 1000.0,
                        samples=samples,
                        detail=exc.message,
                        error_code=exc.code,
                        last_frame=current,
                        may_have_taken_effect=False,
                    )
                except ProtocolError as exc:
                    return NodeWaitResult(
                        ok=False,
                        status="error",
                        target_node=target_node.node_id,
                        elapsed_ms=(clock() - t_start) * 1000.0,
                        samples=samples,
                        detail=exc.message,
                        error_code=exc.code.value,
                        last_frame=current,
                        may_have_taken_effect=False,
                    )
                last_eval = ev
                if ev.matched:
                    if _is_stop_triggered(
                        stop_event, expected_stop_gen, stop_generation_getter
                    ):
                        return NodeWaitResult(
                            ok=False,
                            status="cancelled",
                            target_node=target_node.node_id,
                            elapsed_ms=(clock() - t_start) * 1000.0,
                            samples=samples,
                            detail="Node state wait cancelled after evaluation",
                            error_code="CANCELLED",
                            evaluation=ev,
                            last_frame=current,
                            may_have_taken_effect=False,
                        )
                    post_eval_now = clock()
                    post_eval_age = post_eval_now - current.captured_monotonic
                    if post_eval_now >= effective_deadline - _DEADLINE_EPSILON_S:
                        matched_after_deadline = True
                        break
                    if post_eval_age <= valid_max_age:
                        return NodeWaitResult(
                            ok=True,
                            status="satisfied",
                            target_node=target_node.node_id,
                            elapsed_ms=(post_eval_now - t_start) * 1000.0,
                            samples=samples,
                            detail=f"Reached target node {target_node.node_id!r}",
                            evaluation=ev,
                            last_frame=current,
                            may_have_taken_effect=False,
                        )
                    saw_stale_frame = True
                    last_stale_age_s = post_eval_age

        remaining_s = effective_deadline - clock()
        if remaining_s <= _DEADLINE_EPSILON_S:
            break
        sleep_dt = min(effective_post_check.poll_ms / 1000.0, remaining_s)
        interrupted = _sleep_interruptibly(sleep_dt, stop_event, sleep_fn)
        if interrupted or _is_stop_triggered(
            stop_event, expected_stop_gen, stop_generation_getter
        ):
            return NodeWaitResult(
                ok=False,
                status="cancelled",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=samples,
                detail="Node state wait cancelled during polling",
                error_code="CANCELLED",
                evaluation=last_eval,
                last_frame=last_frame,
                may_have_taken_effect=False,
            )

    elapsed_ms = (clock() - t_start) * 1000.0

    # P1-A：先检查急停事件/代次；若总截止已过，绝不发起额外诊断抓帧，也不报告 WRONG_NODE_REACHED
    if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
        return NodeWaitResult(
            ok=False,
            status="cancelled",
            target_node=target_node.node_id,
            elapsed_ms=elapsed_ms,
            samples=samples,
            detail="Node state wait cancelled at deadline",
            error_code="CANCELLED",
            evaluation=last_eval,
            last_frame=last_frame,
            may_have_taken_effect=False,
        )

    overall_deadline_expired = (
        deadline_monotonic is not None
        and (deadline_monotonic - clock()) <= _DEADLINE_EPSILON_S
    )
    if matched_after_deadline or poll_attempts == 0 or overall_deadline_expired:
        if samples == 0 and saw_stale_frame:
            stale_age = (
                last_stale_age_s
                if last_stale_age_s is not None
                else (
                    clock() - last_frame.captured_monotonic
                    if last_frame is not None
                    else valid_max_age
                )
            )
            return NodeWaitResult(
                ok=False,
                status="error",
                target_node=target_node.node_id,
                elapsed_ms=elapsed_ms,
                samples=samples,
                detail=(
                    f"Polled frame age {stale_age:.3f}s exceeds max_frame_age_s="
                    f"{valid_max_age:.3f}s before deadline while waiting for "
                    f"{target_node.node_id!r}"
                ),
                error_code=MapErrorCode.STALE_MATCH_FRAME.value,
                evaluation=last_eval,
                last_frame=last_frame,
                diagnostics={
                    "expected_node": target_node.node_id,
                    "frame_age_s": round(stale_age, 4),
                    "max_frame_age_s": valid_max_age,
                },
                may_have_taken_effect=False,
            )
        return NodeWaitResult(
            ok=False,
            status="timeout",
            target_node=target_node.node_id,
            elapsed_ms=elapsed_ms,
            samples=samples,
            detail=(
                f"Deadline exceeded after {elapsed_ms:.1f}ms while waiting for node "
                f"{target_node.node_id!r}"
            ),
            error_code="SEQUENCE_TIMEOUT",
            evaluation=last_eval,
            last_frame=last_frame,
            may_have_taken_effect=False,
        )

    # 仅在剩余总预算 > 0 时发起超时诊断抓帧；抓帧与匹配后均再次校验急停与总截止
    try:
        diag_frame = capture.get_latest_frame_meta()
        diag_bgr = frame_to_bgr_array(diag_frame.frame)
    except Exception as exc:
        if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
            return NodeWaitResult(
                ok=False,
                status="cancelled",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=samples,
                detail="Node state wait cancelled during timeout diagnosis capture",
                error_code="CANCELLED",
                evaluation=last_eval,
                last_frame=last_frame,
                may_have_taken_effect=False,
            )
        return NodeWaitResult(
            ok=False,
            status="error",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Capture error during timeout diagnosis for node "
                f"{target_node.node_id!r}: {exc}"
            ),
            error_code="CAPTURE_ERROR",
            evaluation=last_eval,
            last_frame=last_frame,
            may_have_taken_effect=False,
        )

    if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
        return NodeWaitResult(
            ok=False,
            status="cancelled",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail="Node state wait cancelled after diagnosis capture",
            error_code="CANCELLED",
            evaluation=last_eval,
            last_frame=diag_frame,
            may_have_taken_effect=False,
        )
    if (
        deadline_monotonic is not None
        and (deadline_monotonic - clock()) <= _DEADLINE_EPSILON_S
    ):
        return NodeWaitResult(
            ok=False,
            status="timeout",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Deadline exceeded during timeout diagnosis capture for node "
                f"{target_node.node_id!r}"
            ),
            error_code="SEQUENCE_TIMEOUT",
            evaluation=last_eval,
            last_frame=diag_frame,
            may_have_taken_effect=False,
        )

    diag_res = (int(diag_bgr.shape[1]), int(diag_bgr.shape[0]))
    if diag_res != resolved_res:
        return NodeWaitResult(
            ok=False,
            status="error",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Frame resolution changed to {diag_res[0]}x{diag_res[1]} "
                f"during timeout diagnosis for node {target_node.node_id!r} "
                f"(expected {resolved_res[0]}x{resolved_res[1]})"
            ),
            error_code=MapErrorCode.RESOLUTION_CHANGED.value,
            evaluation=last_eval,
            last_frame=diag_frame,
            diagnostics={
                "expected_resolution": list(resolved_res),
                "actual_resolution": list(diag_res),
            },
            may_have_taken_effect=False,
        )

    diag_age = clock() - diag_frame.captured_monotonic
    if diag_age > valid_max_age:
        return NodeWaitResult(
            ok=False,
            status="error",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Diagnosis frame age {diag_age:.3f}s exceeds max_frame_age_s="
                f"{valid_max_age:.3f}s while waiting for {target_node.node_id!r}"
            ),
            error_code=MapErrorCode.STALE_MATCH_FRAME.value,
            evaluation=last_eval,
            last_frame=diag_frame,
            diagnostics={
                "expected_node": target_node.node_id,
                "frame_age_s": round(diag_age, 4),
                "max_frame_age_s": valid_max_age,
            },
            may_have_taken_effect=False,
        )

    diag_seq = (diag_frame.session_gen, diag_frame.grab_seq)
    effective_diag_hw = high_water_seq
    if (
        frame_guard is not None
        and frame_guard.high_water is not None
        and frame_guard.high_water > effective_diag_hw
    ):
        effective_diag_hw = frame_guard.high_water
    if diag_seq < effective_diag_hw or diag_seq < effective_baseline:
        return NodeWaitResult(
            ok=False,
            status="error",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Diagnosis frame sequence {list(diag_seq)} regressed behind "
                f"high-water {list(effective_diag_hw)} / baseline {list(effective_baseline)}"
            ),
            error_code=MapErrorCode.STALE_MATCH_FRAME.value,
            evaluation=last_eval,
            last_frame=diag_frame,
            diagnostics={
                "expected_node": target_node.node_id,
                "observed_node": None,
                "reason": "diag_frame_seq_regressed",
                "high_water_seq": list(effective_diag_hw),
                "baseline_seq": list(effective_baseline),
                "observed_seq": list(diag_seq),
            },
            may_have_taken_effect=False,
        )
    if samples == 0 and diag_seq <= effective_baseline:
        return NodeWaitResult(
            ok=False,
            status="timeout",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Timed out after {elapsed_ms:.1f}ms waiting for node "
                f"{target_node.node_id!r}; no fresh frame newer than baseline "
                f"{effective_baseline} arrived"
            ),
            error_code=MapErrorCode.NODE_TRANSITION_FAILED.value,
            last_frame=diag_frame,
            diagnostics={
                "expected_node": target_node.node_id,
                "observed_node": None,
                "baseline_seq": list(effective_baseline),
            },
            may_have_taken_effect=False,
        )
    if diag_seq <= effective_diag_hw or diag_seq <= effective_baseline:
        return NodeWaitResult(
            ok=False,
            status="error",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Diagnosis frame sequence {list(diag_seq)} is not strictly newer "
                f"than high-water {list(effective_diag_hw)} and baseline "
                f"{list(effective_baseline)}"
            ),
            error_code=MapErrorCode.STALE_MATCH_FRAME.value,
            evaluation=last_eval,
            last_frame=diag_frame,
            diagnostics={
                "expected_node": target_node.node_id,
                "observed_node": None,
                "reason": "diag_frame_not_newer_than_high_water",
                "high_water_seq": list(effective_diag_hw),
                "baseline_seq": list(effective_baseline),
                "observed_seq": list(diag_seq),
            },
            may_have_taken_effect=False,
        )
    if frame_guard is not None:
        frame_guard.observe(diag_seq)

    # detect_current_node 前再次复检年龄、急停与总截止
    if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
        return NodeWaitResult(
            ok=False,
            status="cancelled",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail="Node state wait cancelled before timeout diagnosis matching",
            error_code="CANCELLED",
            evaluation=last_eval,
            last_frame=diag_frame,
            may_have_taken_effect=False,
        )
    if (
        deadline_monotonic is not None
        and (deadline_monotonic - clock()) <= _DEADLINE_EPSILON_S
    ):
        return NodeWaitResult(
            ok=False,
            status="timeout",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Deadline exceeded before timeout diagnosis matching for node "
                f"{target_node.node_id!r}"
            ),
            error_code="SEQUENCE_TIMEOUT",
            evaluation=last_eval,
            last_frame=diag_frame,
            may_have_taken_effect=False,
        )
    pre_match_age = clock() - diag_frame.captured_monotonic
    if pre_match_age > valid_max_age:
        return NodeWaitResult(
            ok=False,
            status="error",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Diagnosis frame age {pre_match_age:.3f}s exceeds max_frame_age_s="
                f"{valid_max_age:.3f}s before diagnosis matching"
            ),
            error_code=MapErrorCode.STALE_MATCH_FRAME.value,
            evaluation=last_eval,
            last_frame=diag_frame,
            diagnostics={
                "expected_node": target_node.node_id,
                "frame_age_s": round(pre_match_age, 4),
                "max_frame_age_s": valid_max_age,
            },
            may_have_taken_effect=False,
        )

    # 用年龄合格且严格新于 high-water/baseline 的新鲜诊断帧做全节点诊断
    detection: NodeDetectionResult | None = None
    if snapshot.control_map is not None:
        try:
            detection = detect_current_node(diag_bgr, snapshot)
        except (ControlMapError, ProtocolError) as exc:
            err_code = (
                exc.code
                if isinstance(exc, ControlMapError)
                else exc.code.value
            )
            return NodeWaitResult(
                ok=False,
                status="error",
                target_node=target_node.node_id,
                elapsed_ms=(clock() - t_start) * 1000.0,
                samples=samples,
                detail=exc.message,
                error_code=err_code,
                evaluation=last_eval,
                last_frame=diag_frame,
                may_have_taken_effect=False,
            )

    if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
        return NodeWaitResult(
            ok=False,
            status="cancelled",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail="Node state wait cancelled during timeout diagnosis",
            error_code="CANCELLED",
            evaluation=last_eval,
            last_frame=diag_frame,
            may_have_taken_effect=False,
        )
    if (
        deadline_monotonic is not None
        and (deadline_monotonic - clock()) <= _DEADLINE_EPSILON_S
    ):
        return NodeWaitResult(
            ok=False,
            status="timeout",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Deadline exceeded during timeout diagnosis matching for node "
                f"{target_node.node_id!r}"
            ),
            error_code="SEQUENCE_TIMEOUT",
            evaluation=last_eval,
            last_frame=diag_frame,
            may_have_taken_effect=False,
        )
    post_match_age = clock() - diag_frame.captured_monotonic
    if post_match_age > valid_max_age:
        return NodeWaitResult(
            ok=False,
            status="error",
            target_node=target_node.node_id,
            elapsed_ms=(clock() - t_start) * 1000.0,
            samples=samples,
            detail=(
                f"Diagnosis frame aged to {post_match_age:.3f}s (> {valid_max_age:.3f}s) "
                f"during timeout diagnosis matching for node {target_node.node_id!r}"
            ),
            error_code=MapErrorCode.STALE_MATCH_FRAME.value,
            evaluation=last_eval,
            last_frame=diag_frame,
            diagnostics={
                "expected_node": target_node.node_id,
                "observed_node": None,
                "frame_age_s": round(post_match_age, 4),
                "max_frame_age_s": valid_max_age,
            },
            may_have_taken_effect=False,
        )

    diag_target_eval = (
        detection.evaluations.get(target_node.node_id)
        if detection is not None
        else last_eval
    )
    diagnostics: dict[str, Any] = {
        "expected_node": target_node.node_id,
        "observed_node": None,
        "target_anchor_scores": _anchor_scores_summary(diag_target_eval),
    }
    if detection is not None:
        diagnostics["matched_nodes"] = list(detection.matched_nodes)
        diagnostics["node_scores"] = detection.to_public_dict()["node_scores"]

    if (
        detection is not None
        and detection.status == "matched"
        and detection.node_id is not None
        and detection.node_id != target_node.node_id
    ):
        diagnostics["observed_node"] = detection.node_id
        return NodeWaitResult(
            ok=False,
            status="timeout",
            target_node=target_node.node_id,
            elapsed_ms=elapsed_ms,
            samples=samples,
            detail=(
                f"Did not reach target node {target_node.node_id!r} within "
                f"{elapsed_ms:.1f}ms; frame uniquely matches node {detection.node_id!r}"
            ),
            error_code=MapErrorCode.WRONG_NODE_REACHED.value,
            evaluation=diag_target_eval,
            observed_node=detection.node_id,
            detection=detection,
            last_frame=diag_frame,
            diagnostics=diagnostics,
            may_have_taken_effect=False,
        )

    return NodeWaitResult(
        ok=False,
        status="timeout",
        target_node=target_node.node_id,
        elapsed_ms=elapsed_ms,
        samples=samples,
        detail=(
            f"Timed out after {elapsed_ms:.1f}ms waiting for target node "
            f"{target_node.node_id!r}"
        ),
        error_code=MapErrorCode.NODE_TRANSITION_FAILED.value,
        evaluation=diag_target_eval,
        observed_node=None,
        detection=detection,
        last_frame=diag_frame,
        diagnostics=diagnostics,
        may_have_taken_effect=False,
    )


class _GuardedCapture(ScreenCapture):
    """运行级粘性抓帧守卫：在 ``execute_sequence`` 与派发前检查点实施
    急停代次、分辨率漂移与帧年龄守卫。

    首次触发 abort 后状态粘性保持至整次运行结束，不可清除，后续抓帧与 HID
    派发一律拒绝（即使画面后续恢复原分辨率）。
    """

    def __init__(
        self,
        inner: ScreenCapture,
        *,
        expected_resolution: tuple[int, int],
        max_frame_age_s: float,
        clock: Callable[[], float],
        stop_event: threading.Event | None,
        expected_stop_generation: int | None,
        stop_generation_getter: Callable[[], int] | None,
        frame_guard: FrameSeqGuard | None = None,
        deadline_monotonic: float | None = None,
    ) -> None:
        self._inner = inner
        self._expected_resolution = expected_resolution
        self._max_frame_age_s = max_frame_age_s
        self._clock = clock
        self._stop_event = stop_event
        self._expected_stop_generation = expected_stop_generation
        self._stop_generation_getter = stop_generation_getter
        self._frame_guard = frame_guard if frame_guard is not None else FrameSeqGuard()
        self._deadline_monotonic = deadline_monotonic
        self.abort_reason: str | None = None
        self.abort_message: str | None = None
        self.abort_frame: CapturedFrame | None = None
        self.abort_diagnostics: dict[str, Any] = {}
        self.last_valid_frame: CapturedFrame | None = None

    @property
    def max_seen_seq(self) -> tuple[int, int] | None:
        return self._frame_guard.high_water

    def record_abort(
        self,
        reason: str,
        message: str,
        *,
        frame: CapturedFrame | None = None,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        if self.abort_reason is not None:
            return
        self.abort_reason = reason
        self.abort_message = message
        self.abort_frame = frame
        self.abort_diagnostics = dict(diagnostics) if diagnostics else {}

    def observe_seq(self, seq: tuple[int, int]) -> None:
        self._frame_guard.observe(seq)

    def start(self) -> None:
        self._inner.start()

    def close(self) -> None:
        self._inner.close()

    def status(self) -> CaptureStatus:
        return self._inner.status()

    def get_latest_frame(self) -> Any:
        return self.get_latest_frame_meta().frame

    def get_latest_frame_meta(self) -> CapturedFrame:
        if self.abort_reason is not None:
            raise RuntimeError(self.abort_message or f"Capture aborted: {self.abort_reason}")
        if _is_stop_triggered(
            self._stop_event,
            self._expected_stop_generation,
            self._stop_generation_getter,
        ):
            self.record_abort("CANCELLED", "Map run cancelled during capture check")
            raise RuntimeError(self.abort_message or "Map run cancelled")
        try:
            frame = self._inner.get_latest_frame_meta()
            bgr = frame_to_bgr_array(frame.frame)
        except Exception as exc:
            # P1-4：抓帧失败时按优先级判定主错误：CANCELLED > SEQUENCE_TIMEOUT > CAPTURE_ERROR，
            # 并将抓帧异常附入 diagnostics.secondary_abort
            cap_secondary = {
                "secondary_abort": {
                    "error_code": "CAPTURE_ERROR",
                    "message": f"Capture error: {exc}",
                }
            }
            if _is_stop_triggered(
                self._stop_event,
                self._expected_stop_generation,
                self._stop_generation_getter,
            ):
                self.record_abort(
                    "CANCELLED",
                    "Map run cancelled during capture check",
                    diagnostics=cap_secondary,
                )
            elif (
                self._deadline_monotonic is not None
                and (self._deadline_monotonic - self._clock())
                <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S
            ):
                self.record_abort(
                    "SEQUENCE_TIMEOUT",
                    "Map run deadline exceeded during capture check",
                    diagnostics=cap_secondary,
                )
            else:
                self.record_abort("CAPTURE_ERROR", f"Capture error: {exc}")
            raise
        if _is_stop_triggered(
            self._stop_event,
            self._expected_stop_generation,
            self._stop_generation_getter,
        ):
            self.record_abort(
                "CANCELLED",
                "Map run cancelled during capture check",
                frame=frame,
            )
            raise RuntimeError(self.abort_message or "Map run cancelled")
        actual_res = (int(bgr.shape[1]), int(bgr.shape[0]))
        if actual_res != self._expected_resolution:
            msg = (
                f"Capture resolution changed to {actual_res[0]}x{actual_res[1]} "
                f"(expected {self._expected_resolution[0]}x{self._expected_resolution[1]})"
            )
            self.record_abort(
                MapErrorCode.RESOLUTION_CHANGED.value,
                msg,
                frame=frame,
                diagnostics={
                    "expected_resolution": list(self._expected_resolution),
                    "actual_resolution": list(actual_res),
                },
            )
            raise VisionResolutionError(msg)
        frame_age = self._clock() - frame.captured_monotonic
        if frame_age > self._max_frame_age_s:
            msg = (
                f"Captured frame age {frame_age:.3f}s exceeds limit "
                f"{self._max_frame_age_s:.3f}s"
            )
            self.record_abort(
                MapErrorCode.STALE_MATCH_FRAME.value,
                msg,
                frame=frame,
                diagnostics={
                    "frame_age_s": round(frame_age, 4),
                    "max_frame_age_s": self._max_frame_age_s,
                },
            )
            raise RuntimeError(msg)
        seen_seq = (frame.session_gen, frame.grab_seq)
        # P0-1 / P0-2：通过运行级共享 FrameSeqGuard 拒绝倒退帧，一旦倒退粘性中止
        ok_seq, prev_hw = self._frame_guard.check_and_observe(seen_seq)
        if not ok_seq:
            assert prev_hw is not None
            msg = (
                f"Captured frame sequence regressed from {list(prev_hw)} "
                f"to {list(seen_seq)}"
            )
            self.record_abort(
                MapErrorCode.STALE_MATCH_FRAME.value,
                msg,
                frame=frame,
                diagnostics={
                    "reason": "frame_seq_regressed",
                    "max_seen_seq": list(prev_hw),
                    "observed_seq": list(seen_seq),
                },
            )
            raise RuntimeError(msg)
        self.last_valid_frame = frame
        return frame


def _transport_supports_irreversible_write_gate(
    transport: HidTransport,
) -> tuple[bool, str]:
    """P1-2：不可逆边既校验 supports_pre_write_check 能力标记，也校验绑定 send_command 实际签名。"""
    if getattr(transport, "supports_pre_write_check", False) is not True:
        return (False, "supports_pre_write_check_false")
    try:
        sig = inspect.signature(transport.send_command)
    except (TypeError, ValueError):
        return (False, "send_command_signature_uninspectable")
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    required_params = ("pre_write_check", "deadline_monotonic", "final_write_guard")
    missing = [
        name
        for name in required_params
        if name not in sig.parameters and not has_var_kw
    ]
    if missing:
        return (False, f"send_command_missing_params:{','.join(missing)}")
    return (True, "ok")


class _GuardedHidTransport(HidTransport):
    """在每次业务 ``send_command`` 前后实施取消/代次/截止时间/分辨率/帧年龄/不可逆校验并统计实际写出数。

    - 不拦截或改变 ``status()`` 与 ``release_all_best_effort()``；
    - ``ping`` / ``release_all`` 不计入 ``business_commands_sent``；
    - 凡 ``inner.send_command`` 正常返回（无论 ``resp.ok`` 真假）均计为已写出业务命令；
    - ``TransportError`` 计数遵循 ``write_started``（True 计入，False 绝不计入，None 时回退到 ``may_have_taken_effect is True``）；
    - 回执后基线只接受严格新于 ``pre_dispatch_seq`` 与边级高水位且捕获时间不早于回执的新帧。
    """

    def __init__(
        self,
        inner: HidTransport,
        *,
        capture: _GuardedCapture,
        expected_resolution: tuple[int, int],
        max_frame_age_s: float,
        deadline_monotonic: float,
        stop_event: threading.Event | None,
        expected_stop_generation: int | None,
        stop_generation_getter: Callable[[], int] | None,
        clock: Callable[[], float],
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._inner = inner
        self._capture = capture
        self._expected_resolution = expected_resolution
        self._max_frame_age_s = max_frame_age_s
        self._deadline_monotonic = deadline_monotonic
        self._stop_event = stop_event
        self._expected_stop_generation = expected_stop_generation
        self._stop_generation_getter = stop_generation_getter
        self._clock = clock
        self._sleep_fn = sleep_fn
        self.business_commands_sent = 0
        self.transport_may_have_taken_effect = False
        self.last_post_cmd_frame: CapturedFrame | None = None
        self._pending_match_frame: CapturedFrame | None = None
        self._pre_dispatch_validator: (
            Callable[[str, dict[str, Any] | None, CapturedFrame], tuple[str, str] | None]
            | None
        ) = None
        self._edge_high_water_seq: tuple[int, int] | None = None
        self._last_pre_dispatch_high_water: tuple[int, int] | None = None
        self.pre_dispatch_aborted = False
        self.abort_reason: str | None = None
        self.abort_message: str | None = None
        self.abort_frame: CapturedFrame | None = None
        self.abort_diagnostics: dict[str, Any] = {}
        self.supports_pre_write_check = _transport_supports_irreversible_write_gate(inner)[0]
        try:
            sig = inspect.signature(inner.send_command)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
            self._inner_accepts_pre_write_check = (
                "pre_write_check" in sig.parameters or has_var_kw
            )
            self._inner_accepts_deadline_monotonic = (
                "deadline_monotonic" in sig.parameters or has_var_kw
            )
            self._inner_accepts_final_write_guard = (
                "final_write_guard" in sig.parameters or has_var_kw
            )
        except (TypeError, ValueError):
            self._inner_accepts_pre_write_check = False
            self._inner_accepts_deadline_monotonic = False
            self._inner_accepts_final_write_guard = False

    def record_abort(
        self,
        reason: str,
        message: str,
        *,
        frame: CapturedFrame | None = None,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        if self.abort_reason is not None:
            return
        self.abort_reason = reason
        self.abort_message = message
        self.abort_frame = frame
        self.abort_diagnostics = dict(diagnostics) if diagnostics else {}

    def clear_edge_state(self) -> None:
        """只清理边内基线、高水位与不可逆校验器，绝不清除运行级粘性 abort。"""
        self.last_post_cmd_frame = None
        self._pending_match_frame = None
        self._pre_dispatch_validator = None
        self._edge_high_water_seq = None
        self._last_pre_dispatch_high_water = None
        self.pre_dispatch_aborted = False

    def observe_seq(self, seq: tuple[int, int]) -> None:
        if self._edge_high_water_seq is None or seq > self._edge_high_water_seq:
            self._edge_high_water_seq = seq

    def observe_pre_dispatch_seq(self, seq: tuple[int, int]) -> None:
        self.observe_seq(seq)
        if (
            self._last_pre_dispatch_high_water is None
            or seq > self._last_pre_dispatch_high_water
        ):
            self._last_pre_dispatch_high_water = seq

    def get_verify_frame_floor(self) -> tuple[int, int] | None:
        """P1-1：返回包含回执后基线与此前运行高水位的严格单调下限，verify 仅接受严格大于此下限的新帧。"""
        candidates: list[tuple[int, int]] = []
        if self._edge_high_water_seq is not None:
            candidates.append(self._edge_high_water_seq)
        if self._last_pre_dispatch_high_water is not None:
            candidates.append(self._last_pre_dispatch_high_water)
        if self.last_post_cmd_frame is not None:
            candidates.append(
                (
                    self.last_post_cmd_frame.session_gen,
                    self.last_post_cmd_frame.grab_seq,
                )
            )
        if self._capture.max_seen_seq is not None:
            candidates.append(self._capture.max_seen_seq)
        return max(candidates) if candidates else None

    @property
    def edge_high_water_seq(self) -> tuple[int, int] | None:
        return self._edge_high_water_seq

    def set_pending_match_frame(self, frame: CapturedFrame | None) -> None:
        self._pending_match_frame = frame
        if frame is not None:
            self.observe_seq((frame.session_gen, frame.grab_seq))

    def set_pre_dispatch_validator(
        self,
        validator: Callable[
            [str, dict[str, Any] | None, CapturedFrame], tuple[str, str] | None
        ]
        | None,
    ) -> None:
        self._pre_dispatch_validator = validator

    def connect(self) -> None:
        self._inner.connect()

    def close(self) -> None:
        self._inner.close()

    def status(self) -> TransportStatus:
        return self._inner.status()

    def release_all_best_effort(self) -> TransportResponse | None:
        return self._inner.release_all_best_effort()

    def _raise_pre_dispatch_abort(
        self,
        message: str,
        *,
        cause: Exception | None = None,
    ) -> Any:
        self.pre_dispatch_aborted = True
        exc = TransportError(
            ErrorCode.INVALID_ARG,
            message,
            may_have_taken_effect=False,
            write_started=False,
        )
        if cause is not None:
            raise exc from cause
        raise exc

    def _check_pre_dispatch_guards(self) -> float:
        if self.abort_reason is not None:
            self._raise_pre_dispatch_abort(
                self.abort_message or f"Aborted: {self.abort_reason}"
            )
        if self._capture.abort_reason is not None:
            self.record_abort(
                self._capture.abort_reason,
                self._capture.abort_message or f"Capture aborted: {self._capture.abort_reason}",
                frame=self._capture.abort_frame,
                diagnostics=self._capture.abort_diagnostics,
            )
            self._raise_pre_dispatch_abort(
                self.abort_message or "Capture guard aborted"
            )
        if _is_stop_triggered(
            self._stop_event,
            self._expected_stop_generation,
            self._stop_generation_getter,
        ):
            self.record_abort(
                "CANCELLED", "Map run cancelled before dispatching HID command"
            )
            self._raise_pre_dispatch_abort(
                self.abort_message or "Map run cancelled"
            )
        remaining_s = (
            self._deadline_monotonic
            - self._clock()
            - _CLEANUP_RESERVE_S
            - _DEADLINE_EPSILON_S
        )
        if remaining_s <= 0.0:
            self.record_abort(
                "SEQUENCE_TIMEOUT",
                "Map run deadline reached before dispatching HID command",
            )
            self._raise_pre_dispatch_abort(
                self.abort_message or "Map run deadline reached"
            )
        return remaining_s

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
        if cmd in _NON_BUSINESS_COMMANDS:
            extra_kw: dict[str, Any] = {}
            if self._inner_accepts_pre_write_check:
                extra_kw["pre_write_check"] = pre_write_check
            elif pre_write_check is not None:
                pre_write_check()
            if self._inner_accepts_deadline_monotonic:
                extra_kw["deadline_monotonic"] = deadline_monotonic
            if self._inner_accepts_final_write_guard:
                extra_kw["final_write_guard"] = final_write_guard
            elif final_write_guard is not None:
                final_write_guard()
            return self._inner.send_command(cmd, params, timeout_s=timeout_s, **extra_kw)

        pending_match = self._pending_match_frame if cmd == "click" else None
        if cmd == "click":
            self._pending_match_frame = None

        self._check_pre_dispatch_guards()

        pre_probe_frame = self._capture.last_valid_frame
        if self._capture.max_seen_seq is not None:
            self.observe_pre_dispatch_seq(self._capture.max_seen_seq)
        t_before_probe = self._clock()
        pre_probe_was_fresh = (
            pre_probe_frame is not None
            and (t_before_probe - pre_probe_frame.captured_monotonic)
            <= self._max_frame_age_s
        )
        watched_frame = (
            pending_match
            if pending_match is not None
            else (pre_probe_frame if pre_probe_was_fresh else None)
        )
        latest_pre_dispatch_seq: list[tuple[int, int] | None] = [None]

        def _probe_and_validate() -> float:
            self._check_pre_dispatch_guards()
            try:
                probe_frame = self._capture.get_latest_frame_meta()
            except Exception as exc:
                if self._capture.abort_reason is not None:
                    self.record_abort(
                        self._capture.abort_reason,
                        self._capture.abort_message or str(exc),
                        frame=self._capture.abort_frame,
                        diagnostics=self._capture.abort_diagnostics,
                    )
                else:
                    self.record_abort(
                        "CAPTURE_ERROR",
                        f"Failed to probe capture before HID dispatch: {exc}",
                    )
                self._raise_pre_dispatch_abort(
                    self.abort_message or str(exc), cause=exc
                )

            probe_seq = (probe_frame.session_gen, probe_frame.grab_seq)
            latest_pre_dispatch_seq[0] = probe_seq
            self.observe_pre_dispatch_seq(probe_seq)

            remaining = self._check_pre_dispatch_guards()

            if cmd == "click" and watched_frame is not None:
                watched_age = self._clock() - watched_frame.captured_monotonic
                if watched_age > self._max_frame_age_s:
                    msg = (
                        f"Matched frame age {watched_age:.3f}s exceeds limit "
                        f"{self._max_frame_age_s:.3f}s after pre-dispatch probe"
                    )
                    self._capture.record_abort(
                        MapErrorCode.STALE_MATCH_FRAME.value,
                        msg,
                        frame=watched_frame,
                        diagnostics={
                            "frame_age_s": round(watched_age, 4),
                            "max_frame_age_s": self._max_frame_age_s,
                        },
                    )
                    self.record_abort(
                        MapErrorCode.STALE_MATCH_FRAME.value,
                        msg,
                        frame=watched_frame,
                        diagnostics={
                            "frame_age_s": round(watched_age, 4),
                            "max_frame_age_s": self._max_frame_age_s,
                        },
                    )
                    self._raise_pre_dispatch_abort(msg)

            # P0-A：不可逆点击在当前 probe 帧上原子校验节点+锚点+精确 HID 坐标
            if self._pre_dispatch_validator is not None:
                try:
                    val_err = self._pre_dispatch_validator(cmd, params, probe_frame)
                except Exception as exc:
                    msg = f"Pre-dispatch validation raised an error: {exc}"
                    self.record_abort(
                        MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                        msg,
                        frame=probe_frame,
                    )
                    self._raise_pre_dispatch_abort(msg, cause=exc)
                if val_err is not None:
                    if (
                        isinstance(val_err, tuple)
                        and len(val_err) == 2
                        and isinstance(val_err[0], str)
                        and isinstance(val_err[1], str)
                    ):
                        val_code, val_msg = val_err
                    else:
                        val_code = MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
                        val_msg = f"Pre-dispatch validation rejected command: {val_err!r}"
                    self.record_abort(val_code, val_msg, frame=probe_frame)
                    self._raise_pre_dispatch_abort(val_msg)

                remaining = self._check_pre_dispatch_guards()
                probe_age = self._clock() - probe_frame.captured_monotonic
                if probe_age > self._max_frame_age_s:
                    msg = (
                        f"Pre-dispatch probe frame age {probe_age:.3f}s exceeds limit "
                        f"{self._max_frame_age_s:.3f}s after validation"
                    )
                    self._capture.record_abort(
                        MapErrorCode.STALE_MATCH_FRAME.value,
                        msg,
                        frame=probe_frame,
                        diagnostics={
                            "frame_age_s": round(probe_age, 4),
                            "max_frame_age_s": self._max_frame_age_s,
                        },
                    )
                    self.record_abort(
                        MapErrorCode.STALE_MATCH_FRAME.value,
                        msg,
                        frame=probe_frame,
                        diagnostics={
                            "frame_age_s": round(probe_age, 4),
                            "max_frame_age_s": self._max_frame_age_s,
                        },
                    )
                    self._raise_pre_dispatch_abort(msg)
                if cmd == "click" and watched_frame is not None:
                    watched_age = self._clock() - watched_frame.captured_monotonic
                    if watched_age > self._max_frame_age_s:
                        msg = (
                            f"Matched frame age {watched_age:.3f}s exceeds limit "
                            f"{self._max_frame_age_s:.3f}s after pre-dispatch validation"
                        )
                        self._capture.record_abort(
                            MapErrorCode.STALE_MATCH_FRAME.value,
                            msg,
                            frame=watched_frame,
                            diagnostics={
                                "frame_age_s": round(watched_age, 4),
                                "max_frame_age_s": self._max_frame_age_s,
                            },
                        )
                        self.record_abort(
                            MapErrorCode.STALE_MATCH_FRAME.value,
                            msg,
                            frame=watched_frame,
                            diagnostics={
                                "frame_age_s": round(watched_age, 4),
                                "max_frame_age_s": self._max_frame_age_s,
                            },
                        )
                        self._raise_pre_dispatch_abort(msg)
            return remaining

        # 入口先做一次 probe + 校验以快速失败并按真实剩余总预算收紧 timeout_s
        remaining_s = _probe_and_validate()
        effective_timeout_s = (
            remaining_s if timeout_s is None else min(float(timeout_s), remaining_s)
        )

        # P0-1：实际写前线性化点闭包——在串口完成写前准备/自动重连/release_all 之后、
        # self._serial.write() 之前再次执行急停/代次/截止/分辨率/高水位复检（不可逆 click 重跑全校验）
        def _final_pre_write_check() -> None:
            if pre_write_check is not None:
                pre_write_check()
            _probe_and_validate()

        # P0-1：最终轻量写前守卫——仅复检 stop/代次/绝对截止/粘性 abort，不做抓帧或视觉匹配，
        # 在串口最后一次可阻塞 timeout/write_timeout 配置之后、write() 之前执行。
        def _lightweight_final_write_guard() -> None:
            if final_write_guard is not None:
                final_write_guard()
            self._check_pre_dispatch_guards()

        # P1-2：计算底层 transport 时钟域下的绝对 deadline，确保 pre_write_check 耗时计入串口预算
        effective_abs_deadline = (
            min(self._deadline_monotonic, deadline_monotonic)
            if deadline_monotonic is not None
            else self._deadline_monotonic
        )
        inner_clock = getattr(self._inner, "_clock", None)
        if inner_clock is self._clock or (
            inner_clock is None and self._clock is time.monotonic
        ):
            tx_deadline = effective_abs_deadline
        else:
            ref_clock = inner_clock if callable(inner_clock) else time.monotonic
            tx_deadline = ref_clock() + max(0.0, effective_abs_deadline - self._clock())

        try:
            call_kw: dict[str, Any] = {}
            if self._inner_accepts_pre_write_check:
                call_kw["pre_write_check"] = _final_pre_write_check
            else:
                _final_pre_write_check()
            if self._inner_accepts_deadline_monotonic:
                call_kw["deadline_monotonic"] = tx_deadline
            if self._inner_accepts_final_write_guard:
                call_kw["final_write_guard"] = _lightweight_final_write_guard
            else:
                _lightweight_final_write_guard()
            resp = self._inner.send_command(
                cmd,
                params,
                timeout_s=effective_timeout_s,
                **call_kw,
            )
        except TransportError as exc:
            # P1-D：优先按 write_started 判定是否实际进入底层写出；None 时回退到 may_have_taken_effect
            if exc.write_started is True or (
                exc.write_started is None and exc.may_have_taken_effect is True
            ):
                self.business_commands_sent += 1
                self.transport_may_have_taken_effect = True
            elif exc.write_started is False and (
                "[SEQUENCE_TIMEOUT]" in exc.message
                or (
                    self._deadline_monotonic - self._clock()
                    <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S
                )
            ):
                self.record_abort(
                    "SEQUENCE_TIMEOUT",
                    exc.message or "Map run deadline exceeded before serial write",
                )
                self.pre_dispatch_aborted = True
            raise

        # 只要 inner.send_command 正常返回（无论 resp.ok 真假），命令均已实际写出
        self.business_commands_sent += 1
        if not resp.ok and resp.err == ErrorCode.USB_NOT_MOUNTED:
            self.transport_may_have_taken_effect = True

        # P1-4：失败回执不需要 post-command baseline，绝不发起抓帧，直接保留设备主错误
        if not resp.ok:
            self.last_post_cmd_frame = None
            return resp

        ack_monotonic = self._clock()
        # P1-4：收到成功回执后、发起基线抓帧前先查急停与剩余总预算；已耗尽则 0 次抓帧直接终止
        if _is_stop_triggered(
            self._stop_event,
            self._expected_stop_generation,
            self._stop_generation_getter,
        ):
            self.last_post_cmd_frame = None
            self.record_abort(
                "CANCELLED",
                "Map run cancelled before capturing post-command baseline frame",
            )
            return resp
        if (
            self._deadline_monotonic - ack_monotonic
            <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S
        ):
            self.last_post_cmd_frame = None
            self.record_abort(
                "SEQUENCE_TIMEOUT",
                "Map run deadline reached before capturing post-command baseline frame",
            )
            return resp

        pre_dispatch_seq = latest_pre_dispatch_seq[0]
        assert pre_dispatch_seq is not None
        required_seq = (
            self._edge_high_water_seq
            if self._edge_high_water_seq is not None
            else pre_dispatch_seq
        )
        if pre_dispatch_seq > required_seq:
            required_seq = pre_dispatch_seq

        # P1-B：成功回执后只接受严格新于 pre_dispatch_seq 与边级高水位且捕获时间 >= ack_monotonic 的帧
        poll_budget_s = min(0.25, self._max_frame_age_s)
        poll_deadline = min(
            ack_monotonic + poll_budget_s,
            self._deadline_monotonic - _CLEANUP_RESERVE_S,
        )
        post_frame: CapturedFrame | None = None
        saw_seq_regression = False
        saw_pre_ack_timestamp = False
        last_rejected_frame: CapturedFrame | None = None

        while True:
            try:
                cand = self._capture.get_latest_frame_meta()
            except Exception as exc:
                self.last_post_cmd_frame = None
                cap_secondary = {
                    "secondary_abort": {
                        "error_code": "CAPTURE_ERROR",
                        "message": f"Post-command baseline capture failed: {exc}",
                    }
                }
                if _is_stop_triggered(
                    self._stop_event,
                    self._expected_stop_generation,
                    self._stop_generation_getter,
                ):
                    self.record_abort(
                        "CANCELLED",
                        "Map run cancelled during post-command baseline capture",
                        diagnostics=cap_secondary,
                    )
                elif (
                    self._deadline_monotonic - self._clock()
                    <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S
                ):
                    self.record_abort(
                        "SEQUENCE_TIMEOUT",
                        "Map run deadline exceeded during post-command baseline capture",
                        diagnostics=cap_secondary,
                    )
                elif self._capture.abort_reason is not None:
                    self.record_abort(
                        self._capture.abort_reason,
                        self._capture.abort_message or str(exc),
                        frame=self._capture.abort_frame,
                        diagnostics=self._capture.abort_diagnostics,
                    )
                else:
                    self.record_abort(
                        "CAPTURE_ERROR",
                        f"Failed to capture post-command baseline frame: {exc}",
                    )
                return resp

            # P1-4：抓帧完成后再次复检 stop 与总截止；已耗尽不得把该帧当作可用基线
            if _is_stop_triggered(
                self._stop_event,
                self._expected_stop_generation,
                self._stop_generation_getter,
            ):
                self.last_post_cmd_frame = None
                self.record_abort(
                    "CANCELLED",
                    "Map run cancelled after post-command baseline capture",
                    frame=cand,
                )
                return resp
            if (
                self._deadline_monotonic - self._clock()
                <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S
            ):
                self.last_post_cmd_frame = None
                self.record_abort(
                    "SEQUENCE_TIMEOUT",
                    "Map run deadline reached after post-command baseline capture",
                    frame=cand,
                )
                return resp

            cand_seq = (cand.session_gen, cand.grab_seq)
            if cand_seq < required_seq:
                saw_seq_regression = True
                last_rejected_frame = cand
            elif cand_seq > required_seq:
                if cand.captured_monotonic >= ack_monotonic - _DEADLINE_EPSILON_S:
                    post_frame = cand
                    self.observe_seq(cand_seq)
                    break
                saw_pre_ack_timestamp = True
                last_rejected_frame = cand
                self.observe_seq(cand_seq)
                required_seq = self._edge_high_water_seq or cand_seq
            else:
                last_rejected_frame = cand

            rem_poll = poll_deadline - self._clock()
            if rem_poll <= _DEADLINE_EPSILON_S:
                break
            step_s = min(0.02, rem_poll)
            interrupted = _sleep_interruptibly(step_s, self._stop_event, self._sleep_fn)
            if interrupted or _is_stop_triggered(
                self._stop_event,
                self._expected_stop_generation,
                self._stop_generation_getter,
            ):
                self.last_post_cmd_frame = None
                self.record_abort(
                    "CANCELLED",
                    "Map run cancelled while waiting for post-command baseline frame",
                    frame=last_rejected_frame,
                )
                return resp
            if (
                self._deadline_monotonic - self._clock()
                <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S
            ):
                self.last_post_cmd_frame = None
                self.record_abort(
                    "SEQUENCE_TIMEOUT",
                    "Map run deadline reached while waiting for post-command baseline frame",
                    frame=last_rejected_frame,
                )
                return resp

        if post_frame is not None:
            self.last_post_cmd_frame = post_frame
            return resp

        self.last_post_cmd_frame = None
        if (
            self._deadline_monotonic - self._clock()
            <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S
        ):
            self.record_abort(
                "SEQUENCE_TIMEOUT",
                "Map run deadline reached before post-command baseline frame arrived",
                frame=last_rejected_frame,
            )
        elif saw_pre_ack_timestamp and not saw_seq_regression:
            self.record_abort(
                MapErrorCode.STALE_MATCH_FRAME.value,
                (
                    "Post-command baseline frame timestamp predates HID command "
                    "acknowledgement; refusing to accept pre-command frame"
                ),
                frame=last_rejected_frame,
                diagnostics={
                    "reason": "post_command_baseline_predates_ack",
                    "ack_monotonic": round(ack_monotonic, 6),
                    "required_after_seq": list(required_seq),
                },
            )
        else:
            reason_tag = (
                "post_command_baseline_seq_regressed"
                if saw_seq_regression
                else "post_command_baseline_unavailable"
            )
            self.record_abort(
                "CAPTURE_ERROR",
                (
                    "Failed to obtain strictly monotonic post-command baseline frame "
                    f"(reason={reason_tag}, required_after_seq={list(required_seq)})"
                ),
                frame=last_rejected_frame,
                diagnostics={
                    "reason": reason_tag,
                    "required_after_seq": list(required_seq),
                },
            )
        return resp


def execute_map_run(
    snapshot: MapSnapshot,
    edges: Sequence[str],
    *,
    params: Mapping[str, str] | None = None,
    allow_irreversible: bool = False,
    confirm_irreversible_edges: list[str] | None = None,
    confirm_map_revision: str | None = None,
    max_duration_s: float | None = None,
    max_frame_age_s: float = DEFAULT_MAX_FRAME_AGE_S,
    max_edges: int = DEFAULT_MAX_MAP_EDGES,
    max_steps: int = DEFAULT_MAX_SEQUENCE_STEPS,
    max_hid_cmds: int = HARD_MAX_HID_COMMANDS,
    max_total_chars: int = HARD_MAX_TOTAL_CHARS,
    command_timeout_s: float = DEFAULT_COMMAND_TIMEOUT_S,
    max_sequence_duration_s: float = DEFAULT_MAX_SEQUENCE_DURATION_S,
    capture: ScreenCapture,
    transport: HidTransport,
    stop_event: threading.Event | None = None,
    stop_generation: int | None = None,
    stop_generation_getter: Callable[[], int] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] | None = None,
    release_all_fn: Callable[[], bool] | None = None,
    started_monotonic: float | None = None,
) -> MapRunOutcome:
    """在已持有 ``hid_exec_lock`` 的前提下按显式边序列执行控制地图路径。

    不获取 ``hid_exec_lock``，不注册 ``active_cancel_event``；所有静态预检、
    不可逆门禁、入口帧分辨率/新鲜度与起点唯一性校验均在 0 HID 前完成。
    """
    t_queued = started_monotonic if started_monotonic is not None else clock()
    run_id = uuid.uuid4().hex[:12]

    # 1. 快照完整性与参数类型预校验（全部在任何业务 HID 前）
    if (
        not isinstance(snapshot, MapSnapshot)
        or snapshot.control_map is None
        or not snapshot.revision
        or snapshot.revision != snapshot.control_map.revision
    ):
        raise ControlMapError(
            MapErrorCode.MAP_CORRUPTED,
            "MapSnapshot must include a consistent control_map and revision",
        )
    control_map = snapshot.control_map

    if not _is_strict_bool(allow_irreversible):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"allow_irreversible must be a strict bool, got {allow_irreversible!r}",
        )
    if confirm_irreversible_edges is not None:
        if not isinstance(confirm_irreversible_edges, list) or not all(
            isinstance(item, str) and bool(item)
            for item in confirm_irreversible_edges
        ):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                "confirm_irreversible_edges must be a list of non-empty edge IDs or None",
            )
    if confirm_map_revision is not None and not isinstance(confirm_map_revision, str):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"confirm_map_revision must be a string or None, got {confirm_map_revision!r}",
        )
    if params is not None and not isinstance(params, Mapping):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"params must be a mapping or None, got {type(params).__name__}",
        )
    valid_max_frame_age = _require_positive_finite_float(
        max_frame_age_s, field="max_frame_age_s"
    )
    valid_cmd_timeout = _require_positive_finite_float(
        command_timeout_s, field="command_timeout_s"
    )
    valid_max_seq_duration = _require_positive_finite_float(
        max_sequence_duration_s, field="max_sequence_duration_s"
    )
    if max_duration_s is not None:
        valid_req_duration = _require_positive_finite_float(
            max_duration_s, field="max_duration_s"
        )
        effective_max_duration = min(valid_req_duration, valid_max_seq_duration)
    else:
        effective_max_duration = valid_max_seq_duration

    for budget_name, budget_val in (
        ("max_edges", max_edges),
        ("max_steps", max_steps),
        ("max_hid_cmds", max_hid_cmds),
        ("max_total_chars", max_total_chars),
    ):
        if not _is_strict_int(budget_val) or budget_val < 1:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"{budget_name} must be a positive integer, got {budget_val!r}",
            )

    if stop_generation is not None and not _is_strict_int(stop_generation):
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            f"stop_generation must be an int or None, got {stop_generation!r}",
        )
    expected_stop_gen = (
        stop_generation
        if stop_generation is not None
        else (stop_generation_getter() if stop_generation_getter is not None else None)
    )

    if not isinstance(edges, (list, tuple)) or not edges:
        raise ControlMapError(
            MapErrorCode.INVALID_ARG,
            "edges must be a non-empty list of edge IDs",
        )
    edge_ids: list[str] = []
    edge_specs: list[EdgeSpec] = []
    for raw_eid in edges:
        eid = validate_edge_id(raw_eid)
        spec = control_map.edges.get(eid)
        if spec is None:
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"Unknown edge_id {eid!r} in map {control_map.map_id!r}",
            )
        edge_ids.append(eid)
        edge_specs.append(spec)

    # 2. 路径编译（连通性、参数槽、逐边白名单与跨边预算，0 HID）
    compiled_edges = compile_path(
        edge_specs,
        snapshot,
        params=params,
        max_edges=max_edges,
        max_steps=max_steps,
        max_hid_cmds=max_hid_cmds,
        max_total_chars=max_total_chars,
    )

    planned_edges = [ce.edge.edge_id for ce in compiled_edges]
    total_edges = len(compiled_edges)
    total_steps = sum(ce.step_count for ce in compiled_edges)
    start_node = compiled_edges[0].edge.from_node
    expected_resolution = (snapshot.source_width, snapshot.source_height)
    deadline = t_queued + effective_max_duration

    completed_edges = 0
    completed_steps = 0
    final_node: str | None = None
    edge_results: list[dict[str, Any]] = []
    last_frame: CapturedFrame | None = None

    frame_guard = FrameSeqGuard()
    guarded_capture = _GuardedCapture(
        capture,
        expected_resolution=expected_resolution,
        max_frame_age_s=valid_max_frame_age,
        clock=clock,
        stop_event=stop_event,
        expected_stop_generation=expected_stop_gen,
        stop_generation_getter=stop_generation_getter,
        frame_guard=frame_guard,
        deadline_monotonic=deadline,
    )
    guarded_transport = _GuardedHidTransport(
        transport,
        capture=guarded_capture,
        expected_resolution=expected_resolution,
        max_frame_age_s=valid_max_frame_age,
        deadline_monotonic=deadline,
        stop_event=stop_event,
        expected_stop_generation=expected_stop_gen,
        stop_generation_getter=stop_generation_getter,
        clock=clock,
        sleep_fn=sleep_fn,
    )

    def _sticky_abort() -> tuple[str, str, dict[str, Any], CapturedFrame | None] | None:
        cap_abort: tuple[str, str, dict[str, Any], CapturedFrame | None] | None = (
            (
                guarded_capture.abort_reason,
                guarded_capture.abort_message
                or f"Capture guard aborted: {guarded_capture.abort_reason}",
                dict(guarded_capture.abort_diagnostics),
                guarded_capture.abort_frame,
            )
            if guarded_capture.abort_reason is not None
            else None
        )
        tx_abort: tuple[str, str, dict[str, Any], CapturedFrame | None] | None = (
            (
                guarded_transport.abort_reason,
                guarded_transport.abort_message
                or f"Transport guard aborted: {guarded_transport.abort_reason}",
                dict(guarded_transport.abort_diagnostics),
                guarded_transport.abort_frame,
            )
            if guarded_transport.abort_reason is not None
            else None
        )
        if cap_abort is None:
            return tx_abort
        if tx_abort is None:
            return cap_abort

        # P1-4：急停 CANCELLED > 总截止 SEQUENCE_TIMEOUT > 其他粘性异常；被降级异常附入 secondary_abort
        def _abort_rank(code: str) -> int:
            if code == "CANCELLED":
                return 0
            if code == "SEQUENCE_TIMEOUT":
                return 1
            return 2

        primary, secondary = (
            (tx_abort, cap_abort)
            if _abort_rank(tx_abort[0]) < _abort_rank(cap_abort[0])
            else (cap_abort, tx_abort)
        )
        merged_diag = dict(primary[2])
        if (
            secondary[0] != primary[0]
            and "secondary_abort" not in merged_diag
        ):
            merged_diag["secondary_abort"] = {
                "error_code": secondary[0],
                "message": secondary[1],
            }
        return (primary[0], primary[1], merged_diag, primary[3] or secondary[3])

    def _status_for_abort_code(
        code: str,
    ) -> Literal["blocked", "error", "timeout", "cancelled"]:
        if code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value:
            return "blocked"
        if code == "CANCELLED":
            return "cancelled"
        if code == "SEQUENCE_TIMEOUT":
            return "timeout"
        return "error"

    def _make_failure(
        *,
        status: Literal["blocked", "error", "timeout", "cancelled", "verify_failed"],
        error_code: str,
        message: str,
        failure_phase: str,
        failed_edge_index: int | None = None,
        failed_edge_id: str | None = None,
        failed_step_index: int | None = None,
        failed_step_may_have_taken_effect: bool = False,
        extra_may_have_taken_effect: bool = False,
        release_all_attempted: bool = False,
        release_all_succeeded: bool | None = None,
        blocked_edges: Sequence[str] = (),
        safe_prefix_edges: Sequence[str] = (),
        diagnostics: Mapping[str, Any] | None = None,
        frame: CapturedFrame | None = None,
    ) -> MapRunOutcome:
        if failure_phase in {"precheck", "gate", "start_node_check"} and (
            guarded_transport.business_commands_sent == 0
            and not guarded_transport.transport_may_have_taken_effect
        ):
            may_effect = False
        else:
            may_effect = bool(
                guarded_transport.business_commands_sent > 0
                or guarded_transport.transport_may_have_taken_effect
                or failed_step_may_have_taken_effect
                or extra_may_have_taken_effect
            )
        return MapRunOutcome(
            ok=False,
            status=status,
            run_id=run_id,
            map_id=control_map.map_id,
            planned_edges=planned_edges,
            completed_edges=completed_edges,
            total_edges=total_edges,
            completed_steps=completed_steps,
            total_steps=total_steps,
            elapsed_ms=(clock() - t_queued) * 1000.0,
            start_node=start_node,
            final_node=final_node,
            edge_results=edge_results,
            business_commands_sent=guarded_transport.business_commands_sent,
            may_have_taken_effect=may_effect,
            failed_edge_index=failed_edge_index,
            failed_edge_id=failed_edge_id,
            failed_step_index=failed_step_index,
            failure_phase=failure_phase,
            failed_step_may_have_taken_effect=failed_step_may_have_taken_effect,
            error_code=error_code,
            message=message,
            release_all_attempted=release_all_attempted,
            release_all_succeeded=release_all_succeeded,
            blocked_edges=list(blocked_edges),
            safe_prefix_edges=list(safe_prefix_edges),
            diagnostics=dict(diagnostics) if diagnostics else {},
            last_frame=frame if frame is not None else last_frame,
        )

    # 3. 静态不可逆门禁与 revision 绑定校验（0 HID）
    irrev_indices = [
        idx
        for idx, ce in enumerate(compiled_edges)
        if _is_edge_irreversible(ce.edge, control_map)
    ]
    if irrev_indices:
        blocked = [compiled_edges[idx].edge.edge_id for idx in irrev_indices]
        safe_prefix = [ce.edge.edge_id for ce in compiled_edges[: irrev_indices[0]]]
        if len(irrev_indices) > 1 or irrev_indices[0] != total_edges - 1:
            return _make_failure(
                status="blocked",
                error_code=MapErrorCode.IRREVERSIBLE_NOT_TERMINAL.value,
                message=(
                    "At most one irreversible edge is allowed and it must be the "
                    f"final edge of the path (blocked={blocked})"
                ),
                failure_phase="gate",
                blocked_edges=blocked,
                safe_prefix_edges=safe_prefix,
                diagnostics={
                    "irreversible_indices": irrev_indices,
                    "blocked_edges": blocked,
                    "safe_prefix_edges": safe_prefix,
                },
            )

        irrev_edge = compiled_edges[-1].edge
        if (
            len(irrev_edge.steps) != 1
            or irrev_edge.steps[0].get("action") != "locate_and_click"
            or bool(irrev_edge.params)
        ):
            raise ControlMapError(
                MapErrorCode.INVALID_ARG,
                f"Irreversible edge {irrev_edge.edge_id!r} must have exactly one "
                "'locate_and_click' step and no text params",
            )

        irrev_clicks = compiled_edges[-1].steps[0].params.get("clicks", 1)
        if irrev_clicks != 1:
            return _make_failure(
                status="blocked",
                error_code=MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                message=(
                    f"Irreversible edge {irrev_edge.edge_id!r} requires clicks == 1 "
                    f"so every physical click is individually gated (got clicks={irrev_clicks!r})"
                ),
                failure_phase="gate",
                blocked_edges=blocked,
                safe_prefix_edges=safe_prefix,
                diagnostics={
                    "reason": "irreversible_multi_click_disallowed",
                    "expected_clicks": 1,
                    "configured_clicks": irrev_clicks,
                    "policy": "Each physical click on an irreversible edge must pass an individual gate",
                },
            )

        # P1-2 / P1-3：不可逆边强制要求底层传输声明 supports_pre_write_check=True 且绑定
        # send_command 实际签名接受 pre_write_check / deadline_monotonic / final_write_guard
        gate_supported, gate_reason = _transport_supports_irreversible_write_gate(
            transport
        )
        if not gate_supported:
            return _make_failure(
                status="blocked",
                error_code=MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                message=(
                    f"Irreversible edge {irrev_edge.edge_id!r} requires a transport "
                    "supporting pre_write_check, deadline_monotonic, and final_write_guard "
                    f"({gate_reason})"
                ),
                failure_phase="gate",
                blocked_edges=blocked,
                safe_prefix_edges=safe_prefix,
                diagnostics={
                    "reason": "transport_missing_pre_write_check",
                    "detail_reason": gate_reason,
                    "transport_type": type(transport).__name__,
                },
            )

        if allow_irreversible is not True:
            return _make_failure(
                status="blocked",
                error_code=MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                message=(
                    f"Irreversible edge {irrev_edge.edge_id!r} requires "
                    "allow_irreversible=True, exact confirm_irreversible_edges, "
                    "and confirm_map_revision"
                ),
                failure_phase="gate",
                blocked_edges=blocked,
                safe_prefix_edges=safe_prefix,
                diagnostics={"reason": "allow_irreversible_false"},
            )
        if confirm_irreversible_edges != [irrev_edge.edge_id]:
            return _make_failure(
                status="blocked",
                error_code=MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                message=(
                    f"confirm_irreversible_edges must equal [{irrev_edge.edge_id!r}], "
                    f"got {confirm_irreversible_edges!r}"
                ),
                failure_phase="gate",
                blocked_edges=blocked,
                safe_prefix_edges=safe_prefix,
                diagnostics={
                    "reason": "confirm_irreversible_edges_mismatch",
                    "expected_confirm_edges": [irrev_edge.edge_id],
                    "provided_confirm_edges": confirm_irreversible_edges,
                },
            )
        if confirm_map_revision is None:
            return _make_failure(
                status="blocked",
                error_code=MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                message=(
                    f"Irreversible edge {irrev_edge.edge_id!r} requires "
                    "confirm_map_revision matching the loaded snapshot revision"
                ),
                failure_phase="gate",
                blocked_edges=blocked,
                safe_prefix_edges=safe_prefix,
                diagnostics={"reason": "confirm_map_revision_missing"},
            )
        if confirm_map_revision != snapshot.revision:
            return _make_failure(
                status="blocked",
                error_code=MapErrorCode.MAP_REVISION_MISMATCH.value,
                message=(
                    f"confirm_map_revision {confirm_map_revision!r} does not match "
                    f"loaded snapshot revision {snapshot.revision!r}"
                ),
                failure_phase="gate",
                blocked_edges=blocked,
                safe_prefix_edges=safe_prefix,
                diagnostics={
                    "expected_revision": snapshot.revision,
                    "provided_revision": confirm_map_revision,
                },
            )
    elif confirm_map_revision is not None and confirm_map_revision != snapshot.revision:
        return _make_failure(
            status="blocked",
            error_code=MapErrorCode.MAP_REVISION_MISMATCH.value,
            message=(
                f"confirm_map_revision {confirm_map_revision!r} does not match "
                f"loaded snapshot revision {snapshot.revision!r}"
            ),
            failure_phase="gate",
            diagnostics={
                "expected_revision": snapshot.revision,
                "provided_revision": confirm_map_revision,
            },
        )

    # 4. 入口取消/截止时间检查（0 HID）
    if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
        return _make_failure(
            status="cancelled",
            error_code="CANCELLED",
            message="Map run cancelled before start",
            failure_phase="precheck",
        )
    if deadline - clock() <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S:
        return _make_failure(
            status="timeout",
            error_code="SEQUENCE_TIMEOUT",
            message=f"Map run exceeded time budget ({effective_max_duration:.2f}s) before start",
            failure_phase="precheck",
        )

    # 5. 入口新鲜帧与分辨率/起点唯一性校验（0 HID）
    try:
        entry_frame = capture.get_latest_frame_meta()
        entry_bgr = frame_to_bgr_array(entry_frame.frame)
    except Exception as exc:
        return _make_failure(
            status="error",
            error_code="CAPTURE_ERROR",
            message=f"Failed to capture entry frame: {exc}",
            failure_phase="start_node_check",
        )
    last_frame = entry_frame

    entry_res = (int(entry_bgr.shape[1]), int(entry_bgr.shape[0]))
    if entry_res != expected_resolution:
        return _make_failure(
            status="error",
            error_code=MapErrorCode.RESOLUTION_MISMATCH.value,
            message=(
                f"Entry frame resolution {entry_res[0]}x{entry_res[1]} does not match "
                f"map resolution {expected_resolution[0]}x{expected_resolution[1]}"
            ),
            failure_phase="start_node_check",
            diagnostics={
                "expected_resolution": list(expected_resolution),
                "actual_resolution": list(entry_res),
            },
            frame=entry_frame,
        )

    entry_age = clock() - entry_frame.captured_monotonic
    if entry_age > valid_max_frame_age:
        return _make_failure(
            status="error",
            error_code=MapErrorCode.STALE_MATCH_FRAME.value,
            message=(
                f"Entry frame age {entry_age:.3f}s exceeds limit "
                f"{valid_max_frame_age:.3f}s"
            ),
            failure_phase="start_node_check",
            diagnostics={
                "frame_age_s": round(entry_age, 4),
                "max_frame_age_s": valid_max_frame_age,
            },
            frame=entry_frame,
        )

    entry_detection = detect_current_node(entry_bgr, snapshot)
    start_eval = entry_detection.evaluations[start_node]
    if not start_eval.matched:
        return _make_failure(
            status="verify_failed",
            error_code=MapErrorCode.START_NODE_MISMATCH.value,
            message=(
                f"Current screen does not match start node {start_node!r} "
                f"(matched_nodes={list(entry_detection.matched_nodes)})"
            ),
            failure_phase="start_node_check",
            diagnostics={
                "expected_node": start_node,
                "observed_node": entry_detection.node_id,
                "matched_nodes": list(entry_detection.matched_nodes),
                "target_anchor_scores": _anchor_scores_summary(start_eval),
                "node_scores": entry_detection.to_public_dict()["node_scores"],
            },
            frame=entry_frame,
        )
    if entry_detection.status != "matched" or entry_detection.node_id != start_node:
        return _make_failure(
            status="verify_failed",
            error_code=MapErrorCode.CURRENT_NODE_AMBIGUOUS.value,
            message=(
                f"Start node {start_node!r} matched alongside other node(s): "
                f"{list(entry_detection.matched_nodes)}"
            ),
            failure_phase="start_node_check",
            diagnostics={
                "expected_node": start_node,
                "matched_nodes": list(entry_detection.matched_nodes),
                "node_scores": entry_detection.to_public_dict()["node_scores"],
            },
            frame=entry_frame,
        )

    # P0-2：将入口帧序号写入运行级高水位，防止后续出现早于入口帧的倒退帧
    guarded_capture.observe_seq((entry_frame.session_gen, entry_frame.grab_seq))

    # 6. 逐边顺序执行（绝不重发、不切备选边、不重规划）
    for edge_idx, compiled_edge in enumerate(compiled_edges):
        edge = compiled_edge.edge
        is_irrev = _is_edge_irreversible(edge, control_map)

        sticky = _sticky_abort()
        if sticky is not None:
            s_code, s_msg, s_diag, s_frame = sticky
            return _make_failure(
                status=_status_for_abort_code(s_code),
                error_code=s_code,
                message=s_msg,
                failure_phase="edge_entry",
                failed_edge_index=edge_idx,
                failed_edge_id=edge.edge_id,
                diagnostics=s_diag,
                frame=s_frame,
            )

        if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
            return _make_failure(
                status="cancelled",
                error_code="CANCELLED",
                message=f"Map run cancelled before edge {edge.edge_id!r}",
                failure_phase="edge_entry",
                failed_edge_index=edge_idx,
                failed_edge_id=edge.edge_id,
            )

        if deadline - clock() <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S:
            return _make_failure(
                status="timeout",
                error_code="SEQUENCE_TIMEOUT",
                message=(
                    f"Map run exceeded time budget ({effective_max_duration:.2f}s) "
                    f"before edge {edge.edge_id!r}"
                ),
                failure_phase="edge_entry",
                failed_edge_index=edge_idx,
                failed_edge_id=edge.edge_id,
            )

        # 每边入口帧尺寸与新鲜度检查（第 0 条边已由 f0 检查过）
        pre_edge_frame: CapturedFrame
        pre_edge_bgr: np.ndarray
        if edge_idx == 0:
            pre_edge_frame = entry_frame
            pre_edge_bgr = entry_bgr
        else:
            try:
                pre_edge_frame = guarded_capture.get_latest_frame_meta()
                pre_edge_bgr = frame_to_bgr_array(pre_edge_frame.frame)
            except Exception as exc:
                sticky = _sticky_abort()
                if sticky is not None:
                    s_code, s_msg, s_diag, s_frame = sticky
                    return _make_failure(
                        status=_status_for_abort_code(s_code),
                        error_code=s_code,
                        message=s_msg,
                        failure_phase="edge_entry",
                        failed_edge_index=edge_idx,
                        failed_edge_id=edge.edge_id,
                        diagnostics=s_diag,
                        frame=s_frame,
                    )
                return _make_failure(
                    status="error",
                    error_code="CAPTURE_ERROR",
                    message=f"Failed to capture frame at entry of edge {edge.edge_id!r}: {exc}",
                    failure_phase="edge_entry",
                    failed_edge_index=edge_idx,
                    failed_edge_id=edge.edge_id,
                )
            last_frame = pre_edge_frame

        # 不可逆末边执行前：先用同一张新鲜帧做入口预检（避免连 park_cursor move 也误发），
        # 同时在 execute_sequence 实际点击派发点通过 pre_click_validator 绑定到实际匹配帧，
        # 并在最终派发前 probe 通过 pre_dispatch_validator 绑定节点+锚点+精确 HID 坐标。
        irrev_click_diag: dict[str, Any] = {}
        pre_click_validator: (
            Callable[[CapturedFrame, TemplateMatchResult, ValidatedStep], tuple[str, str] | None]
            | None
        ) = None
        pre_dispatch_validator: (
            Callable[[str, dict[str, Any] | None, CapturedFrame], tuple[str, str] | None]
            | None
        ) = None
        irrev_frame_for_hw: CapturedFrame | None = None

        if is_irrev:
            irrev_frame = pre_edge_frame
            irrev_bgr = pre_edge_bgr
            if clock() - irrev_frame.captured_monotonic > valid_max_frame_age:
                try:
                    irrev_frame = guarded_capture.get_latest_frame_meta()
                    irrev_bgr = frame_to_bgr_array(irrev_frame.frame)
                except Exception as exc:
                    sticky = _sticky_abort()
                    if sticky is not None:
                        s_code, s_msg, s_diag, s_frame = sticky
                        return _make_failure(
                            status=_status_for_abort_code(s_code),
                            error_code=s_code,
                            message=s_msg,
                            failure_phase="gate",
                            failed_edge_index=edge_idx,
                            failed_edge_id=edge.edge_id,
                            blocked_edges=[edge.edge_id],
                            safe_prefix_edges=planned_edges[:edge_idx],
                            diagnostics=s_diag,
                            frame=s_frame,
                        )
                    return _make_failure(
                        status="error",
                        error_code="CAPTURE_ERROR",
                        message=(
                            f"Failed to capture fresh frame for irreversible edge "
                            f"{edge.edge_id!r}: {exc}"
                        ),
                        failure_phase="gate",
                        failed_edge_index=edge_idx,
                        failed_edge_id=edge.edge_id,
                        blocked_edges=[edge.edge_id],
                        safe_prefix_edges=planned_edges[:edge_idx],
                    )
                last_frame = irrev_frame
            irrev_frame_for_hw = irrev_frame

            irrev_detection = detect_current_node(irrev_bgr, snapshot)
            irrev_from_eval = irrev_detection.evaluations[edge.from_node]
            if (
                not irrev_from_eval.matched
                or irrev_detection.status != "matched"
                or irrev_detection.node_id != edge.from_node
            ):
                return _make_failure(
                    status="blocked",
                    error_code=MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                    message=(
                        f"Irreversible edge {edge.edge_id!r} pre-dispatch check failed: "
                        f"from_node {edge.from_node!r} not uniquely matched "
                        f"(matched_nodes={list(irrev_detection.matched_nodes)})"
                    ),
                    failure_phase="gate",
                    failed_edge_index=edge_idx,
                    failed_edge_id=edge.edge_id,
                    blocked_edges=[edge.edge_id],
                    safe_prefix_edges=planned_edges[:edge_idx],
                    diagnostics={
                        "reason": "from_node_not_uniquely_matched",
                        "expected_node": edge.from_node,
                        "matched_nodes": list(irrev_detection.matched_nodes),
                        "target_anchor_scores": _anchor_scores_summary(irrev_from_eval),
                    },
                    frame=irrev_frame,
                )

            click_step = compiled_edge.steps[0]
            assert click_step.loaded_template is not None
            target_match = match_template(
                irrev_bgr,
                click_step.loaded_template.image_bgr,
                search_region=click_step.params["search_region"],
                threshold=click_step.params["threshold"],
                ambiguity_margin=click_step.params["ambiguity_margin"],
            )
            if target_match.status != "found" or target_match.center_pixel is None:
                return _make_failure(
                    status="blocked",
                    error_code=MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                    message=(
                        f"Irreversible edge {edge.edge_id!r} pre-dispatch check failed: "
                        f"target anchor {click_step.params['template_id']!r} status="
                        f"{target_match.status!r} (score={target_match.score:.4f})"
                    ),
                    failure_phase="gate",
                    failed_edge_index=edge_idx,
                    failed_edge_id=edge.edge_id,
                    blocked_edges=[edge.edge_id],
                    safe_prefix_edges=planned_edges[:edge_idx],
                    diagnostics={
                        "reason": "target_anchor_not_found",
                        "expected_node": edge.from_node,
                        "anchor_id": click_step.params["template_id"],
                        "match_status": target_match.status,
                        "score": round(target_match.score, 5),
                        "second_best_score": (
                            round(target_match.second_best_score, 5)
                            if target_match.second_best_score is not None
                            else None
                        ),
                    },
                    frame=irrev_frame,
                )

            target_px = target_match.center_pixel[0] + click_step.params["offset_px_x"]
            target_py = target_match.center_pixel[1] + click_step.params["offset_px_y"]
            if (
                target_px < 0
                or target_px >= target_match.frame_width
                or target_py < 0
                or target_py >= target_match.frame_height
            ):
                return _make_failure(
                    status="blocked",
                    error_code=MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                    message=(
                        f"Irreversible edge {edge.edge_id!r} click target "
                        f"({target_px}, {target_py}) falls outside frame "
                        f"{target_match.frame_width}x{target_match.frame_height}"
                    ),
                    failure_phase="gate",
                    failed_edge_index=edge_idx,
                    failed_edge_id=edge.edge_id,
                    blocked_edges=[edge.edge_id],
                    safe_prefix_edges=planned_edges[:edge_idx],
                    diagnostics={
                        "reason": "target_offset_out_of_bounds",
                        "target_pixel": [target_px, target_py],
                    },
                    frame=irrev_frame,
                )

            def _validate_irreversible_click(
                match_frame: CapturedFrame,
                _mres: TemplateMatchResult,
                _step: ValidatedStep,
                *,
                _edge: EdgeSpec = edge,
                _diag_out: dict[str, Any] = irrev_click_diag,
            ) -> tuple[str, str] | None:
                sticky_now = _sticky_abort()
                if sticky_now is not None:
                    return (sticky_now[0], sticky_now[1])
                if _is_stop_triggered(
                    stop_event, expected_stop_gen, stop_generation_getter
                ):
                    guarded_capture.record_abort(
                        "CANCELLED",
                        f"Map run cancelled before irreversible click on {_edge.edge_id!r}",
                        frame=match_frame,
                    )
                    return (
                        "CANCELLED",
                        f"Map run cancelled before irreversible click on {_edge.edge_id!r}",
                    )
                if deadline - clock() <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S:
                    return (
                        "SEQUENCE_TIMEOUT",
                        f"Map run exceeded time budget ({effective_max_duration:.2f}s) "
                        f"before irreversible click on {_edge.edge_id!r}",
                    )
                match_age = clock() - match_frame.captured_monotonic
                if match_age > valid_max_frame_age:
                    msg = (
                        f"Irreversible match frame age {match_age:.3f}s exceeds limit "
                        f"{valid_max_frame_age:.3f}s"
                    )
                    guarded_capture.record_abort(
                        MapErrorCode.STALE_MATCH_FRAME.value,
                        msg,
                        frame=match_frame,
                        diagnostics={
                            "frame_age_s": round(match_age, 4),
                            "max_frame_age_s": valid_max_frame_age,
                        },
                    )
                    return (MapErrorCode.STALE_MATCH_FRAME.value, msg)

                match_bgr = frame_to_bgr_array(match_frame.frame)
                match_res = (int(match_bgr.shape[1]), int(match_bgr.shape[0]))
                if match_res != expected_resolution:
                    msg = (
                        f"Frame resolution changed to {match_res[0]}x{match_res[1]} "
                        f"before irreversible click on {_edge.edge_id!r}"
                    )
                    guarded_capture.record_abort(
                        MapErrorCode.RESOLUTION_CHANGED.value,
                        msg,
                        frame=match_frame,
                        diagnostics={
                            "expected_resolution": list(expected_resolution),
                            "actual_resolution": list(match_res),
                        },
                    )
                    return (MapErrorCode.RESOLUTION_CHANGED.value, msg)

                detection = detect_current_node(match_bgr, snapshot)
                from_eval = detection.evaluations[_edge.from_node]
                if (
                    not from_eval.matched
                    or detection.status != "matched"
                    or detection.node_id != _edge.from_node
                ):
                    _diag_out.clear()
                    _diag_out.update(
                        {
                            "reason": "match_frame_from_node_mismatch",
                            "expected_node": _edge.from_node,
                            "observed_node": detection.node_id,
                            "matched_nodes": list(detection.matched_nodes),
                            "target_anchor_scores": _anchor_scores_summary(from_eval),
                        }
                    )
                    return (
                        MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                        f"Irreversible edge {_edge.edge_id!r} click blocked: match frame "
                        f"does not uniquely match from_node {_edge.from_node!r} "
                        f"(matched_nodes={list(detection.matched_nodes)})",
                    )

                if _is_stop_triggered(
                    stop_event, expected_stop_gen, stop_generation_getter
                ):
                    guarded_capture.record_abort(
                        "CANCELLED",
                        f"Map run cancelled during irreversible click validation on {_edge.edge_id!r}",
                        frame=match_frame,
                    )
                    return (
                        "CANCELLED",
                        f"Map run cancelled during irreversible click validation on {_edge.edge_id!r}",
                    )
                if deadline - clock() <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S:
                    return (
                        "SEQUENCE_TIMEOUT",
                        f"Map run exceeded time budget ({effective_max_duration:.2f}s) "
                        f"after irreversible click validation on {_edge.edge_id!r}",
                    )
                post_val_age = clock() - match_frame.captured_monotonic
                if post_val_age > valid_max_frame_age:
                    msg = (
                        f"Irreversible match frame age {post_val_age:.3f}s exceeded "
                        f"limit {valid_max_frame_age:.3f}s during validation"
                    )
                    guarded_capture.record_abort(
                        MapErrorCode.STALE_MATCH_FRAME.value,
                        msg,
                        frame=match_frame,
                        diagnostics={
                            "frame_age_s": round(post_val_age, 4),
                            "max_frame_age_s": valid_max_frame_age,
                        },
                    )
                    return (MapErrorCode.STALE_MATCH_FRAME.value, msg)

                guarded_transport.set_pending_match_frame(match_frame)
                return None

            def _validate_irreversible_probe_dispatch(
                cmd_name: str,
                cmd_params: dict[str, Any] | None,
                probe_frame: CapturedFrame,
                *,
                _edge: EdgeSpec = edge,
                _step: ValidatedStep = click_step,
                _diag_out: dict[str, Any] = irrev_click_diag,
            ) -> tuple[str, str] | None:
                if cmd_name != "click":
                    return None
                expected_btn = _step.params["button"]
                expected_clicks = _step.params["clicks"]
                if (
                    not isinstance(cmd_params, Mapping)
                    or cmd_params.get("btn") != expected_btn
                    or cmd_params.get("clicks") != expected_clicks
                    or expected_clicks != 1
                ):
                    _diag_out.clear()
                    _diag_out.update(
                        {
                            "reason": "probe_dispatch_click_params_mismatch",
                            "expected_button": expected_btn,
                            "expected_clicks": expected_clicks,
                            "actual_params": dict(cmd_params)
                            if isinstance(cmd_params, Mapping)
                            else None,
                        }
                    )
                    return (
                        MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                        f"Irreversible edge {_edge.edge_id!r} click blocked: "
                        "dispatch click params do not match gated step",
                    )

                probe_bgr = frame_to_bgr_array(probe_frame.frame)
                probe_res = (int(probe_bgr.shape[1]), int(probe_bgr.shape[0]))
                if probe_res != expected_resolution:
                    msg = (
                        f"Frame resolution changed to {probe_res[0]}x{probe_res[1]} "
                        f"during final irreversible probe on {_edge.edge_id!r}"
                    )
                    guarded_capture.record_abort(
                        MapErrorCode.RESOLUTION_CHANGED.value,
                        msg,
                        frame=probe_frame,
                        diagnostics={
                            "expected_resolution": list(expected_resolution),
                            "actual_resolution": list(probe_res),
                        },
                    )
                    return (MapErrorCode.RESOLUTION_CHANGED.value, msg)

                detection = detect_current_node(probe_bgr, snapshot)
                from_eval = detection.evaluations[_edge.from_node]
                if (
                    not from_eval.matched
                    or detection.status != "matched"
                    or detection.node_id != _edge.from_node
                ):
                    _diag_out.clear()
                    _diag_out.update(
                        {
                            "reason": "probe_frame_from_node_mismatch",
                            "expected_node": _edge.from_node,
                            "observed_node": detection.node_id,
                            "matched_nodes": list(detection.matched_nodes),
                            "target_anchor_scores": _anchor_scores_summary(from_eval),
                        }
                    )
                    return (
                        MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                        f"Irreversible edge {_edge.edge_id!r} click blocked: final probe "
                        f"frame does not uniquely match from_node {_edge.from_node!r} "
                        f"(matched_nodes={list(detection.matched_nodes)})",
                    )

                assert _step.loaded_template is not None
                probe_match = match_template(
                    probe_bgr,
                    _step.loaded_template.image_bgr,
                    search_region=_step.params["search_region"],
                    threshold=_step.params["threshold"],
                    ambiguity_margin=_step.params["ambiguity_margin"],
                )
                if probe_match.status != "found" or probe_match.center_pixel is None:
                    _diag_out.clear()
                    _diag_out.update(
                        {
                            "reason": "probe_frame_target_anchor_not_found",
                            "expected_node": _edge.from_node,
                            "anchor_id": _step.params["template_id"],
                            "match_status": probe_match.status,
                            "score": round(probe_match.score, 5),
                            "second_best_score": (
                                round(probe_match.second_best_score, 5)
                                if probe_match.second_best_score is not None
                                else None
                            ),
                        }
                    )
                    return (
                        MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                        f"Irreversible edge {_edge.edge_id!r} click blocked: final probe "
                        f"target anchor {_step.params['template_id']!r} status="
                        f"{probe_match.status!r}",
                    )

                probe_px = probe_match.center_pixel[0] + _step.params["offset_px_x"]
                probe_py = probe_match.center_pixel[1] + _step.params["offset_px_y"]
                if (
                    probe_px < 0
                    or probe_px >= probe_match.frame_width
                    or probe_py < 0
                    or probe_py >= probe_match.frame_height
                ):
                    _diag_out.clear()
                    _diag_out.update(
                        {
                            "reason": "probe_frame_target_out_of_bounds",
                            "probe_pixel": [probe_px, probe_py],
                        }
                    )
                    return (
                        MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                        f"Irreversible edge {_edge.edge_id!r} click blocked: final probe "
                        f"target pixel ({probe_px}, {probe_py}) out of bounds",
                    )

                probe_tx, probe_ty = pixel_to_norm(
                    probe_px,
                    probe_py,
                    probe_match.frame_width,
                    probe_match.frame_height,
                )
                probe_hx, probe_hy = norm_to_hid(probe_tx, probe_ty)
                if cmd_params.get("x") != probe_hx or cmd_params.get("y") != probe_hy:
                    _diag_out.clear()
                    _diag_out.update(
                        {
                            "reason": "probe_frame_click_coords_mismatch",
                            "expected_node": _edge.from_node,
                            "anchor_id": _step.params["template_id"],
                            "planned_hid": [cmd_params.get("x"), cmd_params.get("y")],
                            "probe_hid": [probe_hx, probe_hy],
                            "probe_pixel": [probe_px, probe_py],
                        }
                    )
                    return (
                        MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value,
                        f"Irreversible edge {_edge.edge_id!r} click blocked: final probe "
                        f"target HID ({probe_hx}, {probe_hy}) differs from planned "
                        f"({cmd_params.get('x')}, {cmd_params.get('y')})",
                    )
                return None

            pre_click_validator = _validate_irreversible_click
            pre_dispatch_validator = _validate_irreversible_probe_dispatch

        cmds_before_edge = guarded_transport.business_commands_sent
        guarded_transport.clear_edge_state()
        guarded_transport.observe_pre_dispatch_seq(
            (pre_edge_frame.session_gen, pre_edge_frame.grab_seq)
        )
        if irrev_frame_for_hw is not None:
            guarded_transport.observe_pre_dispatch_seq(
                (irrev_frame_for_hw.session_gen, irrev_frame_for_hw.grab_seq)
            )
        if pre_dispatch_validator is not None:
            guarded_transport.set_pre_dispatch_validator(pre_dispatch_validator)

        edge_outcome: SequenceOutcome = execute_sequence(
            list(compiled_edge.steps),
            capture=guarded_capture,
            transport=guarded_transport,
            command_timeout_s=valid_cmd_timeout,
            max_duration_s=effective_max_duration,
            expected_resolution=expected_resolution,
            max_frame_age_s=valid_max_frame_age,
            verify_max_frame_age_s=valid_max_frame_age,
            frame_floor_getter=guarded_transport.get_verify_frame_floor,
            stop_check=lambda: _is_stop_triggered(
                stop_event, expected_stop_gen, stop_generation_getter
            ),
            stop_event=stop_event,
            release_all_fn=release_all_fn,
            clock=clock,
            sleep_fn=sleep_fn,
            started_monotonic=t_queued,
            pre_click_validator=pre_click_validator,
        )

        cmds_in_edge = guarded_transport.business_commands_sent - cmds_before_edge
        if edge_outcome.last_frame is not None:
            last_frame = edge_outcome.last_frame
        elif guarded_capture.last_valid_frame is not None:
            last_frame = guarded_capture.last_valid_frame

        if not edge_outcome.ok:
            completed_steps += edge_outcome.completed_steps
            completed_hid_in_edge = count_validated_steps_budget(
                compiled_edge.steps[: edge_outcome.completed_steps]
            )[1]
            cmds_in_failed_step = max(0, cmds_in_edge - completed_hid_in_edge)
            # P2-2：以 _GuardedHidTransport 按 write_started 统计的实际写出数为准，
            # 不再盲目继承 Phase 1 对写前 SERIAL_TIMEOUT 的保守 may_have_taken_effect 升级
            failed_step_may_effect = cmds_in_failed_step > 0

            fail_status: Literal[
                "blocked", "error", "timeout", "cancelled", "verify_failed"
            ]
            fail_code: str
            fail_msg: str
            fail_diag: dict[str, Any] = {}
            fail_frame = edge_outcome.last_frame
            fail_phase = "edge_steps"
            fail_step_index: int | None = edge_outcome.failed_step_index
            fail_blocked: list[str] = []
            fail_safe_prefix: list[str] = []

            sticky = _sticky_abort()
            _device_transport_errors = {
                ErrorCode.USB_NOT_MOUNTED.value,
                ErrorCode.SERIAL_DISCONNECTED.value,
                ErrorCode.INVALID_JSON.value,
                ErrorCode.UNKNOWN_CMD.value,
                ErrorCode.INVALID_ARG.value,
            }
            is_device_or_transport_error = (
                not guarded_transport.pre_dispatch_aborted
                and (
                    edge_outcome.error_code in _device_transport_errors
                    or (
                        edge_outcome.error_code == ErrorCode.SERIAL_TIMEOUT.value
                        and cmds_in_failed_step > 0
                    )
                )
            )
            # P1-3：若已有 CANCELLED / SEQUENCE_TIMEOUT 粘性 abort 且非设备/传输错误，
            # 以粘性 abort 为主错误（防止 verify WAIT_TIMEOUT 覆盖或重复嵌套 CANCELLED），
            # 原始抓帧/等待异常放于 diagnostics.secondary_abort
            promote_sticky = sticky is not None and (
                guarded_transport.pre_dispatch_aborted
                or edge_outcome.error_code == "CAPTURE_ERROR"
                or (
                    sticky[0] in {"CANCELLED", "SEQUENCE_TIMEOUT"}
                    and not is_device_or_transport_error
                )
            )
            if promote_sticky:
                assert sticky is not None
                fail_code, fail_msg, s_diag, s_frame = sticky
                fail_diag.update(s_diag)
                if s_frame is not None:
                    fail_frame = s_frame
                if (
                    "secondary_abort" not in fail_diag
                    and edge_outcome.error_code is not None
                    and edge_outcome.error_code != fail_code
                ):
                    fail_diag["secondary_abort"] = {
                        "error_code": edge_outcome.error_code,
                        "message": edge_outcome.message or "",
                    }
                if fail_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value:
                    fail_status = "blocked"
                    fail_phase = "gate"
                    fail_blocked = [edge.edge_id]
                    fail_safe_prefix = planned_edges[:edge_idx]
                    fail_diag.update(irrev_click_diag)
                else:
                    fail_status = _status_for_abort_code(fail_code)
            elif edge_outcome.error_code == MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value:
                fail_code = MapErrorCode.IRREVERSIBLE_GATE_BLOCKED.value
                fail_status = "blocked"
                fail_phase = "gate"
                fail_msg = edge_outcome.message or f"Irreversible edge {edge.edge_id!r} blocked"
                fail_blocked = [edge.edge_id]
                fail_safe_prefix = planned_edges[:edge_idx]
                fail_diag.update(irrev_click_diag)
                if sticky is not None:
                    s_code, s_msg, s_diag, _s_frame = sticky
                    fail_diag["secondary_abort"] = {
                        "error_code": s_code,
                        "message": s_msg,
                        "diagnostics": s_diag,
                    }
            elif edge_outcome.error_code == MapErrorCode.RESOLUTION_MISMATCH.value:
                # 入口检查已通过，之后出现尺寸不一致统一上报 RESOLUTION_CHANGED
                fail_code = MapErrorCode.RESOLUTION_CHANGED.value
                fail_status = "error"
                fail_msg = edge_outcome.message or "Capture resolution changed during edge"
                if sticky is not None:
                    s_code, s_msg, s_diag, _s_frame = sticky
                    fail_diag["secondary_abort"] = {
                        "error_code": s_code,
                        "message": s_msg,
                        "diagnostics": s_diag,
                    }
            else:
                fail_code = edge_outcome.error_code or "SEQUENCE_ERROR"
                if fail_code == "SEQUENCE_TIMEOUT":
                    fail_status = "timeout"
                elif fail_code == "CANCELLED":
                    fail_status = "cancelled"
                else:
                    fail_status = (
                        edge_outcome.status
                        if edge_outcome.status != "completed"
                        else "error"
                    )
                fail_msg = edge_outcome.message or f"Edge {edge.edge_id!r} failed"
                if sticky is not None:
                    s_code, s_msg, s_diag, _s_frame = sticky
                    fail_diag["secondary_abort"] = {
                        "error_code": s_code,
                        "message": s_msg,
                        "diagnostics": s_diag,
                    }

            # P2：仅由 execute_sequence 显式标记的序列入口失败归类为 edge_entry 且 failed_step_index=None；
            # 步骤 0 内部的写前断连保持 failure_phase="edge_steps"、failed_step_index=0
            if edge_outcome.entry_failure and fail_phase == "edge_steps":
                fail_phase = "edge_entry"
                fail_step_index = None

            edge_results.append(
                {
                    "edge_index": edge_idx,
                    "edge_id": edge.edge_id,
                    "from_node": edge.from_node,
                    "to_node": edge.to_node,
                    "irreversible": is_irrev,
                    "ok": False,
                    "error_code": fail_code,
                    "completed_steps": edge_outcome.completed_steps,
                    "total_steps": edge_outcome.total_steps,
                    "business_commands_sent": cmds_in_edge,
                    "step_results": edge_outcome.step_results,
                }
            )
            return _make_failure(
                status=fail_status,
                error_code=fail_code,
                message=fail_msg,
                failure_phase=fail_phase,
                failed_edge_index=edge_idx,
                failed_edge_id=edge.edge_id,
                failed_step_index=fail_step_index,
                failed_step_may_have_taken_effect=failed_step_may_effect,
                release_all_attempted=edge_outcome.release_all_attempted,
                release_all_succeeded=edge_outcome.release_all_succeeded,
                blocked_edges=fail_blocked,
                safe_prefix_edges=fail_safe_prefix,
                diagnostics=fail_diag,
                frame=fail_frame,
            )

        # 边动作步全部成功；首先检查粘性 abort（例如最后命令回执后抓基线时发现分辨率漂移/超龄/失败）
        completed_steps += edge_outcome.completed_steps
        edge_dispatched_hid = cmds_in_edge > 0

        sticky = _sticky_abort()
        if sticky is not None:
            s_code, s_msg, s_diag, s_frame = sticky
            edge_results.append(
                {
                    "edge_index": edge_idx,
                    "edge_id": edge.edge_id,
                    "from_node": edge.from_node,
                    "to_node": edge.to_node,
                    "irreversible": is_irrev,
                    "ok": False,
                    "error_code": s_code,
                    "completed_steps": edge_outcome.completed_steps,
                    "total_steps": edge_outcome.total_steps,
                    "business_commands_sent": cmds_in_edge,
                    "step_results": edge_outcome.step_results,
                }
            )
            return _make_failure(
                status=_status_for_abort_code(s_code),
                error_code=s_code,
                message=s_msg,
                failure_phase="post_edge_node_check",
                failed_edge_index=edge_idx,
                failed_edge_id=edge.edge_id,
                failed_step_index=None,
                failed_step_may_have_taken_effect=edge_dispatched_hid,
                extra_may_have_taken_effect=edge_dispatched_hid,
                diagnostics=s_diag,
                frame=s_frame,
            )

        if _is_stop_triggered(stop_event, expected_stop_gen, stop_generation_getter):
            edge_results.append(
                {
                    "edge_index": edge_idx,
                    "edge_id": edge.edge_id,
                    "from_node": edge.from_node,
                    "to_node": edge.to_node,
                    "irreversible": is_irrev,
                    "ok": False,
                    "error_code": "CANCELLED",
                    "completed_steps": edge_outcome.completed_steps,
                    "total_steps": edge_outcome.total_steps,
                    "business_commands_sent": cmds_in_edge,
                    "step_results": edge_outcome.step_results,
                }
            )
            return _make_failure(
                status="cancelled",
                error_code="CANCELLED",
                message=f"Map run cancelled before post-edge check of {edge.edge_id!r}",
                failure_phase="post_edge_node_check",
                failed_edge_index=edge_idx,
                failed_edge_id=edge.edge_id,
                failed_step_index=None,
                failed_step_may_have_taken_effect=edge_dispatched_hid,
                extra_may_have_taken_effect=edge_dispatched_hid,
            )

        if deadline - clock() <= _CLEANUP_RESERVE_S + _DEADLINE_EPSILON_S:
            edge_results.append(
                {
                    "edge_index": edge_idx,
                    "edge_id": edge.edge_id,
                    "from_node": edge.from_node,
                    "to_node": edge.to_node,
                    "irreversible": is_irrev,
                    "ok": False,
                    "error_code": "SEQUENCE_TIMEOUT",
                    "completed_steps": edge_outcome.completed_steps,
                    "total_steps": edge_outcome.total_steps,
                    "business_commands_sent": cmds_in_edge,
                    "step_results": edge_outcome.step_results,
                }
            )
            return _make_failure(
                status="timeout",
                error_code="SEQUENCE_TIMEOUT",
                message=(
                    f"Map run exceeded time budget ({effective_max_duration:.2f}s) "
                    f"before post-edge node check of {edge.edge_id!r}"
                ),
                failure_phase="post_edge_node_check",
                failed_edge_index=edge_idx,
                failed_edge_id=edge.edge_id,
                failed_step_index=None,
                failed_step_may_have_taken_effect=edge_dispatched_hid,
                extra_may_have_taken_effect=edge_dispatched_hid,
            )

        # P1-2：有业务 HID 的边必须使用最后一条业务命令完成后的基线帧，绝不回退到 pre_edge_frame
        if edge_dispatched_hid:
            post_baseline_frame = guarded_transport.last_post_cmd_frame
            if post_baseline_frame is None:
                edge_results.append(
                    {
                        "edge_index": edge_idx,
                        "edge_id": edge.edge_id,
                        "from_node": edge.from_node,
                        "to_node": edge.to_node,
                        "irreversible": is_irrev,
                        "ok": False,
                        "error_code": "CAPTURE_ERROR",
                        "completed_steps": edge_outcome.completed_steps,
                        "total_steps": edge_outcome.total_steps,
                        "business_commands_sent": cmds_in_edge,
                        "step_results": edge_outcome.step_results,
                    }
                )
                return _make_failure(
                    status="error",
                    error_code="CAPTURE_ERROR",
                    message=(
                        f"Missing post-command baseline frame after edge {edge.edge_id!r}; "
                        "refusing to fall back to pre-edge frame"
                    ),
                    failure_phase="post_edge_node_check",
                    failed_edge_index=edge_idx,
                    failed_edge_id=edge.edge_id,
                    failed_step_index=None,
                    failed_step_may_have_taken_effect=True,
                    extra_may_have_taken_effect=True,
                )
            baseline_seq = (
                post_baseline_frame.session_gen,
                post_baseline_frame.grab_seq,
            )
            if (
                guarded_transport.edge_high_water_seq is not None
                and guarded_transport.edge_high_water_seq > baseline_seq
            ):
                baseline_seq = guarded_transport.edge_high_water_seq
        else:
            baseline_seq = (pre_edge_frame.session_gen, pre_edge_frame.grab_seq)
            if (
                guarded_transport.edge_high_water_seq is not None
                and guarded_transport.edge_high_water_seq > baseline_seq
            ):
                baseline_seq = guarded_transport.edge_high_water_seq

        wait_res = wait_for_node_state(
            capture,
            snapshot,
            control_map.nodes[edge.to_node],
            expected_resolution=expected_resolution,
            max_frame_age_s=valid_max_frame_age,
            baseline_seq=baseline_seq,
            post_check=edge.post_check,
            deadline_monotonic=deadline - _CLEANUP_RESERVE_S,
            stop_event=stop_event,
            stop_generation=expected_stop_gen,
            stop_generation_getter=stop_generation_getter,
            clock=clock,
            sleep_fn=sleep_fn,
            frame_guard=frame_guard,
        )
        if wait_res.last_frame is not None:
            last_frame = wait_res.last_frame

        if not wait_res.ok:
            wait_err_code = (
                wait_res.error_code or MapErrorCode.NODE_TRANSITION_FAILED.value
            )
            if wait_err_code in {
                MapErrorCode.RESOLUTION_CHANGED.value,
                "CANCELLED",
            }:
                guarded_capture.record_abort(
                    wait_err_code,
                    wait_res.detail,
                    frame=wait_res.last_frame,
                    diagnostics=wait_res.diagnostics,
                )
            wait_status_map: dict[
                str, Literal["error", "timeout", "cancelled", "verify_failed"]
            ] = {
                "cancelled": "cancelled",
                "timeout": "verify_failed",
                "error": "error",
            }
            wait_fail_status: Literal[
                "error", "timeout", "cancelled", "verify_failed"
            ] = (
                "timeout"
                if wait_err_code == "SEQUENCE_TIMEOUT"
                else wait_status_map.get(wait_res.status, "verify_failed")
            )
            edge_results.append(
                {
                    "edge_index": edge_idx,
                    "edge_id": edge.edge_id,
                    "from_node": edge.from_node,
                    "to_node": edge.to_node,
                    "irreversible": is_irrev,
                    "ok": False,
                    "error_code": wait_err_code,
                    "completed_steps": edge_outcome.completed_steps,
                    "total_steps": edge_outcome.total_steps,
                    "business_commands_sent": cmds_in_edge,
                    "step_results": edge_outcome.step_results,
                    "post_check": wait_res.to_public_dict(),
                }
            )
            return _make_failure(
                status=wait_fail_status,
                error_code=wait_err_code,
                message=wait_res.detail,
                failure_phase="post_edge_node_check",
                failed_edge_index=edge_idx,
                failed_edge_id=edge.edge_id,
                failed_step_index=None,
                failed_step_may_have_taken_effect=edge_dispatched_hid,
                extra_may_have_taken_effect=edge_dispatched_hid,
                diagnostics=wait_res.diagnostics,
                frame=wait_res.last_frame,
            )

        completed_edges += 1
        final_node = edge.to_node
        edge_results.append(
            {
                "edge_index": edge_idx,
                "edge_id": edge.edge_id,
                "from_node": edge.from_node,
                "to_node": edge.to_node,
                "irreversible": is_irrev,
                "ok": True,
                "completed_steps": edge_outcome.completed_steps,
                "total_steps": edge_outcome.total_steps,
                "business_commands_sent": cmds_in_edge,
                "step_results": edge_outcome.step_results,
                "post_check": wait_res.to_public_dict(),
            }
        )

    sticky = _sticky_abort()
    if sticky is not None:
        s_code, s_msg, s_diag, s_frame = sticky
        return _make_failure(
            status=_status_for_abort_code(s_code),
            error_code=s_code,
            message=s_msg,
            failure_phase="post_edge_node_check",
            diagnostics=s_diag,
            frame=s_frame,
        )

    return MapRunOutcome(
        ok=True,
        status="completed",
        run_id=run_id,
        map_id=control_map.map_id,
        planned_edges=planned_edges,
        completed_edges=completed_edges,
        total_edges=total_edges,
        completed_steps=completed_steps,
        total_steps=total_steps,
        elapsed_ms=(clock() - t_queued) * 1000.0,
        start_node=start_node,
        final_node=final_node,
        edge_results=edge_results,
        business_commands_sent=guarded_transport.business_commands_sent,
        may_have_taken_effect=False,
        last_frame=last_frame,
    )
