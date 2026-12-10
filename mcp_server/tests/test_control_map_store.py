"""控制地图 Phase 2 PR1：Schema、不可变资产库、锚点完整性与边编译测试。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from ai_peripheral_mcp.control_map import (
    ControlMapError,
    MapErrorCode,
    MapStore,
    ParamSpec,
    compile_edge,
    compile_path,
    map_to_document,
    parse_map_document,
    parse_map_draft,
)
from ai_peripheral_mcp.protocol import ErrorCode, ProtocolError, region_to_pixel_box


def _textured_frame(width: int = 320, height: int = 240) -> np.ndarray:
    ys, xs = np.mgrid[0:height, 0:width]
    b = ((xs * 3 + ys * 5) % 180 + 20).astype(np.uint8)
    g = ((xs * 7 + ys * 2) % 180 + 20).astype(np.uint8)
    r = ((xs * 5 + ys * 11) % 180 + 20).astype(np.uint8)
    return np.stack([b, g, r], axis=2)


def _button(width: int = 40, height: int = 30, color: tuple[int, int, int] = (40, 90, 200)) -> np.ndarray:
    btn = np.zeros((height, width, 3), dtype=np.uint8)
    btn[:, :] = color
    cv2.rectangle(btn, (1, 1), (width - 2, height - 2), (240, 240, 240), 2)
    cv2.line(btn, (4, 4), (width - 5, height - 5), (20, 230, 80), 2)
    cv2.circle(btn, (width // 2, height // 2), 5, (255, 210, 30), -1)
    return btn


def _demo_frame() -> np.ndarray:
    frame = _textured_frame()
    frame[0:30, 0:40] = _button()
    frame[0:30, 160:200] = _button(color=(200, 80, 40))
    return frame


def _crop_region(frame: np.ndarray, region: list[int]) -> np.ndarray:
    height, width = frame.shape[:2]
    left, top, right, bottom = region_to_pixel_box(tuple(region), width, height)
    return frame[top:bottom, left:right].copy()


def _demo_images(frame: np.ndarray | None = None) -> dict[str, np.ndarray]:
    image = _demo_frame() if frame is None else frame
    return {
        "save_button": _crop_region(image, [0, 0, 125, 125]),
        "saved_toast": _crop_region(image, [500, 0, 625, 125]),
    }


def _demo_payload(map_id: str = "demo_map.v1") -> dict[str, Any]:
    return {
        "map_id": map_id,
        "title": "Demo map",
        "description": "Phase 2 test fixture",
        "app_name": "demo",
        "source_width": 320,
        "source_height": 240,
        "anchors": {
            "save_button": {
                "source": {"kind": "capture_region", "region": [0, 0, 125, 125]},
                "search_region": [0, 0, 250, 250],
            },
            "saved_toast": {
                "source": {"kind": "capture_region", "region": [500, 0, 625, 125]},
                "search_region": [500, 0, 750, 250],
            },
        },
        "nodes": {
            "main": {"title": "Main", "anchors": {"all_of": ["save_button"]}},
            "saved": {"title": "Saved", "anchors": {"all_of": ["saved_toast"]}},
        },
        "edges": {
            "open_save": {
                "from_node": "main",
                "to_node": "saved",
                "description": "Click save and wait for the toast",
                "steps": [
                    {"action": "locate_and_click", "anchor_id": "save_button"},
                    {
                        "action": "wait_for_condition",
                        "mode": "template_present",
                        "anchor_id": "saved_toast",
                        "timeout_ms": 1000,
                    },
                ],
            }
        },
    }


def _fixed_now() -> datetime:
    return datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def _save_demo(store: MapStore, *, map_id: str = "demo_map.v1") -> Any:
    payload = _demo_payload(map_id)
    draft = parse_map_draft(payload)
    return store.save_new(
        draft,
        _demo_images(),
        capture_frame_size=(320, 240),
        now=_fixed_now(),
    )


def test_save_load_roundtrip_and_immutable_new_id(tmp_path: Path) -> None:
    store = MapStore(tmp_path / "maps")
    info = _save_demo(store)
    assert info.dry_run is False
    assert info.schema_version == 1
    assert info.path == tmp_path / "maps" / "demo_map.v1"
    assert info.anchor_count == 2
    assert info.node_count == 2
    assert info.edge_count == 1
    assert info.irreversible_edges == ()
    assert (info.path / "map.json").is_file()
    assert (info.path / "anchors" / "save_button.png").is_file()

    snapshot = store.load_snapshot("demo_map.v1")
    assert snapshot.revision == info.revision
    assert snapshot.source_width == 320
    assert snapshot.source_height == 240
    assert snapshot.control_map is not None
    assert snapshot.control_map.map_id == "demo_map.v1"
    assert snapshot.load_template("save_button").width == 41
    assert snapshot.load_template("save_button").height == 31
    assert snapshot.anchor_png_bytes["save_button"].startswith(b"\x89PNG")

    with pytest.raises(ProtocolError) as exc:
        snapshot.load_template("missing")
    assert exc.value.code == ErrorCode.INVALID_ARG

    document = map_to_document(snapshot.control_map)
    parsed = parse_map_document(document)
    assert parsed.revision == snapshot.revision
    assert map_to_document(parsed)["revision"] == info.revision

    with pytest.raises(ControlMapError) as exc:
        _save_demo(store)
    assert exc.value.code == MapErrorCode.MAP_ALREADY_EXISTS

    with pytest.raises(ControlMapError) as exc:
        store.save_new(
            parse_map_draft(_demo_payload("demo_map.v1")),
            _demo_images(),
            capture_frame_size=(320, 240),
            dry_run=True,
            now=_fixed_now(),
        )
    assert exc.value.code == MapErrorCode.MAP_ALREADY_EXISTS


def test_list_maps_reports_valid_and_corrupted_entries(tmp_path: Path) -> None:
    store = MapStore(tmp_path / "maps")
    _save_demo(store)
    broken = tmp_path / "maps" / "broken"
    broken.mkdir()
    (broken / "map.json").write_text("{}", encoding="utf-8")
    (tmp_path / "maps" / ".staging-leftover").mkdir()

    summaries = store.list_maps()
    by_id = {summary.map_id: summary for summary in summaries}
    assert by_id["demo_map.v1"].valid is True
    assert by_id["demo_map.v1"].title == "Demo map"
    assert by_id["demo_map.v1"].edge_count == 1
    assert by_id["broken"].valid is False
    assert by_id["broken"].error_code == MapErrorCode.MAP_CORRUPTED
    assert ".staging-leftover" not in by_id

    assert [summary.map_id for summary in store.list_maps(include_invalid=False)] == [
        "demo_map.v1"
    ]


def test_base_map_inheritance_and_reanchor(tmp_path: Path) -> None:
    store = MapStore(tmp_path / "maps")
    base_info = _save_demo(store)
    base_snapshot = store.load_snapshot("demo_map.v1")

    inherited_payload = _demo_payload("demo_map.v2")
    inherited_payload["anchors"] = {}
    inherited_draft = parse_map_draft(inherited_payload)
    inherited_info = store.save_new(
        inherited_draft,
        {},
        base_map_id="demo_map.v1",
        now=_fixed_now(),
    )
    assert inherited_info.revision != base_info.revision
    inherited_snapshot = store.load_snapshot("demo_map.v2")
    assert inherited_snapshot.anchor_png_bytes == base_snapshot.anchor_png_bytes
    assert inherited_snapshot.anchor_specs == base_snapshot.anchor_specs

    reanchor_payload = _demo_payload("demo_map.v3")
    reanchor_payload["anchors"] = {
        "save_button": {
            "source": {"kind": "capture_region", "region": [0, 0, 125, 125]},
            "search_region": [0, 0, 250, 250],
        }
    }
    new_button = _button(width=41, height=31, color=(30, 30, 220))
    reanchor_images = {"save_button": new_button}
    reanchor_draft = parse_map_draft(reanchor_payload)
    store.save_new(
        reanchor_draft,
        reanchor_images,
        base_map_id="demo_map.v1",
        capture_frame_size=(320, 240),
        now=_fixed_now(),
    )
    reanchored = store.load_snapshot("demo_map.v3")
    assert reanchored.anchor_png_bytes["save_button"] != base_snapshot.anchor_png_bytes[
        "save_button"
    ]
    assert (
        reanchored.anchor_png_bytes["saved_toast"]
        == base_snapshot.anchor_png_bytes["saved_toast"]
    )
    assert reanchored.anchor_specs["saved_toast"] == base_snapshot.anchor_specs[
        "saved_toast"
    ]


def test_base_map_resolution_and_missing_source(tmp_path: Path) -> None:
    store = MapStore(tmp_path / "maps")
    _save_demo(store)

    payload = _demo_payload("demo_map.badres")
    payload["source_width"] = 640
    payload["source_height"] = 480
    payload["anchors"] = {}
    with pytest.raises(ControlMapError) as exc:
        store.save_new(
            parse_map_draft(payload),
            {},
            base_map_id="demo_map.v1",
            now=_fixed_now(),
        )
    assert exc.value.code == MapErrorCode.RESOLUTION_MISMATCH

    with pytest.raises(ControlMapError) as exc:
        store.load_snapshot("missing_map")
    assert exc.value.code == MapErrorCode.MAP_NOT_FOUND

    no_image_payload = _demo_payload("demo_map.noimage")
    no_image_payload["anchors"] = {}
    with pytest.raises(ControlMapError) as exc:
        store.save_new(
            parse_map_draft(no_image_payload),
            {},
            now=_fixed_now(),
        )
    assert exc.value.code == MapErrorCode.ANCHOR_MISSING


def test_dry_run_has_no_filesystem_side_effects_and_same_revision(tmp_path: Path) -> None:
    root = tmp_path / "maps"
    store = MapStore(root)
    draft = parse_map_draft(_demo_payload("dry_run_map"))
    dry = store.save_new(
        draft,
        _demo_images(),
        capture_frame_size=(320, 240),
        dry_run=True,
        now=_fixed_now(),
    )
    assert dry.dry_run is True
    assert dry.path is None
    assert not root.exists()

    actual = store.save_new(
        draft,
        _demo_images(),
        capture_frame_size=(320, 240),
        now=_fixed_now(),
    )
    assert actual.revision == dry.revision
    assert actual.dry_run is False
    assert (root / "dry_run_map" / "map.json").is_file()


def test_schema_rejects_raw_template_ids_and_unknown_fields() -> None:
    payload = _demo_payload("schema_map")
    payload["unknown"] = True
    with pytest.raises(ControlMapError) as exc:
        parse_map_draft(payload)
    assert exc.value.code == MapErrorCode.INVALID_ARG

    payload = _demo_payload("schema_map")
    payload["edges"]["open_save"]["steps"][0]["template_id"] = "save_button"
    with pytest.raises(ControlMapError) as exc:
        parse_map_draft(payload)
    assert exc.value.code == MapErrorCode.INVALID_ARG

    payload = _demo_payload("schema_map")
    payload["edges"]["open_save"]["steps"][1]["template_id"] = "saved_toast"
    with pytest.raises(ControlMapError) as exc:
        parse_map_draft(payload)
    assert exc.value.code == MapErrorCode.INVALID_ARG

    payload = _demo_payload("schema_map")
    payload["anchors"]["save_button"]["source"] = {"kind": "template_import"}
    with pytest.raises(ControlMapError) as exc:
        parse_map_draft(payload)
    assert exc.value.code == MapErrorCode.INVALID_ARG


def test_text_param_placeholder_and_runtime_budget(tmp_path: Path) -> None:
    payload = _demo_payload("text_map")
    payload["edges"] = {
        "type_query": {
            "from_node": "main",
            "to_node": "saved",
            "params_schema": {"query": {"type": "ascii", "max_len": 5}},
            "steps": [{"action": "type", "text_param": "query"}],
        }
    }
    store = MapStore(tmp_path / "maps")
    draft = parse_map_draft(payload)
    info = store.save_new(
        draft,
        _demo_images(),
        capture_frame_size=(320, 240),
        now=_fixed_now(),
    )
    assert info.revision

    snapshot = store.load_snapshot("text_map")
    edge = snapshot.control_map.edges["type_query"]  # type: ignore[union-attr]
    placeholder = compile_edge(edge, snapshot, placeholder=True)
    assert placeholder.steps[0].params["text"] == "AAAAA"
    assert placeholder.total_chars == 5

    compiled = compile_edge(edge, snapshot, params={"query": "hello"})
    assert compiled.steps[0].params["text"] == "hello"
    assert compiled.total_chars == 5

    for bad_params in (
        {"query": ""},
        {"query": "toolong"},
        {"query": "中文"},
        {"query": 123},
    ):
        with pytest.raises(ControlMapError) as exc:
            compile_edge(edge, snapshot, params=bad_params)  # type: ignore[arg-type]
        assert exc.value.code == MapErrorCode.INVALID_ARG

    with pytest.raises(ControlMapError) as exc:
        compile_edge(edge, snapshot, params={})
    assert exc.value.code == MapErrorCode.INVALID_ARG

    with pytest.raises(ControlMapError) as exc:
        compile_edge(edge, snapshot, params={"query": "hello", "extra": "x"})
    assert exc.value.code == MapErrorCode.INVALID_ARG


def test_compile_path_aggregates_cross_edge_budget(tmp_path: Path) -> None:
    payload = _demo_payload("path_map")
    payload["nodes"]["done"] = {
        "title": "Done",
        "anchors": {"all_of": ["saved_toast"]},
    }
    payload["edges"] = {
        "type_query": {
            "from_node": "main",
            "to_node": "saved",
            "params_schema": {"query": {"type": "ascii", "max_len": 5}},
            "steps": [{"action": "type", "text_param": "query"}],
        },
        "submit": {
            "from_node": "saved",
            "to_node": "done",
            "steps": [{"action": "locate_and_click", "anchor_id": "saved_toast"}],
        },
    }
    store = MapStore(tmp_path / "maps")
    store.save_new(
        parse_map_draft(payload),
        _demo_images(),
        capture_frame_size=(320, 240),
        now=_fixed_now(),
    )
    snapshot = store.load_snapshot("path_map")
    edges = [
        snapshot.control_map.edges["type_query"],  # type: ignore[union-attr]
        snapshot.control_map.edges["submit"],  # type: ignore[union-attr]
    ]
    compiled = compile_path(
        edges,
        snapshot,
        params={"query": "hey"},
        max_edges=5,
        max_steps=5,
        max_hid_cmds=2,
        max_total_chars=3,
    )
    assert [edge.step_count for edge in compiled] == [1, 1]
    assert sum(edge.total_chars for edge in compiled) == 3

    with pytest.raises(ControlMapError) as exc:
        compile_path(
            edges,
            snapshot,
            params={"query": "hey"},
            max_edges=5,
            max_steps=5,
            max_hid_cmds=2,
            max_total_chars=2,
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG

    with pytest.raises(ControlMapError) as exc:
        compile_path(
            edges,
            snapshot,
            params={"query": "hey"},
            max_edges=5,
            max_steps=5,
            max_hid_cmds=1,
            max_total_chars=3,
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG

    with pytest.raises(ControlMapError) as exc:
        compile_path(
            edges,
            snapshot,
            params={"query": "hey"},
            max_edges=5,
            max_steps=1,
            max_hid_cmds=2,
            max_total_chars=3,
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG

    with pytest.raises(ControlMapError) as exc:
        compile_path(
            edges,
            snapshot,
            params={"query": "hey", "unknown": "x"},
            max_edges=5,
            max_steps=5,
            max_hid_cmds=2,
            max_total_chars=3,
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG

    with pytest.raises(ControlMapError) as exc:
        compile_path(
            [edges[1], edges[0]],
            snapshot,
            params={"query": "hey"},
            max_edges=5,
            max_steps=5,
            max_hid_cmds=2,
            max_total_chars=3,
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG


def test_irreversible_edge_shape_and_info(tmp_path: Path) -> None:
    payload = _demo_payload("irreversible_map")
    payload["nodes"]["confirm"] = {
        "title": "Confirm",
        "irreversible": True,
        "anchors": {"all_of": ["saved_toast"]},
    }
    payload["edges"] = {
        "confirm_action": {
            "from_node": "main",
            "to_node": "confirm",
            "steps": [{"action": "locate_and_click", "anchor_id": "saved_toast"}],
        }
    }
    store = MapStore(tmp_path / "maps")
    info = store.save_new(
        parse_map_draft(payload),
        _demo_images(),
        capture_frame_size=(320, 240),
        now=_fixed_now(),
    )
    assert info.irreversible_edges == ("confirm_action",)

    bad_payload = deepcopy(payload)
    bad_payload["map_id"] = "irreversible_bad"
    bad_payload["edges"]["confirm_action"]["steps"] = [
        {"action": "locate_and_click", "anchor_id": "saved_toast"},
        {"action": "sleep", "ms": 10},
    ]
    with pytest.raises(ControlMapError) as exc:
        parse_map_draft(bad_payload)
    assert exc.value.code == MapErrorCode.INVALID_ARG

    text_payload = deepcopy(payload)
    text_payload["map_id"] = "irreversible_text"
    text_payload["edges"]["confirm_action"]["params_schema"] = {
        "txt": {"type": "ascii", "max_len": 3}
    }
    text_payload["edges"]["confirm_action"]["steps"] = [
        {"action": "locate_and_click", "anchor_id": "saved_toast"}
    ]
    with pytest.raises(ControlMapError) as exc:
        parse_map_draft(text_payload)
    assert exc.value.code == MapErrorCode.INVALID_ARG


def test_anchor_and_map_integrity_guards(tmp_path: Path) -> None:
    root = tmp_path / "maps"
    store = MapStore(root)
    _save_demo(store)
    anchor_path = root / "demo_map.v1" / "anchors" / "save_button.png"
    anchor_path.write_bytes(b"not a png")
    with pytest.raises(ControlMapError) as exc:
        store.load_snapshot("demo_map.v1")
    assert exc.value.code == MapErrorCode.ANCHOR_INTEGRITY_ERROR

    # 重新保存一张干净地图用于其余守卫测试
    store2 = MapStore(tmp_path / "maps2")
    _save_demo(store2)
    map_json = tmp_path / "maps2" / "demo_map.v1" / "map.json"
    original = map_json.read_text(encoding="utf-8")
    map_json.write_text(original.replace('"title": "Demo map"', '"title": "Tampered"'), encoding="utf-8")
    with pytest.raises(ControlMapError) as exc:
        store2.load_snapshot("demo_map.v1")
    assert exc.value.code == MapErrorCode.MAP_CORRUPTED

    store3 = MapStore(tmp_path / "maps3")
    _save_demo(store3)
    duplicate_json = tmp_path / "maps3" / "demo_map.v1" / "map.json"
    duplicate_json.write_text('{"map_id": "a", "map_id": "b"}', encoding="utf-8")
    with pytest.raises(ControlMapError) as exc:
        store3.load_snapshot("demo_map.v1")
    assert exc.value.code == MapErrorCode.MAP_CORRUPTED


def test_path_security_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "maps"
    root.mkdir()
    store = MapStore(root)
    for bad_map_id in ("../evil", "a/b", "..", ".", "a\\b", ""):
        with pytest.raises(ControlMapError) as exc:
            store.load_snapshot(bad_map_id)
        assert exc.value.code in {
            MapErrorCode.INVALID_ARG,
            MapErrorCode.MAP_NOT_FOUND,
        }

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "map.json").write_text("{}", encoding="utf-8")
    (root / "evil").symlink_to(outside)
    with pytest.raises(ControlMapError) as exc:
        store.load_snapshot("evil")
    assert exc.value.code == MapErrorCode.INVALID_ARG

    store2 = MapStore(tmp_path / "maps2")
    _save_demo(store2)
    map_json = tmp_path / "maps2" / "demo_map.v1" / "map.json"
    copy_path = tmp_path / "map_copy.json"
    copy_path.write_bytes(map_json.read_bytes())
    map_json.unlink()
    map_json.symlink_to(copy_path)
    with pytest.raises(ControlMapError) as exc:
        store2.load_snapshot("demo_map.v1")
    assert exc.value.code == MapErrorCode.MAP_CORRUPTED

    store3 = MapStore(tmp_path / "maps3")
    _save_demo(store3)
    anchor_path = tmp_path / "maps3" / "demo_map.v1" / "anchors" / "save_button.png"
    anchor_copy = tmp_path / "anchor_copy.png"
    anchor_copy.write_bytes(anchor_path.read_bytes())
    anchor_path.unlink()
    anchor_path.symlink_to(anchor_copy)
    with pytest.raises(ControlMapError) as exc:
        store3.load_snapshot("demo_map.v1")
    assert exc.value.code == MapErrorCode.ANCHOR_INTEGRITY_ERROR


def test_anchor_crop_and_roi_validation(tmp_path: Path) -> None:
    store = MapStore(tmp_path / "maps")
    payload = _demo_payload("crop_map")
    payload["anchors"]["save_button"]["source"]["region"] = [0, 0, 250, 250]
    with pytest.raises(ControlMapError) as exc:
        store.save_new(
            parse_map_draft(payload),
            _demo_images(),
            capture_frame_size=(320, 240),
            now=_fixed_now(),
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG

    payload = _demo_payload("roi_map")
    payload["anchors"]["save_button"]["search_region"] = [0, 0, 50, 50]
    with pytest.raises(ControlMapError) as exc:
        store.save_new(
            parse_map_draft(payload),
            _demo_images(),
            capture_frame_size=(320, 240),
            now=_fixed_now(),
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG

    payload = _demo_payload("node_roi_map")
    payload["nodes"]["main"]["anchors"]["all_of"] = [
        {"anchor_id": "save_button", "search_region": [0, 0, 50, 50]}
    ]
    with pytest.raises(ControlMapError) as exc:
        store.save_new(
            parse_map_draft(payload),
            _demo_images(),
            capture_frame_size=(320, 240),
            now=_fixed_now(),
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG


def test_new_anchor_image_requires_capture_region(tmp_path: Path) -> None:
    payload = _demo_payload("no_source_map")
    del payload["anchors"]["save_button"]["source"]
    with pytest.raises(ControlMapError) as exc:
        MapStore(tmp_path / "maps").save_new(
            parse_map_draft(payload),
            _demo_images(),
            capture_frame_size=(320, 240),
            now=_fixed_now(),
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG


def test_direct_dataclass_draft_cannot_bypass_step_validation(tmp_path: Path) -> None:
    draft = parse_map_draft(_demo_payload("direct_map"))
    raw_template_edge = replace(
        draft.edges["open_save"],
        steps=({"action": "locate_and_click", "template_id": "save_button"},),
    )
    raw_template_draft = replace(draft, edges={"open_save": raw_template_edge})
    store = MapStore(tmp_path / "maps")
    with pytest.raises(ControlMapError) as exc:
        store.save_new(
            raw_template_draft,
            _demo_images(),
            capture_frame_size=(320, 240),
            now=_fixed_now(),
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG

    bad_param_edge = replace(
        draft.edges["open_save"],
        params={"q": ParamSpec(name="q", max_len=0, required=True)},
        steps=({"action": "type", "text_param": "q"},),
    )
    bad_param_draft = replace(draft, edges={"open_save": bad_param_edge})
    with pytest.raises(ControlMapError) as exc:
        store.save_new(
            bad_param_draft,
            _demo_images(),
            capture_frame_size=(320, 240),
            now=_fixed_now(),
        )
    assert exc.value.code == MapErrorCode.INVALID_ARG


def test_parse_rejects_undeclared_and_unused_params() -> None:
    payload = _demo_payload("param_map")
    payload["edges"]["open_save"]["steps"] = [
        {"action": "type", "text_param": "missing"}
    ]
    payload["edges"]["open_save"]["params_schema"] = {}
    with pytest.raises(ControlMapError) as exc:
        parse_map_draft(payload)
    assert exc.value.code == MapErrorCode.INVALID_ARG

    payload = _demo_payload("param_map")
    payload["edges"]["open_save"]["steps"] = [{"action": "click", "x": 1, "y": 1}]
    payload["edges"]["open_save"]["params_schema"] = {
        "unused": {"type": "ascii", "max_len": 3}
    }
    with pytest.raises(ControlMapError) as exc:
        parse_map_draft(payload)
    assert exc.value.code == MapErrorCode.INVALID_ARG

    payload = _demo_payload("param_map")
    payload["edges"]["open_save"]["steps"] = [
        {"action": "type", "text_param": "query"}
    ]
    payload["edges"]["open_save"]["params_schema"] = {
        "query": {"type": "ascii", "max_len": 3, "required": False}
    }
    with pytest.raises(ControlMapError) as exc:
        parse_map_draft(payload)
    assert exc.value.code == MapErrorCode.INVALID_ARG


def test_compile_edge_inherits_anchor_defaults(tmp_path: Path) -> None:
    payload = _demo_payload("inherit_map")
    payload["anchors"]["save_button"]["threshold"] = 0.9
    payload["anchors"]["save_button"]["ambiguity_margin"] = 0.2
    store = MapStore(tmp_path / "maps")
    store.save_new(
        parse_map_draft(payload),
        _demo_images(),
        capture_frame_size=(320, 240),
        now=_fixed_now(),
    )
    snapshot = store.load_snapshot("inherit_map")
    edge = snapshot.control_map.edges["open_save"]  # type: ignore[union-attr]
    compiled = compile_edge(edge, snapshot, placeholder=True)
    locate = compiled.steps[0].params
    assert locate["template_id"] == "save_button"
    assert locate["search_region"] == (0, 0, 250, 250)
    assert locate["threshold"] == 0.9
    assert locate["ambiguity_margin"] == 0.2
    wait = compiled.steps[1].params["wait_spec"]
    assert wait.template_id == "saved_toast"
    assert wait.region == (500, 0, 750, 250)

    with pytest.raises(ControlMapError) as exc:
        compile_edge(edge, snapshot, params={"unexpected": "x"})
    assert exc.value.code == MapErrorCode.INVALID_ARG
