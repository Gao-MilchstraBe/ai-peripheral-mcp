#!/usr/bin/env python3
"""YUYV / MJPG 匿名盲测逐字评分与受控配对分析器（仅测试用）。

转写输入 JSON 格式：
{
  "pack_id": "必填，须与 blind_pack/blind_index.json 及 blind_key.json 的 pack_id 完全一致",
  "model_name": "可选，若填写须与 --model-name 一致",
  "transcriptions": [
    {
      "blind_id": "img_a3f9c10e7b2d",
      "s12": ["01 ...", "... (20 行)"],
      "s10": ["01 ...", "... (20 行)"]
    },
    {
      "blind_id": "img_8d1e4b2a90cf",
      "s12": ["01 ...", "... (20 行)"]
    }
  ]
}

约束：
- 严格逐字整行判定（不忽略大小写、空格或标点），单行内多处错误仅扣该 1 行；
- 强制读取公开 `blind_pack/blind_index.json`（`--blind-index` 或从 `--blind-key` 同目录定位），
  核对公开索引、私有 key、转写三方 `pack_id` 完全一致，且每个 `blind_id` 及其块布局（s12/s10）一致；
- 同组对比强制要求同 seed、同 split、同 source、mode=='real'、negotiation_ok==True、
  实际采样与配置一致，且校验 truth_sha256；
- 由本轮 `planned_comparisons` 决定哪些配对必须齐全：计划内缺任一侧即非零退出拒绝产出 A/B；
  计划外的默认矩阵对照在报告中显式列为 `not_planned`（不报错、不假装已比较）。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

VALID_SPLITS: frozenset[str] = frozenset({"tuning", "holdout"})
SUBSAMPLING_TO_PILLOW: dict[str, int] = {"420": 2, "444": 0}
VALID_BLOCKS: frozenset[str] = frozenset({"s12", "s10"})

# 默认全 7 项矩阵的完整受控对照目录（用于子集运行时在报告中显式标出 not_planned 项）
DEFAULT_PLANNED_COMPARISONS: dict[str, tuple[dict[str, Any], ...]] = {
    "fourcc_full": (
        {
            "control": {"jpeg_quality": 80, "jpeg_subsampling": "444", "mime_type": "image/jpeg"},
            "baseline_case_id": "mjpg_q80_444",
            "candidate_case_id": "yuyv_q80_444",
        },
        {
            "control": {"jpeg_quality": 90, "jpeg_subsampling": "444", "mime_type": "image/jpeg"},
            "baseline_case_id": "mjpg_q90_444",
            "candidate_case_id": "yuyv_q90_444",
        },
    ),
    "subsampling_full": (
        {
            "control": {"fourcc": "MJPG", "jpeg_quality": 80, "mime_type": "image/jpeg"},
            "baseline_case_id": "mjpg_q80_420",
            "candidate_case_id": "mjpg_q80_444",
        },
    ),
    "quality_full": (
        {
            "control": {"fourcc": "MJPG", "jpeg_subsampling": "420", "mime_type": "image/jpeg"},
            "case_ids": ["mjpg_q80_420", "mjpg_q95_420"],
        },
        {
            "control": {"fourcc": "MJPG", "jpeg_subsampling": "444", "mime_type": "image/jpeg"},
            "case_ids": ["mjpg_q80_444", "mjpg_q85_444", "mjpg_q90_444"],
        },
        {
            "control": {"fourcc": "YUYV", "jpeg_subsampling": "444", "mime_type": "image/jpeg"},
            "case_ids": ["yuyv_q80_444", "yuyv_q90_444"],
        },
    ),
    "fourcc_region": (
        {
            "control": {
                "block": "s12",
                "mime_type": "image/png",
                "jpeg_quality": None,
                "jpeg_subsampling": None,
            },
            "baseline_case_id": "mjpg_q80_420_region_s12",
            "candidate_case_id": "yuyv_q80_444_region_s12",
        },
        {
            "control": {
                "block": "s10",
                "mime_type": "image/png",
                "jpeg_quality": None,
                "jpeg_subsampling": None,
            },
            "baseline_case_id": "mjpg_q80_420_region_s10",
            "candidate_case_id": "yuyv_q80_444_region_s10",
        },
    ),
}


class AnalysisValidationError(ValueError):
    """输入数据不符合盲测受控对照约束时抛出，拒绝产出 A/B 结论。"""


def _load_json(path: Path, label: str) -> tuple[Any, str]:
    if not path.exists() or not path.is_file():
        raise AnalysisValidationError(f"{label} file does not exist: {path}")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise AnalysisValidationError(f"Invalid JSON in {label} ({path}): {exc}") from exc
    return parsed, sha


def load_truth(truth_path: Path) -> tuple[dict[str, Any], str]:
    data, sha = _load_json(truth_path, "truth")
    if not isinstance(data, dict):
        raise AnalysisValidationError("truth JSON root must be an object")
    seed = data.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise AnalysisValidationError(f"truth JSON missing integer 'seed', got {seed!r}")
    for blk in ("s12", "s10"):
        lines = data.get(blk)
        if (
            not isinstance(lines, list)
            or len(lines) != 20
            or not all(isinstance(x, str) for x in lines)
        ):
            raise AnalysisValidationError(
                f"truth JSON block {blk!r} must be a list of 20 strings"
            )
    return data, sha


def score_block_strict(truth_lines: list[str], pred_lines: list[str]) -> dict[str, Any]:
    """严格逐字整行判定：一行内无论错几字均只扣该行，统计 20 条中整行完全正确的条数。"""
    correct = 0
    errors: list[dict[str, Any]] = []
    for idx, expected in enumerate(truth_lines):
        actual = pred_lines[idx] if idx < len(pred_lines) else None
        if actual == expected:
            correct += 1
        else:
            errors.append(
                {
                    "line_index": idx + 1,
                    "expected": expected,
                    "actual": actual,
                }
            )
    extra_lines = list(pred_lines[len(truth_lines) :]) if len(pred_lines) > len(truth_lines) else []
    total = len(truth_lines)
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "line_count_actual": len(pred_lines),
        "extra_lines": extra_lines,
        "errors": errors,
    }


def _validate_region_box(region: Any, blind_id: str) -> tuple[int, int, int, int]:
    if not isinstance(region, list) or len(region) != 4:
        raise AnalysisValidationError(
            f"Entry {blind_id!r} is a region sample but has invalid region box: {region!r}"
        )
    vals: list[int] = []
    for coord in region:
        if not isinstance(coord, int) or isinstance(coord, bool) or coord < 0 or coord > 1000:
            raise AnalysisValidationError(
                f"Entry {blind_id!r} has out-of-range region coordinate: {region!r}"
            )
        vals.append(coord)
    x1, y1, x2, y2 = vals
    if x1 >= x2 or y1 >= y2:
        raise AnalysisValidationError(
            f"Entry {blind_id!r} has degenerate region box: {region!r}"
        )
    return (x1, y1, x2, y2)


def _validate_planned_comparisons_schema(
    raw_plan: Any,
    raw_samples: Any,
) -> tuple[dict[str, list[dict[str, Any]]], list[str] | None]:
    if not isinstance(raw_plan, dict):
        raise AnalysisValidationError(
            "blind_key missing 'planned_comparisons' object (cannot verify per-comparison completeness)"
        )
    required_keys = ("fourcc_full", "subsampling_full", "quality_full", "fourcc_region")
    normalized: dict[str, list[dict[str, Any]]] = {}
    total_planned = 0
    for key in required_keys:
        items = raw_plan.get(key)
        if not isinstance(items, list):
            raise AnalysisValidationError(
                f"blind_key.planned_comparisons[{key!r}] must be a list"
            )
        clean_list: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise AnalysisValidationError(
                    f"blind_key.planned_comparisons[{key!r}][{idx}] must be an object"
                )
            if key == "quality_full":
                cids = item.get("case_ids")
                if (
                    not isinstance(cids, list)
                    or len(cids) < 2
                    or not all(isinstance(c, str) and c.strip() for c in cids)
                ):
                    raise AnalysisValidationError(
                        f"blind_key.planned_comparisons['quality_full'][{idx}] requires >=2 case_ids"
                    )
            else:
                b_cid = item.get("baseline_case_id")
                c_cid = item.get("candidate_case_id")
                if (
                    not isinstance(b_cid, str)
                    or not b_cid.strip()
                    or not isinstance(c_cid, str)
                    or not c_cid.strip()
                ):
                    raise AnalysisValidationError(
                        f"blind_key.planned_comparisons[{key!r}][{idx}] requires "
                        "'baseline_case_id' and 'candidate_case_id'"
                    )
            clean_list.append(dict(item))
        normalized[key] = clean_list
        total_planned += len(clean_list)

    if total_planned == 0:
        raise AnalysisValidationError(
            "blind_key.planned_comparisons contains no planned controlled comparisons"
        )

    planned_samples: list[str] | None = None
    if raw_samples is not None:
        if (
            not isinstance(raw_samples, list)
            or not raw_samples
            or not all(isinstance(s, str) and s.strip() for s in raw_samples)
        ):
            raise AnalysisValidationError("blind_key.planned_samples must be a non-empty list of strings")
        planned_samples = list(raw_samples)

    return normalized, planned_samples


def _validate_blind_key(
    blind_key: Any,
    *,
    truth_seed: int,
    truth_sha256: str,
) -> tuple[list[dict[str, Any]], str, int, str, str, dict[str, list[dict[str, Any]]], list[str] | None]:
    if not isinstance(blind_key, dict):
        raise AnalysisValidationError("blind_key JSON root must be an object")

    pack_id = blind_key.get("pack_id")
    if not isinstance(pack_id, str) or not pack_id.strip():
        raise AnalysisValidationError(
            "blind_key missing non-empty 'pack_id' (cannot bind transcriptions to this capture run)"
        )
    pack_id = pack_id.strip()

    top_mode = blind_key.get("mode")
    if top_mode is not None and top_mode != "real":
        raise AnalysisValidationError(
            f"blind_key mode={top_mode!r} is not eligible for hardware A/B analysis (requires 'real')"
        )
    if blind_key.get("hardware_eligible") is False:
        raise AnalysisValidationError(
            "blind_key is marked hardware_eligible=false; refusing hardware A/B report"
        )
    top_truth_sha = blind_key.get("truth_sha256")
    if top_truth_sha is not None and top_truth_sha != truth_sha256:
        raise AnalysisValidationError(
            f"blind_key truth_sha256 mismatch: key={top_truth_sha!r} != truth={truth_sha256!r}"
        )

    planned_comparisons, planned_samples = _validate_planned_comparisons_schema(
        blind_key.get("planned_comparisons"),
        blind_key.get("planned_samples"),
    )

    entries = blind_key.get("entries")
    if not isinstance(entries, list) or not entries:
        raise AnalysisValidationError("blind_key must contain a non-empty 'entries' list")

    seen_blind_ids: set[str] = set()
    seen_case_ids: set[str] = set()
    splits: set[str] = set()
    seeds: set[int] = set()
    sources: set[str] = set()

    validated: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise AnalysisValidationError(f"blind_key entry #{idx} must be an object")
        blind_id = entry.get("blind_id")
        case_id = entry.get("case_id")
        if not isinstance(blind_id, str) or not blind_id.strip():
            raise AnalysisValidationError(f"blind_key entry #{idx} missing non-empty 'blind_id'")
        if not isinstance(case_id, str) or not case_id.strip():
            raise AnalysisValidationError(f"blind_key entry {blind_id!r} missing non-empty 'case_id'")
        if blind_id in seen_blind_ids:
            raise AnalysisValidationError(f"Duplicate blind_id in blind_key: {blind_id!r}")
        if case_id in seen_case_ids:
            raise AnalysisValidationError(f"Duplicate case_id in blind_key: {case_id!r}")
        seen_blind_ids.add(blind_id)
        seen_case_ids.add(case_id)

        # 拒绝降级样本、非真机样本、协商不通过样本
        status = entry.get("status")
        if status != "ok":
            raise AnalysisValidationError(
                f"Degraded/failed sample {case_id!r} ({blind_id}) with status={status!r} "
                "cannot enter A/B analysis"
            )
        mode = entry.get("mode", "real")
        if mode != "real" or entry.get("hardware_eligible") is False:
            raise AnalysisValidationError(
                f"Sample {case_id!r} ({blind_id}) is not hardware-eligible (mode={mode!r})"
            )
        if entry.get("negotiation_applicable") is False:
            raise AnalysisValidationError(
                f"Sample {case_id!r} ({blind_id}) has negotiation_applicable=false"
            )
        if entry.get("negotiation_ok") is not True:
            raise AnalysisValidationError(
                f"Sample {case_id!r} ({blind_id}) has negotiation_ok={entry.get('negotiation_ok')!r} "
                "(must be True)"
            )
        warnings = entry.get("negotiation_warnings")
        if isinstance(warnings, list) and len(warnings) > 0:
            raise AnalysisValidationError(
                f"Sample {case_id!r} ({blind_id}) has negotiation_warnings={warnings!r}"
            )

        fourcc_cfg = entry.get("fourcc_config")
        fourcc_rb = entry.get("fourcc_readback")
        if not isinstance(fourcc_cfg, str) or not fourcc_cfg:
            raise AnalysisValidationError(f"Sample {case_id!r} missing fourcc_config")
        if fourcc_rb != fourcc_cfg:
            raise AnalysisValidationError(
                f"Sample {case_id!r} ({blind_id}) FOURCC readback mismatch: "
                f"config={fourcc_cfg!r} readback={fourcc_rb!r}"
            )

        # seed / split / source / truth_sha256 一致性
        seed = entry.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise AnalysisValidationError(f"Sample {case_id!r} missing integer 'seed'")
        seeds.add(seed)
        if seed != truth_seed:
            raise AnalysisValidationError(
                f"Sample {case_id!r} ({blind_id}) seed={seed} does not match truth seed={truth_seed}"
            )

        entry_truth_sha = entry.get("truth_sha256")
        if entry_truth_sha is not None and entry_truth_sha != truth_sha256:
            raise AnalysisValidationError(
                f"Sample {case_id!r} ({blind_id}) truth_sha256 mismatch"
            )

        split = entry.get("split")
        if not isinstance(split, str) or split not in VALID_SPLITS:
            raise AnalysisValidationError(
                f"Sample {case_id!r} ({blind_id}) has invalid split={split!r}"
            )
        splits.add(split)

        source = entry.get("source")
        if not isinstance(source, str) or not source.strip():
            raise AnalysisValidationError(f"Sample {case_id!r} ({blind_id}) missing 'source'")
        sources.add(source)

        blocks = entry.get("blocks")
        if (
            not isinstance(blocks, list)
            or not blocks
            or not all(isinstance(b, str) and b in VALID_BLOCKS for b in blocks)
            or len(set(blocks)) != len(blocks)
        ):
            raise AnalysisValidationError(
                f"Sample {case_id!r} ({blind_id}) has invalid blocks={blocks!r}"
            )

        sample_kind = entry.get("sample_kind")
        if sample_kind not in ("full", "region"):
            sample_kind = "region" if entry.get("region") is not None else "full"

        mime_type = entry.get("mime_type")
        jpeg_quality = entry.get("jpeg_quality")
        jpeg_sub = entry.get("jpeg_subsampling")
        actual_sampling = entry.get("actual_jpeg_sampling")

        if sample_kind == "full":
            if set(blocks) != VALID_BLOCKS:
                raise AnalysisValidationError(
                    f"Full-screen sample {case_id!r} must include both 's12' and 's10' blocks, got {blocks!r}"
                )
            if mime_type != "image/jpeg":
                raise AnalysisValidationError(
                    f"Full-screen sample {case_id!r} must have mime_type='image/jpeg', got {mime_type!r}"
                )
            if jpeg_sub not in SUBSAMPLING_TO_PILLOW:
                raise AnalysisValidationError(
                    f"Full-screen sample {case_id!r} has invalid jpeg_subsampling={jpeg_sub!r}"
                )
            expected_sampling = SUBSAMPLING_TO_PILLOW[jpeg_sub]
            if actual_sampling != expected_sampling:
                raise AnalysisValidationError(
                    f"Full-screen sample {case_id!r} ({blind_id}) sampling mismatch: "
                    f"config={jpeg_sub!r} (expected {expected_sampling}), actual={actual_sampling!r}"
                )
            if not isinstance(jpeg_quality, int) or isinstance(jpeg_quality, bool) or not (1 <= jpeg_quality <= 100):
                raise AnalysisValidationError(
                    f"Full-screen sample {case_id!r} has invalid jpeg_quality={jpeg_quality!r}"
                )
            if entry.get("region") is not None:
                raise AnalysisValidationError(
                    f"Full-screen sample {case_id!r} must have region=null"
                )
        else:
            if len(blocks) != 1:
                raise AnalysisValidationError(
                    f"Region sample {case_id!r} must specify exactly 1 block ('s12' or 's10'), got {blocks!r}"
                )
            _validate_region_box(entry.get("region"), blind_id)
            if mime_type == "image/png":
                if actual_sampling is not None:
                    raise AnalysisValidationError(
                        f"Region PNG sample {case_id!r} must have actual_jpeg_sampling=null, "
                        f"got {actual_sampling!r}"
                    )
            elif mime_type == "image/jpeg":
                if jpeg_sub not in SUBSAMPLING_TO_PILLOW or actual_sampling != SUBSAMPLING_TO_PILLOW[jpeg_sub]:
                    raise AnalysisValidationError(
                        f"Region JPEG sample {case_id!r} sampling mismatch: "
                        f"config={jpeg_sub!r}, actual={actual_sampling!r}"
                    )
            else:
                raise AnalysisValidationError(
                    f"Region sample {case_id!r} has unsupported mime_type={mime_type!r}"
                )

        normalized = dict(entry)
        normalized["sample_kind"] = sample_kind
        validated.append(normalized)

    if len(seeds) != 1:
        raise AnalysisValidationError(
            f"Mixed seeds detected across comparison group: {sorted(seeds)}"
        )
    if len(splits) != 1:
        raise AnalysisValidationError(
            f"Cross-split mixing is forbidden (tuning vs holdout must be analyzed separately): {sorted(splits)}"
        )
    if len(sources) != 1:
        raise AnalysisValidationError(
            f"Mixed source resolutions detected across comparison group: {sorted(sources)}"
        )

    return (
        validated,
        next(iter(splits)),
        next(iter(seeds)),
        next(iter(sources)),
        pack_id,
        planned_comparisons,
        planned_samples,
    )


def _validate_blind_index(
    raw_index: Any,
    *,
    expected_pack_id: str,
    expected_split: str,
    entries_by_blind_id: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """校验公开 blind_pack/blind_index.json 与私有 blind_key.json 的 pack_id、split、ID 集及块布局一致。"""
    if not isinstance(raw_index, dict):
        raise AnalysisValidationError("blind_index JSON root must be an object")

    idx_pack_id = raw_index.get("pack_id")
    if not isinstance(idx_pack_id, str) or not idx_pack_id.strip():
        raise AnalysisValidationError(
            "blind_index missing non-empty 'pack_id' (cannot verify three-way pack_id binding)"
        )
    idx_pack_id = idx_pack_id.strip()
    if idx_pack_id != expected_pack_id:
        raise AnalysisValidationError(
            f"pack_id mismatch: blind_index={idx_pack_id!r} != blind_key={expected_pack_id!r} "
            "(three-way pack_id binding failed)"
        )

    idx_split = raw_index.get("split")
    if not isinstance(idx_split, str) or idx_split not in VALID_SPLITS:
        raise AnalysisValidationError(f"blind_index has invalid split={idx_split!r}")
    if idx_split != expected_split:
        raise AnalysisValidationError(
            f"split mismatch: blind_index={idx_split!r} != blind_key={expected_split!r}"
        )

    items = raw_index.get("items")
    if not isinstance(items, list) or not items:
        raise AnalysisValidationError("blind_index must contain a non-empty 'items' list")

    by_id: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise AnalysisValidationError(f"blind_index.items[{idx}] must be an object")
        bid = item.get("blind_id")
        if not isinstance(bid, str) or not bid.strip():
            raise AnalysisValidationError(f"blind_index.items[{idx}] missing non-empty 'blind_id'")
        if bid in by_id:
            raise AnalysisValidationError(f"Duplicate blind_id in blind_index: {bid!r}")
        filename = item.get("file")
        if not isinstance(filename, str) or not filename.strip():
            raise AnalysisValidationError(f"blind_index item {bid!r} missing non-empty 'file'")
        blocks = item.get("blocks")
        if (
            not isinstance(blocks, list)
            or not blocks
            or not all(isinstance(b, str) and b in VALID_BLOCKS for b in blocks)
            or len(set(blocks)) != len(blocks)
        ):
            raise AnalysisValidationError(
                f"blind_index item {bid!r} has invalid blocks={blocks!r}"
            )
        by_id[bid] = {
            "blind_id": bid,
            "file": filename,
            "blocks": list(blocks),
        }

    index_ids = set(by_id.keys())
    key_ids = set(entries_by_blind_id.keys())
    if index_ids != key_ids:
        missing_in_index = sorted(key_ids - index_ids)
        extra_in_index = sorted(index_ids - key_ids)
        raise AnalysisValidationError(
            f"blind_id set mismatch between blind_index and blind_key: "
            f"missing_in_index={missing_in_index}, extra_in_index={extra_in_index}"
        )

    for bid, idx_item in by_id.items():
        key_entry = entries_by_blind_id[bid]
        if idx_item["blocks"] != list(key_entry["blocks"]):
            raise AnalysisValidationError(
                f"Block layout mismatch for blind_id={bid!r}: "
                f"blind_index={idx_item['blocks']!r} != blind_key={key_entry['blocks']!r}"
            )
        key_file = key_entry.get("file")
        if key_file is not None and idx_item["file"] != key_file:
            raise AnalysisValidationError(
                f"File name mismatch for blind_id={bid!r}: "
                f"blind_index={idx_item['file']!r} != blind_key={key_file!r}"
            )

    return by_id


def _validate_transcriptions(
    raw_trans: Any,
    entries_by_blind_id: dict[str, dict[str, Any]],
    index_by_blind_id: dict[str, dict[str, Any]],
    *,
    model_name: str,
    expected_pack_id: str,
) -> dict[str, dict[str, list[str]]]:
    if not isinstance(raw_trans, dict):
        raise AnalysisValidationError("transcriptions JSON root must be an object")

    trans_pack_id = raw_trans.get("pack_id")
    if not isinstance(trans_pack_id, str) or not trans_pack_id.strip():
        raise AnalysisValidationError(
            "transcriptions JSON missing required non-empty 'pack_id' "
            "(must match blind_index.json and blind_key.json)"
        )
    if trans_pack_id.strip() != expected_pack_id:
        raise AnalysisValidationError(
            f"pack_id mismatch: transcriptions={trans_pack_id.strip()!r} != "
            f"blind_index/blind_key={expected_pack_id!r} (refusing cross-run / tuning-holdout reuse)"
        )

    file_model = raw_trans.get("model_name")
    if file_model is not None and str(file_model).strip():
        if str(file_model).strip() != model_name:
            raise AnalysisValidationError(
                f"model_name mismatch: --model-name={model_name!r} vs transcriptions file {file_model!r}"
            )

    items = raw_trans.get("transcriptions")
    if not isinstance(items, list) or not items:
        raise AnalysisValidationError("transcriptions JSON must contain a non-empty 'transcriptions' list")

    by_id: dict[str, dict[str, list[str]]] = {}
    for idx, rec in enumerate(items):
        if not isinstance(rec, dict):
            raise AnalysisValidationError(f"transcriptions[{idx}] must be an object")
        bid = rec.get("blind_id")
        if not isinstance(bid, str) or not bid.strip():
            raise AnalysisValidationError(f"transcriptions[{idx}] missing non-empty 'blind_id'")
        if bid in by_id:
            raise AnalysisValidationError(f"Duplicate blind_id in transcriptions: {bid!r}")
        if bid not in index_by_blind_id or bid not in entries_by_blind_id:
            raise AnalysisValidationError(
                f"Unknown blind_id in transcriptions not found in blind_index/blind_key: {bid!r}"
            )
        expected_blocks = index_by_blind_id[bid]["blocks"]
        unexpected_blocks = [
            blk for blk in VALID_BLOCKS if blk not in expected_blocks and rec.get(blk) is not None
        ]
        if unexpected_blocks:
            raise AnalysisValidationError(
                f"Block layout mismatch for blind_id={bid!r}: unexpected block(s) "
                f"{sorted(unexpected_blocks)} not declared in blind_index blocks={expected_blocks!r}"
            )
        block_map: dict[str, list[str]] = {}
        for blk in expected_blocks:
            lines = rec.get(blk)
            if (
                not isinstance(lines, list)
                or len(lines) == 0
                or not all(isinstance(line, str) for line in lines)
            ):
                raise AnalysisValidationError(
                    f"Missing or invalid transcription block {blk!r} for blind_id={bid!r} "
                    "(must be a non-empty list of strings matching blind_index blocks)"
                )
            block_map[blk] = lines
        by_id[bid] = block_map

    missing_ids = sorted(set(index_by_blind_id.keys()) - set(by_id.keys()))
    if missing_ids:
        raise AnalysisValidationError(
            f"Missing transcriptions for blind_id(s): {missing_ids}"
        )
    return by_id


def _num_delta(a: float | int | None, b: float | int | None) -> float | int | None:
    if a is None or b is None:
        return None
    diff = b - a
    return round(diff, 4) if isinstance(diff, float) else diff


def _full_side_metrics(
    item: dict[str, Any],
    *,
    label_key: str,
    label_value: Any,
    include_fps: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "case_id": item["case_id"],
        label_key: label_value,
        "s12_correct": item["scores"]["s12"]["correct"],
        "s10_correct": item["scores"]["s10"]["correct"],
        "image_bytes": item["image_bytes"],
        "call_wall_s": item["call_wall_s"],
    }
    if include_fps:
        out["measured_grab_fps"] = item["measured_grab_fps"]
    return out


def _region_side_metrics(item: dict[str, Any], *, block: str, fourcc: str) -> dict[str, Any]:
    return {
        "case_id": item["case_id"],
        "fourcc": fourcc,
        "correct": item["scores"][block]["correct"],
        "total": item["scores"][block]["total"],
        "image_bytes": item["image_bytes"],
        "call_wall_s": item["call_wall_s"],
    }


def _make_pair_report(
    *,
    pair_type: str,
    control: dict[str, Any],
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    delta_fields: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "pair_type": pair_type,
        "control": control,
        "baseline": baseline,
        "candidate": candidate,
        "delta": {
            field: _num_delta(baseline[field], candidate[field])
            for field in delta_fields
        },
    }


def _validate_planned_comparisons_complete(
    planned_comparisons: dict[str, list[dict[str, Any]]],
    planned_samples: list[str] | None,
    scored_items: list[dict[str, Any]],
    comparisons: dict[str, Any],
) -> None:
    """按本轮计划的每个对照分别核验两侧/全点是否完整，缺任一侧即报错拒绝产出 A/B。"""
    present_ids = {it["case_id"] for it in scored_items}

    # 1) 逐个核验双侧受控配对（fourcc_full / subsampling_full / fourcc_region）
    for comp_key in ("fourcc_full", "subsampling_full", "fourcc_region"):
        actual_pairs = {
            (p["baseline"]["case_id"], p["candidate"]["case_id"]): p["control"]
            for p in comparisons[comp_key]
        }
        for spec in planned_comparisons[comp_key]:
            b_cid = spec["baseline_case_id"]
            c_cid = spec["candidate_case_id"]
            ctrl = spec.get("control")
            missing_sides = [cid for cid in (b_cid, c_cid) if cid not in present_ids]
            if missing_sides:
                raise AnalysisValidationError(
                    f"Missing side(s) {missing_sides} for planned {comp_key} comparison "
                    f"({b_cid} vs {c_cid}, control={ctrl})"
                )
            if (b_cid, c_cid) not in actual_pairs:
                raise AnalysisValidationError(
                    f"Planned {comp_key} comparison ({b_cid} vs {c_cid}, control={ctrl}) "
                    "failed to form a controlled pair (control attributes diverged)"
                )
            if isinstance(ctrl, dict) and actual_pairs[(b_cid, c_cid)] != ctrl:
                raise AnalysisValidationError(
                    f"Planned {comp_key} comparison ({b_cid} vs {c_cid}) control mismatch: "
                    f"planned={ctrl} != actual={actual_pairs[(b_cid, c_cid)]}"
                )

    # 2) 逐个核验质量档位受控曲线（quality_full）
    actual_quality = [
        (g["control"], [pt["case_id"] for pt in g["points"]])
        for g in comparisons["quality_full"]
    ]
    for spec in planned_comparisons["quality_full"]:
        req_cids = list(spec["case_ids"])
        ctrl = spec.get("control")
        missing_cids = [cid for cid in req_cids if cid not in present_ids]
        if missing_cids:
            raise AnalysisValidationError(
                f"Missing point(s) {missing_cids} for planned quality_full comparison "
                f"(planned={req_cids}, control={ctrl})"
            )
        matched = any(
            (not isinstance(ctrl, dict) or act_ctrl == ctrl) and set(req_cids).issubset(set(act_cids))
            for act_ctrl, act_cids in actual_quality
        )
        if not matched:
            raise AnalysisValidationError(
                f"Planned quality_full comparison ({req_cids}, control={ctrl}) "
                "failed to form a controlled quality group"
            )

    # 3) 若记录了计划样本清单，核验无遗漏样本且无计划外样本
    if planned_samples is not None:
        missing_samples = [cid for cid in planned_samples if cid not in present_ids]
        if missing_samples:
            raise AnalysisValidationError(
                f"Missing planned sample(s) from blind_key: {missing_samples}"
            )
        extra_samples = sorted(present_ids - set(planned_samples))
        if extra_samples:
            raise AnalysisValidationError(
                f"Unexpected unplanned sample(s) present in blind_key: {extra_samples}"
            )


def _compute_not_planned_comparisons(
    planned_comparisons: dict[str, list[dict[str, Any]]],
    planned_samples: list[str] | None,
) -> list[dict[str, Any]]:
    """对比默认 7 项矩阵完整对照目录，显式列出未列入本轮计划的默认对照（status='not_planned'）。"""
    planned_sample_set = set(planned_samples) if planned_samples is not None else None
    not_planned: list[dict[str, Any]] = []

    for comp_key in ("fourcc_full", "subsampling_full"):
        planned_pairs = {
            (spec["baseline_case_id"], spec["candidate_case_id"])
            for spec in planned_comparisons[comp_key]
        }
        for spec in DEFAULT_PLANNED_COMPARISONS[comp_key]:
            b_cid = spec["baseline_case_id"]
            c_cid = spec["candidate_case_id"]
            if (b_cid, c_cid) not in planned_pairs:
                omitted = (
                    [cid for cid in (b_cid, c_cid) if cid not in planned_sample_set]
                    if planned_sample_set is not None
                    else [b_cid, c_cid]
                )
                not_planned.append(
                    {
                        "status": "not_planned",
                        "pair_type": comp_key,
                        "control": dict(spec["control"]),
                        "baseline_case_id": b_cid,
                        "candidate_case_id": c_cid,
                        "missing_planned_cases": omitted,
                        "reason": "not included in this run's planned_comparisons",
                    }
                )

    planned_quality_by_ctrl: dict[tuple[Any, ...], list[str]] = {}
    for spec in planned_comparisons["quality_full"]:
        ctrl = spec.get("control") or {}
        key = (ctrl.get("fourcc"), ctrl.get("jpeg_subsampling"), ctrl.get("mime_type"))
        planned_quality_by_ctrl[key] = list(spec["case_ids"])

    for spec in DEFAULT_PLANNED_COMPARISONS["quality_full"]:
        ctrl = spec["control"]
        key = (ctrl["fourcc"], ctrl["jpeg_subsampling"], ctrl["mime_type"])
        default_cids = list(spec["case_ids"])
        planned_cids = planned_quality_by_ctrl.get(key, [])
        omitted = [cid for cid in default_cids if cid not in planned_cids]
        if omitted:
            not_planned.append(
                {
                    "status": "not_planned",
                    "pair_type": "quality_full",
                    "control": dict(ctrl),
                    "case_ids": default_cids,
                    "planned_case_ids": planned_cids,
                    "missing_planned_cases": omitted,
                    "reason": (
                        "not included in this run's planned_comparisons"
                        if not planned_cids
                        else "partial default quality group; omitted point(s) were not planned"
                    ),
                }
            )

    planned_region_keys = {
        (
            spec["baseline_case_id"],
            spec["candidate_case_id"],
            (spec.get("control") or {}).get("block"),
        )
        for spec in planned_comparisons["fourcc_region"]
    }
    for spec in DEFAULT_PLANNED_COMPARISONS["fourcc_region"]:
        b_cid = spec["baseline_case_id"]
        c_cid = spec["candidate_case_id"]
        blk = spec["control"]["block"]
        if (b_cid, c_cid, blk) not in planned_region_keys:
            omitted = (
                [cid for cid in (b_cid, c_cid) if cid not in planned_sample_set]
                if planned_sample_set is not None
                else [b_cid, c_cid]
            )
            not_planned.append(
                {
                    "status": "not_planned",
                    "pair_type": "fourcc_region",
                    "control": dict(spec["control"]),
                    "baseline_case_id": b_cid,
                    "candidate_case_id": c_cid,
                    "missing_planned_cases": omitted,
                    "reason": "not included in this run's planned_comparisons",
                }
            )

    return not_planned


def _build_comparisons(
    scored_items: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], set[str]]:
    """按受控配对规则构建实际可形成的 A/B 对比（具体缺侧校验由本轮 planned_comparisons 决定）。"""
    full_items = [it for it in scored_items if it["sample_kind"] == "full"]
    region_items = [it for it in scored_items if it["sample_kind"] == "region"]

    paired_case_ids: set[str] = set()

    # 1) FOURCC 全屏受控对比：同质量、同采样、同编码
    fourcc_full_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for it in full_items:
        key = (it["jpeg_quality"], it["jpeg_subsampling"], it["mime_type"])
        fourcc_full_groups[key].append(it)

    fourcc_full_pairs: list[dict[str, Any]] = []
    for (q, sub, mime), group in sorted(fourcc_full_groups.items()):
        by_fcc = {it["fourcc_config"]: it for it in group}
        if len(by_fcc) != len(group):
            raise AnalysisValidationError(
                f"Duplicate full-screen entries for (quality={q}, subsampling={sub}, mime={mime})"
            )
        if len(by_fcc) >= 2:
            for it in group:
                paired_case_ids.add(it["case_id"])
            ordered_fccs = sorted(by_fcc.keys())
            base_fcc = "MJPG" if "MJPG" in by_fcc else ordered_fccs[0]
            base = by_fcc[base_fcc]
            for other_fcc in ordered_fccs:
                if other_fcc == base_fcc:
                    continue
                other = by_fcc[other_fcc]
                fourcc_full_pairs.append(
                    _make_pair_report(
                        pair_type="fourcc_full",
                        control={
                            "jpeg_quality": q,
                            "jpeg_subsampling": sub,
                            "mime_type": mime,
                        },
                        baseline=_full_side_metrics(
                            base, label_key="fourcc", label_value=base_fcc, include_fps=True
                        ),
                        candidate=_full_side_metrics(
                            other, label_key="fourcc", label_value=other_fcc, include_fps=True
                        ),
                        delta_fields=(
                            "s12_correct",
                            "s10_correct",
                            "image_bytes",
                            "call_wall_s",
                            "measured_grab_fps",
                        ),
                    )
                )

    # 2) 色度采样全屏受控对比：同 FOURCC、同质量
    sub_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for it in full_items:
        sub_groups[(it["fourcc_config"], it["jpeg_quality"], it["mime_type"])].append(it)

    subsampling_full_pairs: list[dict[str, Any]] = []
    for (fcc, q, mime), group in sorted(sub_groups.items()):
        by_sub = {it["jpeg_subsampling"]: it for it in group}
        if "420" in by_sub and "444" in by_sub:
            a, b = by_sub["420"], by_sub["444"]
            paired_case_ids.add(a["case_id"])
            paired_case_ids.add(b["case_id"])
            subsampling_full_pairs.append(
                _make_pair_report(
                    pair_type="subsampling_full",
                    control={"fourcc": fcc, "jpeg_quality": q, "mime_type": mime},
                    baseline=_full_side_metrics(a, label_key="jpeg_subsampling", label_value="420"),
                    candidate=_full_side_metrics(b, label_key="jpeg_subsampling", label_value="444"),
                    delta_fields=("s12_correct", "s10_correct", "image_bytes", "call_wall_s"),
                )
            )

    # 3) 质量档位全屏受控对比：同 FOURCC、同采样
    qual_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for it in full_items:
        qual_groups[(it["fourcc_config"], it["jpeg_subsampling"], it["mime_type"])].append(it)

    quality_full_groups: list[dict[str, Any]] = []
    for (fcc, sub, mime), group in sorted(qual_groups.items()):
        if len(group) >= 2:
            ordered = sorted(group, key=lambda x: x["jpeg_quality"])
            for it in ordered:
                paired_case_ids.add(it["case_id"])
            quality_full_groups.append(
                {
                    "pair_type": "quality_full",
                    "control": {"fourcc": fcc, "jpeg_subsampling": sub, "mime_type": mime},
                    "points": [
                        _full_side_metrics(
                            it, label_key="jpeg_quality", label_value=it["jpeg_quality"]
                        )
                        for it in ordered
                    ],
                }
            )

    # 4) Region 受控对比：同框、同块、同编码、同质量、同采样（仅对双侧均存在者配对，是否必需由 planned_comparisons 决定）
    reg_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for it in region_items:
        blk = it["blocks"][0]
        box = tuple(it["region"])
        key = (blk, box, it["mime_type"], it["jpeg_quality"], it["jpeg_subsampling"])
        reg_groups[key].append(it)

    fourcc_region_pairs: list[dict[str, Any]] = []
    for (blk, box, mime, q, sub), group in sorted(reg_groups.items()):
        by_fcc = {it["fourcc_config"]: it for it in group}
        if len(by_fcc) != len(group):
            raise AnalysisValidationError(
                f"Duplicate region entries for block={blk} box={list(box)}"
            )
        if len(by_fcc) < 2:
            continue
        for it in group:
            paired_case_ids.add(it["case_id"])
        ordered_fccs = sorted(by_fcc.keys())
        base_fcc = "MJPG" if "MJPG" in by_fcc else ordered_fccs[0]
        base = by_fcc[base_fcc]
        for other_fcc in ordered_fccs:
            if other_fcc == base_fcc:
                continue
            other = by_fcc[other_fcc]
            fourcc_region_pairs.append(
                _make_pair_report(
                    pair_type="fourcc_region",
                    control={
                        "block": blk,
                        "region": list(box),
                        "mime_type": mime,
                        "jpeg_quality": q,
                        "jpeg_subsampling": sub,
                    },
                    baseline=_region_side_metrics(base, block=blk, fourcc=base_fcc),
                    candidate=_region_side_metrics(other, block=blk, fourcc=other_fcc),
                    delta_fields=("correct", "image_bytes", "call_wall_s"),
                )
            )

    # 5) 附加信息性对比：同进程 full vs region
    full_by_id = {it["case_id"]: it for it in full_items}
    full_vs_region: list[dict[str, Any]] = []
    for it in sorted(region_items, key=lambda x: x["case_id"]):
        parent_id = it.get("parent_case_id")
        if parent_id in full_by_id:
            parent = full_by_id[parent_id]
            blk = it["blocks"][0]
            full_vs_region.append(
                {
                    "pair_type": "full_vs_region_diagnostic",
                    "fourcc": it["fourcc_config"],
                    "block": blk,
                    "region": it["region"],
                    "full_case_id": parent["case_id"],
                    "region_case_id": it["case_id"],
                    "full_correct": parent["scores"][blk]["correct"],
                    "region_correct": it["scores"][blk]["correct"],
                    "delta_correct": _num_delta(
                        parent["scores"][blk]["correct"],
                        it["scores"][blk]["correct"],
                    ),
                }
            )

    # 6) 单列无效跨变量组合（多于 1 个变量同时变化，不得作 A/B 配对）
    invalid_combinations: list[dict[str, Any]] = []
    sorted_full = sorted(full_items, key=lambda x: x["case_id"])
    for i in range(len(sorted_full)):
        for j in range(i + 1, len(sorted_full)):
            a, b = sorted_full[i], sorted_full[j]
            diffs: list[str] = []
            if a["fourcc_config"] != b["fourcc_config"]:
                diffs.append("fourcc")
            if a["jpeg_quality"] != b["jpeg_quality"]:
                diffs.append("jpeg_quality")
            if a["jpeg_subsampling"] != b["jpeg_subsampling"]:
                diffs.append("jpeg_subsampling")
            if len(diffs) >= 2:
                invalid_combinations.append(
                    {
                        "case_a": a["case_id"],
                        "case_b": b["case_id"],
                        "confounded_variables": diffs,
                        "reason": f"multiple variables differ simultaneously: {', '.join(diffs)}",
                    }
                )

    comparisons = {
        "fourcc_full": fourcc_full_pairs,
        "subsampling_full": subsampling_full_pairs,
        "quality_full": quality_full_groups,
        "fourcc_region": fourcc_region_pairs,
        "full_vs_region": full_vs_region,
    }
    return comparisons, invalid_combinations, paired_case_ids


def analyze_blind_run(
    *,
    transcriptions_path: Path,
    blind_key_path: Path,
    truth_path: Path,
    model_name: str,
    blind_index_path: Path | None = None,
) -> dict[str, Any]:
    if not isinstance(model_name, str) or not model_name.strip():
        raise AnalysisValidationError("--model-name must be a non-empty string")
    clean_model = model_name.strip()

    truth, truth_sha256 = load_truth(truth_path)
    raw_key, _key_sha = _load_json(blind_key_path, "blind_key")
    (
        entries,
        split,
        seed,
        source,
        pack_id,
        planned_comparisons,
        planned_samples,
    ) = _validate_blind_key(
        raw_key,
        truth_seed=truth["seed"],
        truth_sha256=truth_sha256,
    )
    entries_by_blind_id = {e["blind_id"]: e for e in entries}

    resolved_index_path = (
        blind_index_path
        if blind_index_path is not None
        else (blind_key_path.parent / "blind_pack" / "blind_index.json")
    )
    raw_index, _index_sha = _load_json(resolved_index_path, "blind_index")
    index_by_blind_id = _validate_blind_index(
        raw_index,
        expected_pack_id=pack_id,
        expected_split=split,
        entries_by_blind_id=entries_by_blind_id,
    )

    raw_trans, _trans_sha = _load_json(transcriptions_path, "transcriptions")
    trans_by_id = _validate_transcriptions(
        raw_trans,
        entries_by_blind_id,
        index_by_blind_id,
        model_name=clean_model,
        expected_pack_id=pack_id,
    )

    scored_items: list[dict[str, Any]] = []
    for entry in sorted(entries, key=lambda e: e["case_id"]):
        bid = entry["blind_id"]
        pred_blocks = trans_by_id[bid]
        scores: dict[str, Any] = {}
        for blk in entry["blocks"]:
            scores[blk] = score_block_strict(truth[blk], pred_blocks[blk])
        scored_items.append(
            {
                "blind_id": bid,
                "case_id": entry["case_id"],
                "parent_case_id": entry.get("parent_case_id", entry["case_id"]),
                "sample_kind": entry["sample_kind"],
                "blocks": list(entry["blocks"]),
                "fourcc_config": entry["fourcc_config"],
                "fourcc_readback": entry["fourcc_readback"],
                "jpeg_quality": entry.get("jpeg_quality"),
                "jpeg_subsampling": entry.get("jpeg_subsampling"),
                "actual_jpeg_sampling": entry.get("actual_jpeg_sampling"),
                "mime_type": entry.get("mime_type"),
                "region": entry.get("region"),
                "image_bytes": entry.get("image_bytes"),
                "call_wall_s": entry.get("call_wall_s"),
                "measured_grab_fps": entry.get("measured_grab_fps"),
                "device_status_wall_s": entry.get("device_status_wall_s"),
                "model_name": clean_model,
                "scores": scores,
            }
        )

    comparisons, invalid_combinations, paired_case_ids = _build_comparisons(scored_items)
    _validate_planned_comparisons_complete(
        planned_comparisons,
        planned_samples,
        scored_items,
        comparisons,
    )

    # 计划内对照均已齐全后，校验不得存在完全未参与任何受控对比的孤立全屏样本
    unpaired_full = sorted(
        it["case_id"]
        for it in scored_items
        if it["sample_kind"] == "full" and it["case_id"] not in paired_case_ids
    )
    if unpaired_full:
        raise AnalysisValidationError(
            f"Unpaired full-screen sample(s) lacking controlled A/B counterpart: {unpaired_full}"
        )

    total_pairs = (
        len(comparisons["fourcc_full"])
        + len(comparisons["subsampling_full"])
        + len(comparisons["quality_full"])
        + len(comparisons["fourcc_region"])
    )
    if total_pairs == 0:
        raise AnalysisValidationError("No valid controlled comparison pairs found")

    not_planned = _compute_not_planned_comparisons(planned_comparisons, planned_samples)

    return {
        "schema_version": "1.2",
        "pack_id": pack_id,
        "model_name": clean_model,
        "split": split,
        "seed": seed,
        "source": source,
        "truth_sha256": truth_sha256,
        "scope_note": (
            "结果仅在当前读图模型、画面源分辨率、目标机渲染链路与本机采集卡条件下成立，不可外推。"
        ),
        "planned_comparisons": planned_comparisons,
        "not_planned": not_planned,
        "items": scored_items,
        "comparisons": comparisons,
        "invalid_combinations": invalid_combinations,
    }


def format_summary_text(report: dict[str, Any]) -> str:
    lines: list[str] = [
        f"Pack: {report['pack_id']} | Model: {report['model_name']} | "
        f"Split: {report['split']} | Seed: {report['seed']} | Source: {report['source']}",
        "-" * 96,
        f"{'case_id':28s} {'s12':>7s} {'s10':>7s} {'bytes':>10s} {'wall_s':>8s} {'fps':>8s}",
    ]
    for it in report["items"]:
        s12 = (
            f"{it['scores']['s12']['correct']}/{it['scores']['s12']['total']}"
            if "s12" in it["scores"]
            else "-"
        )
        s10 = (
            f"{it['scores']['s10']['correct']}/{it['scores']['s10']['total']}"
            if "s10" in it["scores"]
            else "-"
        )
        b = str(it["image_bytes"]) if it["image_bytes"] is not None else "-"
        w = f"{it['call_wall_s']:.3f}" if isinstance(it["call_wall_s"], (int, float)) else "-"
        fps = (
            f"{it['measured_grab_fps']:.2f}"
            if isinstance(it["measured_grab_fps"], (int, float))
            else "-"
        )
        lines.append(f"{it['case_id']:28s} {s12:>7s} {s10:>7s} {b:>10s} {w:>8s} {fps:>8s}")
    lines.append("-" * 96)
    comps = report["comparisons"]
    for p in comps["fourcc_full"]:
        ctrl = p["control"]
        d = p["delta"]
        lines.append(
            f"[FOURCC full q={ctrl['jpeg_quality']} {ctrl['jpeg_subsampling']}] "
            f"{p['baseline']['case_id']} -> {p['candidate']['case_id']}: "
            f"d_s12={d['s12_correct']:+d}, d_s10={d['s10_correct']:+d}, "
            f"d_bytes={d['image_bytes']}, d_fps={d['measured_grab_fps']}"
        )
    for p in comps["subsampling_full"]:
        ctrl = p["control"]
        d = p["delta"]
        lines.append(
            f"[Subsampling {ctrl['fourcc']} q={ctrl['jpeg_quality']}] "
            f"{p['baseline']['case_id']} -> {p['candidate']['case_id']}: "
            f"d_s12={d['s12_correct']:+d}, d_s10={d['s10_correct']:+d}, d_bytes={d['image_bytes']}"
        )
    for p in comps["fourcc_region"]:
        ctrl = p["control"]
        d = p["delta"]
        lines.append(
            f"[FOURCC region {ctrl['block']} box={ctrl['region']}] "
            f"{p['baseline']['case_id']} -> {p['candidate']['case_id']}: "
            f"d_correct={d['correct']:+d}, d_bytes={d['image_bytes']}"
        )
    not_planned = report.get("not_planned") or []
    if not_planned:
        lines.append(f"Not planned in this run ({len(not_planned)} default comparison(s) omitted):")
        for item in not_planned:
            ptype = item["pair_type"]
            if ptype == "quality_full":
                cids = ", ".join(item["case_ids"])
                omitted = ", ".join(item.get("missing_planned_cases") or [])
                lines.append(f"  [NOT_PLANNED {ptype}] {cids} (omitted: {omitted})")
            else:
                omitted = ", ".join(item.get("missing_planned_cases") or [])
                lines.append(
                    f"  [NOT_PLANNED {ptype}] {item['baseline_case_id']} vs {item['candidate_case_id']} "
                    f"(omitted: {omitted})"
                )
    lines.append(f"Invalid cross-variable combinations listed: {len(report['invalid_combinations'])}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="YUYV / MJPG 匿名盲测严格逐字评分与受控配对分析器"
    )
    ap.add_argument("--transcriptions", required=True, help="盲测转写 JSON 路径")
    ap.add_argument("--blind-key", required=True, help="私有 blind_key.json 路径")
    ap.add_argument(
        "--blind-index",
        default=None,
        help="公开 blind_pack/blind_index.json 路径（未传时默认按 blind_key 同目录下的 blind_pack/blind_index.json 定位）",
    )
    ap.add_argument("--truth", required=True, help="text_ground_truth.json 路径")
    ap.add_argument("--model-name", required=True, help="读图模型名称（必填）")
    ap.add_argument("--out", default=None, help="结构化 JSON 分析报告输出路径")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    ns = ap.parse_args(argv)
    try:
        report = analyze_blind_run(
            transcriptions_path=Path(ns.transcriptions),
            blind_key_path=Path(ns.blind_key),
            blind_index_path=Path(ns.blind_index) if ns.blind_index else None,
            truth_path=Path(ns.truth),
            model_name=ns.model_name,
        )
    except AnalysisValidationError as exc:
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if ns.out:
        out_path = Path(ns.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(format_summary_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
