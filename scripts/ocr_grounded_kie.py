#!/usr/bin/env python3
# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
"""Utilities for OCR-grounded RoT-KIE experiments.

This module is intentionally lightweight and optional. It provides:
1. OCR/layout metadata construction from annotation textlines.
2. Layout-aware evidence text serialization for teacher rendering.
3. Rule-based schema verification / repair for JSON outputs.
4. OCR faithfulness metrics and adaptive routing heuristics.
"""

from __future__ import annotations

import ast
import json
import math
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image


def safe_json_dict(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except Exception:
        try:
            parsed = ast.literal_eval(text)
        except Exception:
            return None
    return parsed if isinstance(parsed, dict) else None


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", "", text)
    return text.strip().lower()


def polygon_to_bbox(polygon: Sequence[float]) -> Optional[List[float]]:
    if not polygon or len(polygon) < 8:
        return None
    xs = [float(polygon[i]) for i in range(0, len(polygon), 2)]
    ys = [float(polygon[i]) for i in range(1, len(polygon), 2)]
    return [min(xs), min(ys), max(xs), max(ys)]


def normalize_bbox(
    bbox: Sequence[float],
    width: Optional[float] = None,
    height: Optional[float] = None,
) -> List[float]:
    if width is None or width <= 0 or height is None or height <= 0:
        return [round(float(v), 4) for v in bbox[:4]]
    x1, y1, x2, y2 = bbox[:4]
    return [
        round(float(x1) / width, 4),
        round(float(y1) / height, 4),
        round(float(x2) / width, 4),
        round(float(y2) / height, 4),
    ]


def _block_sort_key(block: Dict[str, Any]) -> Tuple[float, float]:
    bbox = block.get("bbox") or [0, 0, 0, 0]
    return (float(bbox[1]), float(bbox[0]))


def _text_similarity(a: str, b: str) -> float:
    na = normalize_text(a)
    nb = normalize_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        shorter = min(len(na), len(nb))
        longer = max(len(na), len(nb))
        return shorter / max(longer, 1)
    return SequenceMatcher(None, na, nb).ratio()


def load_textlines_from_anno(anno_json_path: str | Path) -> List[Dict[str, Any]]:
    anno_path = Path(anno_json_path)
    if not anno_path.is_file():
        return []
    try:
        with anno_path.open("r", encoding="utf-8") as f:
            anno = json.load(f)
    except Exception:
        return []
    textlines = anno.get("textlines")
    return textlines if isinstance(textlines, list) else []


def build_ocr_blocks(
    textlines: Sequence[Dict[str, Any]],
    *,
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
    max_blocks: int = 256,
) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    for idx, item in enumerate(textlines):
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        bbox = polygon_to_bbox(item.get("polygon") or [])
        if bbox is None:
            continue
        conf = item.get("confidence", item.get("score", item.get("conf", 1.0)))
        try:
            conf = float(conf)
        except Exception:
            conf = 1.0
        blocks.append(
            {
                "text": text,
                "bbox": bbox,
                "bbox_norm": normalize_bbox(bbox, image_width, image_height),
                "confidence": round(conf, 4),
                "reading_order": idx,
            }
        )

    blocks = sorted(blocks, key=_block_sort_key)
    for order, block in enumerate(blocks):
        block["reading_order"] = order
    if max_blocks > 0:
        blocks = blocks[:max_blocks]
    return blocks


def _extract_schema_fields(answer_text: str | Dict[str, Any] | None) -> List[str]:
    answer_dict = safe_json_dict(answer_text)
    if not answer_dict:
        return []
    return [str(k) for k in answer_dict.keys()]


def build_field_grounding(
    answer_text: str | Dict[str, Any] | None,
    ocr_blocks: Sequence[Dict[str, Any]],
    *,
    fuzzy_threshold: float = 0.82,
) -> List[Dict[str, Any]]:
    answer_dict = safe_json_dict(answer_text)
    if not answer_dict:
        return []

    grounded_fields: List[Dict[str, Any]] = []
    for field_name, field_value in answer_dict.items():
        if isinstance(field_value, (dict, list)):
            continue
        value_text = "" if field_value is None else str(field_value)
        norm_value = normalize_text(value_text)
        matched_blocks: List[Dict[str, Any]] = []
        if norm_value:
            for block in ocr_blocks:
                score = _text_similarity(value_text, block.get("text", ""))
                if score >= fuzzy_threshold:
                    matched_blocks.append(
                        {
                            "reading_order": int(block.get("reading_order", 0)),
                            "score": round(score, 4),
                            "text": block.get("text", ""),
                        }
                    )
        grounded_fields.append(
            {
                "field": str(field_name),
                "value": value_text,
                "matched_blocks": matched_blocks[:8],
            }
        )
    return grounded_fields


def compute_layout_entropy(ocr_blocks: Sequence[Dict[str, Any]], bins: int = 4) -> float:
    if not ocr_blocks:
        return 0.0
    counts = [0 for _ in range(bins * bins)]
    for block in ocr_blocks:
        bbox = block.get("bbox_norm") or block.get("bbox") or [0, 0, 0, 0]
        x = max(0.0, min(0.999, float(bbox[0])))
        y = max(0.0, min(0.999, float(bbox[1])))
        xi = min(bins - 1, int(x * bins))
        yi = min(bins - 1, int(y * bins))
        counts[yi * bins + xi] += 1
    total = sum(counts)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts:
        if count <= 0:
            continue
        p = count / total
        entropy -= p * math.log(p + 1e-12, 2)
    max_entropy = math.log(len(counts), 2)
    return round(entropy / max(max_entropy, 1e-6), 4)


def build_grounded_meta(
    *,
    answer_text: str | Dict[str, Any] | None,
    ocr_blocks: Sequence[Dict[str, Any]],
    max_blocks_in_meta: int = 128,
) -> Dict[str, Any]:
    trimmed_blocks = list(ocr_blocks[: max(0, max_blocks_in_meta)])
    grounded_fields = build_field_grounding(answer_text, trimmed_blocks)
    avg_conf = (
        sum(float(block.get("confidence", 1.0)) for block in trimmed_blocks) / len(trimmed_blocks)
        if trimmed_blocks
        else 0.0
    )
    low_conf_ratio = (
        sum(1 for block in trimmed_blocks if float(block.get("confidence", 1.0)) < 0.8) / len(trimmed_blocks)
        if trimmed_blocks
        else 0.0
    )
    candidate_conflicts = sum(
        1 for field in grounded_fields if len(field.get("matched_blocks") or []) > 1
    )
    complexity = (
        min(len(trimmed_blocks), 128) / 128.0
        + compute_layout_entropy(trimmed_blocks)
        + low_conf_ratio
        + min(candidate_conflicts, 20) / 20.0
    )
    return {
        "field_schema": _extract_schema_fields(answer_text),
        "ocr_blocks": trimmed_blocks,
        "grounded_fields": grounded_fields,
        "avg_confidence": round(avg_conf, 4),
        "low_conf_ratio": round(low_conf_ratio, 4),
        "layout_entropy": compute_layout_entropy(trimmed_blocks),
        "candidate_conflict_count": candidate_conflicts,
        "complexity_score": round(complexity, 4),
    }


def build_layout_aware_evidence_text(
    question: str,
    grounded_meta: Dict[str, Any],
    *,
    include_confidence: bool = True,
    include_schema: bool = True,
    max_blocks: int = 64,
) -> str:
    parts: List[str] = [f"QUESTION: {question.strip()}"]
    schema_fields = grounded_meta.get("field_schema") or []
    if include_schema and schema_fields:
        parts.append("SCHEMA: " + " | ".join(str(field) for field in schema_fields))

    parts.append("OCR_BLOCKS:")
    for block in list(grounded_meta.get("ocr_blocks") or [])[:max_blocks]:
        bbox = block.get("bbox_norm") or block.get("bbox") or [0, 0, 0, 0]
        conf_text = f" conf={block.get('confidence', 1.0):.2f}" if include_confidence else ""
        parts.append(
            f"[#{block.get('reading_order', 0):03d}] text={block.get('text', '')!r} "
            f"bbox=({bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}){conf_text}"
        )

    grounded_fields = grounded_meta.get("grounded_fields") or []
    if grounded_fields:
        parts.append("FIELD_HINTS:")
        for item in grounded_fields:
            refs = ",".join(f"#{m['reading_order']}" for m in item.get("matched_blocks") or [])
            value = str(item.get("value", ""))
            parts.append(f"field={item.get('field','')} value={value!r} refs={refs or 'none'}")

    return "\n".join(parts)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def get_grounded_prompt_options(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    cfg = config or {}
    data_cfg = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    training_cfg = cfg.get("training", {}) if isinstance(cfg, dict) else {}

    def _get(name: str, default: Any) -> Any:
        if name in data_cfg:
            return data_cfg[name]
        if name in training_cfg:
            return training_cfg[name]
        return default

    return {
        "enabled": _as_bool(_get("use_grounded_prompt", False)),
        "max_blocks": max(int(_get("grounded_prompt_max_blocks", 32)), 1),
        "max_chars_per_block": max(int(_get("grounded_prompt_max_chars_per_block", 48)), 8),
        "max_raw_lines": max(int(_get("grounded_prompt_max_raw_lines", 12)), 1),
        "include_bbox": _as_bool(_get("grounded_prompt_include_bbox", True)),
    }


def guess_anno_path(image_path: str | Path) -> Optional[Path]:
    path = Path(image_path)
    if not path.exists():
        return None

    candidates = []
    if "imgs_train" in path.parts:
        idx = path.parts.index("imgs_train")
        candidates.append(Path(*path.parts[:idx], "anno_train", f"{path.name}.json"))
    if "imgs_test" in path.parts:
        idx = path.parts.index("imgs_test")
        candidates.append(Path(*path.parts[:idx], "anno_test", f"{path.name}.json"))
    if "imgs_val" in path.parts:
        idx = path.parts.index("imgs_val")
        candidates.append(Path(*path.parts[:idx], "anno_val", f"{path.name}.json"))
    candidates.append(path.with_suffix(path.suffix + ".json"))

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def ensure_prompt_grounded_meta(
    image_path: str | Path | None,
    sample_meta: Optional[Dict[str, Any]],
    *,
    max_blocks: int = 128,
) -> Dict[str, Any]:
    meta = dict(sample_meta or {})
    grounded = dict((meta.get("grounded_kie") or {}))
    if grounded.get("ocr_blocks"):
        meta["grounded_kie"] = grounded
        return meta

    if not image_path:
        return meta

    anno_path = guess_anno_path(image_path)
    if anno_path is None:
        return meta

    try:
        with Image.open(image_path) as img:
            width, height = img.size
        textlines = load_textlines_from_anno(anno_path)
        ocr_blocks = build_ocr_blocks(
            textlines,
            image_width=width,
            image_height=height,
            max_blocks=max_blocks,
        )
    except Exception:
        return meta

    if not ocr_blocks:
        return meta

    grounded["ocr_blocks"] = ocr_blocks
    meta["grounded_kie"] = grounded
    return meta


def _trim_prompt_fragment(text: Any, max_chars: int) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 3)].rstrip() + "..."


def build_grounded_prompt_text(
    question: str,
    sample_meta: Optional[Dict[str, Any]],
    *,
    max_blocks: int = 32,
    max_chars_per_block: int = 48,
    max_raw_lines: int = 12,
    include_bbox: bool = True,
) -> str:
    question_text = str(question or "").strip()
    meta = sample_meta or {}
    grounded = ((meta.get("grounded_kie") or meta) if isinstance(meta, dict) else {}) or {}

    prompt_lines: List[str] = []
    for block in list(grounded.get("ocr_blocks") or [])[: max(0, max_blocks)]:
        text = _trim_prompt_fragment(block.get("text", ""), max_chars_per_block)
        if not text:
            continue
        prefix = f"[#{int(block.get('reading_order', len(prompt_lines))):03d}] "
        if include_bbox:
            bbox = block.get("bbox_norm") or block.get("bbox") or [0, 0, 0, 0]
            line = f"{prefix}{text} @ ({bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]})"
        else:
            line = f"{prefix}{text}"
        prompt_lines.append(line)

    if not prompt_lines:
        raw_ocr_text = meta.get("raw_ocr_text", "") if isinstance(meta, dict) else ""
        for idx, line in enumerate(str(raw_ocr_text or "").splitlines()):
            text = _trim_prompt_fragment(line, max_chars_per_block)
            if not text:
                continue
            prompt_lines.append(f"[L{idx + 1:02d}] {text}")
            if len(prompt_lines) >= max_raw_lines:
                break

    if not prompt_lines:
        return question_text

    header = (
        "The following OCR candidate fragments are listed in reading order. Prioritize these fragments and their relative positions when extracting fields. "
        "If a value cannot be confirmed, output an empty string; do not guess."
    )
    return f"{question_text}\n\n{header}\n" + "\n".join(prompt_lines)


def choose_adaptive_rot_route(
    sample_meta: Optional[Dict[str, Any]],
    *,
    default_tokens: int = 256,
    fast_tokens: int = 32,
    short_tokens: int = 96,
    full_tokens: int = 256,
    fast_threshold: float = 0.75,
    short_threshold: float = 1.55,
    disable_fast_route: bool = False,
) -> Dict[str, Any]:
    grounded = ((sample_meta or {}).get("grounded_kie") or sample_meta or {})
    complexity = grounded.get("complexity_score")
    try:
        complexity = float(complexity)
    except Exception:
        return {"route": "default", "vision_tokens": int(default_tokens), "complexity_score": None}

    if not disable_fast_route and complexity < fast_threshold:
        return {"route": "fast", "vision_tokens": int(fast_tokens), "complexity_score": complexity}
    if complexity < short_threshold:
        return {"route": "short", "vision_tokens": int(short_tokens), "complexity_score": complexity}
    return {"route": "full", "vision_tokens": int(full_tokens), "complexity_score": complexity}


def _extract_braced_json(text: str) -> str:
    text = str(text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    left = text.find("{")
    right = text.rfind("}")
    if 0 <= left < right:
        return text[left : right + 1]
    return text


def schema_verify_and_repair_prediction(
    prediction: str,
    sample_meta: Optional[Dict[str, Any]] = None,
    *,
    drop_extra_fields: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    schema_fields = (((sample_meta or {}).get("grounded_kie") or sample_meta or {}).get("field_schema") or [])
    candidate = _extract_braced_json(prediction)
    pred_dict = safe_json_dict(candidate)
    info = {
        "valid_json_before": pred_dict is not None,
        "valid_json_after": False,
        "schema_field_count": len(schema_fields),
        "repaired": False,
    }
    if pred_dict is None:
        return prediction, info

    if schema_fields:
        repaired: Dict[str, Any] = {}
        for field in schema_fields:
            repaired[field] = pred_dict.get(field, "")
        if not drop_extra_fields:
            for key, value in pred_dict.items():
                if key not in repaired:
                    repaired[key] = value
        pred_dict = repaired
        info["repaired"] = True

    repaired_text = json.dumps(pred_dict, ensure_ascii=False)
    info["valid_json_after"] = True
    return repaired_text, info


def _ocr_value_match(
    value_text: str,
    ocr_texts: Iterable[str],
    *,
    fuzzy_threshold: float = 0.84,
) -> bool:
    normalized_value = normalize_text(value_text)
    if not normalized_value:
        return True
    for source in ocr_texts:
        if _text_similarity(value_text, source) >= fuzzy_threshold:
            return True
    return False


def compute_ocr_grounding_metrics(
    prediction: str,
    ground_truth: str,
    *,
    sample_meta: Optional[Dict[str, Any]] = None,
    cot_text: Optional[str] = None,
) -> Dict[str, Any]:
    pred_dict = safe_json_dict(prediction) or {}
    gt_dict = safe_json_dict(ground_truth) or {}
    grounded = ((sample_meta or {}).get("grounded_kie") or sample_meta or {})
    ocr_blocks = grounded.get("ocr_blocks") or []
    ocr_texts = [str(block.get("text", "")) for block in ocr_blocks if block.get("text")]
    if not ocr_texts and cot_text:
        ocr_texts = [line for line in str(cot_text).splitlines() if line.strip()]

    pred_values = [
        str(value)
        for value in pred_dict.values()
        if not isinstance(value, (dict, list)) and str(value).strip()
    ]
    gt_values = [
        str(value)
        for value in gt_dict.values()
        if not isinstance(value, (dict, list)) and str(value).strip()
    ]

    pred_matches = sum(1 for value in pred_values if _ocr_value_match(value, ocr_texts))
    gt_matches = sum(1 for value in gt_values if _ocr_value_match(value, ocr_texts))
    pred_total = len(pred_values)
    gt_total = len(gt_values)

    return {
        "predicted_value_count": pred_total,
        "ground_truth_value_count": gt_total,
        "faithful_prediction_count": pred_matches,
        "faithful_ground_truth_count": gt_matches,
        "ocr_faithfulness_rate": pred_matches / pred_total if pred_total else 0.0,
        "hallucination_rate": (pred_total - pred_matches) / pred_total if pred_total else 0.0,
        "evidence_recall": gt_matches / gt_total if gt_total else 0.0,
    }


def aggregate_ocr_grounding_metrics(
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    if not records:
        return {
            "ocr_faithfulness_rate": 0.0,
            "hallucination_rate": 0.0,
            "evidence_recall": 0.0,
            "predicted_value_count": 0,
            "ground_truth_value_count": 0,
        }

    pred_total = sum(int(record.get("predicted_value_count", 0)) for record in records)
    gt_total = sum(int(record.get("ground_truth_value_count", 0)) for record in records)
    pred_match_total = sum(int(record.get("faithful_prediction_count", 0)) for record in records)
    gt_match_total = sum(int(record.get("faithful_ground_truth_count", 0)) for record in records)

    return {
        "ocr_faithfulness_rate": pred_match_total / pred_total if pred_total else 0.0,
        "hallucination_rate": (pred_total - pred_match_total) / pred_total if pred_total else 0.0,
        "evidence_recall": gt_match_total / gt_total if gt_total else 0.0,
        "predicted_value_count": pred_total,
        "ground_truth_value_count": gt_total,
    }


def build_faithfulness_token_weights(
    tokenizer: Any,
    answer_text: str,
    sample_meta: Optional[Dict[str, Any]],
    *,
    boost: float = 1.0,
    max_tokens: Optional[int] = None,
    min_match_score: float = 0.0,
    min_ocr_confidence: float = 0.0,
    unique_match_only: bool = False,
    max_token_weight: Optional[float] = None,
) -> Optional[List[float]]:
    grounded = ((sample_meta or {}).get("grounded_kie") or sample_meta or {})
    grounded_fields = grounded.get("grounded_fields") or []
    if not grounded_fields:
        return None
    ocr_blocks = grounded.get("ocr_blocks") or []
    confidence_by_order = {
        int(block.get("reading_order", idx)): float(block.get("confidence", 0.0) or 0.0)
        for idx, block in enumerate(ocr_blocks)
    }

    try:
        tokenized = tokenizer(
            answer_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
    except Exception:
        return None

    offsets = tokenized.get("offset_mapping")
    if offsets is None:
        return None

    spans: List[Tuple[int, int, float]] = []
    answer_text_str = str(answer_text)
    max_extra = None
    if max_token_weight is not None:
        max_extra = max(0.0, float(max_token_weight) - 1.0)
    for item in grounded_fields:
        matches = list(item.get("matched_blocks") or [])
        if not matches:
            continue
        if unique_match_only and len(matches) != 1:
            continue

        best_match = max(matches, key=lambda match: float(match.get("score", 0.0) or 0.0))
        best_score = float(best_match.get("score", 0.0) or 0.0)
        best_confidence = confidence_by_order.get(
            int(best_match.get("reading_order", -1)),
            0.0,
        )
        if best_score < float(min_match_score):
            continue
        if best_confidence < float(min_ocr_confidence):
            continue

        value = str(item.get("value", "")).strip()
        if not value:
            continue
        extra_weight = float(boost) * best_score * best_confidence
        if max_extra is not None:
            extra_weight = min(extra_weight, max_extra)
        if extra_weight <= 0:
            continue
        start = 0
        while True:
            pos = answer_text_str.find(value, start)
            if pos < 0:
                break
            spans.append((pos, pos + len(value), extra_weight))
            start = pos + max(len(value), 1)

    if not spans:
        return None

    weights: List[float] = []
    for start, end in offsets:
        extra = 0.0
        for span_start, span_end, span_extra in spans:
            overlap = min(end, span_end) - max(start, span_start)
            if overlap > 0:
                extra = max(extra, span_extra)
        weights.append(1.0 + extra)

    if max_tokens is not None and max_tokens > 0:
        if len(weights) < max_tokens:
            weights.extend([1.0] * (max_tokens - len(weights)))
        weights = weights[:max_tokens]
    return weights if weights else None


def build_field_block_alignment_targets(
    answer_text: str,
    sample_meta: Optional[Dict[str, Any]],
    *,
    min_match_score: float = 0.0,
    min_ocr_confidence: float = 0.0,
    unique_match_only: bool = True,
    skip_ambiguous_spans: bool = True,
    max_examples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build high-confidence field-to-block weak labels for alignment training.

    Each returned item describes one answer-value span and the OCR block that is
    treated as its positive evidence. This is intentionally stricter than the
    generic grounded metadata because alignment loss is sensitive to noisy
    positives.
    """
    grounded = ((sample_meta or {}).get("grounded_kie") or sample_meta or {})
    grounded_fields = grounded.get("grounded_fields") or []
    if not grounded_fields:
        return []

    ocr_blocks = grounded.get("ocr_blocks") or []
    block_by_order = {
        int(block.get("reading_order", idx)): block
        for idx, block in enumerate(ocr_blocks)
    }

    answer_text_str = str(answer_text or "")
    if not answer_text_str:
        return []

    targets: List[Dict[str, Any]] = []
    for item in grounded_fields:
        matches = list(item.get("matched_blocks") or [])
        if not matches:
            continue
        if unique_match_only and len(matches) != 1:
            continue

        best_match = max(matches, key=lambda match: float(match.get("score", 0.0) or 0.0))
        best_score = float(best_match.get("score", 0.0) or 0.0)
        if best_score < float(min_match_score):
            continue

        reading_order = int(best_match.get("reading_order", -1))
        block = block_by_order.get(reading_order)
        if not block:
            continue
        block_confidence = float(block.get("confidence", 0.0) or 0.0)
        if block_confidence < float(min_ocr_confidence):
            continue

        value = str(item.get("value", "") or "").strip()
        if not value:
            continue

        occurrences: List[Tuple[int, int]] = []
        start = 0
        while True:
            pos = answer_text_str.find(value, start)
            if pos < 0:
                break
            occurrences.append((pos, pos + len(value)))
            start = pos + max(len(value), 1)

        if not occurrences:
            continue
        if skip_ambiguous_spans and len(occurrences) != 1:
            continue

        span_start, span_end = occurrences[0]
        targets.append(
            {
                "field": str(item.get("field", "")),
                "value": value,
                "span_start": int(span_start),
                "span_end": int(span_end),
                "positive_reading_order": reading_order,
                "positive_match_score": best_score,
                "positive_ocr_confidence": block_confidence,
            }
        )
        if max_examples is not None and max_examples > 0 and len(targets) >= int(max_examples):
            break

    return targets
