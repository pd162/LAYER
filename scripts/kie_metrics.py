#!/usr/bin/env python3
# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
"""KIE metrics: JSON parse rate, field-level precision/recall/F1, field exact match, and strict record accuracy.

Predictions and annotations are key-value JSON strings and may contain nested lists, such as line items.
Scalar fields participate in field matching; nested structures are flattened into "parent.child" paths.
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, Optional, Tuple


def parse_json_safe(s: str) -> Optional[dict]:
    """Parse model output as a dictionary when possible; return None on failure."""
    if s is None:
        return None
    if isinstance(s, dict):
        return s
    s = s.strip()
    # Remove an optional ```json ... ``` wrapper.
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        # Fallback: retry the substring from the first { to the last }.
        l, r = s.find("{"), s.rfind("}")
        if 0 <= l < r:
            try:
                obj = json.loads(s[l:r + 1])
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
        return None


def _flatten(d: Any, prefix: str = "") -> Dict[str, str]:
    """Flatten nested dictionaries/lists into {flattened_key: string_value}."""
    out: Dict[str, str] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                out.update(_flatten(v, key))
            else:
                out[key] = "" if v is None else str(v)
    elif isinstance(d, list):
        for i, v in enumerate(d):
            key = f"{prefix}[{i}]"
            if isinstance(v, (dict, list)):
                out.update(_flatten(v, key))
            else:
                out[key] = "" if v is None else str(v)
    return out


def normalize_value(v: str) -> str:
    """Apply conservative NFKC normalization and remove leading, trailing, and internal whitespace."""
    if v is None:
        return ""
    v = unicodedata.normalize("NFKC", str(v))
    v = v.replace("\u3000", " ")  # Ideographic space.
    v = re.sub(r"\s+", "", v)      # Remove whitespace, which is usually insignificant in KIE values.
    return v.strip()


def field_metrics(pred: dict, gt: dict, strict: bool = True) -> Dict[str, Any]:
    """Compute field-level counts for one sample.

    TP: the key occurs in both ground truth and prediction, with equal normalized values.
    FP: a predicted field does not match (missing ground-truth key or unequal value).
    FN: a ground-truth field is not matched by the prediction.
    """
    pf = _flatten(pred) if pred else {}
    gf = _flatten(gt) if gt else {}

    tp, fp, fn = 0, 0, 0
    field_exact = 0  # Count field exact matches only for ground-truth keys.
    for k, gv in gf.items():
        pv = pf.get(k)
        gv_n = normalize_value(gv) if strict else normalize_value(gv)
        if pv is not None and normalize_value(pv) == gv_n:
            tp += 1
            field_exact += 1
        else:
            fn += 1
    for k, pv in pf.items():
        if k not in gf:
            fp += 1
        else:
            if normalize_value(pv) != normalize_value(gf[k]):
                fp += 1
    n_gt = len(gf)
    record_strict = (field_exact == n_gt) and (len(pf) == n_gt) and n_gt > 0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "n_gt_fields": n_gt,
        "field_exact": field_exact,
        "record_strict": bool(record_strict),
    }


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def aggregate(pred_strs, gt_strs, strict: bool = True) -> Dict[str, Any]:
    """Aggregate dataset metrics from prediction and ground-truth string lists."""
    n = len(gt_strs)
    parse_ok = 0
    sum_tp = sum_fp = sum_fn = 0
    sum_field_exact = 0
    sum_gt_fields = 0
    macro_f1_sum = 0.0
    record_strict_ok = 0
    macro_count = 0

    for pred_s, gt_s in zip(pred_strs, gt_strs):
        gt = parse_json_safe(gt_s)
        pred = parse_json_safe(pred_s)
        if pred is not None:
            parse_ok += 1
        m = field_metrics(pred or {}, gt or {}, strict=strict)
        sum_tp += m["tp"]; sum_fp += m["fp"]; sum_fn += m["fn"]
        sum_field_exact += m["field_exact"]
        sum_gt_fields += m["n_gt_fields"]
        if m["record_strict"]:
            record_strict_ok += 1
        _, _, f1 = prf(m["tp"], m["fp"], m["fn"])
        macro_f1_sum += f1
        macro_count += 1

    micro_p, micro_r, micro_f1 = prf(sum_tp, sum_fp, sum_fn)
    return {
        "num_samples": n,
        "json_parse_rate": parse_ok / n if n else 0.0,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1_sum / macro_count if macro_count else 0.0,
        "field_exact_match": sum_field_exact / sum_gt_fields if sum_gt_fields else 0.0,
        "record_strict_accuracy": record_strict_ok / n if n else 0.0,
    }


if __name__ == "__main__":
    # Simple self-check.
    gt = '{"a": "1", "b": "¥84.88", "items": [{"x": "1"}]}'
    pred = '{"a": "1", "b": "¥ 84.88", "items": [{"x": "2"}]}'
    print(aggregate([pred], [gt]))
