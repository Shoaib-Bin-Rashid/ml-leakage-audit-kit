"""Deterministic value normalization and predictor-vector hashing utilities."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

_MISSING_STRING_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})


def is_missing(value: Any) -> bool:
    """Return True if *value* represents a missing, empty, or non-finite entry."""
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return math.isnan(value) or math.isinf(value)
    if isinstance(value, str):
        return value.strip().lower() in _MISSING_STRING_TOKENS
    return False


def canonicalize_value(value: Any, float_precision: int = 8) -> str:
    """Convert *value* into a deterministic canonical string for hashing and comparison."""
    if is_missing(value):
        return "<MISSING>"
    if isinstance(value, bool):
        return "bool:true" if value else "bool:false"
    if isinstance(value, int):
        return f"num:{float(value):.{float_precision}f}"
    if isinstance(value, float):
        rounded = round(value, float_precision)
        if rounded == 0.0:
            rounded = 0.0
        return f"num:{rounded:.{float_precision}f}"
    if isinstance(value, str):
        return f"str:{value.strip()}"
    return f"json:{json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)}"


def predictor_hash(
    row: Mapping[str, Any],
    feature_cols: Sequence[str],
    float_precision: int = 8,
) -> str:
    """Compute a deterministic SHA-256 digest of a row's normalized predictor vector."""
    if not feature_cols:
        raise ValueError("feature_cols must contain at least one column name.")
    payload = [
        [col, canonicalize_value(row.get(col), float_precision=float_precision)]
        for col in feature_cols
    ]
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
