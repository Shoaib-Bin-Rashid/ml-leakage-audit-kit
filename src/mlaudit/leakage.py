"""Metadata leakage heuristics and train/test exact feature-vector overlap auditing."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mlaudit._normalize import canonicalize_value, is_missing, predictor_hash

_IDENTITY_EXACT = frozenset(
    {
        "id",
        "uid",
        "uuid",
        "guid",
        "ip",
        "src_ip",
        "dst_ip",
        "ip_address",
        "mac",
        "mac_address",
        "email",
        "host",
        "hostname",
        "session",
        "session_id",
        "flow_id",
        "record_id",
        "row_id",
        "sample_id",
        "user_id",
        "account_id",
        "device_id",
        "patient_id",
        "transaction_id",
        "event_id",
        "index",
        "idx",
    }
)
_IDENTITY_TOKENS = frozenset(
    {"uuid", "guid", "uid", "email", "hostname", "mac", "session", "account", "patient"}
)
_IDENTITY_SUFFIXES = ("_id", "_uid", "_uuid", "_guid", "_ip", "_mac")

_TIMESTAMP_EXACT = frozenset(
    {
        "ts",
        "time",
        "timestamp",
        "datetime",
        "date",
        "epoch",
        "unix_ts",
        "unix_time",
        "created_at",
        "updated_at",
        "ingested_at",
        "event_time",
        "start_time",
        "end_time",
        "capture_time",
    }
)
_TIMESTAMP_TOKENS = frozenset({"timestamp", "datetime", "epoch", "date"})
_TIMESTAMP_SUFFIXES = ("_at", "_ts", "_time", "_timestamp", "_date")

_CAPTURE_EXACT = frozenset(
    {
        "file",
        "filename",
        "file_name",
        "filepath",
        "file_path",
        "path",
        "pcap",
        "pcap_file",
        "capture",
        "capture_file",
        "source_file",
        "src_file",
        "batch",
        "batch_id",
        "split",
        "fold",
        "dataset",
        "origin",
        "collector",
        "ingest_batch",
        "label_source",
    }
)
_CAPTURE_TOKENS = frozenset(
    {"pcap", "capture", "filename", "filepath", "collector", "provenance"}
)
_CAPTURE_SUFFIXES = ("_file", "_path", "_pcap", "_batch", "_source")

_ISO_TIMESTAMP_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_FILE_EXT_RE = re.compile(
    r".+\.(?:pcap|pcapng|csv|tsv|json|jsonl|parquet|log|txt|gz|zip)$", re.IGNORECASE
)
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")


@dataclass(frozen=True)
class MetadataLeakageFinding:
    """A detected metadata or cardinality leakage risk on a feature column."""

    column: str
    category: str
    severity: str
    rationale: str
    unique_ratio: float | None = None


@dataclass(frozen=True)
class SplitOverlapReport:
    """Audit report for exact normalized predictor-vector overlap between train and test."""

    train_rows: int
    test_rows: int
    unique_train_vectors: int
    unique_test_vectors: int
    colliding_unique_vectors: int
    leaked_test_rows: int
    leak_ratio: float
    overlap_detected: bool
    sample_colliding_hashes: tuple[str, ...]


def _normalize_col_name(col: str) -> tuple[str, set[str]]:
    snake = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", col.strip()).lower()
    snake = re.sub(r"[^a-z0-9]+", "_", snake).strip("_")
    tokens = {tok for tok in snake.split("_") if tok}
    return snake, tokens


def _try_parse_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if re.fullmatch(r"[+-]?\d+", stripped):
            return int(stripped)
    return None


def _is_continuous_float(values: Sequence[Any]) -> bool:
    has_non_integer_float = False
    for val in values:
        if isinstance(val, bool):
            return False
        if isinstance(val, float):
            if not val.is_integer():
                has_non_integer_float = True
        elif isinstance(val, int):
            continue
        elif isinstance(val, str):
            try:
                parsed = float(val.strip())
            except ValueError:
                return False
            if not parsed.is_integer():
                has_non_integer_float = True
        else:
            return False
    return has_non_integer_float


def detect_metadata_leakage(
    columns: Sequence[str],
    sample_rows: Sequence[Mapping[str, Any]],
    *,
    uniqueness_threshold: float = 0.95,
    min_rows_for_cardinality: int = 20,
    min_rows_for_monotonic: int = 5,
) -> list[MetadataLeakageFinding]:
    """Flag identity, timestamp, capture-file, monotonic-ID, and near-unique leakage columns.

    Inspects both column naming patterns and observed values across *sample_rows*.
    """
    if not 0.0 < uniqueness_threshold <= 1.0:
        raise ValueError("uniqueness_threshold must be in (0.0, 1.0].")
    if min_rows_for_cardinality < 2:
        raise ValueError("min_rows_for_cardinality must be >= 2.")
    if min_rows_for_monotonic < 2:
        raise ValueError("min_rows_for_monotonic must be >= 2.")

    findings: list[MetadataLeakageFinding] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add(
        col: str,
        category: str,
        severity: str,
        rationale: str,
        unique_ratio: float | None = None,
    ) -> None:
        key = (col, category)
        if key not in seen_pairs:
            seen_pairs.add(key)
            findings.append(
                MetadataLeakageFinding(
                    column=col,
                    category=category,
                    severity=severity,
                    rationale=rationale,
                    unique_ratio=unique_ratio,
                )
            )

    for col in columns:
        snake, tokens = _normalize_col_name(col)
        non_missing = [
            row[col]
            for row in sample_rows
            if col in row and not is_missing(row[col])
        ]
        unique_ratio: float | None = None
        if non_missing:
            canonical_vals = {canonicalize_value(v) for v in non_missing}
            unique_ratio = len(canonical_vals) / len(non_missing)

        # 1. Name-based heuristics
        if (
            snake in _IDENTITY_EXACT
            or bool(tokens & _IDENTITY_TOKENS)
            or any(snake.endswith(sfx) for sfx in _IDENTITY_SUFFIXES)
        ):
            _add(
                col,
                "identity",
                "high",
                f"Column name '{col}' matches an entity/record identifier pattern.",
                unique_ratio,
            )

        if (
            snake in _TIMESTAMP_EXACT
            or bool(tokens & _TIMESTAMP_TOKENS)
            or any(snake.endswith(sfx) for sfx in _TIMESTAMP_SUFFIXES)
        ):
            _add(
                col,
                "timestamp",
                "high",
                f"Column name '{col}' matches a temporal/timestamp metadata pattern.",
                unique_ratio,
            )

        if (
            snake in _CAPTURE_EXACT
            or bool(tokens & _CAPTURE_TOKENS)
            or any(snake.endswith(sfx) for sfx in _CAPTURE_SUFFIXES)
        ):
            _add(
                col,
                "capture_artifact",
                "high",
                f"Column name '{col}' matches a capture-file, batch, or provenance pattern.",
                unique_ratio,
            )

        if not non_missing:
            continue

        # 2. Value-based heuristics
        str_values = [v.strip() for v in non_missing if isinstance(v, str)]
        if str_values:
            iso_hits = sum(1 for s in str_values if _ISO_TIMESTAMP_RE.match(s))
            if iso_hits / len(str_values) >= 0.8:
                _add(
                    col,
                    "timestamp",
                    "high",
                    f"Values in '{col}' follow ISO-8601 date/timestamp formatting "
                    f"({iso_hits}/{len(str_values)} sample rows).",
                    unique_ratio,
                )

            uuid_hits = sum(1 for s in str_values if _UUID_RE.match(s))
            if uuid_hits / len(str_values) >= 0.8:
                _add(
                    col,
                    "identity",
                    "high",
                    f"Values in '{col}' match UUID identifiers "
                    f"({uuid_hits}/{len(str_values)} sample rows).",
                    unique_ratio,
                )

            file_hits = sum(1 for s in str_values if _FILE_EXT_RE.match(s))
            if file_hits / len(str_values) >= 0.8:
                _add(
                    col,
                    "capture_artifact",
                    "high",
                    f"Values in '{col}' look like capture/source filenames "
                    f"({file_hits}/{len(str_values)} sample rows).",
                    unique_ratio,
                )

        # 3. Monotonic integer sequence & Unix epoch detection
        parsed_ints = [_try_parse_int(v) for v in non_missing]
        if all(v is not None for v in parsed_ints) and len(parsed_ints) >= min_rows_for_monotonic:
            int_seq = [v for v in parsed_ints if v is not None]
            strictly_inc = all(int_seq[i] < int_seq[i + 1] for i in range(len(int_seq) - 1))
            strictly_dec = all(int_seq[i] > int_seq[i + 1] for i in range(len(int_seq) - 1))
            if strictly_inc or strictly_dec:
                direction = "increasing" if strictly_inc else "decreasing"
                _add(
                    col,
                    "monotonic_id",
                    "high",
                    f"Column '{col}' is a strictly {direction} integer sequence across "
                    f"{len(int_seq)} rows (likely row index, sequence ID, or epoch clock).",
                    unique_ratio,
                )
            epoch_hits = sum(1 for v in int_seq if 1_000_000_000 <= v <= 2_500_000_000)
            if epoch_hits / len(int_seq) >= 0.8:
                _add(
                    col,
                    "timestamp",
                    "high",
                    f"Values in '{col}' fall in Unix epoch-second range "
                    f"({epoch_hits}/{len(int_seq)} sample rows).",
                    unique_ratio,
                )

        # 4. Near-unique discrete cardinality detection (excludes genuine continuous floats)
        if (
            unique_ratio is not None
            and len(non_missing) >= min_rows_for_cardinality
            and unique_ratio >= uniqueness_threshold
            and not _is_continuous_float(non_missing)
        ):
            _add(
                col,
                "near_unique_cardinality",
                "medium",
                f"Discrete column '{col}' has {unique_ratio:.1%} unique values across "
                f"{len(non_missing)} rows (threshold {uniqueness_threshold:.1%}), "
                "risking memorization of entity keys.",
                unique_ratio,
            )

    return findings


def audit_split_overlap(
    train_rows: Sequence[Mapping[str, Any]],
    test_rows: Sequence[Mapping[str, Any]],
    feature_cols: Sequence[str],
    *,
    float_precision: int = 8,
    max_sample_hashes: int = 10,
) -> SplitOverlapReport:
    """Detect exact normalized feature-vector overlap between train and test splits."""
    if not feature_cols:
        raise ValueError("feature_cols must contain at least one column name.")
    if max_sample_hashes < 0:
        raise ValueError("max_sample_hashes must be non-negative.")

    train_hashes = {
        predictor_hash(row, feature_cols, float_precision=float_precision)
        for row in train_rows
    }
    test_row_hashes = [
        predictor_hash(row, feature_cols, float_precision=float_precision)
        for row in test_rows
    ]
    unique_test_hashes = set(test_row_hashes)

    colliding_hashes = sorted(train_hashes & unique_test_hashes)
    colliding_set = set(colliding_hashes)

    leaked_test_rows = sum(1 for digest in test_row_hashes if digest in colliding_set)
    leak_ratio = leaked_test_rows / len(test_rows) if test_rows else 0.0

    return SplitOverlapReport(
        train_rows=len(train_rows),
        test_rows=len(test_rows),
        unique_train_vectors=len(train_hashes),
        unique_test_vectors=len(unique_test_hashes),
        colliding_unique_vectors=len(colliding_hashes),
        leaked_test_rows=leaked_test_rows,
        leak_ratio=leak_ratio,
        overlap_detected=leaked_test_rows > 0,
        sample_colliding_hashes=tuple(colliding_hashes[:max_sample_hashes]),
    )
