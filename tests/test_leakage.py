"""Tests for mlaudit.leakage."""

from __future__ import annotations

import math

import pytest

from mlaudit.leakage import audit_split_overlap, detect_metadata_leakage


def test_detect_metadata_leakage_flags_name_patterns() -> None:
    cols = ["user_id", "created_at", "capture_file", "packet_length", "entropy"]
    rows = [
        {
            "user_id": f"u_{i}",
            "created_at": f"2026-01-01T00:00:{i:02d}Z",
            "capture_file": f"run_{i % 2}.pcap",
            "packet_length": 64.0 + (i % 5) * 1.25,
            "entropy": 0.1 + (i % 7) * 0.11,
        }
        for i in range(25)
    ]
    findings = detect_metadata_leakage(cols, rows)
    by_col = {(f.column, f.category) for f in findings}
    assert ("user_id", "identity") in by_col
    assert ("created_at", "timestamp") in by_col
    assert ("capture_file", "capture_artifact") in by_col
    assert all(f.column not in {"packet_length", "entropy"} for f in findings)


def test_detect_metadata_leakage_catches_unnamed_monotonic_sequence() -> None:
    rows = [{"opaque_col": 100 + i * 3, "clean": i % 3} for i in range(15)]
    findings = detect_metadata_leakage(["opaque_col", "clean"], rows)
    assert any(f.column == "opaque_col" and f.category == "monotonic_id" for f in findings)
    assert all(f.column != "clean" for f in findings)


def test_detect_metadata_leakage_catches_decreasing_monotonic_sequence() -> None:
    rows = [{"f_seq": 500 - i} for i in range(10)]
    findings = detect_metadata_leakage(["f_seq"], rows)
    assert any(f.column == "f_seq" and f.category == "monotonic_id" for f in findings)


def test_detect_metadata_leakage_catches_uuid_and_iso_and_epoch_values() -> None:
    rows = [
        {
            "col_a": f"123e4567-e89b-12d3-a456-4266141740{i:02d}",
            "col_b": f"2026-03-{(i % 28) + 1:02d}T12:00:00Z",
            "col_c": 1_700_000_000 + (i % 4) * 60,
            "col_d": f"trace_{i % 3}.pcapng",
        }
        for i in range(12)
    ]
    findings = detect_metadata_leakage(["col_a", "col_b", "col_c", "col_d"], rows)
    pairs = {(f.column, f.category) for f in findings}
    assert ("col_a", "identity") in pairs
    assert ("col_b", "timestamp") in pairs
    assert ("col_c", "timestamp") in pairs
    assert ("col_d", "capture_artifact") in pairs


def test_detect_metadata_leakage_near_unique_discrete_vs_continuous_float() -> None:
    rows = [
        {
            "token_code": f"tok_{i}",
            "continuous_signal": 0.012345 * (i + 1),
        }
        for i in range(30)
    ]
    findings = detect_metadata_leakage(["token_code", "continuous_signal"], rows)
    assert any(
        f.column == "token_code" and f.category == "near_unique_cardinality"
        for f in findings
    )
    # Continuous floating-point measurements should NOT trigger discrete cardinality alert
    assert all(f.column != "continuous_signal" for f in findings)


def test_detect_metadata_leakage_camel_case_column_names() -> None:
    rows = [{"sessionId": f"s{i}", "ingestTimestamp": "2026-01-01"} for i in range(5)]
    findings = detect_metadata_leakage(["sessionId", "ingestTimestamp"], rows)
    pairs = {(f.column, f.category) for f in findings}
    assert ("sessionId", "identity") in pairs
    assert ("ingestTimestamp", "timestamp") in pairs


def test_detect_metadata_leakage_invalid_threshold_raises() -> None:
    with pytest.raises(ValueError, match="uniqueness_threshold"):
        detect_metadata_leakage(["a"], [{"a": 1}], uniqueness_threshold=0.0)


def test_audit_split_overlap_zero_leakage() -> None:
    train = [{"x": 1.0, "y": "a"}, {"x": 2.0, "y": "b"}]
    test = [{"x": 3.0, "y": "a"}, {"x": 4.0, "y": "b"}]
    report = audit_split_overlap(train, test, feature_cols=["x", "y"])
    assert report.overlap_detected is False
    assert report.leaked_test_rows == 0
    assert report.colliding_unique_vectors == 0
    assert report.leak_ratio == 0.0
    assert report.sample_colliding_hashes == ()


def test_audit_split_overlap_detects_normalized_duplicates() -> None:
    # 1 and 1.0 and -0.0/0.0 and trimmed strings normalize identically
    train = [
        {"x": 1, "tag": "alpha"},
        {"x": 0.0, "tag": "beta"},
        {"x": 5.0, "tag": "gamma"},
    ]
    test = [
        {"x": 1.0, "tag": " alpha "},
        {"x": -0.0, "tag": "beta"},
        {"x": 1.0, "tag": "alpha"},
        {"x": 9.0, "tag": "delta"},
    ]
    report = audit_split_overlap(train, test, feature_cols=["x", "tag"])
    assert report.overlap_detected is True
    assert report.train_rows == 3
    assert report.test_rows == 4
    assert report.colliding_unique_vectors == 2
    assert report.leaked_test_rows == 3
    assert math.isclose(report.leak_ratio, 0.75)
    assert len(report.sample_colliding_hashes) == 2


def test_audit_split_overlap_empty_test_set() -> None:
    report = audit_split_overlap([{"x": 1}], [], feature_cols=["x"])
    assert report.overlap_detected is False
    assert report.leak_ratio == 0.0
    assert report.test_rows == 0


def test_audit_split_overlap_requires_feature_cols() -> None:
    with pytest.raises(ValueError, match="feature_cols"):
        audit_split_overlap([{"x": 1}], [{"x": 1}], feature_cols=[])
