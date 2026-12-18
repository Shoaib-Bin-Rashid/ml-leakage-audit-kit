"""Tests for mlaudit.manifest."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from mlaudit.manifest import (
    assert_score_parity,
    build_artifact_manifest,
    verify_artifact_manifest,
)


def test_build_and_verify_artifact_manifest_clean(tmp_path: Path) -> None:
    f1 = tmp_path / "metrics.json"
    sub = tmp_path / "nested"
    sub.mkdir()
    f2 = sub / "report.md"
    f1.write_text('{"f1": 0.91}\n', encoding="utf-8")
    f2.write_text("# Audit\n", encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    manifest = build_artifact_manifest(
        paths=[f2, f1],
        base_dir=tmp_path,
        output_path=manifest_path,
        metadata={"run": "unit-test"},
    )
    assert manifest["artifact_count"] == 2
    # Sorted deterministically by relative_path
    assert [a["relative_path"] for a in manifest["artifacts"]] == [
        "metrics.json",
        "nested/report.md",
    ]
    assert manifest_path.is_file()

    report = verify_artifact_manifest(manifest_path, base_dir=tmp_path)
    assert report.verified is True
    assert report.checked_count == 2
    assert report.missing_files == ()
    assert report.mismatched_files == ()
    assert report.unexpected_errors == ()


def test_verify_artifact_manifest_detects_tamper_drift(tmp_path: Path) -> None:
    artifact = tmp_path / "scores.txt"
    artifact.write_text("0.8500\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    build_artifact_manifest([artifact], base_dir=tmp_path, output_path=manifest_path)

    # Tamper with content (same byte length, different digest!)
    artifact.write_text("0.9900\n", encoding="utf-8")
    report = verify_artifact_manifest(manifest_path, base_dir=tmp_path)
    assert report.verified is False
    assert report.mismatched_files == ("scores.txt",)
    assert report.missing_files == ()


def test_verify_artifact_manifest_detects_missing_file(tmp_path: Path) -> None:
    artifact = tmp_path / "model_card.md"
    artifact.write_text("v1\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    build_artifact_manifest([artifact], base_dir=tmp_path, output_path=manifest_path)

    artifact.unlink()
    report = verify_artifact_manifest(manifest_path, base_dir=tmp_path)
    assert report.verified is False
    assert report.missing_files == ("model_card.md",)


def test_build_artifact_manifest_rejects_path_outside_base_dir(tmp_path: Path) -> None:
    inside = tmp_path / "inside"
    inside.mkdir()
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("outside", encoding="utf-8")

    with pytest.raises(ValueError, match="resolves outside base_dir"):
        build_artifact_manifest([outside_file], base_dir=inside)


def test_verify_artifact_manifest_rejects_traversal_entry(tmp_path: Path) -> None:
    base = tmp_path / "workspace"
    base.mkdir()
    manifest_path = base / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "artifact_count": 1,
                "artifacts": [
                    {"relative_path": "../escape.txt", "sha256": "0" * 64, "size_bytes": 1}
                ],
            }
        ),
        encoding="utf-8",
    )
    report = verify_artifact_manifest(manifest_path, base_dir=base)
    assert report.verified is False
    assert len(report.unexpected_errors) == 1


def test_build_artifact_manifest_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_artifact_manifest([tmp_path / "nonexistent.txt"], base_dir=tmp_path)


def test_assert_score_parity_mapping_passes_within_tolerance() -> None:
    local = {"f1": 0.8765432109876, "ece": 0.0123456789012}
    cloud = {"f1": 0.8765432109879, "ece": 0.0123456789010}
    report = assert_score_parity(local, cloud, max_delta=1e-12)
    assert report.passed is True
    assert report.compared_count == 2
    assert report.max_observed_delta <= 1e-12
    assert report.failing_keys == ()


def test_assert_score_parity_mapping_fails_on_drift() -> None:
    local = {"precision": 0.91, "recall": 0.80}
    cloud = {"precision": 0.91, "recall": 0.80 + 1e-9}
    with pytest.raises(AssertionError, match="recall"):
        assert_score_parity(local, cloud, max_delta=1e-12)


def test_assert_score_parity_sequence_passes_and_fails() -> None:
    report = assert_score_parity([0.1, 0.2, 0.3], [0.1, 0.2 + 1e-14, 0.3], max_delta=1e-12)
    assert report.passed is True
    assert report.compared_count == 3
    assert math.isclose(report.max_observed_delta, 1e-14, rel_tol=0.1)

    with pytest.raises(AssertionError, match="\\[1\\]"):
        assert_score_parity([0.1, 0.2], [0.1, 0.2001], max_delta=1e-12)


def test_assert_score_parity_rejects_nan_and_inf() -> None:
    with pytest.raises(AssertionError, match="non-finite"):
        assert_score_parity({"f1": float("nan")}, {"f1": 0.5}, max_delta=1e-12)
    with pytest.raises(AssertionError, match="non-finite"):
        assert_score_parity([float("inf")], [float("inf")], max_delta=1e-12)


def test_assert_score_parity_mismatched_keys_lengths_or_types_raise() -> None:
    with pytest.raises(ValueError, match="key mismatch"):
        assert_score_parity({"a": 1.0}, {"b": 1.0})
    with pytest.raises(ValueError, match="length mismatch"):
        assert_score_parity([0.1, 0.2], [0.1])
    with pytest.raises(TypeError, match="both be mappings"):
        assert_score_parity({"a": 1.0}, [1.0])
