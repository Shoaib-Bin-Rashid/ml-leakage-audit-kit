"""End-to-end verification tests for examples/run_synthetic_audit.py and package exports."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import mlaudit

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_SCRIPT = REPO_ROOT / "examples" / "run_synthetic_audit.py"


def _load_example_module():
    spec = importlib.util.spec_from_file_location("run_synthetic_audit", EXAMPLE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_public_exports_complete() -> None:
    expected = {
        "audit_dropna_selection_bias",
        "estimate_unparsed_bayes_floor",
        "detect_metadata_leakage",
        "audit_split_overlap",
        "predictor_group_kfold",
        "verify_fold_disjointness",
        "evaluate_binary_metrics",
        "audit_calibration_collapse",
        "build_artifact_manifest",
        "verify_artifact_manifest",
        "assert_score_parity",
    }
    assert expected.issubset(set(mlaudit.__all__))


def test_synthetic_generator_is_deterministic_and_clean() -> None:
    mod = _load_example_module()
    rows_a = mod.generate_synthetic_dataset(seed=2026)
    rows_b = mod.generate_synthetic_dataset(seed=2026)
    assert rows_a == rows_b
    assert len(rows_a) == 360
    assert sum(r["label"] for r in rows_a) == 120


def test_end_to_end_synthetic_audit_generates_verified_artifacts(tmp_path: Path) -> None:
    mod = _load_example_module()
    report_path, manifest_path = mod.run_audit(output_dir=tmp_path)

    assert report_path.is_file()
    assert manifest_path.is_file()

    report_text = report_path.read_text(encoding="utf-8")
    assert "synthetic demonstration data" in report_text.lower()
    assert "Selection bias detected:** `True`" in report_text
    assert "Disjoint across all folds: `True`" in report_text
    assert "Collapsed:** `True`" in report_text
    assert "Local vs. cloud parity passed:** `True`" in report_text

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["artifact_count"] == 1
    assert manifest_data["artifacts"][0]["relative_path"] == "audit_report.md"

    verification = mlaudit.verify_artifact_manifest(manifest_path, base_dir=tmp_path)
    assert verification.verified is True


def test_end_to_end_audit_output_is_byte_deterministic(tmp_path: Path) -> None:
    mod = _load_example_module()
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    rep_a, man_a = mod.run_audit(output_dir=dir_a)
    rep_b, man_b = mod.run_audit(output_dir=dir_b)

    assert rep_a.read_bytes() == rep_b.read_bytes()
    assert man_a.read_bytes() == man_b.read_bytes()
