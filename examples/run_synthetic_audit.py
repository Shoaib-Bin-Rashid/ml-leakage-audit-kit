"""End-to-end synthetic ML evaluation integrity audit demonstration.

Generates a 100% synthetic, deterministic tabular dataset in memory (no private or
external data), runs all five mlaudit integrity checks, and writes:
  - samples/audit_report.md
  - samples/manifest.json
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mlaudit import (  # noqa: E402
    assert_score_parity,
    audit_calibration_collapse,
    audit_dropna_selection_bias,
    audit_split_overlap,
    build_artifact_manifest,
    detect_metadata_leakage,
    estimate_unparsed_bayes_floor,
    evaluate_binary_metrics,
    predictor_group_kfold,
    verify_artifact_manifest,
    verify_fold_disjointness,
)


def generate_synthetic_dataset(seed: int = 2026) -> list[dict[str, Any]]:
    """Create a deterministic synthetic binary-classification table with planted pitfalls.

    Planted failure modes (strictly synthetic demonstration data):
      1. Metadata leakage columns: record_id (monotonic), ingest_timestamp (ISO-8601),
         and capture_file (source artifact name).
      2. Class-skewed missingness: 18% of positive rows and 4% of negative rows have
         unparsed/missing feature_alpha so naive dropna() introduces silent selection bias.
      3. Duplicate normalized feature vectors so a naive random split leaks exact
         predictor profiles from train into test.
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    # Construct 120 reusable synthetic predictor profiles (with duplicates across 360 rows).
    positive_profiles = [
        (round(rng.uniform(0.55, 0.98), 4), round(rng.uniform(10.0, 28.0), 3), rng.randint(4, 12))
        for _ in range(40)
    ]
    negative_profiles = [
        (round(rng.uniform(0.02, 0.50), 4), round(rng.uniform(1.0, 12.0), 3), rng.randint(0, 5))
        for _ in range(80)
    ]

    for idx in range(360):
        is_positive = idx % 3 == 0  # 120 positives, 240 negatives
        if is_positive:
            alpha, beta, gamma = positive_profiles[idx % len(positive_profiles)]
            # 18% unparsed positive rows (22 rows)
            missing_alpha = (idx // 3) < 22
            capture_file = f"synthetic_pos_batch_{idx % 4}.csv"
        else:
            alpha, beta, gamma = negative_profiles[idx % len(negative_profiles)]
            # 4.2% unparsed negative rows (10 rows)
            missing_alpha = (idx % 24) == 1
            capture_file = f"synthetic_neg_batch_{idx % 4}.csv"

        rows.append(
            {
                "record_id": 10000 + idx,
                "ingest_timestamp": f"2026-01-{(idx % 28) + 1:02d}T{(idx % 24):02d}:15:00Z",
                "capture_file": capture_file,
                "feature_alpha": None if missing_alpha else alpha,
                "feature_beta": beta,
                "feature_gamma": gamma,
                "label": 1 if is_positive else 0,
            }
        )
    return rows


def run_audit(output_dir: Path | None = None) -> tuple[Path, Path]:
    """Execute the full synthetic audit workflow and return report and manifest paths."""
    samples_dir = output_dir or (REPO_ROOT / "samples")
    samples_dir.mkdir(parents=True, exist_ok=True)

    rows = generate_synthetic_dataset(seed=2026)
    all_feature_cols = [
        "record_id",
        "ingest_timestamp",
        "capture_file",
        "feature_alpha",
        "feature_beta",
        "feature_gamma",
    ]
    clean_feature_cols = ["feature_alpha", "feature_beta", "feature_gamma"]

    # 1. Selection-bias audit on dropna()
    dropna_report = audit_dropna_selection_bias(
        rows=rows,
        required_cols=clean_feature_cols,
        label_col="label",
    )
    dropped_rows = [r for r in rows if r["feature_alpha"] is None]
    total_negatives = sum(1 for r in rows if r["label"] == 0)
    bayes_report = estimate_unparsed_bayes_floor(
        dropped_rows=dropped_rows,
        label_col="label",
        positive_label=1,
        total_negatives=total_negatives,
    )

    # 2. Metadata leakage scan
    metadata_findings = detect_metadata_leakage(all_feature_cols, rows)

    # 3. Naive split overlap vs. remediated predictor-group K-fold
    retained_rows = [r for r in rows if r["feature_alpha"] is not None]
    naive_rng = random.Random(7)
    shuffled = list(retained_rows)
    naive_rng.shuffle(shuffled)
    cutoff = int(len(shuffled) * 0.8)
    naive_overlap = audit_split_overlap(
        train_rows=shuffled[:cutoff],
        test_rows=shuffled[cutoff:],
        feature_cols=clean_feature_cols,
    )

    group_folds = predictor_group_kfold(
        rows=retained_rows,
        feature_cols=clean_feature_cols,
        n_splits=5,
        seed=42,
        label_col="label",
    )
    disjoint_report = verify_fold_disjointness(
        rows=retained_rows,
        folds=group_folds,
        feature_cols=clean_feature_cols,
    )

    # 4. Calibration collapse audit: collapsed baseline vs. well-calibrated synthetic scores
    y_true = [int(r["label"]) for r in retained_rows]
    collapsed_probs = [0.08] * len(y_true)
    collapsed_audit = audit_calibration_collapse(
        y_true=y_true,
        y_prob=collapsed_probs,
        threshold=0.5,
        min_recall=0.05,
    )

    calibrated_probs = [
        min(0.95, max(0.05, float(r["feature_alpha"])))
        for r in retained_rows
    ]
    calibrated_metrics = evaluate_binary_metrics(
        y_true=y_true,
        y_prob=calibrated_probs,
        threshold=0.5,
    )
    calibrated_audit = audit_calibration_collapse(
        y_true=y_true,
        y_prob=calibrated_probs,
        threshold=0.5,
        min_recall=0.05,
    )

    # 5. Local vs. cloud score parity assertion
    local_scores = {
        "precision": calibrated_metrics.precision,
        "recall": calibrated_metrics.recall,
        "f1": calibrated_metrics.f1,
        "fpr": calibrated_metrics.fpr,
        "brier_score": calibrated_metrics.brier_score,
        "ece": calibrated_metrics.ece,
    }
    cloud_scores = {k: v + 1e-14 for k, v in local_scores.items()}
    parity_report = assert_score_parity(local_scores, cloud_scores, max_delta=1e-12)

    # Write markdown report
    report_path = samples_dir / "audit_report.md"
    manifest_path = samples_dir / "manifest.json"

    finding_lines = "\n".join(
        f"- `{f.column}` [{f.severity}/{f.category}]: {f.rationale}"
        for f in metadata_findings
    )
    dropna_reasons = "\n".join(f"- {reason}" for reason in dropna_report.reasons)
    collapsed_reasons = "\n".join(f"- {reason}" for reason in collapsed_audit.reasons)

    report_md = f"""# Synthetic ML Evaluation Integrity Audit Report

> **Notice:** Generated exclusively from deterministic, in-memory **synthetic demonstration data** (`seed=2026`). Contains zero private, clinical, or production records.

## 1. `dropna()` Selection-Bias Audit
- **Total rows:** {dropna_report.total_rows}
- **Retained rows:** {dropna_report.retained_rows}
- **Dropped rows:** {dropna_report.dropped_rows} ({dropna_report.drop_rate:.2%})
- **Per-class drop rate:** class `0` = {dropna_report.per_class_drop_rate["0"]:.2%}, class `1` = {dropna_report.per_class_drop_rate["1"]:.2%}
- **Class balance (before -> after):**
  - class `0`: {dropna_report.class_balance_before["0"]:.2%} -> {dropna_report.class_balance_after["0"]:.2%} ({dropna_report.class_balance_shift["0"]:+.2%})
  - class `1`: {dropna_report.class_balance_before["1"]:.2%} -> {dropna_report.class_balance_after["1"]:.2%} ({dropna_report.class_balance_shift["1"]:+.2%})
- **Selection bias detected:** `{dropna_report.selection_bias_detected}`
{dropna_reasons}

### Unparsed-Row Bayes Floor
- **Dropped positives / negatives:** {bayes_report.dropped_positives} / {bayes_report.dropped_negatives} (out of {bayes_report.total_negatives} total negatives)
- **Indistinguishable collision:** `{bayes_report.indistinguishable_collision}`
- **Bayes-optimal error rate on unparsed bucket:** {bayes_report.bayes_optimal_error_rate:.2%} (`{bayes_report.bayes_optimal_action}`)
- **Irreducible FPR at full positive recovery:** {bayes_report.irreducible_fpr_at_full_recovery:.2%}
- **Summary:** {bayes_report.summary}

## 2. Metadata & Cardinality Leakage Scan
Detected **{len(metadata_findings)}** leakage findings across {len(all_feature_cols)} candidate columns:
{finding_lines}

## 3. Split Overlap Audit & Predictor-Group K-Fold Remediation
- **Naive 80/20 random split overlap:**
  - Train rows: {naive_overlap.train_rows}, Test rows: {naive_overlap.test_rows}
  - Leaked test rows: **{naive_overlap.leaked_test_rows}** ({naive_overlap.leak_ratio:.2%})
  - Colliding unique predictor vectors: {naive_overlap.colliding_unique_vectors}
- **Remediated 5-fold `predictor_group_kfold` verification:**
  - Folds checked: {disjoint_report.n_folds}
  - Disjoint across all folds: `{disjoint_report.is_disjoint}`
  - Total predictor-hash violations: {disjoint_report.total_violations}

## 4. Calibration & Collapse Audit
### A. Collapsed Baseline (Transparently Preserved Negative Result)
- **Collapsed:** `{collapsed_audit.collapsed}` (`{collapsed_audit.collapse_mode}`)
- **Accuracy:** {collapsed_audit.metrics.accuracy:.4f} | **Precision:** {collapsed_audit.metrics.precision:.4f} | **Recall:** {collapsed_audit.metrics.recall:.4f} | **F1:** {collapsed_audit.metrics.f1:.4f} | **Brier:** {collapsed_audit.metrics.brier_score:.4f} | **ECE:** {collapsed_audit.metrics.ece:.4f}
{collapsed_reasons}

### B. Calibrated Synthetic Scorer
- **Collapsed:** `{calibrated_audit.collapsed}` (`{calibrated_audit.collapse_mode}`)
- **Accuracy:** {calibrated_metrics.accuracy:.4f} | **Precision:** {calibrated_metrics.precision:.4f} | **Recall:** {calibrated_metrics.recall:.4f} | **F1:** {calibrated_metrics.f1:.4f} | **FPR:** {calibrated_metrics.fpr:.4f} | **Brier:** {calibrated_metrics.brier_score:.4f} | **ECE:** {calibrated_metrics.ece:.4f}

## 5. Reproducibility Parity Check
- **Local vs. cloud parity passed:** `{parity_report.passed}` ({parity_report.compared_count} metrics, max observed delta = `{parity_report.max_observed_delta:.2e}` <= `{parity_report.max_allowed_delta:.2e}`)
"""
    report_path.write_text(report_md, encoding="utf-8")

    # Build and immediately verify the SHA-256 artifact manifest
    build_artifact_manifest(
        paths=[report_path],
        base_dir=samples_dir,
        output_path=manifest_path,
        metadata={
            "dataset": "synthetic_demo_seed_2026",
            "generator": "examples/run_synthetic_audit.py",
        },
    )
    verification = verify_artifact_manifest(manifest_path, base_dir=samples_dir)
    if not verification.verified:
        raise RuntimeError(f"Generated manifest failed verification: {verification}")

    return report_path, manifest_path


if __name__ == "__main__":
    report, manifest = run_audit()
    print(f"Wrote synthetic audit report: {report}")
    print(f"Wrote verified SHA-256 manifest: {manifest}")
