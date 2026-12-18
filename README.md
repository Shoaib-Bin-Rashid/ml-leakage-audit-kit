# ml-leakage-audit-kit

Zero-external-runtime-dependency Python toolkit for **ML evaluation integrity auditing**.

Built purely on the Python 3.11+ standard library (no NumPy, pandas, or PyTorch required), `mlaudit` catches five silent evaluation failures that invalidate tabular ML benchmarks:

1. **`dropna()` Selection Bias & Unparsed Bayes Floor** (`mlaudit.selection_bias`): quantifies per-class row loss, class-balance shift before vs. after dropping missing rows, and the exact theoretical false-positive floor imposed by indistinguishable unparsed rows.
2. **Metadata & Split Leakage** (`mlaudit.leakage`): flags identity, timestamp, capture-file, monotonic-ID, and near-unique discrete columns, and measures exact normalized feature-vector overlap between train and test splits.
3. **Predictor-Group K-Fold Splitting** (`mlaudit.splits`): builds deterministic group-(stratified) K-fold splits keyed by canonical predictor hashes so identical feature vectors never span train and validation folds, with empirical disjointness verification.
4. **Calibration & Collapse Auditing** (`mlaudit.calibration`): computes exact confusion matrix, precision, recall, F1, FPR, accuracy, Brier score, and Expected Calibration Error (ECE), while explicitly flagging silent zero-recall / single-class-collapse failures instead of hiding negative results.
5. **Reproducibility Ledger & Score Parity** (`mlaudit.manifest`): builds and verifies SHA-256 artifact manifests with tamper/drift detection and asserts strict local-vs-cloud floating-point score parity (`max_delta=1e-12`).

---

## Installation

```bash
pip install -e ".[dev]"
```

Requires **Python 3.11+**. Runtime dependencies: **none**.

---

## Quickstart

```python
from mlaudit import (
    assert_score_parity,
    audit_calibration_collapse,
    audit_dropna_selection_bias,
    audit_split_overlap,
    detect_metadata_leakage,
    estimate_unparsed_bayes_floor,
    predictor_group_kfold,
    verify_fold_disjointness,
)

# 1. Detect class-skewed dropna() selection bias
bias = audit_dropna_selection_bias(rows, required_cols=["f1", "f2"], label_col="label")
if bias.selection_bias_detected:
    print(bias.reasons)

# 2. Compute exact irreducible FPR floor on unparsed/dropped rows
floor = estimate_unparsed_bayes_floor(
    dropped_rows=unparsed_rows,
    label_col="label",
    positive_label=1,
    total_negatives=240,
)

# 3. Scan columns for metadata / cardinality leakage and train-test overlap
findings = detect_metadata_leakage(columns, rows)
overlap = audit_split_overlap(train_rows, test_rows, feature_cols=["f1", "f2"])

# 4. Build leak-free predictor-group K-fold splits and verify disjointness
folds = predictor_group_kfold(rows, feature_cols=["f1", "f2"], n_splits=5, seed=42, label_col="label")
disjoint = verify_fold_disjointness(rows, folds, feature_cols=["f1", "f2"])
assert disjoint.is_disjoint

# 5. Audit calibration and catch silent zero-recall collapse
collapse = audit_calibration_collapse(y_true, y_prob, threshold=0.5, min_recall=0.05)

# 6. Assert local vs. cloud floating-point parity
assert_score_parity(local_scores, cloud_scores, max_delta=1e-12)
```

---

## Run the Synthetic End-to-End Example

```bash
python3 examples/run_synthetic_audit.py
```

This generates 100% synthetic demonstration data in memory (`seed=2026`), runs all five integrity audits, writes [`samples/audit_report.md`](samples/audit_report.md) and [`samples/manifest.json`](samples/manifest.json), and verifies the SHA-256 manifest before exiting.

---

## Run Tests

```bash
pytest -v
```

---

## Package Structure

```text
src/mlaudit/
├── _normalize.py      # Canonical value normalization & SHA-256 predictor hashing
├── selection_bias.py  # audit_dropna_selection_bias, estimate_unparsed_bayes_floor
├── leakage.py         # detect_metadata_leakage, audit_split_overlap
├── splits.py          # predictor_group_kfold, verify_fold_disjointness
├── calibration.py     # evaluate_binary_metrics, audit_calibration_collapse
└── manifest.py        # build_artifact_manifest, verify_artifact_manifest, assert_score_parity
```

## License

MIT License. See [LICENSE](LICENSE).
