# Synthetic ML Evaluation Integrity Audit Report

> **Notice:** Generated exclusively from deterministic, in-memory **synthetic demonstration data** (`seed=2026`). Contains zero private, clinical, or production records.

## 1. `dropna()` Selection-Bias Audit
- **Total rows:** 360
- **Retained rows:** 323
- **Dropped rows:** 37 (10.28%)
- **Per-class drop rate:** class `0` = 6.25%, class `1` = 18.33%
- **Class balance (before -> after):**
  - class `0`: 66.67% -> 69.66% (+2.99%)
  - class `1`: 33.33% -> 30.34% (-2.99%)
- **Selection bias detected:** `True`
- Class '0' drop rate 6.25% exceeds threshold 5.00%.
- Class '0' proportion shifted by +2.99% (exceeds +/-2.00%).
- Class '1' drop rate 18.33% exceeds threshold 5.00%.
- Class '1' proportion shifted by -2.99% (exceeds +/-2.00%).

### Unparsed-Row Bayes Floor
- **Dropped positives / negatives:** 22 / 15 (out of 240 total negatives)
- **Indistinguishable collision:** `True`
- **Bayes-optimal error rate on unparsed bucket:** 40.54% (`predict_positive`)
- **Irreducible FPR at full positive recovery:** 6.25%
- **Summary:** Unparsed bucket mixes 22 positives and 15 negatives (Bayes error=40.54%); full positive recovery incurs an irreducible FPR floor of 6.25%.

## 2. Metadata & Cardinality Leakage Scan
Detected **5** leakage findings across 6 candidate columns:
- `record_id` [high/identity]: Column name 'record_id' matches an entity/record identifier pattern.
- `record_id` [high/monotonic_id]: Column 'record_id' is a strictly increasing integer sequence across 360 rows (likely row index, sequence ID, or epoch clock).
- `record_id` [medium/near_unique_cardinality]: Discrete column 'record_id' has 100.0% unique values across 360 rows (threshold 95.0%), risking memorization of entity keys.
- `ingest_timestamp` [high/timestamp]: Column name 'ingest_timestamp' matches a temporal/timestamp metadata pattern.
- `capture_file` [high/capture_artifact]: Column name 'capture_file' matches a capture-file, batch, or provenance pattern.

## 3. Split Overlap Audit & Predictor-Group K-Fold Remediation
- **Naive 80/20 random split overlap:**
  - Train rows: 258, Test rows: 65
  - Leaked test rows: **62** (95.38%)
  - Colliding unique predictor vectors: 52
- **Remediated 5-fold `predictor_group_kfold` verification:**
  - Folds checked: 5
  - Disjoint across all folds: `True`
  - Total predictor-hash violations: 0

## 4. Calibration & Collapse Audit
### A. Collapsed Baseline (Transparently Preserved Negative Result)
- **Collapsed:** `True` (`constant_probability`)
- **Accuracy:** 0.6966 | **Precision:** 0.0000 | **Recall:** 0.0000 | **F1:** 0.0000 | **Brier:** 0.2613 | **ECE:** 0.2234
- Model outputs constant probability (0.080000) across mixed ground-truth classes.
- All 323 predictions fell below threshold 0.5000 (0 predicted positives; recall=0.00% on 98 true positives).
- Recall 0.00% is below min_recall=5.00% (TP=0, FN=98).

### B. Calibrated Synthetic Scorer
- **Collapsed:** `False` (`none`)
- **Accuracy:** 1.0000 | **Precision:** 1.0000 | **Recall:** 1.0000 | **F1:** 1.0000 | **FPR:** 0.0000 | **Brier:** 0.0756 | **ECE:** 0.2415

## 5. Reproducibility Parity Check
- **Local vs. cloud parity passed:** `True` (6 metrics, max observed delta = `1.00e-14` <= `1.00e-12`)
