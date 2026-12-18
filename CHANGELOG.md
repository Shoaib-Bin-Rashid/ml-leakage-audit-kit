# Changelog — `ml-leakage-audit-kit`

## [1.0.0] — 2026-12-18

## ML Leakage Audit Kit (`mlaudit`) v1.0.0

Initial stable release of the zero-external-dependency Python library for auditing data leakage, selection bias, calibration collapse, and artifact reproducibility in ML experiments.

### Verified Highlights
- **`58/58` pytest checks passing** across Python 3.11 & 3.13 (GitHub Actions CI green)
- Modules: `selection_bias` (`dropna()` cohort shift + unparsed Bayes-error floor), `leakage` (metadata leakage + exact train/test predictor overlap), `splits` (deterministic predictor-group K-fold + disjointness verifier), `calibration` (ECE, Brier, zero-recall collapse guard using `math.fsum`), and `manifest` (SHA-256 tamper & score-parity ledger)
- Pure Python stdlib (`0` third-party runtime dependencies) with deterministic synthetic example audit report.
