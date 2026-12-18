# Known Limitations — ML Leakage Audit Kit

1. **Exact Normalized Predictor Grouping:** `predictor_group_kfold` prevents identical normalized feature rows from spanning train/validation folds; domain-level or capture-session shift still requires explicit external group IDs or out-of-distribution holdout datasets.
2. **In-Memory Tabular Scale:** Designed for pure-stdlib zero-dependency clarity on tabular rows in memory; multi-million-row streaming audits should pair these checks with chunked Arrow/Parquet pipelines.
