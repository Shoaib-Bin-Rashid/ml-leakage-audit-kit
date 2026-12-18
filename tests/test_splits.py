"""Tests for mlaudit.splits."""

from __future__ import annotations

import pytest

from mlaudit.leakage import audit_split_overlap
from mlaudit.splits import FoldSplit, predictor_group_kfold, verify_fold_disjointness


def _build_grouped_rows(n_groups: int = 30, copies_per_group: int = 4) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for g in range(n_groups):
        label = 1 if g % 3 == 0 else 0
        for c in range(copies_per_group):
            rows.append(
                {
                    "f1": float(g),
                    "f2": f"bucket_{g % 10}",
                    "extra_meta": f"copy_{c}",
                    "label": label,
                }
            )
    return rows


def test_predictor_group_kfold_guarantees_zero_leakage() -> None:
    rows = _build_grouped_rows(n_groups=25, copies_per_group=5)
    folds = predictor_group_kfold(rows, feature_cols=["f1", "f2"], n_splits=5, seed=42)
    assert len(folds) == 5

    report = verify_fold_disjointness(rows, folds, feature_cols=["f1", "f2"])
    assert report.is_disjoint is True
    assert report.total_violations == 0
    assert report.index_overlap_folds == ()
    assert report.sample_violating_hashes == ()

    for split in folds:
        train_rows = [rows[i] for i in split.train_indices]
        val_rows = [rows[i] for i in split.val_indices]
        overlap = audit_split_overlap(train_rows, val_rows, feature_cols=["f1", "f2"])
        assert overlap.overlap_detected is False


def test_predictor_group_kfold_covers_every_row_once_in_val() -> None:
    rows = _build_grouped_rows(n_groups=20, copies_per_group=3)
    folds = predictor_group_kfold(rows, feature_cols=["f1", "f2"], n_splits=4, seed=7)

    seen_val: list[int] = []
    for split in folds:
        assert len(split.train_indices) + len(split.val_indices) == len(rows)
        assert not (set(split.train_indices) & set(split.val_indices))
        seen_val.extend(split.val_indices)

    assert sorted(seen_val) == list(range(len(rows)))


def test_predictor_group_kfold_is_deterministic_with_seed() -> None:
    rows = _build_grouped_rows(n_groups=30, copies_per_group=3)
    folds_a = predictor_group_kfold(rows, feature_cols=["f1", "f2"], n_splits=5, seed=123)
    folds_b = predictor_group_kfold(rows, feature_cols=["f1", "f2"], n_splits=5, seed=123)
    folds_c = predictor_group_kfold(rows, feature_cols=["f1", "f2"], n_splits=5, seed=999)

    assert folds_a == folds_b
    assert folds_a != folds_c


def test_predictor_group_kfold_stratified_preserves_class_balance() -> None:
    rows = _build_grouped_rows(n_groups=40, copies_per_group=3)
    folds = predictor_group_kfold(
        rows, feature_cols=["f1", "f2"], n_splits=5, seed=42, label_col="label"
    )
    report = verify_fold_disjointness(rows, folds, feature_cols=["f1", "f2"])
    assert report.is_disjoint is True

    global_pos_rate = sum(int(r["label"]) for r in rows) / len(rows)
    for split in folds:
        val_pos_rate = sum(int(rows[i]["label"]) for i in split.val_indices) / len(split.val_indices)
        assert abs(val_pos_rate - global_pos_rate) <= 0.10


def test_predictor_group_kfold_handles_skewed_group_sizes() -> None:
    rows = [{"f1": 0.0, "label": 1}] * 20  # one huge duplicate group
    for g in range(1, 21):
        rows.append({"f1": float(g), "label": g % 2})
    folds = predictor_group_kfold(rows, feature_cols=["f1"], n_splits=4, seed=1, label_col="label")
    report = verify_fold_disjointness(rows, folds, feature_cols=["f1"])
    assert report.is_disjoint is True
    # All 20 duplicates of f1=0.0 must be in exactly one validation fold
    folds_with_zero = [
        f.fold for f in folds if any(rows[i]["f1"] == 0.0 for i in f.val_indices)
    ]
    assert len(folds_with_zero) == 1


def test_verify_fold_disjointness_catches_leaky_naive_split() -> None:
    rows = [
        {"f1": 1.0, "f2": "x"},
        {"f1": 1.0, "f2": "x"},
        {"f1": 2.0, "f2": "y"},
        {"f1": 3.0, "f2": "z"},
    ]
    leaky_folds = [
        FoldSplit(fold=0, train_indices=(0, 2), val_indices=(1, 3)),
        FoldSplit(fold=1, train_indices=(1, 3), val_indices=(0, 2)),
    ]
    report = verify_fold_disjointness(rows, leaky_folds, feature_cols=["f1", "f2"])
    assert report.is_disjoint is False
    assert report.total_violations == 2
    assert report.per_fold_overlap_counts == {0: 1, 1: 1}
    assert len(report.sample_violating_hashes) == 1


def test_verify_fold_disjointness_accepts_tuple_folds_and_detects_index_overlap() -> None:
    rows = [{"f1": float(i)} for i in range(6)]
    bad_tuple_folds = [([0, 1, 2, 3], [3, 4, 5])]
    report = verify_fold_disjointness(rows, bad_tuple_folds, feature_cols=["f1"])
    assert report.is_disjoint is False
    assert report.index_overlap_folds == (0,)
    assert report.total_violations == 1


def test_predictor_group_kfold_raises_when_too_few_unique_groups() -> None:
    rows = [{"f1": 1.0}] * 10 + [{"f1": 2.0}] * 10
    with pytest.raises(ValueError, match="unique predictor groups"):
        predictor_group_kfold(rows, feature_cols=["f1"], n_splits=3)


def test_predictor_group_kfold_invalid_args_raise() -> None:
    rows = [{"f1": float(i)} for i in range(6)]
    with pytest.raises(ValueError, match="at least 2"):
        predictor_group_kfold(rows, feature_cols=["f1"], n_splits=1)
    with pytest.raises(ValueError, match="feature_cols"):
        predictor_group_kfold(rows, feature_cols=[], n_splits=2)


def test_verify_fold_disjointness_out_of_range_index_raises() -> None:
    rows = [{"f1": 1.0}, {"f1": 2.0}]
    with pytest.raises(IndexError, match="out of range"):
        verify_fold_disjointness(rows, [([0], [5])], feature_cols=["f1"])
