"""Tests for mlaudit.selection_bias."""

from __future__ import annotations

import math

import pytest

from mlaudit.selection_bias import (
    audit_dropna_selection_bias,
    estimate_unparsed_bayes_floor,
)


def test_dropna_no_missing_rows_no_bias() -> None:
    rows = [
        {"f1": 1.0, "f2": 2.0, "y": 0} for _ in range(60)
    ] + [
        {"f1": 3.0, "f2": 4.0, "y": 1} for _ in range(40)
    ]
    report = audit_dropna_selection_bias(rows, required_cols=["f1", "f2"], label_col="y")
    assert report.total_rows == 100
    assert report.retained_rows == 100
    assert report.dropped_rows == 0
    assert report.drop_rate == 0.0
    assert report.selection_bias_detected is False
    assert report.reasons == ()
    assert report.class_balance_shift == {"0": 0.0, "1": 0.0}


def test_dropna_detects_class_skewed_drop_rate() -> None:
    rows = []
    for i in range(100):
        # 2% missing in negative class
        rows.append({"f1": None if i < 2 else float(i), "y": 0})
    for i in range(100):
        # 25% missing in positive class -> exceeds 5% default and shifts class balance
        rows.append({"f1": None if i < 25 else float(i), "y": 1})

    report = audit_dropna_selection_bias(rows, required_cols=["f1"], label_col="y")
    assert report.total_rows == 200
    assert report.dropped_rows == 27
    assert report.retained_rows == 173
    assert math.isclose(report.per_class_drop_rate["0"], 0.02)
    assert math.isclose(report.per_class_drop_rate["1"], 0.25)
    assert report.class_balance_before["1"] == 0.5
    assert math.isclose(report.class_balance_after["1"], 75 / 173)
    assert report.class_balance_shift["1"] < -0.05
    assert report.selection_bias_detected is True
    assert len(report.reasons) >= 2


def test_dropna_recognizes_nan_inf_and_sentinel_strings() -> None:
    rows = [
        {"f1": float("nan"), "y": 1},
        {"f1": float("inf"), "y": 1},
        {"f1": "  NA ", "y": 1},
        {"f1": "", "y": 1},
        {"f1": "null", "y": 0},
        {"f1": 1.5, "y": 0},
        {"f1": 2.5, "y": 0},
        {"f1": 3.5, "y": 1},
    ]
    report = audit_dropna_selection_bias(rows, required_cols=["f1"], label_col="y")
    assert report.dropped_rows == 5
    assert report.retained_rows == 3
    assert report.per_class_dropped == {"0": 1, "1": 4}
    assert report.selection_bias_detected is True


def test_dropna_flags_complete_class_elimination() -> None:
    rows = [
        {"f1": 1.0, "y": 0},
        {"f1": 2.0, "y": 0},
        {"f1": None, "y": 1},
        {"f1": None, "y": 1},
    ]
    report = audit_dropna_selection_bias(rows, required_cols=["f1"], label_col="y")
    assert report.selection_bias_detected is True
    assert report.per_class_drop_rate["1"] == 1.0
    assert report.class_balance_after["1"] == 0.0
    assert any("completely eliminated" in r for r in report.reasons)


def test_dropna_empty_input_returns_clean_zero_report() -> None:
    report = audit_dropna_selection_bias([], required_cols=["f1"], label_col="y")
    assert report.total_rows == 0
    assert report.dropped_rows == 0
    assert report.selection_bias_detected is False


def test_dropna_missing_label_raises_value_error() -> None:
    with pytest.raises(ValueError, match="missing label column"):
        audit_dropna_selection_bias([{"f1": 1.0}], required_cols=["f1"], label_col="y")


def test_dropna_symmetric_uniform_drop_above_threshold_still_flagged() -> None:
    # Even if class balance shift is 0, dropping 10% of every class triggers >5% drop flag.
    rows = [
        {"f1": None if i < 10 else 1.0, "y": 0} for i in range(100)
    ] + [
        {"f1": None if i < 10 else 2.0, "y": 1} for i in range(100)
    ]
    report = audit_dropna_selection_bias(rows, required_cols=["f1"], label_col="y")
    assert math.isclose(report.max_abs_balance_shift, 0.0)
    assert math.isclose(report.max_class_drop_rate, 0.10)
    assert report.selection_bias_detected is True


def test_bayes_floor_exact_collision_math() -> None:
    dropped = [{"y": 1}] * 30 + [{"y": 0}] * 12
    report = estimate_unparsed_bayes_floor(
        dropped_rows=dropped,
        label_col="y",
        positive_label=1,
        total_negatives=200,
    )
    assert report.dropped_count == 42
    assert report.dropped_positives == 30
    assert report.dropped_negatives == 12
    assert report.indistinguishable_collision is True
    assert math.isclose(report.unparsed_positive_rate, 30 / 42)
    assert math.isclose(report.irreducible_fpr_at_full_recovery, 12 / 200)
    assert report.bayes_optimal_error_count == 12
    assert math.isclose(report.bayes_optimal_error_rate, 12 / 42)
    assert report.bayes_optimal_action == "predict_positive"
    assert math.isclose(report.bayes_optimal_fpr_contribution, 12 / 200)


def test_bayes_floor_majority_negative_unparsed_bucket() -> None:
    dropped = [{"y": 1}] * 5 + [{"y": 0}] * 25
    report = estimate_unparsed_bayes_floor(
        dropped_rows=dropped,
        label_col="y",
        positive_label=1,
        total_negatives=100,
    )
    assert report.bayes_optimal_action == "predict_negative"
    assert report.bayes_optimal_error_count == 5
    assert report.bayes_optimal_fpr_contribution == 0.0
    assert math.isclose(report.irreducible_fpr_at_full_recovery, 0.25)


def test_bayes_floor_pure_negative_or_empty_dropped_has_zero_fpr_floor() -> None:
    empty_report = estimate_unparsed_bayes_floor([], label_col="y", positive_label=1, total_negatives=50)
    assert empty_report.irreducible_fpr_at_full_recovery == 0.0
    assert empty_report.indistinguishable_collision is False

    neg_only = estimate_unparsed_bayes_floor(
        [{"y": 0}] * 8, label_col="y", positive_label=1, total_negatives=50
    )
    assert neg_only.irreducible_fpr_at_full_recovery == 0.0
    assert neg_only.bayes_optimal_error_count == 0


def test_bayes_floor_invalid_total_negatives_raises() -> None:
    with pytest.raises(ValueError, match="cannot exceed total_negatives"):
        estimate_unparsed_bayes_floor(
            [{"y": 0}] * 10, label_col="y", positive_label=1, total_negatives=5
        )
    with pytest.raises(ValueError, match="non-negative"):
        estimate_unparsed_bayes_floor([], label_col="y", positive_label=1, total_negatives=-1)
