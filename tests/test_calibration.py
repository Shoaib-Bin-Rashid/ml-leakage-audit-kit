"""Tests for mlaudit.calibration."""

from __future__ import annotations

import math

import pytest

from mlaudit.calibration import (
    ConfusionMatrix,
    audit_calibration_collapse,
    evaluate_binary_metrics,
)


def test_evaluate_binary_metrics_exact_confusion_and_rates() -> None:
    y_true = [1, 1, 1, 0, 0, 0, 0, 1]
    y_prob = [0.9, 0.8, 0.2, 0.7, 0.3, 0.1, 0.05, 0.6]
    # Threshold 0.5 -> preds: [1, 1, 0, 1, 0, 0, 0, 1]
    # TP=3, FP=1, TN=3, FN=1
    report = evaluate_binary_metrics(y_true, y_prob, threshold=0.5)
    assert report.n_samples == 8
    assert report.confusion_matrix == ConfusionMatrix(tp=3, fp=1, tn=3, fn=1)
    assert math.isclose(report.precision, 3 / 4)
    assert math.isclose(report.recall, 3 / 4)
    assert math.isclose(report.f1, 3 / 4)
    assert math.isclose(report.fpr, 1 / 4)
    assert math.isclose(report.accuracy, 6 / 8)
    expected_brier = (
        (0.9 - 1) ** 2
        + (0.8 - 1) ** 2
        + (0.2 - 1) ** 2
        + (0.7 - 0) ** 2
        + (0.3 - 0) ** 2
        + (0.1 - 0) ** 2
        + (0.05 - 0) ** 2
        + (0.6 - 1) ** 2
    ) / 8
    assert math.isclose(report.brier_score, expected_brier)
    assert 0.0 <= report.ece <= 1.0


def test_evaluate_binary_metrics_perfect_calibration_zero_ece() -> None:
    # Bin [0.2, 0.3): 2/10 positives -> avg_p=0.2, avg_y=0.2
    # Bin [0.8, 0.9): 8/10 positives -> avg_p=0.8, avg_y=0.8
    y_true = [1, 1] + [0] * 8 + [1] * 8 + [0, 0]
    y_prob = [0.2] * 10 + [0.8] * 10
    report = evaluate_binary_metrics(y_true, y_prob, threshold=0.5, n_bins=10)
    assert math.isclose(report.ece, 0.0, abs_tol=1e-12)
    assert math.isclose(report.brier_score, 0.16, abs_tol=1e-12)


def test_evaluate_binary_metrics_perfect_predictions() -> None:
    y_true = [0, 0, 1, 1]
    y_prob = [0.0, 0.0, 1.0, 1.0]
    report = evaluate_binary_metrics(y_true, y_prob, threshold=0.5)
    assert report.accuracy == 1.0
    assert report.precision == 1.0
    assert report.recall == 1.0
    assert report.f1 == 1.0
    assert report.fpr == 0.0
    assert report.brier_score == 0.0
    assert report.ece == 0.0


def test_evaluate_binary_metrics_handles_prob_equals_one_boundary() -> None:
    report = evaluate_binary_metrics([1, 0], [1.0, 0.0], threshold=0.5, n_bins=5)
    assert report.ece == 0.0
    assert report.brier_score == 0.0


def test_evaluate_binary_metrics_accepts_booleans_and_custom_threshold() -> None:
    report = evaluate_binary_metrics([True, False, True], [0.4, 0.2, 0.8], threshold=0.35)
    assert report.confusion_matrix == ConfusionMatrix(tp=2, fp=0, tn=1, fn=0)
    assert report.recall == 1.0


def test_evaluate_binary_metrics_validation_errors() -> None:
    with pytest.raises(ValueError, match="equal length"):
        evaluate_binary_metrics([0, 1], [0.5])
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_binary_metrics([], [])
    with pytest.raises(ValueError, match="not binary"):
        evaluate_binary_metrics([0, 2], [0.1, 0.9])
    with pytest.raises(ValueError, match="within \\[0.0, 1.0\\]"):
        evaluate_binary_metrics([0, 1], [0.1, 1.2])
    with pytest.raises(ValueError, match="within \\[0.0, 1.0\\]"):
        evaluate_binary_metrics([0, 1], [0.1, float("nan")])


def test_audit_calibration_collapse_detects_constant_zero_recall() -> None:
    # 95% negative imbalanced dataset where model outputs constant 0.05 -> 95% accuracy, 0% recall!
    y_true = [0] * 95 + [1] * 5
    y_prob = [0.05] * 100
    report = audit_calibration_collapse(y_true, y_prob, threshold=0.5, min_recall=0.05)
    assert report.collapsed is True
    assert report.collapse_mode == "constant_probability"
    assert report.metrics.accuracy == 0.95
    assert report.metrics.recall == 0.0
    assert report.prob_std == 0.0
    assert len(report.reasons) >= 2


def test_audit_calibration_collapse_detects_all_negative_non_constant() -> None:
    y_true = [0, 0, 0, 1, 1]
    y_prob = [0.05, 0.12, 0.22, 0.35, 0.48]
    report = audit_calibration_collapse(y_true, y_prob, threshold=0.5, min_recall=0.05)
    assert report.collapsed is True
    assert report.collapse_mode == "all_negative_predictions"
    assert report.metrics.recall == 0.0


def test_audit_calibration_collapse_detects_all_positive_predictions() -> None:
    y_true = [0, 0, 0, 1, 1]
    y_prob = [0.55, 0.65, 0.72, 0.85, 0.92]
    report = audit_calibration_collapse(y_true, y_prob, threshold=0.5, min_recall=0.05)
    assert report.collapsed is True
    assert report.collapse_mode == "all_positive_predictions"
    assert report.metrics.fpr == 1.0


def test_audit_calibration_collapse_detects_low_recall_below_min_recall() -> None:
    y_true = [0] * 50 + [1] * 50
    y_prob = [0.1] * 50 + [0.6, 0.6] + [0.2] * 48  # recall = 2/50 = 4% < 5%
    report = audit_calibration_collapse(y_true, y_prob, threshold=0.5, min_recall=0.05)
    assert report.collapsed is True
    assert report.collapse_mode == "low_recall_collapse"
    assert math.isclose(report.metrics.recall, 0.04)


def test_audit_calibration_collapse_passes_healthy_model() -> None:
    y_true = [0] * 20 + [1] * 20
    y_prob = [0.1 + 0.01 * i for i in range(20)] + [0.7 + 0.01 * i for i in range(20)]
    report = audit_calibration_collapse(y_true, y_prob, threshold=0.5, min_recall=0.05)
    assert report.collapsed is False
    assert report.collapse_mode == "none"
    assert report.reasons == ()
    assert report.metrics.recall == 1.0
    assert report.metrics.fpr == 0.0
