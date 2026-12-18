"""Binary classification metrics, calibration scoring, and collapse detection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ConfusionMatrix:
    """Binary confusion matrix counts."""

    tp: int
    fp: int
    tn: int
    fn: int


@dataclass(frozen=True)
class BinaryMetricsReport:
    """Exact thresholded classification metrics and probability calibration errors."""

    n_samples: int
    threshold: float
    confusion_matrix: ConfusionMatrix
    precision: float
    recall: float
    f1: float
    fpr: float
    accuracy: float
    brier_score: float
    ece: float
    predicted_positive_rate: float
    actual_positive_rate: float


@dataclass(frozen=True)
class CalibrationCollapseReport:
    """Audit report detecting silent zero-recall or single-class probability collapse."""

    collapsed: bool
    collapse_mode: str
    metrics: BinaryMetricsReport
    min_recall_threshold: float
    prob_min: float
    prob_max: float
    prob_std: float
    reasons: tuple[str, ...]


def _validate_binary_inputs(
    y_true: Sequence[int | bool],
    y_prob: Sequence[float],
    threshold: float,
    n_bins: int,
) -> tuple[list[int], list[float]]:
    if len(y_true) != len(y_prob):
        raise ValueError(
            f"y_true ({len(y_true)}) and y_prob ({len(y_prob)}) must have equal length."
        )
    if len(y_true) == 0:
        raise ValueError("y_true and y_prob must be non-empty.")
    if not (0.0 <= threshold <= 1.0) or math.isnan(threshold):
        raise ValueError("threshold must be a finite float within [0.0, 1.0].")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")

    labels: list[int] = []
    for idx, val in enumerate(y_true):
        if isinstance(val, bool):
            labels.append(1 if val else 0)
        elif isinstance(val, int) and val in (0, 1):
            labels.append(val)
        else:
            raise ValueError(f"y_true[{idx}]={val!r} is not binary (expected 0, 1, or bool).")

    probs: list[float] = []
    for idx, prob in enumerate(y_prob):
        if isinstance(prob, bool) or not isinstance(prob, (int, float)):
            raise ValueError(f"y_prob[{idx}]={prob!r} must be a numeric probability.")
        fval = float(prob)
        if math.isnan(fval) or math.isinf(fval) or not (0.0 <= fval <= 1.0):
            raise ValueError(f"y_prob[{idx}]={prob!r} must be finite and within [0.0, 1.0].")
        probs.append(fval)

    return labels, probs


def evaluate_binary_metrics(
    y_true: Sequence[int | bool],
    y_prob: Sequence[float],
    threshold: float = 0.5,
    *,
    n_bins: int = 10,
) -> BinaryMetricsReport:
    """Compute exact precision, recall, F1, FPR, accuracy, confusion matrix, Brier, and ECE."""
    labels, probs = _validate_binary_inputs(y_true, y_prob, threshold, n_bins)
    n = len(labels)

    tp = fp = tn = fn = 0
    brier_sum = 0.0
    bin_counts = [0] * n_bins
    bin_prob_sums = [0.0] * n_bins
    bin_true_sums = [0.0] * n_bins

    for y, p in zip(labels, probs):
        pred = 1 if p >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1

        diff = p - y
        brier_sum += diff * diff

        bin_idx = min(int(p * n_bins), n_bins - 1)
        bin_counts[bin_idx] += 1
        bin_prob_sums[bin_idx] += p
        bin_true_sums[bin_idx] += y

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / n
    brier_score = brier_sum / n

    ece = 0.0
    for count, prob_sum, true_sum in zip(bin_counts, bin_prob_sums, bin_true_sums):
        if count > 0:
            avg_conf = prob_sum / count
            avg_acc = true_sum / count
            ece += (count / n) * abs(avg_acc - avg_conf)

    return BinaryMetricsReport(
        n_samples=n,
        threshold=threshold,
        confusion_matrix=ConfusionMatrix(tp=tp, fp=fp, tn=tn, fn=fn),
        precision=precision,
        recall=recall,
        f1=f1,
        fpr=fpr,
        accuracy=accuracy,
        brier_score=brier_score,
        ece=ece,
        predicted_positive_rate=(tp + fp) / n,
        actual_positive_rate=(tp + fn) / n,
    )


def audit_calibration_collapse(
    y_true: Sequence[int | bool],
    y_prob: Sequence[float],
    threshold: float = 0.5,
    min_recall: float = 0.05,
    *,
    n_bins: int = 10,
) -> CalibrationCollapseReport:
    """Detect silent zero-recall or single-class collapse while preserving full metrics."""
    if not (0.0 <= min_recall <= 1.0) or math.isnan(min_recall):
        raise ValueError("min_recall must be a finite float within [0.0, 1.0].")

    metrics = evaluate_binary_metrics(y_true, y_prob, threshold=threshold, n_bins=n_bins)
    probs = [float(p) for p in y_prob]
    n = len(probs)
    prob_min = min(probs)
    prob_max = max(probs)
    if prob_min == prob_max:
        prob_std = 0.0
    else:
        mean_p = math.fsum(probs) / n
        prob_std = math.sqrt(math.fsum((p - mean_p) ** 2 for p in probs) / n)

    cm = metrics.confusion_matrix
    actual_positives = cm.tp + cm.fn
    actual_negatives = cm.tn + cm.fp
    predicted_positives = cm.tp + cm.fp
    predicted_negatives = cm.tn + cm.fn

    reasons: list[str] = []
    collapse_mode = "none"

    if actual_positives > 0 and actual_negatives > 0 and (prob_max - prob_min) <= 1e-12:
        collapse_mode = "constant_probability"
        reasons.append(
            f"Model outputs constant probability ({prob_min:.6f}) across mixed ground-truth classes."
        )

    if actual_positives > 0 and predicted_positives == 0:
        if collapse_mode == "none":
            collapse_mode = "all_negative_predictions"
        reasons.append(
            f"All {n} predictions fell below threshold {threshold:.4f} (0 predicted positives; "
            f"recall=0.00% on {actual_positives} true positives)."
        )
    elif actual_negatives > 0 and predicted_negatives == 0:
        if collapse_mode == "none":
            collapse_mode = "all_positive_predictions"
        reasons.append(
            f"All {n} predictions met/exceeded threshold {threshold:.4f} (0 predicted negatives; "
            f"FPR=100.00% on {actual_negatives} true negatives)."
        )

    if actual_positives > 0 and metrics.recall < min_recall:
        if collapse_mode == "none":
            collapse_mode = "zero_recall" if metrics.recall == 0.0 else "low_recall_collapse"
        reasons.append(
            f"Recall {metrics.recall:.2%} is below min_recall={min_recall:.2%} "
            f"(TP={cm.tp}, FN={cm.fn})."
        )

    return CalibrationCollapseReport(
        collapsed=bool(reasons),
        collapse_mode=collapse_mode,
        metrics=metrics,
        min_recall_threshold=min_recall,
        prob_min=prob_min,
        prob_max=prob_max,
        prob_std=prob_std,
        reasons=tuple(reasons),
    )
