"""Selection-bias auditing for dropna() pipelines and unparsed-row Bayes floors."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mlaudit._normalize import is_missing


@dataclass(frozen=True)
class DropnaBiasReport:
    """Summary of row loss and class-balance distortion induced by dropping missing rows."""

    total_rows: int
    retained_rows: int
    dropped_rows: int
    drop_rate: float
    per_class_total: dict[str, int]
    per_class_dropped: dict[str, int]
    per_class_drop_rate: dict[str, float]
    class_balance_before: dict[str, float]
    class_balance_after: dict[str, float]
    class_balance_shift: dict[str, float]
    max_class_drop_rate: float
    max_abs_balance_shift: float
    selection_bias_detected: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class BayesFloorReport:
    """Exact theoretical error and false-positive floor on indistinguishable unparsed rows."""

    dropped_count: int
    dropped_positives: int
    dropped_negatives: int
    total_negatives: int
    unparsed_positive_rate: float
    irreducible_fpr_at_full_recovery: float
    bayes_optimal_error_count: int
    bayes_optimal_error_rate: float
    bayes_optimal_action: str
    bayes_optimal_fpr_contribution: float
    indistinguishable_collision: bool
    summary: str


def audit_dropna_selection_bias(
    rows: Sequence[Mapping[str, Any]],
    required_cols: Sequence[str],
    label_col: str,
    *,
    max_class_drop_rate: float = 0.05,
    max_balance_shift: float = 0.02,
) -> DropnaBiasReport:
    """Audit whether dropping rows missing any of *required_cols* introduces selection bias.

    Flags ``selection_bias_detected`` when any class loses more than ``max_class_drop_rate``
    of its rows (default 5%), when any class proportion shifts by more than
    ``max_balance_shift`` (default 2 percentage points), or when a class is completely lost.
    """
    if max_class_drop_rate < 0.0 or max_class_drop_rate > 1.0:
        raise ValueError("max_class_drop_rate must be within [0.0, 1.0].")
    if max_balance_shift < 0.0 or max_balance_shift > 1.0:
        raise ValueError("max_balance_shift must be within [0.0, 1.0].")

    total_rows = len(rows)
    if total_rows == 0:
        return DropnaBiasReport(
            total_rows=0,
            retained_rows=0,
            dropped_rows=0,
            drop_rate=0.0,
            per_class_total={},
            per_class_dropped={},
            per_class_drop_rate={},
            class_balance_before={},
            class_balance_after={},
            class_balance_shift={},
            max_class_drop_rate=0.0,
            max_abs_balance_shift=0.0,
            selection_bias_detected=False,
            reasons=(),
        )

    per_class_total_counter: Counter[str] = Counter()
    per_class_dropped_counter: Counter[str] = Counter()
    per_class_retained_counter: Counter[str] = Counter()

    for idx, row in enumerate(rows):
        if label_col not in row:
            raise ValueError(f"Row {idx} is missing label column '{label_col}'.")
        raw_label = row[label_col]
        if is_missing(raw_label):
            raise ValueError(f"Row {idx} has a missing value in label column '{label_col}'.")
        label_key = str(raw_label)
        per_class_total_counter[label_key] += 1

        row_dropped = any((col not in row) or is_missing(row[col]) for col in required_cols)
        if row_dropped:
            per_class_dropped_counter[label_key] += 1
        else:
            per_class_retained_counter[label_key] += 1

    classes = sorted(per_class_total_counter.keys())
    dropped_rows = sum(per_class_dropped_counter.values())
    retained_rows = total_rows - dropped_rows
    drop_rate = dropped_rows / total_rows

    per_class_total = {cls: per_class_total_counter[cls] for cls in classes}
    per_class_dropped = {cls: per_class_dropped_counter[cls] for cls in classes}
    per_class_drop_rate = {
        cls: per_class_dropped[cls] / per_class_total[cls] for cls in classes
    }

    class_balance_before = {cls: per_class_total[cls] / total_rows for cls in classes}
    if retained_rows > 0:
        class_balance_after = {
            cls: per_class_retained_counter[cls] / retained_rows for cls in classes
        }
    else:
        class_balance_after = {cls: 0.0 for cls in classes}

    class_balance_shift = {
        cls: class_balance_after[cls] - class_balance_before[cls] for cls in classes
    }

    observed_max_drop = max(per_class_drop_rate.values(), default=0.0)
    observed_max_shift = max((abs(delta) for delta in class_balance_shift.values()), default=0.0)

    reasons: list[str] = []
    if retained_rows == 0:
        reasons.append("All rows were dropped by dropna(); zero rows remain.")
    for cls in classes:
        cls_drop = per_class_drop_rate[cls]
        if per_class_retained_counter[cls] == 0:
            reasons.append(f"Class '{cls}' was completely eliminated (100.0% dropped).")
        elif cls_drop > max_class_drop_rate:
            reasons.append(
                f"Class '{cls}' drop rate {cls_drop:.2%} exceeds threshold {max_class_drop_rate:.2%}."
            )
        cls_shift = class_balance_shift[cls]
        if abs(cls_shift) > max_balance_shift:
            reasons.append(
                f"Class '{cls}' proportion shifted by {cls_shift:+.2%} "
                f"(exceeds +/-{max_balance_shift:.2%})."
            )

    return DropnaBiasReport(
        total_rows=total_rows,
        retained_rows=retained_rows,
        dropped_rows=dropped_rows,
        drop_rate=drop_rate,
        per_class_total=per_class_total,
        per_class_dropped=per_class_dropped,
        per_class_drop_rate=per_class_drop_rate,
        class_balance_before=class_balance_before,
        class_balance_after=class_balance_after,
        class_balance_shift=class_balance_shift,
        max_class_drop_rate=observed_max_drop,
        max_abs_balance_shift=observed_max_shift,
        selection_bias_detected=bool(reasons),
        reasons=tuple(reasons),
    )


def estimate_unparsed_bayes_floor(
    dropped_rows: Sequence[Mapping[str, Any]],
    label_col: str,
    positive_label: Any,
    total_negatives: int,
) -> BayesFloorReport:
    """Compute the exact irreducible FPR and Bayes-error floor for unparsed/dropped rows.

    When rows share identical missing/unparsed feature representations, every classifier
    assigns them the same posterior probability. Recovering all ``dropped_positives``
    therefore forces flagging all ``dropped_negatives``, imposing an exact false-positive
    rate floor of ``dropped_negatives / total_negatives``.
    """
    if total_negatives < 0:
        raise ValueError("total_negatives must be non-negative.")

    dropped_count = len(dropped_rows)
    dropped_positives = 0
    dropped_negatives = 0

    for idx, row in enumerate(dropped_rows):
        if label_col not in row:
            raise ValueError(f"Dropped row {idx} is missing label column '{label_col}'.")
        if row[label_col] == positive_label:
            dropped_positives += 1
        else:
            dropped_negatives += 1

    if dropped_negatives > total_negatives:
        raise ValueError(
            f"dropped_negatives ({dropped_negatives}) cannot exceed total_negatives ({total_negatives})."
        )

    if dropped_count == 0:
        return BayesFloorReport(
            dropped_count=0,
            dropped_positives=0,
            dropped_negatives=0,
            total_negatives=total_negatives,
            unparsed_positive_rate=0.0,
            irreducible_fpr_at_full_recovery=0.0,
            bayes_optimal_error_count=0,
            bayes_optimal_error_rate=0.0,
            bayes_optimal_action="predict_negative",
            bayes_optimal_fpr_contribution=0.0,
            indistinguishable_collision=False,
            summary="No unparsed rows present; irreducible FPR floor is 0.00%.",
        )

    unparsed_positive_rate = dropped_positives / dropped_count
    indistinguishable_collision = dropped_positives > 0 and dropped_negatives > 0

    if dropped_positives > 0 and total_negatives > 0:
        irreducible_fpr_at_full_recovery = dropped_negatives / total_negatives
    else:
        irreducible_fpr_at_full_recovery = 0.0

    bayes_optimal_error_count = min(dropped_positives, dropped_negatives)
    bayes_optimal_error_rate = bayes_optimal_error_count / dropped_count

    if dropped_positives > dropped_negatives:
        bayes_optimal_action = "predict_positive"
        bayes_optimal_fpr_contribution = (
            dropped_negatives / total_negatives if total_negatives > 0 else 0.0
        )
    else:
        bayes_optimal_action = "predict_negative"
        bayes_optimal_fpr_contribution = 0.0

    if indistinguishable_collision:
        summary = (
            f"Unparsed bucket mixes {dropped_positives} positives and {dropped_negatives} negatives "
            f"(Bayes error={bayes_optimal_error_rate:.2%}); full positive recovery incurs an "
            f"irreducible FPR floor of {irreducible_fpr_at_full_recovery:.2%}."
        )
    elif dropped_positives > 0:
        summary = (
            f"All {dropped_positives} unparsed rows are positive; flagging them incurs 0 false positives."
        )
    else:
        summary = (
            f"All {dropped_negatives} unparsed rows are negative; predicting negative avoids all false positives."
        )

    return BayesFloorReport(
        dropped_count=dropped_count,
        dropped_positives=dropped_positives,
        dropped_negatives=dropped_negatives,
        total_negatives=total_negatives,
        unparsed_positive_rate=unparsed_positive_rate,
        irreducible_fpr_at_full_recovery=irreducible_fpr_at_full_recovery,
        bayes_optimal_error_count=bayes_optimal_error_count,
        bayes_optimal_error_rate=bayes_optimal_error_rate,
        bayes_optimal_action=bayes_optimal_action,
        bayes_optimal_fpr_contribution=bayes_optimal_fpr_contribution,
        indistinguishable_collision=indistinguishable_collision,
        summary=summary,
    )
