"""Predictor-group K-fold splitting and fold disjointness verification."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mlaudit._normalize import predictor_hash


@dataclass(frozen=True)
class FoldSplit:
    """Single cross-validation split represented by sorted row indices."""

    fold: int
    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]


@dataclass(frozen=True)
class FoldDisjointnessReport:
    """Empirical verification report confirming zero predictor-hash leakage across folds."""

    n_folds: int
    is_disjoint: bool
    total_violations: int
    per_fold_overlap_counts: dict[int, int]
    index_overlap_folds: tuple[int, ...]
    sample_violating_hashes: tuple[str, ...]


def predictor_group_kfold(
    rows: Sequence[Mapping[str, Any]],
    feature_cols: Sequence[str],
    n_splits: int = 5,
    seed: int = 42,
    *,
    label_col: str | None = None,
    float_precision: int = 8,
) -> list[FoldSplit]:
    """Build deterministic group-(stratified) K-fold splits keyed by normalized predictors.

    All rows sharing an identical normalized predictor vector over ``feature_cols`` are
    assigned to the exact same validation fold, preventing train/validation feature leakage.
    When ``label_col`` is provided, groups are assigned greedily to preserve per-class
    balance across folds.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if not feature_cols:
        raise ValueError("feature_cols must contain at least one column name.")
    if len(rows) < n_splits:
        raise ValueError(
            f"Cannot build {n_splits} splits from only {len(rows)} rows."
        )

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        digest = predictor_hash(row, feature_cols, float_precision=float_precision)
        grouped_indices[digest].append(idx)

    if len(grouped_indices) < n_splits:
        raise ValueError(
            f"Only {len(grouped_indices)} unique predictor groups available for "
            f"n_splits={n_splits}; reduce n_splits or inspect duplicate rows."
        )

    # Deterministic tie-breaking order via seeded shuffle on sorted group keys.
    rng = random.Random(seed)
    group_keys = sorted(grouped_indices.keys())
    rng.shuffle(group_keys)
    tie_rank = {key: rank for rank, key in enumerate(group_keys)}

    # Sort largest groups first (longest-processing-time-first) for tight fold balance.
    ordered_groups = sorted(
        group_keys,
        key=lambda k: (-len(grouped_indices[k]), tie_rank[k]),
    )

    fold_buckets: list[list[int]] = [[] for _ in range(n_splits)]
    fold_sizes = [0] * n_splits

    if label_col is None:
        for key in ordered_groups:
            indices = grouped_indices[key]
            target_fold = min(range(n_splits), key=lambda f: (fold_sizes[f], f))
            fold_buckets[target_fold].extend(indices)
            fold_sizes[target_fold] += len(indices)
    else:
        global_class_counts: Counter[str] = Counter()
        group_class_counts: dict[str, Counter[str]] = {}
        for idx, row in enumerate(rows):
            if label_col not in row:
                raise ValueError(f"Row {idx} is missing label column '{label_col}'.")
            global_class_counts[str(row[label_col])] += 1

        for key in ordered_groups:
            counts: Counter[str] = Counter()
            for idx in grouped_indices[key]:
                counts[str(rows[idx][label_col])] += 1
            group_class_counts[key] = counts

        classes = sorted(global_class_counts.keys())
        target_per_fold = {
            cls: global_class_counts[cls] / n_splits for cls in classes
        }
        target_total_per_fold = len(rows) / n_splits
        fold_class_counts: list[Counter[str]] = [Counter() for _ in range(n_splits)]

        for key in ordered_groups:
            indices = grouped_indices[key]
            g_counts = group_class_counts[key]
            g_size = len(indices)

            # Guarantee every fold gets at least one group before optimizing balance.
            empty_folds = [f for f in range(n_splits) if fold_sizes[f] == 0]
            candidates = empty_folds if empty_folds else list(range(n_splits))

            def _imbalance_cost(fold_idx: int) -> tuple[float, int, int]:
                delta_class_penalty = 0.0
                for cls in classes:
                    old_count = fold_class_counts[fold_idx][cls]
                    new_count = old_count + g_counts[cls]
                    denom = max(target_per_fold[cls], 1.0)
                    delta_class_penalty += (
                        (new_count - target_per_fold[cls]) ** 2
                        - (old_count - target_per_fold[cls]) ** 2
                    ) / denom
                old_size = fold_sizes[fold_idx]
                new_size = old_size + g_size
                delta_size_penalty = (
                    (new_size - target_total_per_fold) ** 2
                    - (old_size - target_total_per_fold) ** 2
                ) / max(target_total_per_fold, 1.0)
                return (
                    delta_class_penalty + 0.25 * delta_size_penalty,
                    old_size,
                    fold_idx,
                )

            target_fold = min(candidates, key=_imbalance_cost)
            fold_buckets[target_fold].extend(indices)
            fold_sizes[target_fold] += g_size
            fold_class_counts[target_fold].update(g_counts)

    all_indices = set(range(len(rows)))
    splits: list[FoldSplit] = []
    for fold_idx in range(n_splits):
        val_set = set(fold_buckets[fold_idx])
        val_sorted = tuple(sorted(val_set))
        train_sorted = tuple(sorted(all_indices - val_set))
        splits.append(
            FoldSplit(
                fold=fold_idx,
                train_indices=train_sorted,
                val_indices=val_sorted,
            )
        )
    return splits


def verify_fold_disjointness(
    rows: Sequence[Mapping[str, Any]],
    folds: Sequence[FoldSplit | tuple[Sequence[int], Sequence[int]]],
    feature_cols: Sequence[str],
    *,
    float_precision: int = 8,
    max_sample_hashes: int = 10,
) -> FoldDisjointnessReport:
    """Empirically verify zero predictor-hash overlap between train and val in every fold."""
    if not feature_cols:
        raise ValueError("feature_cols must contain at least one column name.")
    if not folds:
        raise ValueError("folds must contain at least one fold split.")

    row_hashes = [
        predictor_hash(row, feature_cols, float_precision=float_precision)
        for row in rows
    ]
    n_rows = len(rows)

    per_fold_overlap_counts: dict[int, int] = {}
    index_overlap_folds: list[int] = []
    all_violating_hashes: set[str] = set()
    total_violations = 0

    for pos, fold_entry in enumerate(folds):
        if isinstance(fold_entry, FoldSplit):
            fold_id = fold_entry.fold
            train_idx = fold_entry.train_indices
            val_idx = fold_entry.val_indices
        else:
            fold_id = pos
            train_idx, val_idx = fold_entry

        for idx in train_idx:
            if idx < 0 or idx >= n_rows:
                raise IndexError(f"Fold {fold_id} train index {idx} out of range [0, {n_rows}).")
        for idx in val_idx:
            if idx < 0 or idx >= n_rows:
                raise IndexError(f"Fold {fold_id} val index {idx} out of range [0, {n_rows}).")

        if set(train_idx) & set(val_idx):
            index_overlap_folds.append(fold_id)

        train_hashes = {row_hashes[i] for i in train_idx}
        val_hashes = {row_hashes[i] for i in val_idx}
        overlap = train_hashes & val_hashes

        per_fold_overlap_counts[fold_id] = len(overlap)
        total_violations += len(overlap)
        all_violating_hashes.update(overlap)

    is_disjoint = total_violations == 0 and len(index_overlap_folds) == 0
    return FoldDisjointnessReport(
        n_folds=len(folds),
        is_disjoint=is_disjoint,
        total_violations=total_violations,
        per_fold_overlap_counts=per_fold_overlap_counts,
        index_overlap_folds=tuple(index_overlap_folds),
        sample_violating_hashes=tuple(sorted(all_violating_hashes)[:max_sample_hashes]),
    )
