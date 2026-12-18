"""ml-leakage-audit-kit: zero-dependency ML evaluation integrity auditing toolkit."""

from __future__ import annotations

from mlaudit.calibration import (
    BinaryMetricsReport,
    CalibrationCollapseReport,
    ConfusionMatrix,
    audit_calibration_collapse,
    evaluate_binary_metrics,
)
from mlaudit.leakage import (
    MetadataLeakageFinding,
    SplitOverlapReport,
    audit_split_overlap,
    detect_metadata_leakage,
)
from mlaudit.manifest import (
    ArtifactEntry,
    ManifestVerificationReport,
    ScoreParityReport,
    assert_score_parity,
    build_artifact_manifest,
    verify_artifact_manifest,
)
from mlaudit.selection_bias import (
    BayesFloorReport,
    DropnaBiasReport,
    audit_dropna_selection_bias,
    estimate_unparsed_bayes_floor,
)
from mlaudit.splits import (
    FoldDisjointnessReport,
    FoldSplit,
    predictor_group_kfold,
    verify_fold_disjointness,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ArtifactEntry",
    "BayesFloorReport",
    "BinaryMetricsReport",
    "CalibrationCollapseReport",
    "ConfusionMatrix",
    "DropnaBiasReport",
    "FoldDisjointnessReport",
    "FoldSplit",
    "ManifestVerificationReport",
    "MetadataLeakageFinding",
    "ScoreParityReport",
    "SplitOverlapReport",
    "assert_score_parity",
    "audit_calibration_collapse",
    "audit_dropna_selection_bias",
    "audit_split_overlap",
    "build_artifact_manifest",
    "detect_metadata_leakage",
    "estimate_unparsed_bayes_floor",
    "evaluate_binary_metrics",
    "predictor_group_kfold",
    "verify_artifact_manifest",
    "verify_fold_disjointness",
]
