"""SHA-256 artifact reproducibility manifests and floating-point score parity checks."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_CHUNK_SIZE = 65536
_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class ArtifactEntry:
    """Single hashed file entry in a reproducibility manifest."""

    relative_path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class ManifestVerificationReport:
    """Outcome of verifying on-disk artifacts against a SHA-256 manifest ledger."""

    verified: bool
    checked_count: int
    missing_files: tuple[str, ...]
    mismatched_files: tuple[str, ...]
    unexpected_errors: tuple[str, ...]


@dataclass(frozen=True)
class ScoreParityReport:
    """Result of comparing local and remote/cloud floating-point evaluation scores."""

    passed: bool
    compared_count: int
    max_observed_delta: float
    max_allowed_delta: float
    failing_keys: tuple[str, ...]


def _sha256_file(path: Path) -> tuple[str, int]:
    hasher = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            total_bytes += len(chunk)
    return hasher.hexdigest(), total_bytes


def _resolve_within_base(path: Path, base_resolved: Path) -> tuple[Path, str]:
    candidate = path if path.is_absolute() else base_resolved / path
    resolved = candidate.resolve()
    try:
        rel = resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Artifact path '{path}' resolves outside base_dir '{base_resolved}'."
        ) from exc
    return resolved, rel.as_posix()


def build_artifact_manifest(
    paths: Sequence[str | Path],
    base_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic SHA-256 manifest for *paths* relative to *base_dir*.

    If ``output_path`` is provided, writes canonical JSON to disk.
    """
    base_resolved = Path(base_dir).resolve()
    if not base_resolved.is_dir():
        raise ValueError(f"base_dir '{base_dir}' does not exist or is not a directory.")

    entries_by_rel: dict[str, ArtifactEntry] = {}
    for raw_path in paths:
        resolved, rel_posix = _resolve_within_base(Path(raw_path), base_resolved)
        if not resolved.is_file():
            raise FileNotFoundError(f"Artifact file not found: '{resolved}'.")
        digest, size_bytes = _sha256_file(resolved)
        entries_by_rel[rel_posix] = ArtifactEntry(
            relative_path=rel_posix,
            sha256=digest,
            size_bytes=size_bytes,
        )

    ordered_artifacts = [
        {
            "relative_path": entry.relative_path,
            "sha256": entry.sha256,
            "size_bytes": entry.size_bytes,
        }
        for entry in (entries_by_rel[k] for k in sorted(entries_by_rel.keys()))
    ]

    manifest: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "artifact_count": len(ordered_artifacts),
        "artifacts": ordered_artifacts,
    }
    if metadata is not None:
        manifest["metadata"] = dict(metadata)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return manifest


def verify_artifact_manifest(
    manifest_path: str | Path,
    base_dir: str | Path,
) -> ManifestVerificationReport:
    """Verify every artifact listed in *manifest_path* against on-disk SHA-256 digests."""
    base_resolved = Path(base_dir).resolve()
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"Manifest file not found: '{mpath}'.")

    data = json.loads(mpath.read_text(encoding="utf-8"))
    artifacts = data.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("Manifest JSON must contain an 'artifacts' list.")

    missing_files: list[str] = []
    mismatched_files: list[str] = []
    unexpected_errors: list[str] = []
    checked_count = 0

    for item in artifacts:
        if not isinstance(item, Mapping):
            unexpected_errors.append("Encountered non-mapping artifact entry in manifest.")
            continue
        rel_path = item.get("relative_path")
        expected_sha = item.get("sha256")
        expected_size = item.get("size_bytes")
        if not isinstance(rel_path, str) or not isinstance(expected_sha, str):
            unexpected_errors.append(f"Malformed artifact entry: {item!r}")
            continue

        checked_count += 1
        try:
            resolved, _ = _resolve_within_base(Path(rel_path), base_resolved)
        except ValueError as exc:
            unexpected_errors.append(str(exc))
            continue

        if not resolved.is_file():
            missing_files.append(rel_path)
            continue

        actual_sha, actual_size = _sha256_file(resolved)
        size_mismatch = isinstance(expected_size, int) and actual_size != expected_size
        if actual_sha != expected_sha or size_mismatch:
            mismatched_files.append(rel_path)

    verified = not missing_files and not mismatched_files and not unexpected_errors
    return ManifestVerificationReport(
        verified=verified,
        checked_count=checked_count,
        missing_files=tuple(missing_files),
        mismatched_files=tuple(mismatched_files),
        unexpected_errors=tuple(unexpected_errors),
    )


def assert_score_parity(
    local_scores: Mapping[str, float] | Sequence[float],
    cloud_scores: Mapping[str, float] | Sequence[float],
    max_delta: float = 1e-12,
) -> ScoreParityReport:
    """Assert floating-point parity between local and cloud/remote evaluation scores.

    Accepts either two ``Mapping[str, float]`` objects with matching keys or two equal-length
    numeric sequences. Raises ``AssertionError`` if any pair differs by more than ``max_delta``
    or contains non-finite values.
    """
    if max_delta < 0.0 or math.isnan(max_delta):
        raise ValueError("max_delta must be a non-negative finite float.")

    pairs: list[tuple[str, float, float]] = []
    if isinstance(local_scores, Mapping) and isinstance(cloud_scores, Mapping):
        local_keys = set(local_scores.keys())
        cloud_keys = set(cloud_scores.keys())
        if local_keys != cloud_keys:
            missing_in_cloud = sorted(local_keys - cloud_keys)
            missing_in_local = sorted(cloud_keys - local_keys)
            raise ValueError(
                f"Score key mismatch: missing_in_cloud={missing_in_cloud}, "
                f"missing_in_local={missing_in_local}."
            )
        for key in sorted(local_keys):
            pairs.append((str(key), float(local_scores[key]), float(cloud_scores[key])))
    elif not isinstance(local_scores, Mapping) and not isinstance(cloud_scores, Mapping):
        if len(local_scores) != len(cloud_scores):
            raise ValueError(
                f"Score sequence length mismatch: local={len(local_scores)}, "
                f"cloud={len(cloud_scores)}."
            )
        for idx, (loc, cld) in enumerate(zip(local_scores, cloud_scores)):
            pairs.append((f"[{idx}]", float(loc), float(cld)))
    else:
        raise TypeError("local_scores and cloud_scores must both be mappings or both be sequences.")

    max_observed = 0.0
    failing_keys: list[str] = []
    failure_details: list[str] = []

    for label, loc, cld in pairs:
        if math.isnan(loc) or math.isnan(cld) or math.isinf(loc) or math.isinf(cld):
            failing_keys.append(label)
            failure_details.append(f"{label}: non-finite values (local={loc}, cloud={cld})")
            max_observed = float("inf")
            continue
        delta = abs(loc - cld)
        if delta > max_observed:
            max_observed = delta
        if delta > max_delta:
            failing_keys.append(label)
            failure_details.append(
                f"{label}: local={loc:.16g}, cloud={cld:.16g}, delta={delta:.3e} > {max_delta:.3e}"
            )

    if failing_keys:
        joined = "; ".join(failure_details[:5])
        raise AssertionError(
            f"Score parity check failed on {len(failing_keys)}/{len(pairs)} entries: {joined}"
        )

    return ScoreParityReport(
        passed=True,
        compared_count=len(pairs),
        max_observed_delta=max_observed,
        max_allowed_delta=max_delta,
        failing_keys=(),
    )
