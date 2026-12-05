"""Shared atomic I/O, JSON sanitization, runtime isolation, and hashing utilities for WP03."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cohort_definition.governance import enforce_offline_runtime


class WP03Error(RuntimeError):
    """Base error for Work Package 03 pipeline and validation failures."""


class AuditError(WP03Error):
    """Raised when Experiment E07 integrity/alignment/provenance audit fails."""


class CalibrationLeakageError(WP03Error):
    """Raised whenever calibrator fitting and evaluation overlap or leak."""


class GovernanceError(WP03Error):
    """Raised on data governance, isolation, or holdout protection violations."""


class CheckpointError(WP03Error):
    """Raised when resume provenance mismatches or checkpoints are corrupted."""


def enforce_wp03_runtime() -> None:
    """Enforce headless offline plotting and bounded single-thread BLAS/OpenMP execution."""
    enforce_offline_runtime()
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert numpy/Path values and non-finite floats into strict JSON-safe objects."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json_value(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return str(obj)


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> Path:
    """Atomically write strict JSON with sorted keys and sanitized non-finite handling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = sanitize_json_value(value)
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def write_csv_atomic(df: pd.DataFrame, path: Path) -> Path:
    """Atomically write a DataFrame to UTF-8 CSV without index."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)
    return path


def write_npz_atomic(path: Path, **arrays: Any) -> Path:
    """Atomically write compressed numpy arrays."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)
    return path


def safe_child(root: Path, rel: str | Path) -> Path:
    """Resolve a child path and reject directory traversal outside root."""
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise GovernanceError(f"Artifact path escapes root: {rel}")
    return path


def compute_dict_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 digest of a JSON-serializable structure."""
    encoded = json.dumps(
        sanitize_json_value(obj), sort_keys=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def data_source_label(mode: str) -> str:
    """Map execution data_mode to mandatory table provenance label."""
    if mode == "restricted_local":
        return "actual_protected"
    if mode == "synthetic":
        return "synthetic_fixture"
    raise ValueError(f"Unsupported data_mode: {mode!r}")


def load_oof_csv(path: Path) -> pd.DataFrame:
    """Load an OOF CSV while preserving string patient IDs and strict numeric types."""
    df = pd.read_csv(path, dtype={"patient_id": str}, keep_default_na=False)
    required = ["row_index", "patient_id", "y", "p", "fold"]
    if list(df.columns) != required:
        raise AuditError(f"Unexpected OOF columns in {path.name}: {list(df.columns)}")
    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    df["row_index"] = pd.to_numeric(df["row_index"], errors="raise").astype(int)
    df["y"] = pd.to_numeric(df["y"], errors="raise").astype(int)
    df["p"] = pd.to_numeric(df["p"], errors="raise").astype(float)
    df["fold"] = pd.to_numeric(df["fold"], errors="raise").astype(int)
    return df
