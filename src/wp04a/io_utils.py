"""Shared atomic I/O, governance exceptions, table metadata, and hashing utilities for WP04-A."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from wp03.io_utils import (
    AuditError as _WP03AuditError,
    CheckpointError as _WP03CheckpointError,
    GovernanceError as _WP03GovernanceError,
    WP03Error,
    compute_dict_sha256,
    data_source_label,
    enforce_wp03_runtime,
    load_oof_csv,
    read_json,
    safe_child,
    sanitize_json_value,
    write_csv_atomic,
    write_json,
    write_npz_atomic,
)


class WP04AError(WP03Error):
    """Base error for Work Package 04-A pipeline and verification failures."""


class AuditError(_WP03AuditError):
    """Raised when WP01-WP03 provenance, timing, cohort, or holdout audit checks fail."""


class GovernanceError(_WP03GovernanceError):
    """Raised on data governance, isolation, privacy, or holdout sealing violations."""


class CheckpointError(_WP03CheckpointError):
    """Raised when resume provenance mismatches or stage checkpoints are corrupted."""


class ApprovalError(WP04AError):
    """Raised when required human scientific or freeze approval is missing, invalid, or bypassed."""


REQUIRED_TABLE_METADATA_COLS = (
    "data_source_status",
    "evaluation_scope",
    "applicable_cohort",
    "candidate_configuration",
    "exploratory_status",
    "result_availability",
    "statistical_limitations",
)


def enforce_wp04a_runtime() -> None:
    """Enforce headless offline plotting and bounded single-thread BLAS/OpenMP execution."""
    enforce_wp03_runtime()


def add_table_metadata(
    df: pd.DataFrame,
    *,
    data_source: str,
    evaluation_scope: str,
    applicable_cohort: str | list[str],
    candidate_configuration: str | list[str],
    exploratory_status: str | list[str],
    result_availability: str | list[str],
    statistical_limitations: str | list[str],
) -> pd.DataFrame:
    """Attach mandatory scientific reporting metadata columns to every WP04-A table."""
    out = df.copy()
    out["data_source_status"] = data_source
    out["evaluation_scope"] = evaluation_scope
    out["applicable_cohort"] = applicable_cohort
    out["candidate_configuration"] = candidate_configuration
    out["exploratory_status"] = exploratory_status
    out["result_availability"] = result_availability
    out["statistical_limitations"] = statistical_limitations
    return out


__all__ = [
    "ApprovalError",
    "AuditError",
    "CheckpointError",
    "GovernanceError",
    "REQUIRED_TABLE_METADATA_COLS",
    "WP04AError",
    "add_table_metadata",
    "compute_dict_sha256",
    "data_source_label",
    "enforce_wp04a_runtime",
    "load_oof_csv",
    "read_json",
    "safe_child",
    "sanitize_json_value",
    "write_csv_atomic",
    "write_json",
    "write_npz_atomic",
]
