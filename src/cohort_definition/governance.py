"""Fail-closed governance, isolation validation, privacy-safe logging, and immutability checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cohort_definition.config import Phase03GovernanceConfig
from dataset_inspection.governance import (
    RestrictedDataError,
    RestrictedSafeLogger,
    enforce_offline_runtime,
    sanitize_exception,
    snapshot_input_checksums,
    verify_inputs_unmodified,
)

CLOUD_SYNC_INDICATORS = (
    "onedrive",
    "dropbox",
    "google drive",
    "googledrive",
    "iclouddrive",
    "icloud drive",
    "box sync",
    "nextcloud",
    "sharepoint",
)

PLACEHOLDER_TOKENS = (
    "path_to_external_protected",
    "<protected_",
)


def _is_within(child: Path, parent: Path) -> bool:
    """Return True if child equals or resides inside parent."""
    c_res = child.resolve()
    p_res = parent.resolve()
    return c_res == p_res or p_res in c_res.parents


def _has_cloud_sync_segment(path: Path) -> str | None:
    """Detect common cloud-synchronized directory segments in a path."""
    lower_parts = [part.lower() for part in path.resolve().parts]
    for part in lower_parts:
        for indicator in CLOUD_SYNC_INDICATORS:
            if indicator in part:
                return indicator
    return None


def _is_placeholder_path(path: Path) -> bool:
    """Return True if path still contains an unconfigured template placeholder."""
    low = str(path).lower()
    return any(tok in low for tok in PLACEHOLDER_TOKENS)


def validate_execution_isolation(
    data_dir: Path,
    output_dir: Path,
    project_root: Path,
    governance: Phase03GovernanceConfig,
) -> dict[str, Any]:
    """Validate input/output isolation and fail closed in restricted_local mode when unsafe."""
    resolved_data = data_dir.resolve()
    resolved_output = output_dir.resolve()
    resolved_project = project_root.resolve()
    workspace_parent = resolved_project.parent.resolve()

    data_inside_project = _is_within(resolved_data, resolved_project)
    data_inside_workspace_parent = _is_within(resolved_data, workspace_parent)
    output_inside_project = _is_within(resolved_output, resolved_project)
    output_inside_workspace_parent = _is_within(resolved_output, workspace_parent)
    overlapping_io = _is_within(resolved_output, resolved_data) or _is_within(
        resolved_data, resolved_output
    )

    data_placeholder = _is_placeholder_path(data_dir)
    output_placeholder = _is_placeholder_path(output_dir)
    data_cloud = _has_cloud_sync_segment(resolved_data) if governance.reject_cloud_sync_paths else None
    output_cloud = (
        _has_cloud_sync_segment(resolved_output) if governance.reject_cloud_sync_paths else None
    )

    violations: list[str] = []
    if governance.data_mode == "restricted_local":
        if data_placeholder or output_placeholder:
            violations.append(
                "Restricted execution requires explicit external --data-dir and --output-dir paths; "
                "template placeholders are rejected."
            )
        if not governance.allow_workspace_override and (
            data_inside_project or data_inside_workspace_parent
        ):
            violations.append(
                "Restricted data_dir resides inside or adjacent to the AI-indexed workspace. "
                "Relocate restricted PhysioNet data to a protected external directory."
            )
        if not governance.allow_workspace_override and (
            output_inside_project or output_inside_workspace_parent
        ):
            violations.append(
                "Restricted output_dir resides inside or adjacent to the AI-indexed workspace. "
                "Direct actual-data outputs to a protected external directory outside AI indexing."
            )
        if overlapping_io:
            violations.append(
                "output_dir overlaps with data_dir; outputs must never be written inside the raw dataset directory."
            )
        if data_cloud is not None:
            violations.append(
                f"Restricted data_dir appears inside a cloud-synchronized path ({data_cloud})."
            )
        if output_cloud is not None:
            violations.append(
                f"Restricted output_dir appears inside a cloud-synchronized path ({output_cloud})."
            )

    isolation_verified = len(violations) == 0
    if governance.data_mode == "restricted_local" and governance.fail_closed_isolation and not isolation_verified:
        raise RestrictedDataError(
            "FAIL-CLOSED GOVERNANCE ABORT: " + " | ".join(violations)
        )

    return {
        "data_mode": governance.data_mode,
        "fail_closed_isolation": governance.fail_closed_isolation,
        "data_inside_project_root": data_inside_project,
        "data_inside_workspace_parent": data_inside_workspace_parent,
        "output_inside_project_root": output_inside_project,
        "output_inside_workspace_parent": output_inside_workspace_parent,
        "overlapping_input_output": overlapping_io,
        "data_cloud_sync_detected": data_cloud,
        "output_cloud_sync_detected": output_cloud,
        "placeholder_path_detected": data_placeholder or output_placeholder,
        "isolation_verified": isolation_verified,
        "violations": violations,
        "governance_note": (
            "Path-based isolation checks alone do not guarantee OS permissions, network isolation, "
            "or backup exclusion; verify host firewall, disk permissions, and cloud-sync settings."
        ),
    }


__all__ = [
    "RestrictedDataError",
    "RestrictedSafeLogger",
    "enforce_offline_runtime",
    "sanitize_exception",
    "snapshot_input_checksums",
    "validate_execution_isolation",
    "verify_inputs_unmodified",
]
