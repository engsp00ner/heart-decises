"""Hard scientific approval and frozen artifact integrity gate for Phase 04 and Phase 05."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from cohort_definition.approval import PLACEHOLDER_REVIEWER_TOKENS, RESEARCH_DECISION_SPECS
from cohort_definition.config import Phase03GovernanceConfig
from cohort_definition.governance import RestrictedDataError
from cohort_definition.leakage_firewall import LeakageFirewallError, is_hard_prohibited_column
from dataset_inspection.config import compute_file_sha256


class ApprovalGateError(RuntimeError):
    """Raised whenever Phase 04/05 execution is attempted without valid frozen scientific approval."""


def verify_scientific_approval_and_freeze(
    wp01_dir: Path,
    governance: Phase03GovernanceConfig,
) -> dict[str, Any]:
    """Fail closed unless genuine approval manifest, approved feature sets, and frozen artifact hashes verify."""
    wp01_dir = wp01_dir.resolve()
    approval_manifest_path = wp01_dir / "approval" / "scientific_approval_manifest.json"
    frozen_manifest_path = wp01_dir / "frozen" / "frozen_dataset_manifest.json"
    fs_a_path = wp01_dir / "frozen" / "feature_sets" / "FS_A_approved.json"
    fs_b_path = wp01_dir / "frozen" / "feature_sets" / "FS_B_approved.json"

    for p in (approval_manifest_path, frozen_manifest_path, fs_a_path, fs_b_path):
        if not p.is_file():
            raise ApprovalGateError(
                f"SCIENTIFIC APPROVAL GATE BLOCKED: Required frozen/approval artifact missing: {p}"
            )

    approval_manifest = json.loads(approval_manifest_path.read_text(encoding="utf-8"))
    frozen_manifest = json.loads(frozen_manifest_path.read_text(encoding="utf-8"))
    fs_a = json.loads(fs_a_path.read_text(encoding="utf-8"))
    fs_b = json.loads(fs_b_path.read_text(encoding="utf-8"))

    if approval_manifest.get("approval_status") != "APPROVED":
        raise ApprovalGateError("Approval manifest approval_status is not 'APPROVED'.")

    is_synthetic_approval = bool(approval_manifest.get("synthetic_test_approval", False))
    if governance.data_mode == "restricted_local" and is_synthetic_approval:
        raise RestrictedDataError(
            "GOVERNANCE ABORT: Synthetic test approval is strictly prohibited in restricted_local mode."
        )

    reviewer = str(approval_manifest.get("reviewer_identity", "")).strip()
    if reviewer.lower() in PLACEHOLDER_REVIEWER_TOKENS or len(reviewer) < 3:
        raise ApprovalGateError(f"Invalid reviewer_identity in approval manifest: {reviewer!r}")
    try:
        date.fromisoformat(str(approval_manifest.get("approval_date", "")).strip())
    except ValueError as exc:
        raise ApprovalGateError("Invalid or missing ISO approval_date in approval manifest.") from exc

    decisions_by_id = {d["decision_id"]: d for d in approval_manifest.get("decisions", [])}
    for spec in RESEARCH_DECISION_SPECS:
        d = decisions_by_id.get(spec.decision_id)
        if not d or d.get("reviewer_decision") not in {"APPROVED", "APPROVED_WITH_MODIFICATION"}:
            raise ApprovalGateError(
                f"Research decision {spec.decision_id} is not explicitly approved."
            )

    for fs_name, fs_spec in (("FS-A", fs_a), ("FS-B", fs_b)):
        if fs_spec.get("scientific_approval_status") != "APPROVED":
            raise ApprovalGateError(f"{fs_name} scientific_approval_status is not 'APPROVED'.")
        if fs_spec.get("ready_for_actual_modeling") is not True:
            raise ApprovalGateError(f"{fs_name} ready_for_actual_modeling is not True.")
        if governance.data_mode == "restricted_local" and bool(fs_spec.get("synthetic_test_approval", False)):
            raise RestrictedDataError(f"{fs_name} carries synthetic_test_approval=true under restricted_local.")
        bad = [c for c in fs_spec.get("allowlist_columns", []) if is_hard_prohibited_column(c)]
        if bad:
            raise LeakageFirewallError(f"Prohibited columns present in approved {fs_name}: {bad}")

    fs_a_cols = list(fs_a.get("allowlist_columns", []))
    fs_b_cols = list(fs_b.get("allowlist_columns", []))
    if not fs_a_cols or not fs_b_cols:
        raise ApprovalGateError("Approved FS-A and FS-B must both contain at least one predictor.")
    if not set(fs_a_cols).issubset(set(fs_b_cols)):
        raise ApprovalGateError("Approved FS-A must be a subset of approved FS-B.")

    # Verify SHA-256 hashes of every frozen artifact on disk
    recorded_hashes: dict[str, str] = dict(frozen_manifest.get("frozen_artifact_hashes", {}))
    if not recorded_hashes:
        raise ApprovalGateError("frozen_dataset_manifest.json contains no frozen_artifact_hashes.")

    verified_hashes: dict[str, str] = {}
    frozen_dir = wp01_dir / "frozen"
    for rel_path, expected_sha in sorted(recorded_hashes.items()):
        target = frozen_dir / rel_path
        if not target.is_file():
            raise ApprovalGateError(f"Frozen artifact missing from disk: {target}")
        actual_sha = compute_file_sha256(target)
        if actual_sha != expected_sha:
            raise ApprovalGateError(
                f"FROZEN ARTIFACT HASH MISMATCH for {rel_path}: expected {expected_sha}, observed {actual_sha}"
            )
        verified_hashes[rel_path] = actual_sha

    return {
        "gate_passed": True,
        "dataset_version": frozen_manifest.get("dataset_version"),
        "feature_set_version": frozen_manifest.get("feature_set_version"),
        "approval_manifest": approval_manifest,
        "frozen_manifest": frozen_manifest,
        "fs_a_spec": fs_a,
        "fs_b_spec": fs_b,
        "approved_fs_a": fs_a_cols,
        "approved_fs_b": fs_b_cols,
        "verified_hashes": verified_hashes,
    }


def load_verified_frozen_cohort(
    wp01_dir: Path,
    cohort_key: str,
    governance: Phase03GovernanceConfig,
    *,
    gate_result: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a verified frozen cohort CSV after checking approval gate and column allowlist."""
    verified = gate_result or verify_scientific_approval_and_freeze(wp01_dir, governance)
    cohort_path = wp01_dir.resolve() / "frozen" / "cohorts" / f"{cohort_key}_frozen.csv"
    if not cohort_path.is_file():
        raise FileNotFoundError(f"Frozen cohort CSV not found: {cohort_path}")

    df = pd.read_csv(cohort_path, dtype=str, keep_default_na=False)
    pid_col = verified["frozen_manifest"].get("patient_id_column", "inpatient.number")
    tgt_col = verified["frozen_manifest"].get("target_column", "re.admission.within.28.days")
    expected_cols = [pid_col, tgt_col] + verified["approved_fs_b"]
    if list(df.columns) != expected_cols:
        raise LeakageFirewallError(
            f"Frozen cohort {cohort_key} columns do not match approved FS-B allowlist order."
        )
    if df[pid_col].duplicated().any():
        raise ValueError(f"Duplicate patient IDs found in frozen cohort {cohort_key}.")
    return df, verified
