"""Fail-closed WP01, WP02, and WP03 provenance verification, candidate preservation, and dev-split loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cohort_definition.config import Phase03GovernanceConfig
from cohort_definition.governance import validate_execution_isolation
from dataset_inspection.config import compute_file_sha256
from preprocessing.splitting import load_development_dataset
from wp03.io_utils import (
    AuditError as _WP03AuditError,
    CheckpointError as _WP03CheckpointError,
    GovernanceError as _WP03GovernanceError,
)
from wp03.registry import load_wp01_and_wp02_inputs
from wp04a.io_utils import (
    AuditError,
    CheckpointError,
    GovernanceError,
    compute_dict_sha256,
    enforce_wp04a_runtime,
    load_oof_csv,
    read_json,
    safe_child,
)


def _track(tracked: dict[str, str], path: Path) -> str:
    resolved = str(path.resolve())
    digest = compute_file_sha256(path)
    tracked[resolved] = digest
    return digest


def _resolve_relative_input(path_str: str, base_dir: Path, tracked: dict[str, str], markers: tuple[str, ...]) -> Path:
    recorded = Path(path_str)
    resolved_str = str(recorded.resolve())
    if resolved_str in tracked:
        return recorded.resolve()
    parts = recorded.parts
    for marker in markers:
        if marker in parts:
            idx = len(parts) - 1 - parts[::-1].index(marker)
            candidate = safe_child(base_dir, Path(*parts[idx:]))
            if candidate.is_file():
                return candidate.resolve()
    # Try leaf name inside base_dir
    leaf = safe_child(base_dir, recorded.name)
    if leaf.is_file():
        return leaf.resolve()
    raise AuditError(f"Provenance references missing or untracked file: {recorded.name}")


def _verify_preserved_candidates(
    candidate_registry: dict[str, Any],
    config: dict[str, Any],
) -> None:
    expected = config["preserved_candidates"]
    found = candidate_registry.get("candidates", [])
    if [c.get("candidate_id") for c in found] != [c["candidate_id"] for c in expected]:
        raise AuditError("WP03 candidate_registry candidate IDs do not match C01-C04")
    for exp_c, got_c in zip(expected, found):
        for field in ("candidate_id", "wp02_experiment_id", "model_family", "feature_set", "predictor_configuration", "method", "k", "optimize"):
            if got_c.get(field) != exp_c.get(field):
                raise AuditError(
                    f"Preserved candidate {exp_c['candidate_id']} mismatch on field {field!r}: "
                    f"expected {exp_c.get(field)!r}, got {got_c.get(field)!r}"
                )


def load_sensitivity_development_splits(
    wp01_bundle: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Load strictly development-partition sensitivity cohorts without touching sealed holdout files."""
    p4_dir: Path = wp01_bundle["p4_dir"]
    split_manifest = wp01_bundle["split_manifest"]
    pid_col = wp01_bundle["pid_col"]
    tgt_col = wp01_bundle["target_col"]
    primary_dev_df: pd.DataFrame = wp01_bundle["dev_df"]
    primary_y_by_pid = dict(
        zip(primary_dev_df[pid_col].astype(str).str.strip().tolist(), wp01_bundle["y"].tolist())
    )
    primary_dev_pids = set(primary_y_by_pid.keys())
    expected_cols = list(primary_dev_df.columns)

    # Confirm sealed holdout remains unopened before loading any sensitivity split.
    hold_log = safe_child(p4_dir, "splits/holdout_sealed/holdout_access_audit.log")
    if hold_log.exists() or split_manifest.get("holdout_sealed") is not True:
        raise GovernanceError("Holdout sealing violated; refusing to load sensitivity splits")

    sens_splits: dict[str, dict[str, Any]] = {
        "cohort_A": {
            "cohort_key": "cohort_A",
            "dev_df": primary_dev_df,
            "y": wp01_bundle["y"],
            "pids": primary_dev_df[pid_col].astype(str).str.strip().to_numpy(),
            "patient_set": primary_dev_pids,
        }
    }

    for c_key in config["sensitivity_cohorts"]:
        rel = f"splits/development/{c_key}_development.csv"
        dev_path = safe_child(p4_dir, rel)
        expected_sha = split_manifest.get("artifact_hashes", {}).get(rel)
        if not dev_path.is_file() or not expected_sha:
            raise AuditError(f"Missing sensitivity development split or hash for {c_key}")
        actual_sha = _track(wp01_bundle["tracked_hashes"], dev_path)
        if actual_sha != expected_sha:
            raise AuditError(f"Sensitivity development split hash mismatch for {c_key}")

        sdf = load_development_dataset(p4_dir, cohort_key=c_key)
        sdf[pid_col] = sdf[pid_col].astype(str).str.strip()
        if list(sdf.columns) != expected_cols:
            raise AuditError(f"Sensitivity cohort {c_key} columns mismatch Cohort A allowlist")
        if sdf[pid_col].duplicated().any():
            raise AuditError(f"Duplicate patient IDs found in sensitivity development split {c_key}")

        s_pids = sdf[pid_col].tolist()
        s_pid_set = set(s_pids)
        if not s_pid_set.issubset(primary_dev_pids):
            raise GovernanceError(
                f"Sensitivity development split {c_key} contains patients outside primary development split (holdout exposure risk)!"
            )
        raw_y = pd.to_numeric(sdf[tgt_col], errors="raise")
        if not raw_y.isin([0, 1]).all():
            raise AuditError(f"Invalid binary target values in {c_key}_development.csv")
        y_vec = raw_y.to_numpy(dtype=int)
        for p, y_val in zip(s_pids, y_vec.tolist()):
            if primary_y_by_pid[p] != y_val:
                raise AuditError(f"Outcome discrepancy between Cohort A and {c_key} for development patient")

        sens_splits[c_key] = {
            "cohort_key": c_key,
            "dev_df": sdf,
            "y": y_vec,
            "pids": np.asarray(s_pids, dtype=object),
            "patient_set": s_pid_set,
        }

    return sens_splits


def load_and_verify_wp01_wp02_wp03(
    wp01_dir: Path,
    wp02_dir: Path,
    wp03_dir: Path,
    output_dir: Path,
    mode: str,
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify governance, holdout sealing, and WP01/WP02/WP03 provenance & immutability."""
    enforce_wp04a_runtime()
    wp01_dir = Path(wp01_dir).resolve()
    wp02_dir = Path(wp02_dir).resolve()
    wp03_dir = Path(wp03_dir).resolve()
    output_dir = Path(output_dir).resolve()
    project_root = Path(__file__).resolve().parents[2]

    for name, src_dir in (("WP01", wp01_dir), ("WP02", wp02_dir), ("WP03", wp03_dir)):
        if output_dir == src_dir or output_dir.is_relative_to(src_dir):
            raise GovernanceError(f"WP04-A output must not reside inside or overwrite {name}")

    governance = Phase03GovernanceConfig(
        data_mode=mode,
        fail_closed_isolation=mode == "restricted_local",
        allow_workspace_override=mode == "synthetic",
    )
    if mode == "restricted_local":
        required_root = Path(config["protected_output_root"]).resolve()
        if not output_dir.is_relative_to(required_root):
            raise GovernanceError("Actual WP04-A outputs must remain under protected WP04-A directory")
        validate_execution_isolation(wp03_dir, output_dir, project_root, governance)

    # Reuse WP03 fail-closed WP01 & WP02 provenance verification (also validates WP01/WP02 isolation).
    try:
        wp01_bundle, wp02_bundle = load_wp01_and_wp02_inputs(
            wp01_dir, wp02_dir, output_dir, mode, config
        )
    except _WP03GovernanceError as exc:
        raise GovernanceError(str(exc)) from exc
    except _WP03AuditError as exc:
        raise AuditError(str(exc)) from exc
    except _WP03CheckpointError as exc:
        raise CheckpointError(str(exc)) from exc

    # Load and track extra WP01 metadata needed by E14/E15/E16
    approval_reg_path = safe_child(wp01_dir, "approval/clinical_feature_approval_register.csv")
    if not approval_reg_path.is_file():
        raise AuditError("Missing WP01 approval/clinical_feature_approval_register.csv")
    _track(wp01_bundle["tracked_hashes"], approval_reg_path)
    wp01_bundle["approval_register_df"] = pd.read_csv(
        approval_reg_path, dtype=str, keep_default_na=False
    )
    _track(wp01_bundle["tracked_hashes"], safe_child(wp01_dir, "approval/scientific_approval_manifest.json"))
    wp01_bundle["approval_manifest"] = read_json(safe_child(wp01_dir, "approval/scientific_approval_manifest.json"))

    early_audit_path = wp01_dir / "approval_package" / "early_event_sensitivity_audit.json"
    if early_audit_path.is_file():
        _track(wp01_bundle["tracked_hashes"], early_audit_path)
        wp01_bundle["early_event_audit"] = read_json(early_audit_path)
    else:
        wp01_bundle["early_event_audit"] = None

    # Load sensitivity cohort development splits (never holdout!)
    wp01_bundle["sensitivity_splits"] = load_sensitivity_development_splits(wp01_bundle, config)

    # Track optional WP02 stability files used in E18/E19
    for opt_rel in (
        "T01_FS_A_baseline.csv",
        "T02_FS_B_baseline.csv",
        "T05_feature_stability.csv",
        "stability_pairwise_descriptive.csv",
        "shap_ranking_logistic_regression.csv",
        "checkpoints/E04_logistic_regression_mi_30/details.json",
        "checkpoints/E04_logistic_regression_shap_30/details.json",
        "checkpoints/E01_FS_B_prevalence_baseline/oof.csv",
        "checkpoints/E01_FS_A_logistic_regression/oof.csv",
    ):
        p_opt = wp02_dir / opt_rel
        if p_opt.is_file():
            _track(wp02_bundle["tracked_hashes"], p_opt)

    # WP03 provenance & verification gate
    tracked_wp03: dict[str, str] = {}
    required_wp03 = (
        "verification/verification.json",
        "manifest.json",
        "provenance.json",
        "candidate_registry/candidate_registry.json",
        "integrity_audit/e07_audit_report.json",
        "discrimination/e08_discrimination_summary.json",
        "discrimination/e08_bootstrap_replicates.npz",
        "calibration/e09_calibration_summary.json",
        "paired_comparisons/e10_paired_comparisons.json",
        "decision_curves/e11_decision_curve_summary.json",
        "decision_curves/e11_decision_curve_grid.csv",
        "feature_stability/e12_stability_report.json",
        "feature_stability/e12_per_feature_stability.csv",
        "feature_stability/e12_method_stability_summary.csv",
        "feature_stability/e12_l1_primary_fold_rankings.csv",
        "tables/T08_shortlisted_candidate_registry.csv",
        "tables/T09_development_discrimination_ci.csv",
        "tables/T10_calibration_metrics_before_after.csv",
        "tables/T11_paired_model_comparisons.csv",
        "tables/T12_decision_curve_net_benefit_summary.csv",
        "tables/T13_reduced_feature_selection_stability.csv",
        "tables/T14_final_development_candidate_assessment.csv",
        "tables/T15_wp04_scientific_handoff.csv",
        "wp04_handoff/wp04_handoff.json",
    )
    for rel in required_wp03:
        p = safe_child(wp03_dir, rel)
        if not p.is_file():
            raise AuditError(f"Required WP03 artifact missing: {rel}")
        _track(tracked_wp03, p)

    wp03_ver = read_json(wp03_dir / "verification" / "verification.json")
    if wp03_ver.get("passed") is not True or wp03_ver.get("errors"):
        raise AuditError("WP03 standalone verification has not passed cleanly")

    wp03_man = read_json(wp03_dir / "manifest.json")
    if wp03_man.get("data_mode") != mode:
        raise GovernanceError("WP03 data_mode mismatch")
    if wp03_man.get("holdout_accessed") is not False or wp03_man.get("holdout_scored") is not False:
        raise GovernanceError("WP03 reported holdout access violation")
    if wp03_man.get("inputs_unmodified") is not True:
        raise AuditError("WP03 reported inputs_unmodified=False")

    for rel, expected_sha in wp03_man.get("artifacts", {}).items():
        art_path = safe_child(wp03_dir, rel)
        if not art_path.is_file():
            raise AuditError(f"WP03 manifest artifact missing: {rel}")
        actual_sha = _track(tracked_wp03, art_path)
        if actual_sha != expected_sha:
            raise AuditError(f"WP03 manifest artifact hash mismatch: {rel}")

    wp03_prov = read_json(wp03_dir / "provenance.json")
    if wp03_prov.get("data_mode") != mode:
        raise GovernanceError("WP03 provenance data_mode mismatch")
    if wp03_prov.get("config", {}).get("protocol_version") != config["protocol_version"]:
        raise AuditError("WP03 protocol version mismatch")

    # Cross-check WP03 recorded WP01 & WP02 hashes against on-disk WP01 & WP02
    for wp01_str, expected_sha in wp03_prov.get("wp01_inputs", {}).items():
        matched = _resolve_relative_input(
            wp01_str, wp01_dir, wp01_bundle["tracked_hashes"], ("approval", "frozen", "phase_04")
        )
        if _track(wp01_bundle["tracked_hashes"], matched) != expected_sha:
            raise AuditError(f"WP03 provenance WP01 input hash mismatch: {matched.name}")
    for wp02_str, expected_sha in wp03_prov.get("wp02_inputs", {}).items():
        matched = _resolve_relative_input(
            wp02_str, wp02_dir, wp02_bundle["tracked_hashes"], ("checkpoints",)
        )
        if _track(wp02_bundle["tracked_hashes"], matched) != expected_sha:
            raise AuditError(f"WP03 provenance WP02 input hash mismatch: {matched.name}")

    e07_report = read_json(wp03_dir / "integrity_audit" / "e07_audit_report.json")
    if e07_report.get("overall_passed") is not True or e07_report.get("hard_failures"):
        raise AuditError("WP03 E07 audit did not pass cleanly")

    cand_registry = read_json(wp03_dir / "candidate_registry" / "candidate_registry.json")
    _verify_preserved_candidates(cand_registry, config)

    # Load cached WP03 OOF predictions (uncalibrated + nested calibrated) and verify hashes & alignment
    dev_pids = wp01_bundle["dev_df"][wp01_bundle["pid_col"]].astype(str).str.strip().tolist()
    dev_y = wp01_bundle["y"]
    oof_predictions: dict[str, dict[str, pd.DataFrame]] = {}
    details_by_cand: dict[str, list[dict[str, Any]]] = {}

    for entry in cand_registry["candidates"]:
        cid = entry["candidate_id"]
        art_loc = entry["artifact_locations"]
        oof_path_raw = Path(art_loc["oof_path"])
        if not oof_path_raw.is_file():
            # Resolve relative to wp02_dir or wp03_dir
            base_lookup = wp03_dir if art_loc.get("reconstructed") else wp02_dir
            markers = ("reconstructed_candidates", "checkpoints")
            oof_path_raw = _resolve_relative_input(str(oof_path_raw), base_lookup, tracked_wp03, markers)
        details_path_raw = Path(art_loc["details_path"])
        if not details_path_raw.is_file():
            base_lookup = wp03_dir if art_loc.get("reconstructed") else wp02_dir
            details_path_raw = _resolve_relative_input(str(details_path_raw), base_lookup, tracked_wp03, ("reconstructed_candidates", "checkpoints"))

        if compute_file_sha256(oof_path_raw) != entry["model_and_config_hashes"]["oof_csv_sha256"]:
            raise AuditError(f"WP03 candidate {cid} base OOF hash mismatch")
        if compute_file_sha256(details_path_raw) != entry["model_and_config_hashes"]["details_json_sha256"]:
            raise AuditError(f"WP03 candidate {cid} details JSON hash mismatch")

        if art_loc.get("reconstructed"):
            _track(tracked_wp03, oof_path_raw)
            _track(tracked_wp03, details_path_raw)
        else:
            _track(wp02_bundle["tracked_hashes"], oof_path_raw)
            _track(wp02_bundle["tracked_hashes"], details_path_raw)

        details_by_cand[cid] = read_json(details_path_raw)
        oof_predictions[cid] = {}
        for state in ("uncalibrated", "nested_sigmoid", "nested_isotonic"):
            p_path = safe_child(wp03_dir, f"calibration/predictions/{cid}_{state}_oof.csv")
            _track(tracked_wp03, p_path)
            odf = load_oof_csv(p_path)
            if odf["patient_id"].tolist() != dev_pids or not np.array_equal(odf["y"].to_numpy(dtype=int), dev_y):
                raise AuditError(f"WP03 OOF patient/outcome alignment mismatch for {cid} ({state})")
            oof_predictions[cid][state] = odf

    with np.load(wp03_dir / "discrimination" / "e08_bootstrap_replicates.npz", allow_pickle=False) as npz:
        wp03_boot_indices = np.asarray(npz["bootstrap_indices"], dtype=int)
        wp03_boot_arrays = {
            cid: {
                m: np.asarray(npz[f"{cid}__{m}"], dtype=float)
                for m in ("average_precision", "auroc", "brier", "log_loss")
            }
            for cid in [c["candidate_id"] for c in config["preserved_candidates"]]
        }

    wp03_bundle = {
        "wp03_dir": wp03_dir,
        "verification": wp03_ver,
        "manifest": wp03_man,
        "provenance": wp03_prov,
        "candidate_registry": cand_registry,
        "e07_report": e07_report,
        "e08_summary": read_json(wp03_dir / "discrimination" / "e08_discrimination_summary.json"),
        "e09_summary": read_json(wp03_dir / "calibration" / "e09_calibration_summary.json"),
        "e10_comparisons": read_json(wp03_dir / "paired_comparisons" / "e10_paired_comparisons.json"),
        "e11_summary": read_json(wp03_dir / "decision_curves" / "e11_decision_curve_summary.json"),
        "e11_grid_df": pd.read_csv(wp03_dir / "decision_curves" / "e11_decision_curve_grid.csv"),
        "e12_report": read_json(wp03_dir / "feature_stability" / "e12_stability_report.json"),
        "e12_per_feature_df": pd.read_csv(wp03_dir / "feature_stability" / "e12_per_feature_stability.csv"),
        "e12_method_summary_df": pd.read_csv(wp03_dir / "feature_stability" / "e12_method_stability_summary.csv"),
        "e12_primary_rankings_df": pd.read_csv(wp03_dir / "feature_stability" / "e12_l1_primary_fold_rankings.csv"),
        "t08_df": pd.read_csv(wp03_dir / "tables" / "T08_shortlisted_candidate_registry.csv"),
        "t09_df": pd.read_csv(wp03_dir / "tables" / "T09_development_discrimination_ci.csv"),
        "t10_df": pd.read_csv(wp03_dir / "tables" / "T10_calibration_metrics_before_after.csv"),
        "t11_df": pd.read_csv(wp03_dir / "tables" / "T11_paired_model_comparisons.csv"),
        "t12_df": pd.read_csv(wp03_dir / "tables" / "T12_decision_curve_net_benefit_summary.csv"),
        "t13_df": pd.read_csv(wp03_dir / "tables" / "T13_reduced_feature_selection_stability.csv"),
        "t14_df": pd.read_csv(wp03_dir / "tables" / "T14_final_development_candidate_assessment.csv"),
        "t15_df": pd.read_csv(wp03_dir / "tables" / "T15_wp04_scientific_handoff.csv"),
        "handoff": read_json(wp03_dir / "wp04_handoff" / "wp04_handoff.json"),
        "oof_predictions": oof_predictions,
        "details_by_cand": details_by_cand,
        "boot_indices": wp03_boot_indices,
        "boot_arrays": wp03_boot_arrays,
        "tracked_hashes": tracked_wp03,
        "wp03_cfg_sha256": compute_dict_sha256(wp03_prov["config"]),
    }
    return wp01_bundle, wp02_bundle, wp03_bundle
