"""Versioned immutable shortlisted candidate registry and fail-closed WP01/WP02 input loader."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from cohort_definition.config import Phase03GovernanceConfig
from cohort_definition.governance import validate_execution_isolation
from dataset_inspection.config import compute_file_sha256
from experiments.core import metrics as wp02_metrics, validate_folds
from experiments.pipeline import Runner as WP02Runner
from preprocessing.approval_gate import verify_scientific_approval_and_freeze
from preprocessing.feature_types import FeatureTypeRecord
from preprocessing.pipeline_factory import build_preprocessor
from preprocessing.splitting import load_development_dataset
from wp03.io_utils import (
    AuditError,
    GovernanceError,
    compute_dict_sha256,
    enforce_wp03_runtime,
    load_oof_csv,
    read_json,
    safe_child,
    write_json,
)


def _track_file(tracked: dict[str, str], path: Path) -> str:
    resolved = str(path.resolve())
    digest = compute_file_sha256(path)
    tracked[resolved] = digest
    return digest


def _resolve_wp01_input_match(path_str: str, wp01_dir: Path, tracked_wp01: dict[str, str]) -> Path:
    """Resolve a path recorded in WP02 provenance against the verified WP01 directory."""
    recorded = Path(path_str)
    if str(recorded.resolve()) in tracked_wp01:
        return recorded.resolve()
    parts = recorded.parts
    for marker in ("approval", "frozen", "phase_04"):
        if marker in parts:
            idx = len(parts) - 1 - parts[::-1].index(marker)
            candidate = safe_child(wp01_dir, Path(*parts[idx:]))
            if str(candidate.resolve()) in tracked_wp01 or candidate.is_file():
                return candidate.resolve()
    raise AuditError(f"WP02 provenance references untracked WP01 file: {recorded.name}")


def load_wp01_and_wp02_inputs(
    wp01_dir: Path,
    wp02_dir: Path,
    output_dir: Path,
    mode: str,
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify governance, holdout sealing, WP01 freeze, and WP02 verification provenance."""
    enforce_wp03_runtime()
    wp01_dir = wp01_dir.resolve()
    wp02_dir = wp02_dir.resolve()
    output_dir = output_dir.resolve()
    project_root = Path(__file__).resolve().parents[2]

    if output_dir == wp01_dir or output_dir.is_relative_to(wp01_dir):
        raise GovernanceError("WP03 output must not reside inside or overwrite WP01")
    if output_dir == wp02_dir or output_dir.is_relative_to(wp02_dir):
        raise GovernanceError("WP03 output must not reside inside or overwrite WP02")

    governance = Phase03GovernanceConfig(
        data_mode=mode,
        fail_closed_isolation=mode == "restricted_local",
        allow_workspace_override=mode == "synthetic",
    )
    if mode == "restricted_local":
        required_root = Path(config["protected_output_root"]).resolve()
        if not output_dir.is_relative_to(required_root):
            raise GovernanceError("Actual WP03 outputs must remain under protected WP03 directory")
        validate_execution_isolation(wp01_dir, output_dir, project_root, governance)
        validate_execution_isolation(wp02_dir, output_dir, project_root, governance)

    # WP01 verification before loading patient rows.
    p4 = wp01_dir / "phase_04"
    p4_manifest_path = p4 / "phase_04_manifest.json"
    p4_manifest = read_json(p4_manifest_path)
    if p4_manifest.get("data_mode") != mode:
        raise GovernanceError("WP01 data_mode mismatch")

    approval_path = wp01_dir / "approval" / "scientific_approval_manifest.json"
    approval_manifest = read_json(approval_path)
    if mode == "synthetic" and not approval_manifest.get("synthetic_test_approval"):
        raise GovernanceError("Synthetic execution requires synthetic WP01 approval")

    gate = verify_scientific_approval_and_freeze(wp01_dir, governance)
    if gate.get("dataset_version") != "v1.0":
        raise AuditError("WP01 frozen protocol version mismatch")
    if mode == "restricted_local" and (len(gate["approved_fs_a"]), len(gate["approved_fs_b"])) != (52, 108):
        raise AuditError("Approved predictor counts differ from frozen protocol (52, 108)")

    tracked_wp01: dict[str, str] = {}
    for rel, expected_sha in p4_manifest.get("artifact_hashes", {}).items():
        path = safe_child(p4, rel)
        if _track_file(tracked_wp01, path) != expected_sha:
            raise AuditError(f"WP01 phase_04 artifact hash mismatch: {rel}")

    split_path = p4 / "split_manifest.json"
    split_manifest = read_json(split_path)
    if split_manifest.get("holdout_sealed") is not True:
        raise GovernanceError("Holdout must remain sealed in split_manifest.json")
    if split_manifest.get("holdout_feature_statistics_exposed") is not False:
        raise GovernanceError("Holdout feature statistics must remain unexposed")

    holdout_policy_path = p4 / "splits" / "holdout_sealed" / "holdout_access_policy.json"
    if not holdout_policy_path.is_file() or read_json(holdout_policy_path).get("locked") is not True:
        raise GovernanceError("Holdout access policy must exist and remain locked")
    holdout_audit_log = p4 / "splits" / "holdout_sealed" / "holdout_access_audit.log"
    if holdout_audit_log.exists():
        raise GovernanceError("Sealed holdout audit log already exists; holdout isolation violated")

    dev_rel = "splits/development/cohort_A_development.csv"
    dev_path = p4 / dev_rel
    if _track_file(tracked_wp01, dev_path) != split_manifest["artifact_hashes"][dev_rel]:
        raise AuditError("Development cohort artifact hash mismatch")

    for req_path in (
        wp01_dir / "frozen" / "frozen_dataset_manifest.json",
        wp01_dir / "frozen" / "feature_sets" / "FS_A_approved.json",
        wp01_dir / "frozen" / "feature_sets" / "FS_B_approved.json",
        approval_path,
        p4_manifest_path,
        split_path,
        p4 / "fold_registry.json",
        p4 / "preprocessing_specification.json",
        p4 / "feature_type_register.csv",
    ):
        _track_file(tracked_wp01, req_path)

    dev_df = load_development_dataset(p4)
    pid_col = str(split_manifest["grouping_identifier"])
    target_col = str(split_manifest["target_column"])
    dev_df[pid_col] = dev_df[pid_col].astype(str).str.strip()
    if list(dev_df.columns) != [pid_col, target_col] + gate["approved_fs_b"]:
        raise AuditError("Development predictor allowlist column mismatch")
    raw_y = pd.to_numeric(dev_df[target_col], errors="raise")
    if not raw_y.isin([0, 1]).all():
        raise AuditError("Invalid binary target values in development dataset")
    y = raw_y.to_numpy(dtype=int)

    fold_registry = read_json(p4 / "fold_registry.json")
    validate_folds(dev_df, fold_registry, pid_col)

    preproc_spec = read_json(p4 / "preprocessing_specification.json")
    records: list[FeatureTypeRecord] = []
    for row in preproc_spec["features"]:
        rec = dict(row)
        rec["ordinal_order"] = tuple(rec["ordinal_order"].split("|")) if rec["ordinal_order"] else ()
        records.append(FeatureTypeRecord(**rec))
    if {r.feature_name for r in records} != set(gate["approved_fs_b"]):
        raise AuditError("Feature type registry mismatch vs approved FS-B")

    feature_register_df = pd.read_csv(p4 / "feature_type_register.csv", dtype=str, keep_default_na=False)
    feature_metadata = {
        row["feature_name"]: {
            "clinical_category": row.get("clinical_category", ""),
            "clinical_data_type": row.get("clinical_data_type", ""),
            "redundancy_group": row.get("redundancy_group", "NONE"),
            "redundancy_note": row.get("redundancy_note", ""),
            "in_fs_a": str(row.get("in_fs_a", "")).lower() == "true",
        }
        for _, row in feature_register_df.iterrows()
    }

    wp01_bundle = {
        "wp01_dir": wp01_dir,
        "p4_dir": p4,
        "dev_df": dev_df,
        "y": y,
        "pid_col": pid_col,
        "target_col": target_col,
        "records": records,
        "feature_metadata": feature_metadata,
        "fold_registry": fold_registry,
        "gate": gate,
        "split_manifest": split_manifest,
        "p4_manifest": p4_manifest,
        "tracked_hashes": tracked_wp01,
        "frozen_hashes": {
            "frozen_dataset_manifest.json": tracked_wp01[str((wp01_dir / "frozen" / "frozen_dataset_manifest.json").resolve())],
            "FS_A_approved.json": tracked_wp01[str((wp01_dir / "frozen" / "feature_sets" / "FS_A_approved.json").resolve())],
            "FS_B_approved.json": tracked_wp01[str((wp01_dir / "frozen" / "feature_sets" / "FS_B_approved.json").resolve())],
            "cohort_A_development.csv": tracked_wp01[str(dev_path.resolve())],
            "fold_registry.json": tracked_wp01[str((p4 / "fold_registry.json").resolve())],
            "split_manifest.json": tracked_wp01[str(split_path.resolve())],
            "preprocessing_specification.json": tracked_wp01[str((p4 / "preprocessing_specification.json").resolve())],
        },
    }

    # WP02 provenance & verification gate.
    tracked_wp02: dict[str, str] = {}
    required_wp02 = [
        "verification.json",
        "manifest.json",
        "provenance.json",
        "experiment_registry.json",
        "aggregate_metrics.csv",
        "selection_decisions.json",
        "wp03_handoff.json",
    ]
    for rel in required_wp02:
        p = wp02_dir / rel
        if not p.is_file():
            raise AuditError(f"Required WP02 artifact missing: {rel}")
        _track_file(tracked_wp02, p)

    wp02_verification = read_json(wp02_dir / "verification.json")
    if wp02_verification.get("passed") is not True or wp02_verification.get("errors"):
        raise AuditError("WP02 standalone verification has not passed cleanly")

    wp02_manifest = read_json(wp02_dir / "manifest.json")
    if wp02_manifest.get("data_mode") != mode:
        raise GovernanceError("WP02 data_mode mismatch")
    if wp02_manifest.get("holdout_accessed") is not False:
        raise GovernanceError("WP02 reported holdout_accessed=True")
    if wp02_manifest.get("inputs_unmodified") is not True:
        raise AuditError("WP02 reported inputs_unmodified=False")

    for rel, expected_sha in wp02_manifest.get("artifacts", {}).items():
        art_path = safe_child(wp02_dir, rel)
        if not art_path.is_file() or compute_file_sha256(art_path) != expected_sha:
            raise AuditError(f"WP02 manifest artifact missing or hash mismatch: {rel}")

    wp02_provenance = read_json(wp02_dir / "provenance.json")
    if wp02_provenance.get("data_mode") != mode:
        raise GovernanceError("WP02 provenance data_mode mismatch")
    if wp02_provenance.get("config", {}).get("protocol_version") != config["protocol_version"]:
        raise AuditError("WP02 protocol version mismatch")

    for wp01_path_str, expected_sha in wp02_provenance.get("inputs", {}).items():
        matched_path = _resolve_wp01_input_match(wp01_path_str, wp01_dir, tracked_wp01)
        if _track_file(tracked_wp01, matched_path) != expected_sha:
            raise AuditError(f"WP02 provenance input hash mismatch vs WP01 on disk: {matched_path.name}")

    wp02_registry = read_json(wp02_dir / "experiment_registry.json")
    wp02_agg = pd.read_csv(wp02_dir / "aggregate_metrics.csv")

    wp02_bundle = {
        "wp02_dir": wp02_dir,
        "verification": wp02_verification,
        "manifest": wp02_manifest,
        "provenance": wp02_provenance,
        "experiment_registry": wp02_registry,
        "aggregate_metrics": wp02_agg,
        "selection_decisions": read_json(wp02_dir / "selection_decisions.json"),
        "handoff": read_json(wp02_dir / "wp03_handoff.json"),
        "tracked_hashes": tracked_wp02,
    }
    return wp01_bundle, wp02_bundle


def _preprocessor_identity(model_family: str, records: list[FeatureTypeRecord], spec_sha: str) -> dict[str, Any]:
    pre = build_preprocessor(model_family, records)
    return {
        "class": "preprocessing.transformers.ClinicalColumnPreprocessor",
        "mode": pre.mode,
        "missing_strategy": pre.missing_strategy,
        "scaling_strategy": pre.scaling_strategy,
        "nominal_missing_strategy": pre.nominal_missing_strategy,
        "add_missing_indicators": pre.add_missing_indicators,
        "missing_indicator_min_rate": pre.missing_indicator_min_rate,
        "missing_indicator_max_rate": pre.missing_indicator_max_rate,
        "rare_category_min_count": pre.rare_category_min_count,
        "rare_category_min_freq": pre.rare_category_min_freq,
        "drop_constant_in_train": pre.drop_constant_in_train,
        "preprocessing_specification_sha256": spec_sha,
    }


def resolve_or_reconstruct_candidates(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    output_dir: Path,
    config: dict[str, Any],
    resume: bool,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Preserve C01-C04 exactly, verify reused WP02 artifacts, and reconstruct missing ones if needed."""
    wp02_dir: Path = wp02_bundle["wp02_dir"]
    tracked_wp02: dict[str, str] = wp02_bundle["tracked_hashes"]
    wp02_reg_by_exp = {r["experiment"]: r for r in wp02_bundle["experiment_registry"]}
    wp02_man = wp02_bundle["manifest"]
    wp02_prov = wp02_bundle["provenance"]
    wp02_ver = wp02_bundle["verification"]
    wp02_cfg_sha = compute_dict_sha256(wp02_prov["config"])
    spec_sha = wp01_bundle["frozen_hashes"]["preprocessing_specification.json"]

    recon_root = output_dir / "reconstructed_candidates"
    recon_run_hash = compute_dict_sha256(
        {
            "wp02_run_hash": wp02_man["run_hash"],
            "wp02_config_sha": wp02_cfg_sha,
            "wp01_frozen_hashes": wp01_bundle["frozen_hashes"],
        }
    )

    candidate_entries: list[dict[str, Any]] = []
    candidate_artifacts: dict[str, dict[str, Any]] = {}

    for cand_spec in config["preserved_candidates"]:
        cid = cand_spec["candidate_id"]
        exp_id = cand_spec["wp02_experiment_id"]
        ckpt_dir = wp02_dir / "checkpoints" / exp_id
        in_wp02 = exp_id in wp02_reg_by_exp or ckpt_dir.exists()

        if in_wp02:
            if exp_id not in wp02_reg_by_exp or not ckpt_dir.is_dir():
                raise AuditError(f"Incomplete WP02 checkpoint/registry presence for {cid} ({exp_id})")
            done_path = ckpt_dir / "complete.json"
            if not done_path.is_file():
                raise AuditError(f"Missing WP02 completion record for {cid} ({exp_id})")
            done_meta = read_json(done_path)
            if done_meta.get("run_hash") != wp02_man["run_hash"]:
                raise AuditError(f"WP02 checkpoint run_hash mismatch for {cid} ({exp_id})")
            fold_model_hashes: dict[str, str] = {}
            fold_model_paths: list[str] = []
            for rel, expected_sha in done_meta.get("hashes", {}).items():
                target = safe_child(ckpt_dir, rel)
                if not target.is_file():
                    raise AuditError(f"Missing WP02 checkpoint file {rel} for {exp_id}")
                actual_sha = _track_file(tracked_wp02, target)
                if actual_sha != expected_sha:
                    raise AuditError(f"Corrupted WP02 checkpoint file {rel} for {exp_id}")
                if rel.endswith(".joblib"):
                    fold_model_hashes[rel] = actual_sha
                    fold_model_paths.append(str(target))
            _track_file(tracked_wp02, done_path)
            oof_path = ckpt_dir / "oof.csv"
            details_path = ckpt_dir / "details.json"
            oof_df = load_oof_csv(oof_path)
            details = read_json(details_path)
            oof_sha = _track_file(tracked_wp02, oof_path)
            details_sha = _track_file(tracked_wp02, details_path)
            wp02_observed = wp02_reg_by_exp[exp_id]
            artifact_source = "reused_wp02_verified_artifact"
            reconstructed = False
            reconstruction_reason = None
        else:
            # Reconstruct strictly inside WP03 output using frozen WP01 dev split & WP02 config.
            runner = WP02Runner(
                wp01_bundle["dev_df"],
                wp01_bundle["y"],
                wp01_bundle["records"],
                wp01_bundle["fold_registry"],
                wp01_bundle["pid_col"],
                wp02_prov["config"],
                recon_root,
                recon_run_hash,
                resume,
            )
            recon_ckpt = recon_root / "checkpoints" / exp_id
            oof_df, details = runner.experiment(
                exp_id,
                cand_spec["model_family"],
                wp01_bundle["gate"]["approved_fs_b"],
                method=cand_spec["method"],
                k=cand_spec["k"],
                optimize=cand_spec["optimize"],
            )
            oof_df["patient_id"] = oof_df["patient_id"].astype(str).str.strip()
            oof_path = recon_ckpt / "oof.csv"
            details_path = recon_ckpt / "details.json"
            oof_sha = compute_file_sha256(oof_path)
            details_sha = compute_file_sha256(details_path)
            fold_model_paths = sorted(str(p) for p in recon_ckpt.glob("fold_*.joblib"))
            fold_model_hashes = {
                Path(p).name: compute_file_sha256(Path(p)) for p in fold_model_paths
            }
            rec_metrics = wp02_metrics(oof_df["y"], oof_df["p"], wp02_prov["config"]["threshold"])
            wp02_observed = {
                "experiment": exp_id,
                "model": cand_spec["model_family"],
                "feature_set": cand_spec["feature_set"],
                "method": cand_spec["method"],
                "predictor_count": cand_spec["k"] or len(wp01_bundle["gate"]["approved_fs_b"]),
                "stage": "optimized" if cand_spec["optimize"] else ("baseline" if cand_spec["method"] == "full" else "selection"),
                "estimate_status": "reconstructed_from_frozen_wp02_procedure",
                **rec_metrics,
            }
            artifact_source = "reconstructed_from_frozen_wp02_procedure"
            reconstructed = True
            reconstruction_reason = (
                f"{exp_id} was absent from input WP02 directory (for example, synthetic WP02 "
                f"shortlisted another tree family); reconstructed strictly from frozen WP01 "
                f"development folds and WP02 config without modifying WP02 artifacts."
            )

        pre_identity = _preprocessor_identity(
            cand_spec["model_family"], wp01_bundle["records"], spec_sha
        )
        registry_entry = {
            "candidate_id": cid,
            "wp02_experiment_id": exp_id,
            "model_family": cand_spec["model_family"],
            "feature_set": cand_spec["feature_set"],
            "predictor_configuration": cand_spec["predictor_configuration"],
            "feature_selection_procedure": cand_spec["feature_selection_procedure"],
            "hyperparameter_configuration": cand_spec["hyperparameter_configuration"],
            "preprocessing_pipeline_identity": pre_identity,
            "frozen_wp01_hashes": dict(wp01_bundle["frozen_hashes"]),
            "wp02_verification_provenance": {
                "verification_passed": bool(wp02_ver.get("passed")),
                "verification_errors": list(wp02_ver.get("errors", [])),
                "verification_scope": wp02_ver.get("scope", ""),
                "wp02_run_hash": wp02_man["run_hash"],
                "wp02_data_mode": wp02_man["data_mode"],
                "verification_json_sha256": tracked_wp02[str((wp02_dir / "verification.json").resolve())],
                "manifest_json_sha256": tracked_wp02[str((wp02_dir / "manifest.json").resolve())],
            },
            "model_and_config_hashes": {
                "candidate_spec_sha256": compute_dict_sha256(cand_spec),
                "wp02_config_sha256": wp02_cfg_sha,
                "oof_csv_sha256": oof_sha,
                "details_json_sha256": details_sha,
                "fold_model_sha256s": fold_model_hashes,
            },
            "original_exploratory_metrics": {
                "observed_in_input_wp02_or_reconstructed": {
                    k: wp02_observed[k]
                    for k in ("average_precision", "auroc", "brier", "log_loss", "n", "events", "estimate_status")
                    if k in wp02_observed
                },
                "user_reference_actual_wp02_metrics": {
                    "note": "Reference values from verified actual WP02 summary; never used as synthetic or WP03 results.",
                    **cand_spec["reference_actual_wp02_metrics"],
                },
            },
            "shortlisting_rationale": cand_spec["shortlisting_rationale"],
            "statistical_limitations": cand_spec["statistical_limitations"],
            "selection_bias_tier": cand_spec["selection_bias_tier"],
            "calibration_compatibility": cand_spec["calibration_compatibility"],
            "artifact_locations": {
                "artifact_source": artifact_source,
                "reconstructed": reconstructed,
                "reconstruction_reason": reconstruction_reason,
                "oof_path": str(oof_path),
                "details_path": str(details_path),
                "fold_model_paths": fold_model_paths,
            },
            "method": cand_spec["method"],
            "k": cand_spec["k"],
            "optimize": cand_spec["optimize"],
            "fixed_params": cand_spec["fixed_params"],
        }
        candidate_entries.append(registry_entry)
        candidate_artifacts[cid] = {
            "spec": registry_entry,
            "oof_df": oof_df,
            "details": details,
            "oof_path": oof_path,
            "details_path": details_path,
            "wp02_observed": wp02_observed,
            "reconstructed": reconstructed,
        }

    registry_doc = {
        "schema_version": "wp03-candidate-registry-v1",
        "protocol_version": config["protocol_version"],
        "data_mode": wp02_man["data_mode"],
        "holdout_accessed": False,
        "registry_immutability_note": "All four shortlisted candidates C01-C04 are preserved unaltered throughout WP03.",
        "bias_tier_summary": (
            "C01 (fixed baseline, outer-shortlisted), C02 (nested HPO, outer family-shortlisted), "
            "C03 (fold-local fixed-k L1, outer method/k-shortlisted), and C04 (complete nested adaptive "
            "procedure) carry different levels of selection and tuning uncertainty; raw OOF metrics are not "
            "equally unbiased estimates of complete end-to-end procedures."
        ),
        "candidates": candidate_entries,
        "registry_sha256": hashlib.sha256(
            str([e["model_and_config_hashes"]["candidate_spec_sha256"] for e in candidate_entries]).encode("utf-8")
        ).hexdigest(),
    }
    write_json(output_dir / "candidate_registry" / "candidate_registry.json", registry_doc)
    return registry_doc, candidate_artifacts
