"""Resumable stage-checkpointed Work Package 04-A pipeline orchestrator."""

from __future__ import annotations

import importlib.metadata
import platform
from pathlib import Path
from typing import Any

import pandas as pd

from dataset_inspection.config import compute_file_sha256
from wp04a.clinical_utility import run_e19_clinical_utility
from wp04a.cohort_audit import run_e15_cohort_audit
from wp04a.decision_gate import run_e20_decision_gate
from wp04a.feature_efficiency import run_e17_feature_efficiency
from wp04a.figures import generate_all_wp04a_figures
from wp04a.freeze_package import (
    generate_freeze_and_approval_package,
    validate_freeze_approval_payload,
    validate_timing_approval_payload,
)
from wp04a.io_utils import (
    CheckpointError,
    compute_dict_sha256,
    read_json,
    safe_child,
    write_json,
)
from wp04a.provenance import load_and_verify_wp01_wp02_wp03
from wp04a.robustness import run_e16_robustness
from wp04a.stability_diagnostics import run_e18_stability_diagnostics
from wp04a.timing_audit import run_e14_timing_audit


def _stage_ckpt_path(output_dir: Path, stage_name: str) -> Path:
    return output_dir / "checkpoints" / f"stage_{stage_name}.json"


def _try_load_stage_checkpoint(
    output_dir: Path, stage_name: str, run_hash: str, resume: bool
) -> dict[str, Any] | None:
    ckpt_path = _stage_ckpt_path(output_dir, stage_name)
    if not ckpt_path.exists():
        return None
    if not resume:
        raise CheckpointError(
            f"Existing WP04-A stage checkpoint '{stage_name}' requires --resume or a clean output directory"
        )
    meta = read_json(ckpt_path)
    if meta.get("run_hash") != run_hash:
        raise CheckpointError(f"WP04-A stage '{stage_name}' checkpoint run_hash mismatch")
    for rel, expected_sha in meta.get("outputs", {}).items():
        target = safe_child(output_dir, rel)
        if not target.is_file() or compute_file_sha256(target) != expected_sha:
            raise CheckpointError(f"Corrupted WP04-A output '{rel}' for stage '{stage_name}'")
    return meta


def _write_stage_checkpoint(
    output_dir: Path, stage_name: str, run_hash: str, rel_paths: list[str]
) -> None:
    outputs = {rel: compute_file_sha256(safe_child(output_dir, rel)) for rel in rel_paths}
    write_json(
        _stage_ckpt_path(output_dir, stage_name),
        {"stage": stage_name, "run_hash": run_hash, "outputs": outputs},
    )


def refresh_wp04a_manifest(output_dir: Path) -> Path:
    """Recompute manifest.json inventory over output_dir without altering existing provenance."""
    output_dir = Path(output_dir).resolve()
    old_man = read_json(output_dir / "manifest.json")
    artifacts = {
        p.relative_to(output_dir).as_posix(): compute_file_sha256(p)
        for p in sorted(output_dir.rglob("*"))
        if p.is_file()
        and p.relative_to(output_dir).as_posix() not in {"manifest.json", "verification/verification.json"}
        and not p.name.endswith(".tmp")
    }
    old_man["artifact_count"] = len(artifacts)
    old_man["artifacts"] = artifacts
    return write_json(output_dir / "manifest.json", old_man)


def run_wp04a(
    wp01_dir: Path,
    wp02_dir: Path,
    wp03_dir: Path,
    output_dir: Path,
    config_path: Path,
    mode: str,
    resume: bool = False,
    *,
    signed_timing_approval_path: Path | None = None,
    signed_freeze_approval_path: Path | None = None,
    execute_timing_safe_sensitivity: bool = False,
) -> dict[str, Any]:
    """Execute or resume the complete WP04-A scientific audit, robustness, and freeze pipeline."""
    config = read_json(config_path)
    if config.get("protocol_version") != "v1.0":
        raise ValueError("Unexpected WP04-A protocol_version")

    wp01_dir = Path(wp01_dir).resolve()
    wp02_dir = Path(wp02_dir).resolve()
    wp03_dir = Path(wp03_dir).resolve()
    output_dir = Path(output_dir).resolve()

    wp01_bundle, wp02_bundle, wp03_bundle = load_and_verify_wp01_wp02_wp03(
        wp01_dir, wp02_dir, wp03_dir, output_dir, mode, config
    )

    versions = {
        pkg: importlib.metadata.version(pkg)
        for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lightgbm", "shap", "matplotlib", "joblib")
    }
    versions["python"] = platform.python_version()

    source_root = Path(__file__).resolve().parents[1]
    code_hashes = {
        p.relative_to(source_root).as_posix(): compute_file_sha256(p)
        for pkg in ("wp04a", "wp03", "experiments", "preprocessing")
        for p in sorted((source_root / pkg).glob("*.py"))
    }
    provenance = {
        "config": config,
        "wp01_inputs": dict(sorted(wp01_bundle["tracked_hashes"].items())),
        "wp02_inputs": dict(sorted(wp02_bundle["tracked_hashes"].items())),
        "wp03_inputs": dict(sorted(wp03_bundle["tracked_hashes"].items())),
        "versions": versions,
        "code": code_hashes,
        "data_mode": mode,
    }
    run_hash = compute_dict_sha256(provenance)

    output_dir.mkdir(parents=True, exist_ok=True)
    prov_path = output_dir / "provenance.json"
    if prov_path.exists():
        if not resume:
            raise CheckpointError("Existing WP04-A output directory requires --resume or a new output directory")
        if read_json(prov_path) != provenance:
            raise CheckpointError("WP04-A provenance mismatch; use a new output directory")
    else:
        write_json(prov_path, provenance)

    # Stage 1: E14 Clinical Timing & Leakage Audit
    if _try_load_stage_checkpoint(output_dir, "e14_timing_audit", run_hash, resume) is not None:
        e14_result = {
            "report": read_json(output_dir / "timing_audit" / "e14_timing_audit_report.json"),
            "t16_df": pd.read_csv(output_dir / "tables" / "T16_clinical_predictor_timing_audit.csv"),
            "timing_safe_spec": read_json(output_dir / "timing_audit" / "proposed_FS_B_timing_safe_v1_1.json"),
        }
    else:
        e14_result = run_e14_timing_audit(wp01_bundle, wp03_bundle, config, output_dir, mode)
        _write_stage_checkpoint(
            output_dir,
            "e14_timing_audit",
            run_hash,
            [
                "tables/T16_clinical_predictor_timing_audit.csv",
                "timing_audit/e14_timing_audit_report.json",
                "timing_audit/clinical_timing_audit_report.md",
                "timing_audit/proposed_FS_B_timing_safe_v1_1.json",
            ],
        )

    validated_timing: dict[str, Any] | None = None
    if signed_timing_approval_path is not None:
        raw_t_app = read_json(signed_timing_approval_path)
        validated_timing = validate_timing_approval_payload(raw_t_app, e14_result["report"], data_mode=mode)

    validated_freeze: dict[str, Any] | None = None
    if signed_freeze_approval_path is not None:
        raw_f_app = read_json(signed_freeze_approval_path)
        validated_freeze = validate_freeze_approval_payload(raw_f_app, data_mode=mode)

    # Stage 2: E15 Outcome & Cohort Validity Audit
    if _try_load_stage_checkpoint(output_dir, "e15_cohort_audit", run_hash, resume) is not None:
        e15_result = {
            "report": read_json(output_dir / "cohort_audit" / "e15_cohort_validity_report.json"),
            "t17_df": pd.read_csv(output_dir / "tables" / "T17_outcome_and_cohort_validity_summary.csv"),
        }
    else:
        e15_result = run_e15_cohort_audit(wp01_bundle, config, output_dir, mode)
        _write_stage_checkpoint(
            output_dir,
            "e15_cohort_audit",
            run_hash,
            [
                "tables/T17_outcome_and_cohort_validity_summary.csv",
                "cohort_audit/e15_cohort_validity_report.json",
                "cohort_audit/outcome_and_cohort_validity_report.md",
            ],
        )

    # Stage 3: E16 Development-Only Robustness & Sensitivity Analysis
    if _try_load_stage_checkpoint(output_dir, "e16_robustness", run_hash, resume) is not None and not execute_timing_safe_sensitivity:
        cohort_refits: dict[str, dict[str, pd.DataFrame]] = {}
        ckpt_dir = output_dir / "robustness" / "checkpoints"
        for c_key in config["sensitivity_cohorts"]:
            cohort_refits[c_key] = {}
            for cid in config.get("refit_candidates", ["C01", "C02", "C03"]):
                p = ckpt_dir / f"cohort_refit_{c_key}_{cid}.csv"
                if p.is_file():
                    df_r = pd.read_csv(p, dtype={"patient_id": str}, keep_default_na=False)
                    cohort_refits[c_key][cid] = df_r
        e16_result = {
            "summary": read_json(output_dir / "robustness" / "e16_robustness_summary.json"),
            "t18_df": pd.read_csv(output_dir / "tables" / "T18_cohort_sensitivity_analysis.csv"),
            "t19_df": pd.read_csv(output_dir / "tables" / "T19_missingness_robustness_analysis.csv"),
            "t20_df": pd.read_csv(output_dir / "tables" / "T20_subgroup_performance_and_uncertainty.csv"),
            "cohort_refits": cohort_refits,
            "missingness_doc": read_json(output_dir / "robustness" / "e16_missingness_summary.json"),
            "timing_sensitivity": read_json(output_dir / "robustness" / "e16_timing_safe_sensitivity.json"),
        }
    else:
        e16_result = run_e16_robustness(
            wp01_bundle,
            wp02_bundle,
            wp03_bundle,
            e14_result,
            config,
            output_dir,
            mode,
            run_hash,
            resume,
            timing_approval_doc=validated_timing,
            execute_timing_safe_sensitivity=execute_timing_safe_sensitivity,
        )
        _write_stage_checkpoint(
            output_dir,
            "e16_robustness",
            run_hash,
            [
                "tables/T18_cohort_sensitivity_analysis.csv",
                "tables/T19_missingness_robustness_analysis.csv",
                "tables/T20_subgroup_performance_and_uncertainty.csv",
                "robustness/e16_robustness_summary.json",
                "robustness/e16_missingness_summary.json",
                "robustness/e16_missingness_predictor_summary.csv",
                "robustness/e16_timing_safe_sensitivity.json",
            ],
        )

    # Stage 4: E18 Feature Stability & SHAP Comparison
    if _try_load_stage_checkpoint(output_dir, "e18_stability_diagnostics", run_hash, resume) is not None:
        e18_result = {
            "report": read_json(output_dir / "stability_diagnostics" / "e18_stability_diagnostics_report.json"),
            "t22_df": pd.read_csv(output_dir / "tables" / "T22_feature_selection_stability_and_ranking_diagnostics.csv"),
        }
    else:
        e18_result = run_e18_stability_diagnostics(
            wp01_bundle, wp02_bundle, wp03_bundle, e14_result, config, output_dir, mode
        )
        _write_stage_checkpoint(
            output_dir,
            "e18_stability_diagnostics",
            run_hash,
            [
                "tables/T22_feature_selection_stability_and_ranking_diagnostics.csv",
                "stability_diagnostics/e18_stability_diagnostics_report.json",
                "stability_diagnostics/feature_stability_report.md",
            ],
        )

    # Stage 5: E17 Feature Efficiency & Contribution Validation
    if _try_load_stage_checkpoint(output_dir, "e17_feature_efficiency", run_hash, resume) is not None:
        e17_result = {
            "report": read_json(output_dir / "feature_efficiency" / "e17_feature_efficiency_report.json"),
            "t21_df": pd.read_csv(output_dir / "tables" / "T21_full_vs_reduced_feature_efficiency.csv"),
        }
    else:
        e17_result = run_e17_feature_efficiency(
            wp01_bundle, wp02_bundle, wp03_bundle, e14_result, e16_result, e18_result, config, output_dir, mode
        )
        _write_stage_checkpoint(
            output_dir,
            "e17_feature_efficiency",
            run_hash,
            [
                "tables/T21_full_vs_reduced_feature_efficiency.csv",
                "feature_efficiency/e17_feature_efficiency_report.json",
                "feature_efficiency/feature_efficiency_conclusion.md",
            ],
        )

    # Stage 6: E19 Clinical Utility & Baseline Comparison
    if _try_load_stage_checkpoint(output_dir, "e19_clinical_utility", run_hash, resume) is not None:
        e19_result = {
            "report": read_json(output_dir / "clinical_utility" / "e19_clinical_utility_report.json"),
            "t23_df": pd.read_csv(output_dir / "tables" / "T23_clinical_utility_and_baseline_comparison.csv"),
        }
    else:
        e19_result = run_e19_clinical_utility(
            wp01_bundle, wp02_bundle, wp03_bundle, e16_result, config, output_dir, mode
        )
        _write_stage_checkpoint(
            output_dir,
            "e19_clinical_utility",
            run_hash,
            [
                "tables/T23_clinical_utility_and_baseline_comparison.csv",
                "clinical_utility/e19_clinical_utility_report.json",
                "clinical_utility/clinical_utility_report.md",
                "clinical_utility/e19_dca_curves_snapshot.csv",
            ],
        )

    # Stage 7: E20 Decision Gate & Final Model Freeze Package
    timing_ok = bool(validated_timing and validated_timing.get("verified"))
    freeze_ok = bool(validated_freeze and validated_freeze.get("verified"))
    timing_mode = validated_timing["timing_mode"] if validated_timing else "PENDING_HUMAN_REVIEW"

    # Recompute E20/Freeze whenever explicit approvals are supplied or checkpoint absent
    if (
        not timing_ok
        and not freeze_ok
        and _try_load_stage_checkpoint(output_dir, "e20_and_freeze", run_hash, resume) is not None
    ):
        e20_result = {
            "report": read_json(output_dir / "decision_gate" / "e20_decision_gate_report.json"),
            "t24_df": pd.read_csv(output_dir / "tables" / "T24_final_scientific_decision_gate.csv"),
        }
        freeze_result = {
            "freeze_manifest": read_json(output_dir / "freeze_package" / "final_model_freeze_manifest.json"),
            "c03_full_dev_diagnostic": read_json(output_dir / "freeze_package" / "c03_full_dev_selector_diagnostic.json"),
            "t25_df": pd.read_csv(output_dir / "tables" / "T25_proposed_final_model_freeze_specification.csv"),
        }
    else:
        e20_result = run_e20_decision_gate(
            wp01_bundle,
            wp03_bundle,
            e14_result,
            e15_result,
            e16_result,
            e17_result,
            e18_result,
            e19_result,
            timing_approval_verified=timing_ok,
            freeze_approval_verified=freeze_ok,
            timing_approval_mode=timing_mode,
            output_dir=output_dir,
            mode=mode,
        )
        freeze_result = generate_freeze_and_approval_package(
            wp01_bundle,
            wp02_bundle,
            wp03_bundle,
            e14_result,
            e18_result,
            e20_result,
            config,
            output_dir,
            mode,
            run_hash,
            validated_timing_approval=validated_timing,
            validated_freeze_approval=validated_freeze,
        )
        _write_stage_checkpoint(
            output_dir,
            "e20_and_freeze",
            run_hash,
            [
                "tables/T24_final_scientific_decision_gate.csv",
                "tables/T25_proposed_final_model_freeze_specification.csv",
                "decision_gate/e20_decision_gate_report.json",
                "decision_gate/final_decision_gate_report.md",
                "freeze_package/proposed_model_freeze_spec.json",
                "freeze_package/c03_full_dev_selector_diagnostic.json",
                "freeze_package/wp04b_holdout_evaluation_protocol.json",
                "freeze_package/wp04b_holdout_evaluation_protocol.md",
                "freeze_package/final_model_freeze_manifest.json",
                "approval_package/timing_approval_template.csv",
                "approval_package/freeze_approval_template.json",
                "approval_package/wp04a_scientific_review.html",
                "approval_package/APPROVAL_AND_FREEZE_INSTRUCTIONS.md",
            ],
        )

    # Stage 8: Publication Figures (300-DPI PNG + SVG)
    if _try_load_stage_checkpoint(output_dir, "figures", run_hash, resume) is None:
        fig_names = generate_all_wp04a_figures(output_dir)
        fig_rels = [f"figures/{name}.{ext}" for name in fig_names for ext in ("png", "svg")]
        _write_stage_checkpoint(output_dir, "figures", run_hash, fig_rels)

    # Confirm source input immutability across ALL tracked WP01, WP02, and WP03 files
    for path_str, expected_sha in sorted(
        {
            **wp01_bundle["tracked_hashes"],
            **wp02_bundle["tracked_hashes"],
            **wp03_bundle["tracked_hashes"],
        }.items()
    ):
        if compute_file_sha256(Path(path_str)) != expected_sha:
            raise CheckpointError(f"Source input file modified during WP04-A execution: {Path(path_str).name}")

    # Aggregate-only execution report
    gate_rep = e20_result["report"]
    freeze_man = freeze_result["freeze_manifest"]
    report_lines = [
        f"WP04-A execution ({mode}). Actual clinical status: {'PENDING_LOCAL_EXECUTION' if mode == 'synthetic' else 'EXECUTED_REQUIRES_STANDALONE_VERIFICATION'}.",
        "Holdout status: SEALED (holdout_accessed=False, holdout_scored=False).",
        "Preserved candidates: C01, C02, C03, C04.",
        f"E14 timing uncertain predictors: {len(e14_result['report']['uncertain_or_insufficient_predictors'])} | critical leakage: {len(e14_result['report']['critical_leakage_predictors'])}.",
        f"E15 cohort/outcome audit passed: {e15_result['report']['validity_audit_passed']}.",
        f"E18 zero-importance mechanism: {e18_result['report']['mechanism_diagnosis']} (mean nonzero/fold={e18_result['report']['mean_nonzero_l1_per_fold']:.2f}).",
        f"E20 decision gate: {gate_rep['overall_decision']} | WP04-B authorized={freeze_man['wp04b_holdout_unsealing_authorized']}.",
    ]
    (output_dir / "execution_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    artifacts = {
        p.relative_to(output_dir).as_posix(): compute_file_sha256(p)
        for p in sorted(output_dir.rglob("*"))
        if p.is_file()
        and p.relative_to(output_dir).as_posix() not in {"manifest.json", "verification/verification.json"}
        and not p.name.endswith(".tmp")
    }
    write_json(
        output_dir / "manifest.json",
        {
            "schema_version": "wp04a-manifest-v1",
            "protocol_version": config["protocol_version"],
            "run_hash": run_hash,
            "data_mode": mode,
            "holdout_accessed": False,
            "holdout_scored": False,
            "inputs_unmodified": True,
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
        },
    )

    return {
        "run_hash": run_hash,
        "data_mode": mode,
        "artifact_count": len(artifacts),
        "decision_gate": gate_rep["overall_decision"],
        "freeze_status": freeze_man["freeze_status"],
    }
