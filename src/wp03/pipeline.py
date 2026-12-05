"""Resumable end-to-end Work Package 03 orchestrator."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dataset_inspection.config import compute_file_sha256
from wp03.audit import run_e07_audit
from wp03.bootstrap import run_e08_discrimination
from wp03.calibration import run_e09_calibration
from wp03.comparison import run_e10_paired_comparisons
from wp03.decision_curve import run_e11_decision_curves
from wp03.figures import generate_all_figures
from wp03.io_utils import (
    CheckpointError,
    compute_dict_sha256,
    load_oof_csv,
    read_json,
    safe_child,
    write_json,
)
from wp03.registry import load_wp01_and_wp02_inputs, resolve_or_reconstruct_candidates
from wp03.selection import run_e13_selection_and_tables
from wp03.stability import run_e12_feature_stability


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
            f"Existing WP03 stage checkpoint '{stage_name}' requires --resume or a clean output directory"
        )
    meta = read_json(ckpt_path)
    if meta.get("run_hash") != run_hash:
        raise CheckpointError(f"Stage '{stage_name}' checkpoint run_hash mismatch")
    for rel, expected_sha in meta.get("outputs", {}).items():
        target = safe_child(output_dir, rel)
        if not target.is_file() or compute_file_sha256(target) != expected_sha:
            raise CheckpointError(f"Corrupted output '{rel}' for stage '{stage_name}'")
    return meta


def _write_stage_checkpoint(
    output_dir: Path, stage_name: str, run_hash: str, rel_paths: list[str]
) -> None:
    outputs = {}
    for rel in rel_paths:
        target = safe_child(output_dir, rel)
        outputs[rel] = compute_file_sha256(target)
    write_json(
        _stage_ckpt_path(output_dir, stage_name),
        {"stage": stage_name, "run_hash": run_hash, "outputs": outputs},
    )


def _track_optional_wp02_inputs(wp02_bundle: dict[str, Any]) -> None:
    wp02_dir: Path = wp02_bundle["wp02_dir"]
    tracked: dict[str, str] = wp02_bundle["tracked_hashes"]
    for rel in (
        "checkpoints/E04_logistic_regression_mi_30/details.json",
        "checkpoints/E04_logistic_regression_shap_30/details.json",
        "T05_feature_stability.csv",
        "stability_pairwise_descriptive.csv",
        "shap_ranking_logistic_regression.csv",
    ):
        p = wp02_dir / rel
        if p.is_file():
            tracked[str(p.resolve())] = compute_file_sha256(p)
    for exp_id in (
        "E01_FS_B_logistic_regression",
        "E06_xgboost_full",
        "E04_logistic_regression_l1_30",
        "E06_nested_logistic_regression",
    ):
        ckpt = wp02_dir / "checkpoints" / exp_id
        if ckpt.is_dir():
            for file_p in sorted(ckpt.iterdir()):
                if file_p.is_file():
                    tracked[str(file_p.resolve())] = compute_file_sha256(file_p)


def run_wp03(
    wp01_dir: Path,
    wp02_dir: Path,
    output_dir: Path,
    config_path: Path,
    mode: str,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute or resume the complete WP03 pipeline on development-only artifacts."""
    config = read_json(config_path)
    if config.get("protocol_version") != "v1.0":
        raise ValueError("Unexpected WP03 protocol_version")

    wp01_dir = wp01_dir.resolve()
    wp02_dir = wp02_dir.resolve()
    output_dir = output_dir.resolve()

    wp01_bundle, wp02_bundle = load_wp01_and_wp02_inputs(
        wp01_dir, wp02_dir, output_dir, mode, config
    )
    _track_optional_wp02_inputs(wp02_bundle)

    versions = {
        pkg: importlib.metadata.version(pkg)
        for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lightgbm", "shap", "matplotlib", "joblib")
    }
    versions["python"] = platform.python_version()

    source_root = Path(__file__).resolve().parents[1]
    code_hashes = {
        p.relative_to(source_root).as_posix(): compute_file_sha256(p)
        for pkg in ("wp03", "experiments", "preprocessing")
        for p in sorted((source_root / pkg).glob("*.py"))
    }
    provenance = {
        "config": config,
        "wp01_inputs": dict(sorted(wp01_bundle["tracked_hashes"].items())),
        "wp02_inputs": dict(sorted(wp02_bundle["tracked_hashes"].items())),
        "versions": versions,
        "code": code_hashes,
        "data_mode": mode,
    }
    run_hash = compute_dict_sha256(provenance)

    output_dir.mkdir(parents=True, exist_ok=True)
    prov_path = output_dir / "provenance.json"
    if prov_path.exists():
        if not resume:
            raise CheckpointError("Existing WP03 output directory requires --resume or a new output directory")
        if read_json(prov_path) != provenance:
            raise CheckpointError("WP03 output provenance mismatch; use a new output directory")
    else:
        write_json(prov_path, provenance)

    # Stage 1: Preserved Candidate Registry & E07 Audit
    candidate_registry, candidate_artifacts = resolve_or_reconstruct_candidates(
        wp01_bundle, wp02_bundle, output_dir, config, resume
    )
    if _try_load_stage_checkpoint(output_dir, "e07_audit", run_hash, resume) is not None:
        e07_report = read_json(output_dir / "integrity_audit" / "e07_audit_report.json")
        if not e07_report.get("overall_passed"):
            raise CheckpointError("Previously cached E07 audit did not pass")
    else:
        e07_report = run_e07_audit(wp01_bundle, wp02_bundle, candidate_registry, candidate_artifacts, output_dir)
        _write_stage_checkpoint(
            output_dir,
            "e07_audit",
            run_hash,
            ["candidate_registry/candidate_registry.json", "integrity_audit/e07_audit_report.json"],
        )

    ordered_ids = [c["candidate_id"] for c in config["preserved_candidates"]]

    # Stage 2: E08 Discrimination & Conditional Paired Bootstrap
    if _try_load_stage_checkpoint(output_dir, "e08_discrimination", run_hash, resume) is not None:
        e08_sum = read_json(output_dir / "discrimination" / "e08_discrimination_summary.json")
        thr_df = pd.read_csv(output_dir / "discrimination" / "e08_threshold_metrics.csv")
        with np.load(output_dir / "discrimination" / "e08_bootstrap_replicates.npz", allow_pickle=False) as npz:
            indices = npz["bootstrap_indices"]
            arrays = {
                cid: {
                    m: npz[f"{cid}__{m}"]
                    for m in ("average_precision", "auroc", "brier", "log_loss")
                }
                for cid in ordered_ids
            }
        e08_result = {
            "summary": e08_sum,
            "bootstrap_indices": indices,
            "bootstrap_arrays": arrays,
            "threshold_df": thr_df,
        }
    else:
        e08_result = run_e08_discrimination(candidate_artifacts, config, output_dir, mode)
        _write_stage_checkpoint(
            output_dir,
            "e08_discrimination",
            run_hash,
            [
                "discrimination/e08_discrimination_summary.json",
                "discrimination/e08_threshold_metrics.csv",
                "discrimination/e08_roc_pr_curves.csv",
                "discrimination/e08_bootstrap_replicates.npz",
            ],
        )

    # Stage 3: E09 Probability Calibration (Track A nested + Track B conditional diagnostic)
    if _try_load_stage_checkpoint(output_dir, "e09_calibration", run_hash, resume) is not None:
        e09_sum = read_json(output_dir / "calibration" / "e09_calibration_summary.json")
        cal_curves = pd.read_csv(output_dir / "calibration" / "e09_calibration_curves.csv")
        pred_dir = output_dir / "calibration" / "predictions"
        calibrated_probs = {
            cid: {
                state: load_oof_csv(pred_dir / f"{cid}_{state}_oof.csv")["p"].to_numpy(dtype=float)
                for state in (
                    "uncalibrated",
                    "nested_sigmoid",
                    "nested_isotonic",
                    "conditional_sigmoid",
                    "conditional_isotonic",
                )
            }
            for cid in ordered_ids
        }
        e09_result = {
            "summary": e09_sum,
            "records": e09_sum["records"],
            "calibrated_probs": calibrated_probs,
            "curves_df": cal_curves,
        }
    else:
        e09_result = run_e09_calibration(
            wp01_bundle,
            wp02_bundle,
            candidate_artifacts,
            e08_result["bootstrap_indices"],
            config,
            output_dir,
            mode,
            run_hash,
            resume,
        )
        cal_outputs = [
            "calibration/e09_calibration_summary.json",
            "calibration/e09_calibration_curves.csv",
        ] + [
            f"calibration/predictions/{cid}_{state}_oof.csv"
            for cid in ordered_ids
            for state in (
                "uncalibrated",
                "nested_sigmoid",
                "nested_isotonic",
                "conditional_sigmoid",
                "conditional_isotonic",
            )
        ]
        _write_stage_checkpoint(output_dir, "e09_calibration", run_hash, cal_outputs)

    # Stage 4: E10 Paired Model Comparisons
    if _try_load_stage_checkpoint(output_dir, "e10_comparisons", run_hash, resume) is not None:
        e10_doc = read_json(output_dir / "paired_comparisons" / "e10_paired_comparisons.json")
    else:
        e10_doc = run_e10_paired_comparisons(
            candidate_artifacts, e09_result["calibrated_probs"], e08_result, config, output_dir, mode
        )
        _write_stage_checkpoint(
            output_dir,
            "e10_comparisons",
            run_hash,
            ["paired_comparisons/e10_paired_comparisons.json"],
        )

    # Stage 5: E11 Decision Curve Analysis
    if _try_load_stage_checkpoint(output_dir, "e11_decision_curves", run_hash, resume) is not None:
        e11_result = {
            "summary": read_json(output_dir / "decision_curves" / "e11_decision_curve_summary.json"),
            "grid_df": pd.read_csv(output_dir / "decision_curves" / "e11_decision_curve_grid.csv"),
        }
    else:
        e11_result = run_e11_decision_curves(
            candidate_artifacts,
            e09_result["calibrated_probs"],
            e08_result["bootstrap_indices"],
            config,
            output_dir,
            mode,
        )
        _write_stage_checkpoint(
            output_dir,
            "e11_decision_curves",
            run_hash,
            [
                "decision_curves/e11_decision_curve_summary.json",
                "decision_curves/e11_decision_curve_grid.csv",
            ],
        )

    # Stage 6: E12 Reduced-Feature Stability
    if _try_load_stage_checkpoint(output_dir, "e12_stability", run_hash, resume) is not None:
        e12_result = {
            "report": read_json(output_dir / "feature_stability" / "e12_stability_report.json"),
            "per_feature_df": pd.read_csv(output_dir / "feature_stability" / "e12_per_feature_stability.csv"),
            "method_summary_df": pd.read_csv(output_dir / "feature_stability" / "e12_method_stability_summary.csv"),
            "sensitivity_df": pd.read_csv(output_dir / "feature_stability" / "e12_performance_sensitivity.csv"),
        }
    else:
        e12_result = run_e12_feature_stability(
            wp01_bundle, wp02_bundle, candidate_artifacts, config, output_dir, mode, run_hash, resume
        )
        _write_stage_checkpoint(
            output_dir,
            "e12_stability",
            run_hash,
            [
                "feature_stability/e12_l1_primary_fold_rankings.csv",
                "feature_stability/e12_method_stability_summary.csv",
                "feature_stability/e12_per_feature_stability.csv",
                "feature_stability/e12_performance_sensitivity.csv",
                "feature_stability/e12_stability_report.json",
            ],
        )

    # Stage 7: E13 Model Selection, Tables T08-T15 & WP04 Handoff
    if _try_load_stage_checkpoint(output_dir, "e13_selection_and_handoff", run_hash, resume) is not None:
        e13_result = {
            "handoff": read_json(output_dir / "wp04_handoff" / "wp04_handoff.json"),
            "t14_df": pd.read_csv(output_dir / "tables" / "T14_final_development_candidate_assessment.csv"),
            "t15_df": pd.read_csv(output_dir / "tables" / "T15_wp04_scientific_handoff.csv"),
        }
    else:
        e13_result = run_e13_selection_and_tables(
            wp01_bundle,
            wp02_bundle,
            candidate_registry,
            e07_report,
            e08_result,
            e09_result,
            e10_doc,
            e11_result,
            e12_result,
            config,
            output_dir,
            mode,
        )
        _write_stage_checkpoint(
            output_dir,
            "e13_selection_and_handoff",
            run_hash,
            [
                "tables/T08_shortlisted_candidate_registry.csv",
                "tables/T09_development_discrimination_ci.csv",
                "tables/T10_calibration_metrics_before_after.csv",
                "tables/T11_paired_model_comparisons.csv",
                "tables/T12_decision_curve_net_benefit_summary.csv",
                "tables/T13_reduced_feature_selection_stability.csv",
                "tables/T14_final_development_candidate_assessment.csv",
                "tables/T15_wp04_scientific_handoff.csv",
                "wp04_handoff/wp04_handoff.json",
                "wp04_handoff/wp04_execution_plan.md",
            ],
        )

    # Stage 8: Publication Figures
    if _try_load_stage_checkpoint(output_dir, "figures", run_hash, resume) is None:
        fig_names = generate_all_figures(output_dir)
        fig_rels = [f"figures/{name}.{ext}" for name in fig_names for ext in ("png", "svg")]
        _write_stage_checkpoint(output_dir, "figures", run_hash, fig_rels)

    # Confirm source input immutability across ALL tracked WP01 & WP02 files.
    for path_str, expected_sha in sorted(
        {**wp01_bundle["tracked_hashes"], **wp02_bundle["tracked_hashes"]}.items()
    ):
        if compute_file_sha256(Path(path_str)) != expected_sha:
            raise CheckpointError(f"Source input file modified during WP03 execution: {Path(path_str).name}")

    # Execution report (aggregate-only)
    t14_df = e13_result["t14_df"]
    report_lines = [
        f"WP03 execution ({mode}). Actual clinical status: {'PENDING_LOCAL_EXECUTION' if mode == 'synthetic' else 'EXECUTED_REQUIRES_STANDALONE_VERIFICATION'}.",
        "Holdout status: SEALED (holdout_accessed=False, holdout_scored=False).",
        "Preserved candidates: C01 (E01_FS_B_logistic_regression), C02 (E06_xgboost_full), C03 (E04_logistic_regression_l1_30), C04 (E06_nested_logistic_regression).",
        f"Development cohort: n={e08_result['summary']['n_patients']}, events={e08_result['summary']['events']} (prevalence={e08_result['summary']['baseline_prevalence']:.4f}).",
        f"Bootstrap: {e08_result['summary']['n_replicates_total']} paired replicates ({e08_result['summary']['ci_type']}).",
        "Calibration: Track A (nested inner-OOF calibrator fitting per outer fold) is primary; Track B (conditional OOF cross-fit) is secondary diagnostic only.",
        "Paired comparisons and decision-curve threshold grid [0.02, 0.30] are strictly exploratory; no confirmatory superiority or clinical deployment claim is made.",
        "Dispositions: " + "; ".join(f"{r.candidate_id}={r.wp04_disposition} ({r.recommended_calibration_method})" for r in t14_df.itertuples()),
    ]
    (output_dir / "execution_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # Manifest inventorying EVERY generated artifact (excluding manifest.json, verification.json, *.tmp).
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
            "schema_version": "wp03-manifest-v1",
            "protocol_version": config["protocol_version"],
            "run_hash": run_hash,
            "data_mode": mode,
            "holdout_accessed": False,
            "holdout_scored": False,
            "inputs_unmodified": True,
            "candidate_count": len(ordered_ids),
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
        },
    )
    return {
        "run_hash": run_hash,
        "data_mode": mode,
        "artifact_count": len(artifacts),
        "e07_passed": e07_report["overall_passed"],
    }
