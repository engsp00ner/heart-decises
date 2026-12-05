"""Final Model Freeze Package, WP04-B Holdout Protocol, and Offline Human Approval Enforcement."""

from __future__ import annotations

import html
import importlib.metadata
import json
import platform
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cohort_definition.approval import PLACEHOLDER_REVIEWER_TOKENS
from dataset_inspection.config import compute_file_sha256
from experiments.core import rank_features
from wp04a.io_utils import (
    ApprovalError,
    GovernanceError,
    add_table_metadata,
    compute_dict_sha256,
    data_source_label,
    read_json,
    write_csv_atomic,
    write_json,
)


def validate_reviewer_identity_and_date(
    reviewer_identity: str,
    approval_date: str,
    *,
    data_mode: str,
    synthetic_test_approval: bool = False,
) -> tuple[str, str]:
    """Fail closed if reviewer identity is placeholder/AI or if synthetic sign-off is used on actual data."""
    if data_mode == "restricted_local" and synthetic_test_approval:
        raise GovernanceError(
            "GOVERNANCE ABORT: synthetic_test_approval=True is strictly forbidden in restricted_local mode."
        )
    reviewer = str(reviewer_identity or "").strip()
    if reviewer.lower() in PLACEHOLDER_REVIEWER_TOKENS or len(reviewer) < 3:
        raise ApprovalError(f"Invalid or placeholder reviewer_identity: {reviewer!r}")
    try:
        date.fromisoformat(str(approval_date or "").strip())
    except ValueError as exc:
        raise ApprovalError(f"Invalid or missing ISO approval_date: {approval_date!r}") from exc
    return reviewer, str(approval_date).strip()


def validate_timing_approval_payload(
    payload: dict[str, Any],
    e14_report: dict[str, Any],
    *,
    data_mode: str,
) -> dict[str, Any]:
    """Validate an offline human timing approval JSON/CSV payload without modifying v1.0 FS-B."""
    is_syn = bool(payload.get("synthetic_test_approval", False))
    reviewer, app_date = validate_reviewer_identity_and_date(
        str(payload.get("reviewer_identity", "")),
        str(payload.get("approval_date", "")),
        data_mode=data_mode,
        synthetic_test_approval=is_syn,
    )
    uncertain = list(e14_report.get("uncertain_or_insufficient_predictors", []))
    decisions = payload.get("predictor_decisions", {})
    valid_actions = {"RETAIN_WITH_RETROSPECTIVE_CAVEAT", "EXCLUDE_IN_TIMING_SAFE_V1_1"}
    for feat in uncertain:
        act = str(decisions.get(feat, "")).strip().upper()
        if act not in valid_actions:
            raise ApprovalError(
                f"Uncertain predictor {feat!r} missing valid human timing decision ({valid_actions}); got {act!r}"
            )
    retained = [f for f in uncertain if str(decisions.get(f, "")).strip().upper() == "RETAIN_WITH_RETROSPECTIVE_CAVEAT"]
    excluded = [f for f in uncertain if str(decisions.get(f, "")).strip().upper() == "EXCLUDE_IN_TIMING_SAFE_V1_1"]
    return {
        "verified": True,
        "reviewer_identity": reviewer,
        "approval_date": app_date,
        "synthetic_test_approval": is_syn,
        "timing_mode": "EXCLUDE_V1_1_SENSITIVITY_REQUIRED" if excluded else "V1_0_ADMISSION_DAY_RETAINED_WITH_CAVEAT",
        "retained_uncertain_predictors": retained,
        "excluded_uncertain_predictors": excluded,
        "approved_timing_safe_allowlist": list(payload.get("approved_timing_safe_allowlist", [])),
    }


def validate_freeze_approval_payload(
    payload: dict[str, Any],
    *,
    data_mode: str,
) -> dict[str, Any]:
    """Validate an offline human final model freeze approval payload."""
    is_syn = bool(payload.get("synthetic_test_approval", False))
    reviewer, app_date = validate_reviewer_identity_and_date(
        str(payload.get("reviewer_identity", "")),
        str(payload.get("approval_date", "")),
        data_mode=data_mode,
        synthetic_test_approval=is_syn,
    )
    status = str(payload.get("approval_status", "")).strip().upper()
    if status != "APPROVED":
        raise ApprovalError(f"Freeze approval_status must be 'APPROVED'; got {status!r}")
    primary_cid = str(payload.get("approved_primary_candidate", "")).strip()
    if primary_cid not in {"C01", "C02", "C03", "C04"}:
        raise ApprovalError(f"Invalid approved_primary_candidate: {primary_cid!r}")
    cal_method = str(payload.get("approved_calibration_method", "")).strip().lower()
    if cal_method not in {"sigmoid", "uncalibrated"}:
        raise ApprovalError(f"Unsupported freeze calibration method: {cal_method!r}")
    return {
        "verified": True,
        "reviewer_identity": reviewer,
        "approval_date": app_date,
        "synthetic_test_approval": is_syn,
        "approval_status": status,
        "approved_primary_candidate": primary_cid,
        "approved_comparators": list(payload.get("approved_comparators", ["C01", "C02", "C04"])),
        "approved_calibration_method": cal_method,
        "notes": str(payload.get("reviewer_notes", "")).strip(),
    }


def compute_c03_full_dev_selector_diagnostic(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Run C03's L1 selector once on full cohort_A_development.csv to record final frozen predictor list."""
    dev_df = wp01_bundle["dev_df"]
    y_dev = wp01_bundle["y"]
    records = wp01_bundle["records"]
    fs_b_cols = list(wp01_bundle["gate"]["approved_fs_b"])
    seed = int(wp01_bundle["fold_registry"]["random_seed"])
    shap_limit = int(wp02_bundle["provenance"]["config"]["shap_sample_size"])
    rank, scores = rank_features("l1", "logistic_regression", records, dev_df[fs_b_cols], y_dev, seed, shap_limit)
    eff_k = min(30, len(rank))
    top_k = rank[:eff_k]
    nonzero = [f for f in fs_b_cols if float(scores[f]) > 0.0]
    nonzero_in_top_k = [f for f in top_k if float(scores[f]) > 0.0]
    zero_padded_in_top_k = [f for f in top_k if float(scores[f]) == 0.0]
    return {
        "diagnostic": "C03_full_development_L1_selector_only",
        "holdout_accessed": False,
        "n_development_rows": int(len(dev_df)),
        "events_development": int(np.sum(y_dev == 1)),
        "target_top_k": eff_k,
        "n_nonzero_l1_on_full_dev": len(nonzero),
        "n_nonzero_in_top_k": len(nonzero_in_top_k),
        "n_zero_padded_in_top_k": len(zero_padded_in_top_k),
        "selected_top_k_predictors": top_k,
        "nonzero_l1_predictors": nonzero,
        "importance_scores": {k: float(scores[k]) for k in top_k},
        "methodological_distinction": (
            "This predictor list results from fitting C03's L1 ranker once on complete cohort_A_development.csv "
            "for WP04-B freeze deployment. Prior WP02/WP03 cross-validation metrics evaluated the fold-local "
            "selection procedure, NOT this fixed subset."
        ),
    }


def _software_versions() -> dict[str, str]:
    pkgs = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lightgbm", "shap", "matplotlib", "joblib")
    vers = {p: importlib.metadata.version(p) for p in pkgs}
    vers["python"] = platform.python_version()
    return vers


def _build_offline_review_html(
    e14_rep: dict[str, Any],
    e18_rep: dict[str, Any],
    e20_rep: dict[str, Any],
    t16_df: pd.DataFrame,
    t24_df: pd.DataFrame,
    candidates_spec: list[dict[str, Any]],
) -> str:
    uncertain_rows = t16_df[
        t16_df["temporal_eligibility"].isin(["TIMING_UNCERTAIN", "INSUFFICIENT_DOCUMENTATION"])
    ]
    unc_list_json = json.dumps(uncertain_rows["original_feature_name"].tolist())
    rows_html = []
    for _, r in uncertain_rows.iterrows():
        fname = html.escape(str(r["original_feature_name"]))
        rows_html.append(
            f"<tr><td>{fname}</td>"
            f"<td>{html.escape(str(r['temporal_eligibility']))}</td>"
            f"<td>{html.escape(str(r['evidence_confidence']))}</td>"
            f"<td>{html.escape(str(r['potential_leakage_mechanism']))}</td>"
            f"<td><select id='dec_{fname}'>"
            f"<option value='RETAIN_WITH_RETROSPECTIVE_CAVEAT'>RETAIN_WITH_RETROSPECTIVE_CAVEAT</option>"
            f"<option value='EXCLUDE_IN_TIMING_SAFE_V1_1'>EXCLUDE_IN_TIMING_SAFE_V1_1</option>"
            f"</select></td></tr>"
        )
    table_body = "\n".join(rows_html) if rows_html else "<tr><td colspan='5'>Zero uncertain predictors in FS-B.</td></tr>"
    cand_rows = "".join(
        f"<tr><td>{html.escape(c['candidate_id'])}</td><td>{html.escape(c['wp02_experiment_id'])}</td>"
        f"<td>{html.escape(c['proposed_wp04b_role'])}</td><td>{html.escape(c['calibration_fitting_procedure'])}</td></tr>"
        for c in candidates_spec
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>WP04-A Offline Scientific Review &amp; Model Freeze Sign-Off</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.9rem; }}
th, td {{ border: 1px solid #d1d5db; padding: 0.5rem; text-align: left; vertical-align: top; }}
th {{ background: #f3f4f6; }}
.box {{ background: #f9fafb; border: 1px solid #d1d5db; padding: 1rem; border-radius: 6px; margin: 1rem 0; }}
button {{ background: #1d4ed8; color: #fff; border: none; padding: 0.6rem 1.2rem; border-radius: 4px; cursor: pointer; font-weight: 600; }}
</style>
</head>
<body>
<h1>WP04-A Offline Scientific Review &amp; Final Model Freeze Package</h1>
<p><strong>Aggregate Only — Zero Patient Identifiers. Holdout Status: SEALED.</strong></p>
<div class="box">
  <h2>Experiment E20 Decision Gate: <span>{html.escape(e20_rep['overall_decision'])}</span></h2>
  <p>{html.escape(e20_rep['smallest_scientifically_necessary_revision'])}</p>
  <p>E18 Zero-Importance Mechanism: <code>{html.escape(e18_rep['mechanism_diagnosis'])}</code> (mean nonzero L1/fold = {e18_rep['mean_nonzero_l1_per_fold']:.2f})</p>
</div>
<h2>1. Uncertain / Insufficiently Documented FS-B Predictors (E14)</h2>
<table>
<thead><tr><th>Predictor</th><th>Timing Category</th><th>Confidence</th><th>Leakage / Window Note</th><th>Human Decision</th></tr></thead>
<tbody>{table_body}</tbody>
</table>
<h2>2. Proposed Candidate Roles &amp; Calibration Rules (C01–C04)</h2>
<table>
<thead><tr><th>Candidate</th><th>WP02 Experiment</th><th>Proposed WP04-B Role</th><th>Calibration Rule</th></tr></thead>
<tbody>{cand_rows}</tbody>
</table>
<h2>3. Offline Human Sign-Off &amp; JSON Export</h2>
<div class="box">
  <label>Reviewer Identity: <input id="rev_id" type="text" placeholder="Full Name / Researcher ID"/></label><br/><br/>
  <label>Approval Date (ISO): <input id="app_date" type="date" value="{date.today().isoformat()}"/></label><br/><br/>
  <label>Primary WP04-B Candidate:
    <select id="prim_cand"><option value="C03">C03 (Feature Efficiency)</option><option value="C01">C01 (Full FS-B LR)</option><option value="C02">C02 (XGBoost Full)</option><option value="C04">C04 (Nested LR)</option></select>
  </label><br/><br/>
  <label>Freeze Calibration Method:
    <select id="cal_method"><option value="sigmoid">sigmoid (Platt nested OOF)</option><option value="uncalibrated">uncalibrated</option></select>
  </label><br/><br/>
  <label>Reviewer Notes: <input id="rev_notes" type="text" style="width:60%;" placeholder="Clinical & statistical sign-off note"/></label><br/><br/>
  <button onclick="exportApprovals()">Export Signed Timing &amp; Freeze JSON</button>
</div>
<pre id="preview" style="background:#111827;color:#f9fafb;padding:1rem;overflow:auto;"></pre>
<script>
const UNCERTAIN = {unc_list_json};
function exportApprovals() {{
  const rev = document.getElementById('rev_id').value.trim();
  const dt = document.getElementById('app_date').value.trim();
  if (!rev || !dt) {{ alert('Enter valid Reviewer Identity and Approval Date.'); return; }}
  const predDecisions = {{}};
  for (const f of UNCERTAIN) {{
    const el = document.getElementById('dec_' + f);
    if (el) predDecisions[f] = el.value;
  }}
  const timingPayload = {{
    reviewer_identity: rev, approval_date: dt, synthetic_test_approval: false,
    predictor_decisions: predDecisions
  }};
  const freezePayload = {{
    reviewer_identity: rev, approval_date: dt, synthetic_test_approval: false,
    approval_status: 'APPROVED',
    approved_primary_candidate: document.getElementById('prim_cand').value,
    approved_comparators: ['C01', 'C02', 'C04'],
    approved_calibration_method: document.getElementById('cal_method').value,
    reviewer_notes: document.getElementById('rev_notes').value.trim()
  }};
  const combined = {{ timing_approval: timingPayload, freeze_approval: freezePayload }};
  document.getElementById('preview').textContent = JSON.stringify(combined, null, 2);
  for (const [fname, obj] of [['signed_timing_approval.json', timingPayload], ['signed_freeze_approval.json', freezePayload]]) {{
    const blob = new Blob([JSON.stringify(obj, null, 2)], {{type: 'application/json'}});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = fname;
    a.click();
  }}
}}
</script>
</body>
</html>"""


def generate_freeze_and_approval_package(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    wp03_bundle: dict[str, Any],
    e14_result: dict[str, Any],
    e18_result: dict[str, Any],
    e20_result: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
    run_hash: str,
    *,
    validated_timing_approval: dict[str, Any] | None = None,
    validated_freeze_approval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build proposed Final Model Freeze Package (unsigned unless verified approvals supplied)."""
    data_src = data_source_label(mode)
    c03_full_diag = compute_c03_full_dev_selector_diagnostic(wp01_bundle, wp02_bundle)
    versions = _software_versions()
    source_root = Path(__file__).resolve().parents[1]
    code_hashes = {
        p.relative_to(source_root).as_posix(): compute_file_sha256(p)
        for pkg in ("wp04a", "wp03", "experiments", "preprocessing")
        for p in sorted((source_root / pkg).glob("*.py"))
    }
    config_sha = compute_dict_sha256(config)
    seed = int(wp01_bundle["fold_registry"]["random_seed"])
    wp03_reg_by_id = {c["candidate_id"]: c for c in wp03_bundle["candidate_registry"]["candidates"]}

    cand_freeze_specs: list[dict[str, Any]] = []
    for c_cfg in config["preserved_candidates"]:
        cid = c_cfg["candidate_id"]
        reg_entry = wp03_reg_by_id[cid]
        pre_id = reg_entry["preprocessing_pipeline_identity"]
        if cid == "C03":
            fs_proc = (
                "Fit L1 logistic regression (solver='saga', l1_ratio=1.0, C=0.1, max_iter=5000) once on complete "
                "cohort_A_development.csv, sum |coef| per original predictor, and select top min(30, p) predictors "
                f"(full-dev diagnostic: {c03_full_diag['n_nonzero_in_top_k']} nonzero + "
                f"{c03_full_diag['n_zero_padded_in_top_k']} zero-padded slots; CV metrics reflect procedure, not fixed list)."
            )
        else:
            fs_proc = reg_entry["feature_selection_procedure"]

        cand_freeze_specs.append(
            {
                "candidate_id": cid,
                "wp02_experiment_id": c_cfg["wp02_experiment_id"],
                "proposed_wp04b_role": c_cfg["proposed_wp04b_role"],
                "exact_algorithm": (
                    "XGBoost Classifier (CPU hist)" if c_cfg["model_family"] == "xgboost" else "Regularized Logistic Regression"
                ),
                "model_family": c_cfg["model_family"],
                "predictor_eligibility_specification": "Protocol v1.0 approved FS-B (until/unless v1.1 timing revision approved)",
                "feature_selection_procedure": fs_proc,
                "preprocessing_pipeline": f"{pre_id['class']} (mode={pre_id['mode']}, scaling={pre_id['scaling_strategy']})",
                "hyperparameter_configuration_or_selection_rule": reg_entry["hyperparameter_configuration"],
                "training_procedure": (
                    "Fit preprocessing + feature selector (if applicable) + estimator strictly on cohort_A_development.csv "
                    "using unweighted empirical prevalence."
                ),
                "calibration_fitting_procedure": (
                    "Generate 5-fold outer development OOF predictions strictly inside cohort_A_development.csv folds, "
                    "fit single PlattCalibrator (sigmoid) on development OOF predictions (NEVER holdout labels), "
                    "and attach to full-development estimator."
                ),
                "threshold_selection_rule": "Prespecified [0.05, 0.07, 0.10, 0.15, 0.20, 0.50] plus dev-OOF frozen prevalence & Youden thresholds.",
                "missingness_handling": f"{pre_id['missing_strategy']} + add_missing_indicators={pre_id['add_missing_indicators']}",
                "software_versions": f"python={versions['python']}, sklearn={versions['scikit-learn']}, xgboost={versions['xgboost']}",
                "random_seeds": f"split_and_cv_seed={seed}, wp03_boot_seed=20260301, wp04b_holdout_boot_seed={config['wp04b_holdout_protocol']['holdout_bootstrap_seed']}",
                "source_and_configuration_hashes": f"config={config_sha[:12]}..; wp04a_run={run_hash[:12]}..",
                "required_development_artifacts": "cohort_A_development.csv, fold_registry.json, FS_B_approved.json, preprocessing_specification.json",
                "role_approval_status": "APPROVED" if validated_freeze_approval else "PROPOSED_PENDING_HUMAN_APPROVAL",
            }
        )

    freeze_dir = output_dir / "freeze_package"
    app_dir = output_dir / "approval_package"
    freeze_dir.mkdir(parents=True, exist_ok=True)
    app_dir.mkdir(parents=True, exist_ok=True)

    write_json(freeze_dir / "c03_full_dev_selector_diagnostic.json", c03_full_diag)
    write_json(
        freeze_dir / "proposed_model_freeze_spec.json",
        {
            "schema_version": "wp04a-model-freeze-spec-v1",
            "protocol_version": config["protocol_version"],
            "data_mode": mode,
            "holdout_accessed": False,
            "holdout_scored": False,
            "candidates": cand_freeze_specs,
            "software_versions": versions,
            "code_hashes": code_hashes,
            "config_sha256": config_sha,
            "wp01_frozen_hashes": wp01_bundle["frozen_hashes"],
            "wp02_run_hash": wp02_bundle["manifest"]["run_hash"],
            "wp03_run_hash": wp03_bundle["manifest"]["run_hash"],
        },
    )

    hold_proto = {
        "schema_version": "wp04b-holdout-protocol-v1",
        "protocol_version": config["protocol_version"],
        "data_mode": mode,
        "holdout_target": "splits/holdout_sealed/cohort_A_holdout.csv",
        "holdout_currently_sealed": True,
        "retrospective_holdout_model_selection_prohibited": True,
        **config["wp04b_holdout_protocol"],
        "handling_of_undefined_metrics": (
            "If calibration slope or AUROC/AP cannot be estimated (e.g. constant predictions or single class), "
            "report NaN with explicit status flag rather than substituting arbitrary values."
        ),
        "interpretation_limitations": (
            "With ~28 expected positive events in actual sealed holdout (402 rows), holdout AP, AUROC, and calibration "
            "slopes carry substantial sampling uncertainty; report 2,000-replicate bootstrap 95% CIs transparently."
        ),
    }
    write_json(freeze_dir / "wp04b_holdout_evaluation_protocol.json", hold_proto)

    proto_md = [
        "# WP04-B Final Holdout Evaluation Protocol (Prespecified Before Holdout Unsealing)",
        "",
        f"- **Primary Candidate**: `{hold_proto['primary_candidate']}` (with `{hold_proto['co_primary_full_reference']}` as full-feature reference)",
        f"- **Comparators**: `{hold_proto['comparators']}` | **Reporting Order**: `{hold_proto['reporting_order']}`",
        f"- **Primary Metric**: `{hold_proto['primary_metric']}` | **Secondary Metrics**: `{hold_proto['secondary_metrics']}`",
        f"- **Calibration Method**: `{hold_proto['calibration_method']}` (fitted strictly on development OOF predictions, NEVER holdout)",
        f"- **Bootstrap CIs**: `{hold_proto['n_replicates']}` stratified replicates (`seed={hold_proto['holdout_bootstrap_seed']}`)",
        "- **Rule**: Retrospective selection among C01–C04 after seeing holdout metrics is strictly prohibited.",
        "",
    ]
    (freeze_dir / "wp04b_holdout_evaluation_protocol.md").write_text("\n".join(proto_md), encoding="utf-8")

    # Determine signed vs unsigned freeze state
    both_signed = bool(validated_timing_approval and validated_freeze_approval)
    no_go = e20_result["report"]["overall_decision"] == "NO-GO"
    authorized_wp04b = both_signed and not no_go

    freeze_manifest = {
        "schema_version": "wp04a-freeze-manifest-v1",
        "protocol_version": config["protocol_version"],
        "data_mode": mode,
        "freeze_status": "SIGNED_FROZEN_READY_FOR_WP04B" if authorized_wp04b else "UNSIGNED_PROPOSED_PENDING_HUMAN_APPROVAL",
        "signed": authorized_wp04b,
        "holdout_accessed": False,
        "holdout_scored": False,
        "wp04b_holdout_unsealing_authorized": authorized_wp04b,
        "decision_gate": e20_result["report"]["overall_decision"],
        "timing_approval": validated_timing_approval or {"verified": False, "status": "PENDING_HUMAN_APPROVAL"},
        "freeze_approval": validated_freeze_approval or {"verified": False, "status": "PENDING_HUMAN_APPROVAL"},
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(freeze_dir / "final_model_freeze_manifest.json", freeze_manifest)

    # T25 Proposed Final Model Freeze Specification
    t25_df = add_table_metadata(
        pd.DataFrame(cand_freeze_specs),
        data_source=data_src,
        evaluation_scope="pre_holdout_proposed_freeze_specification",
        applicable_cohort="cohort_A_development_refit_to_sealed_holdout",
        candidate_configuration=[f"{c['candidate_id']}:{c['proposed_wp04b_role']}" for c in cand_freeze_specs],
        exploratory_status="unsigned_proposed_freeze" if not authorized_wp04b else "human_signed_frozen_specification",
        result_availability="AVAILABLE",
        statistical_limitations=(
            "Development CV metrics reflect fold-local procedures; full-dev refit artifacts are evaluated once on "
            "sealed holdout only after explicit human freeze approval."
        ),
    )
    write_csv_atomic(t25_df, output_dir / "tables" / "T25_proposed_final_model_freeze_specification.csv")

    # Offline Human Approval Templates & HTML Review Artifact
    t16_df = e14_result["t16_df"]
    unc_df = t16_df[t16_df["temporal_eligibility"].isin(["TIMING_UNCERTAIN", "INSUFFICIENT_DOCUMENTATION"])].copy()
    if len(unc_df):
        tmpl_df = unc_df[
            [
                "original_feature_name",
                "temporal_eligibility",
                "evidence_confidence",
                "c03_l1_selection_freq_5fold",
                "recommended_action",
            ]
        ].copy()
    else:
        tmpl_df = pd.DataFrame(
            columns=[
                "original_feature_name",
                "temporal_eligibility",
                "evidence_confidence",
                "c03_l1_selection_freq_5fold",
                "recommended_action",
            ]
        )
    tmpl_df["human_timing_decision"] = "PENDING"
    tmpl_df["reviewer_identity"] = "PENDING"
    tmpl_df["approval_date"] = "PENDING"
    write_csv_atomic(tmpl_df, app_dir / "timing_approval_template.csv")

    write_json(
        app_dir / "freeze_approval_template.json",
        {
            "reviewer_identity": "PENDING",
            "approval_date": "PENDING",
            "synthetic_test_approval": False,
            "approval_status": "PENDING",
            "approved_primary_candidate": "C03",
            "approved_comparators": ["C01", "C02", "C04"],
            "approved_calibration_method": "sigmoid",
            "reviewer_notes": "",
        },
    )

    review_html = _build_offline_review_html(
        e14_result["report"],
        e18_result["report"],
        e20_result["report"],
        t16_df,
        e20_result["t24_df"],
        cand_freeze_specs,
    )
    (app_dir / "wp04a_scientific_review.html").write_text(review_html, encoding="utf-8")

    inst_lines = [
        "# WP04-A Offline Scientific Approval & Model Freeze Instructions",
        "",
        "1. Open `approval_package/wp04a_scientific_review.html` locally in a browser on the offline workstation.",
        "2. Review all E14 uncertain predictors (`timing_approval_template.csv`), E18 zero-padding diagnostics, and E20 gate findings.",
        "3. Enter your researcher identity, ISO date, timing decisions, and freeze selections, then export `signed_timing_approval.json` and `signed_freeze_approval.json`.",
        "4. Submit approvals via `scripts/submit_wp04a_approval.py` to generate a signed `final_model_freeze_manifest.json`.",
        "",
    ]
    (app_dir / "APPROVAL_AND_FREEZE_INSTRUCTIONS.md").write_text("\n".join(inst_lines), encoding="utf-8")

    return {
        "freeze_manifest": freeze_manifest,
        "c03_full_dev_diagnostic": c03_full_diag,
        "t25_df": t25_df,
    }
