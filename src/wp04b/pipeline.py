"""Human-gated FS-B revision and single-shot WP04-B evaluation."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from experiments.core import fit_model, rank_features
from wp03.calibration import PlattCalibrator, _fit_candidate_procedure_on_partition
from wp03.io_utils import compute_dict_sha256, data_source_label, read_json, safe_child, write_csv_atomic, write_json
from wp04a.io_utils import ApprovalError, GovernanceError
from wp04a.robustness import run_fold_local_refit_with_nested_sigmoid
from wp04b.inputs import (
    BASELINE, CANDIDATES, ENDPOINT, FREEZE, HOLDOUT, MECHANISM, STATES, TIMING_PROPOSAL, VERSION,
    approve_timing, load_base_oof, load_base_recipes, load_development, load_protocol, parse_partition, require,
    sha256_bytes, sha_file, source_fingerprint, verify_signature,
)
from wp04b.reporting import (
    CONDITIONAL, DEVELOPMENT_SCOPE, FINAL_SIGMOID, HOLDOUT_SCOPE, HOLDOUT_STATES, METRICS,
    comparison_plan, model_key, plot_holdout,
    summarize_predictions, summarize_selections, threshold_table,
)

REVISION_ARTIFACTS = (
    "development_metrics.csv", "development_paired_comparisons.csv", "development_selection.csv",
    "c03_full_development_selector.csv", "c03_selector_summary.json", "development_report.md",
)
RESULT_ARTIFACTS = (
    "holdout_metrics.csv", "holdout_paired_comparisons.csv", "holdout_threshold_net_benefit.csv",
    "holdout_performance.png", "holdout_performance.svg", "holdout_paired_ap.png", "holdout_paired_ap.svg",
    "holdout_report.md",
)


def prepare_timing(sources, output):
    sources.check_paths(output)
    sources.check_seal()
    inputs = load_protocol(sources)
    proposal = inputs["proposal"]
    require(not sources.receipt_path(inputs["holdout_sha256"]).exists(), "Holdout receipt already exists", GovernanceError)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / TIMING_PROPOSAL, proposal)
    write_json(output / "timing_approval_template.json", {
        "signer": "", "reviewer_identity": "", "approval_date": "", "decision": "",
        "synthetic_test_approval": False, "proposal": proposal,
    })
    excluded = "\n".join("- " + name for name in proposal["excluded"])
    (output / "timing_review.md").write_text(
        "# FS-B timing approval\n\n"
        f"Data mode {sources.mode}. FS-B {proposal['base_predictor_count']} → {proposal['predictor_count']}.\n\n"
        f"Review the retrospective admission-day baseline window and the dataset-defined endpoint `{ENDPOINT}`. "
        "The available timing is at calendar-day resolution and early events can overlap the measurement window. "
        "Review whether excluding the predictors below adequately addresses the flagged specimen timing.\n\n"
        f"{excluded}\n\n"
        "Review the complete ordered allowlist in timing_proposal.json. If satisfied, create a separate copy of "
        "timing_approval_template.json, enter your authorized signer principal, name, ISO date, and the decision "
        "APPROVE_DEVELOPMENT_ONLY. Keep the embedded proposal intact and sign the exact file with the wp04b-timing "
        "OpenSSH signature namespace. This approval authorizes development evaluation only.\n", encoding="utf-8",
    )
    return proposal


def _fold_indices(df, registry, pid):
    lookup = {p: i for i, p in enumerate(df[pid])}
    return {
        int(fold["fold_id"]): tuple(np.array([lookup[p] for p in fold[k]], dtype=int)
                                  for k in ("train_patient_ids", "val_patient_ids"))
        for fold in registry["primary_outer_cv"]
    }


def _selector_diagnostic(selected, diagnostics):
    scores = diagnostics["original_predictor_scores"]
    return {
        "mechanism": MECHANISM,
        "n_nonzero_original_predictors": sum(score > 0.0 for score in scores.values()),
        "n_nonzero_encoded_coefficients": diagnostics["n_nonzero_encoded_coefficients"],
        "n_nonzero_in_top_30": sum(scores[f] > 0.0 for f in selected),
        "n_zero_padding_in_top_30": sum(scores[f] == 0.0 for f in selected),
        "rows": [{"rank": i, "feature": feature, "original_predictor_score": scores[feature],
                  "selection_source": "nonzero_L1" if scores[feature] > 0.0 else "zero_score_padding"}
                 for i, feature in enumerate(selected, 1)],
    }


def _raw_digest(probabilities):
    return compute_dict_sha256(np.round(probabilities, 12).tolist())


def _thresholds(y, predictions, fixed):
    result = {}
    for cid in CANDIDATES:
        result[cid] = {}
        for development_state, final_state in zip(STATES, HOLDOUT_STATES):
            p = predictions[model_key(cid, development_state)]
            fpr, tpr, th = roc_curve(y, p)
            valid = np.isfinite(th) & (th > 0) & (th < 1)
            if valid.any():
                j = tpr[valid] - fpr[valid]
                youden = th[valid][np.isclose(j, j.max(), atol=1e-12)].min()
            else:
                youden = y.mean()
            result[cid][final_state] = {"development_prevalence": float(y.mean()), "development_youden": float(youden)}
    return {"fixed": fixed, "development_oof": result}


def _bootstrap(protocol):
    return {
        "replicates": protocol["n_replicates"],
        "seed": protocol["holdout_bootstrap_seed"],
        "confidence": protocol["confidence_level"],
    }


def _operating_points(inputs):
    config = inputs["config4"]
    return sorted(set(inputs["protocol"]["operating_thresholds"]) | set(config["decision_curve"]["anchor_thresholds"]))


def _recipe_for_freeze(recipe):
    return {k: recipe[k] for k in ("model", "method", "k", "params", "selected")}


def run_revision(sources, output, timing, timing_signature, timing_signer, trust):
    """Run the four affected development procedures once, then emit an unsigned freeze."""
    sources.check_paths(output)
    sources.check_seal()
    inputs = load_protocol(sources)
    require(not sources.receipt_path(inputs["holdout_sha256"]).exists(), "Holdout receipt already exists", GovernanceError)
    proposal = inputs["proposal"]
    _, timing_digest = approve_timing(timing, timing_signature, timing_signer, trust, proposal)
    output.mkdir(parents=True, exist_ok=False)
    fingerprint = source_fingerprint()
    df, y, registry, records = load_development(inputs)
    pid = inputs["split"]["grouping_identifier"]
    folds = _fold_indices(df, registry, pid)
    fold_labels = np.full(len(y), -1, dtype=int)
    for fid, (_, validation) in folds.items():
        fold_labels[validation] = fid
    config2 = inputs["config2"]
    config4 = inputs["config4"]
    cal_cfg = config4["calibration"]
    seed = int(registry["random_seed"])
    base = inputs["base"]
    revised = proposal["allowlist"]
    pids = df[pid].to_numpy()
    predictions = {}
    predictor_info = {}
    selection_rows = []
    full_recipes = {}
    estimator_parameters = {}
    recipes_by_fold = {}
    oof_digests = {}
    c03 = {}
    for cid in CANDIDATES:
        spec = inputs["specs"][cid]
        original_recipes = load_base_recipes(inputs, cid)
        require(set(original_recipes) == set(folds), "WP03 selection history fold mismatch")
        outer = {}
        refit = run_fold_local_refit_with_nested_sigmoid(
            spec, df, y, pid, records, revised, registry, config2, cal_cfg,
            use_registered_outer_tuning_folds=True, outer_recipes=outer,
        )
        require(np.array_equal(refit["fold"], fold_labels), "Revised OOF fold misalignment")
        revised_raw = refit["p_uncalibrated"].to_numpy()
        oof_digests[cid] = _raw_digest(revised_raw)
        recipes_by_fold[cid] = {str(fid): _recipe_for_freeze(r) for fid, r in outer.items()}
        diagnostic = {} if cid == "C03" else None
        full_model, selected, recipe = _fit_candidate_procedure_on_partition(
            spec, df, y, pids, records, revised, np.arange(len(y)), config2, seed,
            int(cal_cfg["nested_sub_inner_folds"]), fold_seed_offset=0, selector_diagnostics=diagnostic,
        )
        full_recipes[cid] = _recipe_for_freeze({**recipe, "selected": selected})
        estimator_parameters[cid] = full_model.named_steps["model"].get_params(deep=False)
        for version, recs, count in (("v1.0", original_recipes, len(base)), (VERSION, outer, len(revised))):
            info = summarize_selections(recs, count)
            info["mean_outer_fold_nonzero_l1_predictors"] = None
            info["mean_outer_fold_zero_padding"] = None
            if cid == "C03" and version == "v1.0":
                info["mean_outer_fold_nonzero_l1_predictors"] = inputs["base_stability"]["mean_nonzero_l1_per_fold"]
                info["mean_outer_fold_zero_padding"] = inputs["base_stability"]["mean_zero_padded_slots_per_fold"]
            if cid == "C03" and version == VERSION:
                diagnostics = [_selector_diagnostic(r["selected"], r["selector_diagnostics"]) for r in recs.values()]
                info["mean_outer_fold_nonzero_l1_predictors"] = float(np.mean([d["n_nonzero_original_predictors"] for d in diagnostics]))
                info["mean_outer_fold_zero_padding"] = float(np.mean([d["n_zero_padding_in_top_30"] for d in diagnostics]))
            selection_rows.append({"evaluation_scope": DEVELOPMENT_SCOPE, "data_source": data_source_label(sources.mode),
                                   "feature_set_version": version, "candidate": cid, **info})
            for state in STATES:
                key = model_key(cid, state, version)
                predictor_info[key] = info
                predictions[key] = (load_base_oof(inputs, cid, state, df, y, fold_labels)
                                    if version == "v1.0" else refit["p_" + state].to_numpy())
        if cid == "C03":
            c03[VERSION] = _selector_diagnostic(selected, diagnostic)

    base_diag = {}
    base_rank, base_scores = rank_features("l1", "logistic_regression", records, df[base], y, seed,
                                         config2["shap_sample_size"], diagnostics=base_diag)
    base_diag["original_predictor_scores"] = base_scores
    c03["v1.0"] = _selector_diagnostic(base_rank[:30], base_diag)
    old = inputs["base_c03"]
    require(base_rank[:30] == old["selected_top_k_predictors"]
            and c03["v1.0"]["n_nonzero_original_predictors"] == old["n_nonzero_l1_on_full_dev"]
            and c03["v1.0"]["n_zero_padding_in_top_30"] == old["n_zero_padded_in_top_k"],
            "Reproduced v1.0 C03 selector differs from preserved WP04-A diagnostic")
    dev_boot = config4["bootstrap"]
    boot = {"replicates": dev_boot["n_replicates"], "seed": dev_boot["seed"],
            "confidence": dev_boot["confidence_level"]}
    metrics, comparisons, _ = summarize_predictions(y, predictions, predictor_info, sources.mode, DEVELOPMENT_SCOPE, boot)
    write_csv_atomic(metrics, output / "development_metrics.csv")
    write_csv_atomic(comparisons, output / "development_paired_comparisons.csv")
    write_csv_atomic(pd.DataFrame(selection_rows), output / "development_selection.csv")
    selector_rows = []
    selector_summary = {}
    for version, info in c03.items():
        selector_rows.extend({"evaluation_scope": "full_development_selector", "data_source": data_source_label(sources.mode),
                              "feature_set_version": version, **row} for row in info["rows"])
        selector_summary[version] = {k: v for k, v in info.items() if k != "rows"}
    write_csv_atomic(pd.DataFrame(selector_rows), output / "c03_full_development_selector.csv")
    write_json(output / "c03_selector_summary.json", {"data_source": data_source_label(sources.mode), **selector_summary})
    _write_development_report(output, sources.mode, metrics, comparisons, proposal, boot, selector_summary)
    manifest = {
        "schema_version": "wp04b-freeze-manifest-v1",
        "approval_decision_if_signed": "APPROVE_FINAL_SCIENTIFIC_FREEZE_FOR_SINGLE_SHOT_EVALUATION",
        "feature_set_version": VERSION,
        "configuration_rationale": "Remove seven temporally uncertain fields under the admission-day protocol and preserve all model roles.",
        "timing_proposal": proposal,
        "timing_approval_sha256": timing_digest,
        "timing_signer": timing_signer,
        "development_artifacts": {name: sha_file(output / name) for name in REVISION_ARTIFACTS},
        "holdout_target": HOLDOUT,
        "holdout_sha256_from_wp01_manifest": inputs["holdout_sha256"],
        "fold_registry_sha256": inputs["fold_sha256"],
        "preprocessing_specification_sha256": inputs["preprocessor_sha256"],
        "development_sha256": inputs["split"]["artifact_hashes"]["splits/development/cohort_A_development.csv"],
        "patient_unit": "one record per frozen patient",
        "config2": config2,
        "model_roles": inputs["specs"],
        "fitting_seed": seed,
        "c03_selector": {"solver": "saga", "l1_ratio": 1, "C": 0.1, "max_iter": 5000,
                         "k": 30, "ordering": "descending sum of absolute encoded coefficients then ascending feature name"},
        "full_development_recipes": full_recipes,
        "full_development_estimator_parameters": estimator_parameters,
        "preprocessing": "WP02 default fold-local preprocessing with frozen WP01 types and missingness policies",
        "calibration": {
            "method": "non-negative-slope sigmoid on logits using frozen outer development OOF raw probabilities",
            "logit_eps": cal_cfg["logit_eps"],
            "ridge": 1e-6,
            "outer_fold_recipes": recipes_by_fold,
            "development_oof_rounded_12_sha256": oof_digests,
        },
        "development_prevalence": float(y.mean()),
        "thresholds": _thresholds(y, predictions, _operating_points(inputs)),
        "decision_threshold_interpretation": "exploratory net benefit at prespecified and development-only thresholds",
        "primary_comparison": {"metric": "average_precision", "a": "C03", "b": "C01", "state": FINAL_SIGMOID},
        "primary_candidate": "C03",
        "reporting_order": [*CANDIDATES, BASELINE],
        "performance_metrics": [*METRICS, "calibration_intercept", "calibration_slope",
                                "brier_skill_vs_development_prevalence", "net_benefit"],
        "comparisons": comparison_plan(HOLDOUT_SCOPE),
        "bootstrap": _bootstrap(inputs["protocol"]),
        "uncertainty_scope": CONDITIONAL,
        "holdout_accessed": False,
        "runtime": fingerprint,
    }
    require(source_fingerprint() == fingerprint, "Software changed during the revision")
    require(load_protocol(sources)["proposal"] == proposal, "Prior evidence changed during the revision")
    write_json(output / FREEZE, manifest)
    return manifest


def _write_development_report(output, mode, metrics, comparisons, proposal, boot, selector):
    changed = comparisons[(comparisons.comparison == "timing_revision") &
                          (comparisons.metric == "average_precision") & (comparisons.state_a == "nested_sigmoid")]
    processed = "\n".join(
        f"- {row.candidate_a} AP change {row.point_diff:+.4f} ({row.ci_lower:+.4f} to {row.ci_upper:+.4f}). "
        + ("The interval includes zero." if row.ci_lower <= 0 <= row.ci_upper else "Directional exploratory result.")
        for row in changed.itertuples()
    )
    (output / "development_report.md").write_text(
        "# WP04-B preparation | Development OOF comparisons\n\n"
        f"Data source {data_source_label(mode)}. {int(metrics.iloc[0].events)} events among "
        f"{int(metrics.iloc[0].n)} patients. FS-B {proposal['base_predictor_count']} → {proposal['predictor_count']}.\n\n"
        f"Nested sigmoid AP changes after the timing exclusions\n\n{processed}\n\n"
        f"{boot['replicates']} paired bootstrap replicates. {CONDITIONAL} The uncertainty excludes variation from "
        "refitting and model development. Calibration intercept and slope are descriptive point estimates. "
        "All secondary contrasts are exploratory. In nested development calibration, different fitted calibrators "
        "can change pooled rankings across folds.\n\n"
        f"Full-development C03 v1.0 has {selector['v1.0']['n_nonzero_original_predictors']} original predictors "
        f"with nonzero L1 weight and {selector['v1.0']['n_zero_padding_in_top_30']} padded slots. "
        f"Timing-safe C03 has {selector[VERSION]['n_nonzero_original_predictors']} original predictors "
        f"with nonzero L1 weight and {selector[VERSION]['n_zero_padding_in_top_30']} padded slots. "
        "See the selector CSV for the distinction by predictor. Padded slots reflect deterministic ordering. "
        "The full-development selected lists and fold-local development performance describe different fits.\n",
        encoding="utf-8",
    )


def verify_freeze(sources, revision_dir, freeze_signature, freeze_signer, timing, timing_signature, timing_signer,
                  trust, *, check_runtime=True, check_access=True):
    """Verify both detached signatures, the frozen protocol and signed artifact hashes."""
    sources.check_paths(revision_dir)
    inputs = load_protocol(sources)
    if check_access:
        sources.check_seal()
        require(not sources.receipt_path(inputs["holdout_sha256"]).exists(),
                "Holdout single-shot authorization is already consumed", GovernanceError)
    proposal = inputs["proposal"]
    _, timing_digest = approve_timing(timing, timing_signature, timing_signer, trust, proposal)
    manifest, freeze_digest = verify_signature(revision_dir / FREEZE, freeze_signature, freeze_signer,
                                               trust, "wp04b-freeze", sources.mode)
    require(manifest["schema_version"] == "wp04b-freeze-manifest-v1"
            and manifest["approval_decision_if_signed"] == "APPROVE_FINAL_SCIENTIFIC_FREEZE_FOR_SINGLE_SHOT_EVALUATION"
            and manifest["timing_proposal"] == proposal and manifest["timing_approval_sha256"] == timing_digest
            and manifest["timing_signer"] == timing_signer and manifest["holdout_accessed"] is False
            and manifest["feature_set_version"] == VERSION and manifest["holdout_target"] == HOLDOUT
            and manifest["holdout_sha256_from_wp01_manifest"] == inputs["holdout_sha256"]
            and manifest["fold_registry_sha256"] == inputs["fold_sha256"]
            and manifest["preprocessing_specification_sha256"] == inputs["preprocessor_sha256"]
            and manifest["config2"] == inputs["config2"] and manifest["model_roles"] == inputs["specs"]
            and manifest["development_sha256"] == inputs["split"]["artifact_hashes"]["splits/development/cohort_A_development.csv"]
            and manifest["bootstrap"] == _bootstrap(inputs["protocol"])
            and manifest["thresholds"]["fixed"] == _operating_points(inputs)
            and compute_dict_sha256(manifest["comparisons"]) == compute_dict_sha256(comparison_plan(HOLDOUT_SCOPE))
            and manifest["primary_comparison"] == {"metric": "average_precision", "a": "C03", "b": "C01", "state": FINAL_SIGMOID}
            and manifest["reporting_order"] == [*CANDIDATES, BASELINE]
            and set(manifest["development_artifacts"]) == set(REVISION_ARTIFACTS),
            "Signed freeze does not match the approved protocol", ApprovalError)
    for name, sha in manifest["development_artifacts"].items():
        require(sha_file(safe_child(revision_dir, name)) == sha,
                "Signed development artifact changed: " + name, ApprovalError)
    if check_runtime:
        require(manifest["runtime"] == source_fingerprint(), "Software or library versions differ from the freeze", ApprovalError)
    return inputs, manifest, freeze_digest


def _fit_frozen(recipe, df, y, records, train, seed, allowed, config, spec):
    selected = recipe["selected"]
    model, method, params = recipe["model"], recipe["method"], recipe["params"]
    require(model == spec["model_family"] and len(selected) == len(set(selected)) > 0
            and set(selected) <= set(allowed)
            and (params in config["search"][model] if spec["optimize"] else params == {})
            and (selected == allowed and recipe["k"] == 0 if method == "full"
                 else len(selected) == min(recipe["k"], len(allowed)))
            and (method in ("full", "mi", "l1", "shap") and (method == "full" or recipe["k"] in config["counts"])
                 if spec["method"] == "adaptive" else method == spec["method"] and recipe["k"] == spec["k"]),
            "Invalid frozen model recipe", ApprovalError)
    return fit_model(model, [r for r in records if r.feature_name in selected], df.iloc[train][selected],
                     y[train], seed, params, config["imbalance_strategy"])


def _refit_for_holdout(inputs, manifest):
    df, y, registry, records = load_development(inputs)
    pid = inputs["split"]["grouping_identifier"]
    folds = _fold_indices(df, registry, pid)
    features = inputs["proposal"]["allowlist"]
    seed = int(registry["random_seed"])
    config = inputs["config2"]
    recipe_info = manifest["calibration"]
    eps = inputs["config4"]["calibration"]["logit_eps"]
    require(seed == manifest["fitting_seed"] and eps == recipe_info["logit_eps"]
            and recipe_info["ridge"] == 1e-6
            and float(y.mean()) == manifest["development_prevalence"],
            "Frozen development prevalence, RNG seed or calibration epsilon mismatch")
    models = {}
    for cid in CANDIDATES:
        spec = inputs["specs"][cid]
        outer = recipe_info["outer_fold_recipes"][cid]
        require(set(outer) == {str(fid) for fid in folds}, "Frozen outer fold recipes incomplete")
        raw = np.full(len(y), np.nan)
        for fid, (train, validation) in folds.items():
            recipe = outer[str(fid)]
            model = _fit_frozen(recipe, df, y, records, train, seed, features, config, spec)
            raw[validation] = model.predict_proba(df.iloc[validation][recipe["selected"]])[:, 1]
        require(np.isfinite(raw).all() and _raw_digest(raw) == recipe_info["development_oof_rounded_12_sha256"][cid],
                "Reproduced development OOF predictions differ from the signed freeze", ApprovalError)
        cal = PlattCalibrator(eps=eps, ridge=recipe_info["ridge"]).fit(raw, y)
        recipe = manifest["full_development_recipes"][cid]
        model = _fit_frozen(recipe, df, y, records, np.arange(len(y)), seed, features, config, spec)
        require(compute_dict_sha256(model.named_steps["model"].get_params(deep=False))
                == compute_dict_sha256(manifest["full_development_estimator_parameters"][cid]),
                "Refit estimator parameters differ from the signed freeze", ApprovalError)
        models[cid] = (model, recipe["selected"], cal)
    return models, set(df[pid])


def _consume_holdout(inputs, freeze_digest, signer):
    """Record an exclusive, durable receipt immediately before the first holdout byte read."""
    sources = inputs["sources"]
    sources.check_seal()
    receipt = sources.receipt_path(inputs["holdout_sha256"])
    receipt.parent.mkdir(parents=True, exist_ok=True)
    entry = {"freeze_manifest_sha256": freeze_digest, "holdout_sha256": inputs["holdout_sha256"],
             "freeze_signer": signer, "data_mode": sources.mode,
             "opened_utc": datetime.now(timezone.utc).isoformat()}
    try:
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump(entry, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise GovernanceError("Holdout single-shot authorization is already consumed") from exc
    data = safe_child(sources.phase04, HOLDOUT).read_bytes()
    require(sha256_bytes(data) == inputs["holdout_sha256"], "Sealed holdout content differs from WP01 assignment")
    return data, entry, sha_file(receipt)


def run_holdout(sources, revision_dir, output, freeze_signature, freeze_signer, timing, timing_signature,
                timing_signer, trust, *, authorized_final_evaluation):
    """Fit all frozen models before consuming the one-shot holdout receipt."""
    require(authorized_final_evaluation is True, "Explicit offline final evaluation authorization is required", ApprovalError)
    sources.check_paths(output)
    require(not output.resolve().is_relative_to(revision_dir.resolve())
            and not revision_dir.resolve().is_relative_to(output.resolve()),
            "Final and development output directories must be separate", GovernanceError)
    inputs, manifest, freeze_sha = verify_freeze(sources, revision_dir, freeze_signature, freeze_signer,
                                                 timing, timing_signature, timing_signer, trust)
    output.mkdir(parents=True, exist_ok=False)
    models, dev_patients = _refit_for_holdout(inputs, manifest)
    _, _, rechecked_sha = verify_freeze(sources, revision_dir, freeze_signature, freeze_signer, timing,
                                        timing_signature, timing_signer, trust)
    require(rechecked_sha == freeze_sha, "Freeze changed during development-only refit", ApprovalError)
    data, receipt, receipt_sha = _consume_holdout(inputs, freeze_sha, freeze_signer)
    hold, y = parse_partition(data, inputs["split"], inputs["base"], "holdout_summary")
    require(dev_patients.isdisjoint(hold[inputs["split"]["grouping_identifier"]]),
            "Frozen development and holdout patients overlap", GovernanceError)
    probabilities = {}
    predictor_info = {}
    for cid in CANDIDATES:
        model, features, calibrator = models[cid]
        raw = model.predict_proba(hold[features])[:, 1]
        for state, p in zip(HOLDOUT_STATES, (raw, calibrator.predict(raw))):
            key = model_key(cid, state)
            probabilities[key] = p
            predictor_info[key] = {"predictor_count": len(features)}
    base_key = model_key(BASELINE, "constant")
    probabilities[base_key] = np.full(len(y), manifest["development_prevalence"])
    predictor_info[base_key] = {"predictor_count": 0}

    metrics, comparisons, draws = summarize_predictions(
        y, probabilities, predictor_info, sources.mode, HOLDOUT_SCOPE, manifest["bootstrap"],
    )
    thresholds = threshold_table(y, probabilities, manifest["thresholds"], draws, manifest["bootstrap"]["confidence"], sources.mode)
    write_csv_atomic(metrics, output / "holdout_metrics.csv")
    write_csv_atomic(comparisons, output / "holdout_paired_comparisons.csv")
    write_csv_atomic(thresholds, output / "holdout_threshold_net_benefit.csv")
    plot_holdout(metrics, comparisons, output, sources.mode)
    primary = comparisons[(comparisons.comparison == "feature_efficiency") & (comparisons.metric == "average_precision")
                          & (comparisons.state_a == FINAL_SIGMOID)].iloc[0]
    (output / "holdout_report.md").write_text(
        "# WP04-B | Single-shot final holdout evaluation\n\n"
        f"Data source {data_source_label(sources.mode)}. {int(y.sum())} events among {len(y)} patients. "
        f"Feature configuration {VERSION}. Observed endpoint `{ENDPOINT}`.\n\n"
        f"The primary comparison is sigmoid-calibrated C03 minus C01 on AP. Difference {primary.point_diff:+.4f}, "
        f"paired 95% CI {primary.ci_lower:+.4f} to {primary.ci_upper:+.4f}. "
        + ("The interval includes zero. " if primary.ci_lower <= 0 <= primary.ci_upper else
           "The interval excludes zero in this conditional comparison. ")
        + "Interpret the direction and precision with the limited event count. "
        f"The prevalence reference used development prevalence ({manifest['development_prevalence']:.4f}).\n\n"
        f"{manifest['bootstrap']['replicates']} shared bootstrap draws. {CONDITIONAL} "
        "The intervals exclude retraining and selection variability. AP and AUROC may be unstable with few events. "
        "Calibration slope and intercept are descriptive, and slope is undefined for near-constant predictions. "
        "Secondary contrasts and net benefit are exploratory.\n",
        encoding="utf-8",
    )
    result = {
        "schema_version": "wp04b-results-v1",
        "evaluation_scope": HOLDOUT_SCOPE,
        "data_mode": sources.mode,
        "feature_set_version": VERSION,
        "endpoint": ENDPOINT,
        "freeze_manifest_sha256": freeze_sha,
        "access_receipt_sha256": receipt_sha,
        "access_receipt": receipt,
        "holdout_accessed": True,
        "holdout_scored": True,
        "n": len(y),
        "events": int(y.sum()),
        "development_prevalence": manifest["development_prevalence"],
        "bootstrap": manifest["bootstrap"],
        "artifacts": {name: sha_file(output / name) for name in RESULT_ARTIFACTS},
    }
    write_json(output / "manifest.json", result)
    return result
