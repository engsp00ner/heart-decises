"""Independent aggregate verification without loading a development or holdout partition."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wp03.io_utils import data_source_label, read_json, safe_child
from wp04b.inputs import BASELINE, CANDIDATES, ENDPOINT, VERSION, require, sha_file
from wp04b.pipeline import RESULT_ARTIFACTS, verify_freeze
from wp04b.reporting import HOLDOUT_SCOPE, HOLDOUT_STATES, METRICS, comparison_plan, model_key


def _same(a, b):
    return bool(np.allclose(a, b, rtol=1e-9, atol=1e-11))


def _unique_index(df, columns):
    require(not df.duplicated(columns).any(), "Duplicate aggregate table row")
    return df.set_index(columns)


def _table(output, name, expected_columns, mode):
    frame = pd.read_csv(safe_child(output, name))
    require(set(frame.columns) == set(expected_columns) | {"evaluation_scope", "data_source"}
            and set(frame["evaluation_scope"]) == {HOLDOUT_SCOPE}
            and set(frame["data_source"]) == {data_source_label(mode)}, "Unexpected aggregate schema or scope")
    return frame


def verify_results(sources, revision, output, freeze_signature, freeze_signer, timing, timing_signature, timing_signer, trust):
    sources.check_paths(output)
    inputs, freeze, frozen_hash = verify_freeze(
        sources, revision, freeze_signature, freeze_signer, timing, timing_signature, timing_signer, trust,
        check_runtime=False, check_access=False,
    )
    result = read_json(safe_child(output, "manifest.json"))
    summary = inputs["split"]["cohort_A"]["holdout_summary"]
    receipt_path = sources.receipt_path(inputs["holdout_sha256"])
    receipt = read_json(receipt_path)
    require(result["schema_version"] == "wp04b-results-v1"
            and result["holdout_accessed"] is True and result["holdout_scored"] is True
            and result["evaluation_scope"] == HOLDOUT_SCOPE and result["data_mode"] == sources.mode
            and result["endpoint"] == ENDPOINT and result["feature_set_version"] == VERSION
            and result["freeze_manifest_sha256"] == frozen_hash and result["access_receipt"] == receipt
            and receipt["freeze_manifest_sha256"] == frozen_hash and receipt["freeze_signer"] == freeze_signer
            and receipt["holdout_sha256"] == inputs["holdout_sha256"] and receipt["data_mode"] == sources.mode
            and result["access_receipt_sha256"] == sha_file(receipt_path)
            and result["n"] == summary["n_records"] and result["events"] == summary["positive_count"]
            and result["bootstrap"] == freeze["bootstrap"]
            and result["development_prevalence"] == freeze["development_prevalence"], "Result or access provenance mismatch")
    require(set(result["artifacts"]) == set(RESULT_ARTIFACTS)
            and {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
            == {*RESULT_ARTIFACTS, "manifest.json"}, "Unexpected result artifact inventory")
    for name, digest in result["artifacts"].items():
        require(sha_file(safe_child(output, name)) == digest, "Result artifact hash mismatch: " + name)

    mode = sources.mode
    metrics = _table(output, "holdout_metrics.csv", {
        "feature_set_version", "candidate", "prediction_state", "n", "events", "predictor_count",
        "calibration_intercept", "calibration_slope", "slope_status",
        "brier_skill_vs_development_prevalence", "brier_skill_lower", "brier_skill_upper",
        *METRICS, *(metric + suffix for metric in METRICS for suffix in ("_lower", "_upper")),
    }, mode)
    keys = [model_key(cid, state) for cid in CANDIDATES for state in HOLDOUT_STATES] + [model_key(BASELINE, "constant")]
    metrics = _unique_index(metrics, ["feature_set_version", "candidate", "prediction_state"])
    require(list(metrics.index) == keys and set(metrics.n) == {result["n"]}
            and set(metrics.events) == {result["events"]}, "Wrong candidate order or patient counts")
    base_key = keys[-1]
    prev = result["development_prevalence"]
    observed = result["events"] / result["n"]
    brier = observed * (1 - prev) ** 2 + (1 - observed) * prev ** 2
    loss = -observed * np.log(prev) - (1 - observed) * np.log1p(-prev)
    ref = metrics.loc[base_key]
    require(_same([ref.average_precision, ref.auroc, ref.brier, ref.log_loss], [observed, 0.5, brier, loss])
            and np.isnan(ref.calibration_slope)
            and _same(metrics.brier_skill_vs_development_prevalence, 1 - metrics.brier / brier),
            "Prevalence-only reference or Brier skill mismatch")
    for key in keys:
        cid = key[1]
        expected = 0 if cid == BASELINE else len(freeze["full_development_recipes"][cid]["selected"])
        require(metrics.loc[key, "predictor_count"] == expected, "Fitted predictor count mismatch")
    for metric in METRICS:
        value = metrics[metric]
        lo, hi = metrics[metric + "_lower"], metrics[metric + "_upper"]
        require(np.isfinite([value, lo, hi]).all() and (value >= 0).all() and (lo >= 0).all()
                and (lo <= hi).all() and (metric == "log_loss" or ((value <= 1).all() and (hi <= 1).all())),
                "Invalid metric or conditional CI")

    pairs = _table(output, "holdout_paired_comparisons.csv", {
        "comparison", "version_a", "version_b", "candidate_a", "candidate_b", "state_a", "state_b", "metric",
        "favorable_direction", "point_diff", "ci_lower", "ci_upper", "n_valid_replicates", "ci_status",
    }, mode)
    expected = [(group, a, b, metric) for group, a, b in comparison_plan(HOLDOUT_SCOPE) for metric in METRICS]
    actual = []
    for row in pairs.itertuples():
        a, b = (row.version_a, row.candidate_a, row.state_a), (row.version_b, row.candidate_b, row.state_b)
        actual.append((row.comparison, a, b, row.metric))
        require(_same(row.point_diff, metrics.loc[a, row.metric] - metrics.loc[b, row.metric])
                and row.n_valid_replicates == freeze["bootstrap"]["replicates"]
                and np.isfinite([row.ci_lower, row.ci_upper]).all() and row.ci_lower <= row.ci_upper
                and row.ci_status == ("includes_zero_inconclusive" if row.ci_lower <= 0 <= row.ci_upper
                                      else "directional_exploratory"), "Paired comparison is inconsistent")
    require(actual == expected, "Missing or unordered prespecified comparisons")

    net = _table(output, "holdout_threshold_net_benefit.csv", {
        "candidate", "prediction_state", "threshold_rule", "threshold", "net_benefit",
        "net_benefit_treat_all", "net_benefit_treat_none", "net_benefit_difference_vs_development_prevalence",
        "paired_lower", "paired_upper",
    }, mode)
    net = _unique_index(net, ["candidate", "prediction_state", "threshold_rule"])
    threshold_keys = set()
    for _, cid, state in keys:
        thresholds = {f"fixed_{t:g}": t for t in freeze["thresholds"]["fixed"]}
        if cid != BASELINE:
            thresholds.update(freeze["thresholds"]["development_oof"][cid][state])
        for rule, threshold in thresholds.items():
            key = (cid, state, rule)
            threshold_keys.add(key)
            row = net.loc[key]
            treat_all = observed - (1 - observed) * threshold / (1 - threshold)
            require(_same(row.threshold, threshold) and _same(row.net_benefit_treat_all, treat_all)
                    and row.net_benefit_treat_none == 0
                    and _same(row.net_benefit_difference_vs_development_prevalence,
                              row.net_benefit - (treat_all if prev >= threshold else 0))
                    and np.isfinite([row.paired_lower, row.paired_upper]).all()
                    and row.paired_lower <= row.paired_upper, "Operating-point table is inconsistent")
    require(set(net.index) == threshold_keys, "Unexpected operating-point rows")
    return {
        "passed": True, "errors": [], "verified_artifact_count": len(RESULT_ARTIFACTS),
        "signed_development_artifact_count": len(freeze["development_artifacts"]),
        "paired_comparison_count": len(pairs), "operating_point_count": len(net),
        "data_mode": mode, "n": result["n"], "events": result["events"],
    }
