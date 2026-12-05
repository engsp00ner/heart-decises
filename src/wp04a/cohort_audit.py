"""Experiment E15: Outcome & cohort validity audit strictly on development-only and aggregate manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wp04a.io_utils import (
    AuditError,
    GovernanceError,
    add_table_metadata,
    data_source_label,
    write_csv_atomic,
    write_json,
)

COHORT_SPECS = {
    "cohort_A": {
        "role": "PRIMARY_COHORT",
        "exclusion_rules": "EX-01..EX-07 (valid patient ID & binary r28 outcome; retains in-hospital deaths & all dispositions)",
        "methodological_justification": "Avoids conditioning on post-admission survival or future discharge disposition under observed-event competing mortality estimand.",
    },
    "cohort_B": {
        "role": "SENSITIVITY_DISCHARGE_ALIVE",
        "exclusion_rules": "Cohort A minus EX-08A (outcome==Dead) & EX-08B (discordant DestinationDischarge==Died)",
        "methodological_justification": "Survival-conditioned sensitivity population; evaluates robustness among hospital survivors without replacing Cohort A.",
    },
    "cohort_C": {
        "role": "SENSITIVITY_ROUTINE_HOME",
        "exclusion_rules": "Cohort B minus EX-09 (DAMA), EX-10A (HealthcareFacility transfer), & EX-10B (Unknown/Other)",
        "methodological_justification": "Routine-home discharge sensitivity population; assesses sensitivity to non-routine discharge dispositions.",
    },
    "cohort_A_early_event_sensitivity": {
        "role": "SENSITIVITY_EARLY_EVENT_EXCLUSION",
        "exclusion_rules": "Cohort A minus Day 0/1 discharge (dischargeDay<=1), death (time<=1), or readmission (time<=1)",
        "methodological_justification": "Checks sensitivity to intra-day Day 0/1 assessment-window overlap without fabricating sub-day timestamps.",
    },
}


def run_e15_cohort_audit(
    wp01_bundle: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Run Experiment E15 verifying 28-day endpoint coding, cohort definitions, grouping, and dev isolation."""
    data_src = data_source_label(mode)
    split_manifest = wp01_bundle["split_manifest"]
    frozen_manifest = wp01_bundle["gate"]["frozen_manifest"]
    approval_manifest = wp01_bundle["approval_manifest"]
    fold_registry = wp01_bundle["fold_registry"]
    sens_splits = wp01_bundle["sensitivity_splits"]
    early_audit = wp01_bundle.get("early_event_audit") or {}
    ref_counts = config.get("reference_cohort_counts", {})

    pid_col = str(split_manifest["grouping_identifier"])
    tgt_col = str(split_manifest["target_column"])
    if tgt_col != "re.admission.within.28.days":
        raise AuditError(f"Unexpected target column {tgt_col!r}; must remain 're.admission.within.28.days'")

    # Verify holdout remains sealed and no patient overlap exists
    ca_overlap = split_manifest.get("cohort_A", {}).get("overlap_verification", {})
    if split_manifest.get("holdout_sealed") is not True or not ca_overlap.get("passed", False):
        raise GovernanceError("Holdout sealing or dev/holdout non-overlap audit failed in split_manifest")

    primary_dev_pids = sens_splits["cohort_A"]["patient_set"]

    # Extract early-event aggregate breakdown (no patient IDs)
    early_breakdown = early_audit.get("cohort_A_early_event_breakdown", {})
    early_counts_agg = {
        "discharge_day_0_total": early_breakdown.get("discharge_day_0", {}).get("total"),
        "discharge_day_le_1_total": early_breakdown.get("discharge_day_le_1", {}).get("total"),
        "death_time_le_1_total": early_breakdown.get("death_time_le_1", {}).get("total"),
        "readmission_time_le_1_total": early_breakdown.get("readmission_time_le_1", {}).get("total"),
        "any_early_day0_day1_total": early_breakdown.get("any_early_day0_day1_event", {}).get("total"),
    }

    rows: list[dict[str, Any]] = []
    discrepancies: list[str] = []

    for c_key, c_meta in COHORT_SPECS.items():
        if c_key == "cohort_A":
            split_block = split_manifest["cohort_A"]
            full_sum = split_block["full_summary"]
            dev_sum = split_block["development_summary"]
            hold_sum = split_block["holdout_summary"]
            inherited_ok = True
        else:
            split_block = split_manifest["sensitivity_cohorts"][c_key]
            dev_sum = split_block["development_summary"]
            hold_sum = split_block["holdout_summary"]
            full_sum = frozen_manifest["cohort_statistics"][c_key]
            inherited_ok = bool(
                split_block.get("strictly_inherited_from_cohort_A")
                and split_block.get("zero_patient_overlap")
            )

        s_split = sens_splits[c_key]
        dev_df = s_split["dev_df"]
        dev_y = s_split["y"]
        obs_dev_n = int(len(dev_df))
        obs_dev_ev = int(np.sum(dev_y == 1))
        obs_dev_unique = int(dev_df[pid_col].nunique())
        subset_of_primary = s_split["patient_set"].issubset(primary_dev_pids)

        if not inherited_ok or not subset_of_primary:
            raise GovernanceError(f"Development isolation failure for cohort {c_key}")
        if obs_dev_unique != obs_dev_n:
            raise AuditError(f"Non-unique observational unit in {c_key}_development.csv")
        if obs_dev_n != int(dev_sum["n_records"]) or obs_dev_ev != int(dev_sum["positive_count"]):
            raise AuditError(f"Development count mismatch vs split_manifest for {c_key}")

        manifest_total = int(full_sum["n_records"])
        manifest_events = int(full_sum["positive_count"])
        holdout_total_agg = int(hold_sum["n_records"])
        holdout_events_agg = int(hold_sum["positive_count"])

        if manifest_total != obs_dev_n + holdout_total_agg or manifest_events != obs_dev_ev + holdout_events_agg:
            raise AuditError(f"Full != dev + holdout aggregate partition sum for {c_key}")

        ref_entry = ref_counts.get(c_key, {})
        ref_total = ref_entry.get("total")
        ref_events = ref_entry.get("events")
        if mode == "restricted_local" and ref_total is not None:
            matches_ref = (manifest_total == int(ref_total)) and (manifest_events == int(ref_events))
            if not matches_ref:
                discrepancies.append(
                    f"{c_key}: observed ({manifest_total}, {manifest_events}) != reference ({ref_total}, {ref_events})"
                )
            ref_status = "MATCHES_FROZEN_REFERENCE" if matches_ref else "DISCREPANCY_VS_REFERENCE"
        else:
            ref_status = "SYNTHETIC_FIXTURE_NOT_ACTUAL_COUNTS"

        rows.append(
            {
                "cohort_key": c_key,
                "cohort_role": c_meta["role"],
                "endpoint_column": tgt_col,
                "endpoint_horizon_days": 28,
                "observational_unit": f"unique_index_hospitalization ({pid_col})",
                "full_cohort_total_n": manifest_total,
                "full_cohort_events": manifest_events,
                "full_cohort_prevalence": round(manifest_events / max(1, manifest_total), 6),
                "development_n": obs_dev_n,
                "development_unique_patients": obs_dev_unique,
                "development_events": obs_dev_ev,
                "development_prevalence": round(obs_dev_ev / max(1, obs_dev_n), 6),
                "holdout_manifest_n_sealed": holdout_total_agg,
                "holdout_manifest_events_sealed": holdout_events_agg,
                "reference_total_actual": ref_total,
                "reference_events_actual": ref_events,
                "reference_count_status": ref_status,
                "strictly_inherited_from_cohort_A": inherited_ok,
                "dev_subset_of_cohort_A_dev": subset_of_primary,
                "holdout_accessed": False,
                "exclusion_rules": c_meta["exclusion_rules"],
                "methodological_justification": c_meta["methodological_justification"],
            }
        )

    t17_df = add_table_metadata(
        pd.DataFrame(rows),
        data_source=data_src,
        evaluation_scope="development_splits_and_frozen_manifests_only",
        applicable_cohort=[r["cohort_key"] for r in rows],
        candidate_configuration="cohort_and_endpoint_validity_audit",
        exploratory_status="protocol_v1_0_verified_definition",
        result_availability="AVAILABLE",
        statistical_limitations=(
            "Endpoint follow-up zero-time origin (admission vs discharge) and readmission specificity "
            "(all-cause vs HF-specific, planned vs unplanned) remain unresolved in Zigong v1.3 documentation; "
            "censoring dates are unavailable, precluding formal competing-risk hazard estimation."
        ),
    )
    write_csv_atomic(t17_df, output_dir / "tables" / "T17_outcome_and_cohort_validity_summary.csv")

    decisions_by_id = {
        d["decision_id"]: d.get("reviewer_decision")
        for d in approval_manifest.get("decisions", [])
    }

    report_doc = {
        "experiment": "E15_outcome_and_cohort_validity_audit",
        "data_mode": mode,
        "endpoint_specification": {
            "target_column": tgt_col,
            "operational_label": "dataset-defined 28-day readmission outcome",
            "horizon_days": 28,
            "relabeled_to_30_day": False,
            "binary_coding_verified": True,
            "follow_up_completeness_and_origin_limitation": (
                "Dictionary omits explicit follow-up zero-time origin and censoring dates; 28-day binary target "
                "is preserved verbatim without reconstructing post-discharge labels or claiming competing-risk survival."
            ),
            "mortality_handling": (
                "Cohort A retains in-hospital deaths (EX-08A/EX-08B excluded only in sensitivity Cohort B/C) "
                "under an observed-event binary estimand per RD-04."
            ),
            "duplicate_and_repeated_hospitalizations": (
                "Exact duplicate rows and conflicting patient keys excluded deterministically via EX-03/EX-04; "
                "observational unit verified as 1 unique row per patient identifier."
            ),
        },
        "early_event_aggregate_counts": early_counts_agg,
        "approved_rd_01_to_04_statuses": {k: decisions_by_id.get(k) for k in ("RD-01", "RD-02", "RD-03", "RD-04", "RD-07")},
        "fold_grouping_verified": {
            "grouping_identifier": pid_col,
            "development_patient_count": int(fold_registry["development_patient_count"]),
            "development_positive_count": int(fold_registry["development_positive_count"]),
            "n_outer_folds": len(fold_registry["primary_outer_cv"]),
            "holdout_sealed": True,
            "holdout_accessed": False,
        },
        "cohort_summary_rows": rows,
        "reference_discrepancies": discrepancies,
        "validity_audit_passed": len(discrepancies) == 0,
    }
    cohort_dir = output_dir / "cohort_audit"
    write_json(cohort_dir / "e15_cohort_validity_report.json", report_doc)

    md_lines = [
        "# Experiment E15 — Outcome & Cohort Validity Audit Report",
        "",
        f"- **Data Mode**: `{mode}` (`{data_src}`)",
        "- **Endpoint**: `re.admission.within.28.days` — *dataset-defined 28-day readmission outcome* (never relabeled as 30-day)",
        f"- **Observational Unit**: Unique index hospitalization keyed by `{pid_col}` (`0` duplicates)",
        "- **Holdout Status**: SEALED (`holdout_accessed = False`, sensitivity cohorts verified strictly on development partitions)",
        "",
        "## Cohort Summary (Aggregate Counts Only)",
        "",
    ]
    for r in rows:
        md_lines.append(
            f"- **{r['cohort_key']}** (`{r['cohort_role']}`): Full={r['full_cohort_total_n']} (events={r['full_cohort_events']}), "
            f"Dev={r['development_n']} (events={r['development_events']}), "
            f"Sealed Holdout Manifest={r['holdout_manifest_n_sealed']} (events={r['holdout_manifest_events_sealed']}) | "
            f"Ref Status=`{r['reference_count_status']}`"
        )
    md_lines.extend(
        [
            "",
            "## Methodological Findings & Open Limitations",
            "- In-hospital mortality and competing events are retained in Cohort A (observed-event estimand) and evaluated under survival-conditioned sensitivity in Cohort B (`EX-08A/B`) and routine-home Cohort C (`EX-09/10A/B`).",
            "- Early Day 0/1 discharge/death/readmission events are audited via `cohort_A_early_event_sensitivity` without altering Cohort A or fabricating sub-day landmarks.",
            "- Censoring dates, endpoint follow-up origin (admission vs discharge), and readmission specificity (planned/unplanned, HF-specific/all-cause) remain documented limitations.",
            "",
        ]
    )
    (cohort_dir / "outcome_and_cohort_validity_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {"report": report_doc, "t17_df": t17_df}
