"""Experiment E14: Clinical timing & leakage audit for Protocol v1.0 prediction setting and FS-B predictors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from cohort_definition.leakage_firewall import is_hard_prohibited_column
from cohort_definition.publication_evidence import (
    PublicationTimingEvidence,
    lookup_publication_evidence,
)
from dataset_inspection.dictionary_schema import normalize_identifier_name
from wp04a.io_utils import (
    add_table_metadata,
    data_source_label,
    write_csv_atomic,
    write_json,
)

TIMING_CATEGORIES = (
    "VERIFIED_AVAILABLE_AT_PREDICTION",
    "AVAILABLE_WITHIN_DEFINED_BASELINE_WINDOW",
    "TIMING_UNCERTAIN",
    "POST_PREDICTION",
    "OUTCOME_RELATED_OR_LEAKAGE",
    "INSUFFICIENT_DOCUMENTATION",
)

# Day-1 arterial blood-gas / acid-base / oxygenation analytes whose specimen timing relative to
# supplemental O2 initiation or acute resuscitation is unverified without sub-day timestamps.
_BLOOD_GAS_UNCERTAIN_NORMS = {
    "ph",
    "fio2",
    "oxygen_saturation",
    "partial_oxygen_pressure",
    "partial_pressure_of_carbon_dioxide",
    "oxyhemoglobin",
    "reduced_hemoglobin",
    "methemoglobin",
    "carboxyhemoglobin",
    "standard_residual_base",
    "standard_bicarbonate",
    "actual_bicarbonate",
    "total_carbon_dioxide",
    "lactate",
}

_CARE_PATHWAY_NORMS = {"admission_ward", "admission_way", "occupation"}


def build_prediction_setting_adjudication(
    wp01_bundle: dict[str, Any],
    data_mode: str,
) -> dict[str, Any]:
    """Document and distinguish admission-time, admission-day baseline window, and discharge-time settings."""
    early_audit = wp01_bundle.get("early_event_audit") or {}
    subday_available = bool(early_audit.get("subday_timestamps_available", False))
    early_breakdown = early_audit.get("cohort_A_early_event_breakdown", {})

    return {
        "protocol_version": "v1.0",
        "data_mode": data_mode,
        "adopted_setting_in_v1_0": "ADMISSION_DAY_BASELINE_WINDOW_PREDICTION",
        "clinical_framing": "Retrospective admission-day baseline prognostic modeling (NOT validated hour-zero real-time triage deployment).",
        "endpoint_column": "re.admission.within.28.days",
        "endpoint_label": "dataset-defined 28-day readmission outcome (strictly distinct from 30-day readmission)",
        "subday_timestamps_available": subday_available,
        "intra_day_landmark_verifiable": False,
        "early_day0_day1_overlap_counts": {
            "discharge_day_0": early_breakdown.get("discharge_day_0", {}),
            "discharge_day_le_1": early_breakdown.get("discharge_day_le_1", {}),
            "death_time_le_1": early_breakdown.get("death_time_le_1", {}),
            "readmission_time_le_1": early_breakdown.get("readmission_time_le_1", {}),
            "any_early_day0_day1_event": early_breakdown.get("any_early_day0_day1_event", {}),
        },
        "compared_prediction_settings": [
            {
                "setting_id": "1_ADMISSION_TIME_PREDICTION",
                "prediction_time": "Hospital admission presentation (Hour 0 / Front sheet & admission-note history)",
                "supported_feature_set": "FS-A (verified pre-admission history and admission triage only)",
                "supported_by_fs_b": False,
                "reason": "Day-one laboratory turnaround and calendar admission-day clinical scales cannot be guaranteed available at Hour 0.",
            },
            {
                "setting_id": "2_ADMISSION_DAY_BASELINE_WINDOW_PREDICTION",
                "prediction_time": "Completion of index admission-day baseline clinical evaluation and day-one laboratory panel",
                "supported_feature_set": "FS-B (Protocol v1.0 primary exploratory predictor set)",
                "supported_by_fs_b": True,
                "reason": "Supported at calendar-day resolution by Zhang et al. (Scientific Data 2021) for baseline clinical characteristics and day-one labs, subject to Day 0/1 event overlap and arterial blood-gas / O2 timing caveats.",
            },
            {
                "setting_id": "3_DISCHARGE_TIME_PREDICTION",
                "prediction_time": "Hospital discharge (end of index hospitalization)",
                "supported_feature_set": "NOT IMPLEMENTED in Protocol v1.0",
                "supported_by_fs_b": False,
                "reason": "Early project roadmap considered discharge-time prediction, but Protocol v1.0 freezes admission-day baseline assessment and strictly excludes dischargeDay, DestinationDischarge, and discharge.department. However, dataset documentation for re.admission.within.28.days leaves follow-up zero-time origin (admission vs discharge) unresolved/mixed.",
            },
        ],
        "outcome_window_origin_resolution": (
            "Dataset dictionary and Zhang et al. (2021) prose leave follow-up zero-time origin mixed/unresolved "
            "between admission-origin (0 <= T_adm <= 28) and discharge-origin (0 <= T_adm - dischargeDay <= 28). "
            "Protocol v1.0 preserves re.admission.within.28.days unaltered as 'dataset-defined 28-day readmission outcome' "
            "and prohibits silently changing the prediction time to discharge-time to rescue post-baseline predictors."
        ),
    }


def classify_predictor_timing(
    feature_name: str,
    *,
    register_row: dict[str, Any] | None = None,
    feature_meta: dict[str, Any] | None = None,
    pub_ev: PublicationTimingEvidence | None = None,
    c03_l1_freq: float | None = None,
    c03_l1_nonzero_freq: float | None = None,
    is_priority: bool = False,
) -> dict[str, Any]:
    """Classify a single predictor into one of the six strict E14 timing categories without guessing."""
    reg = register_row or {}
    meta = feature_meta or {}
    if pub_ev is None:
        pub_ev = lookup_publication_evidence(feature_name)

    norm = normalize_identifier_name(feature_name)
    doc_time = str(reg.get("documented_measurement_time", "")).strip() or "UNDOCUMENTED"
    pub_window = str(reg.get("measurement_timing", "")).strip() or (
        pub_ev.documented_measurement_window if pub_ev else "UNRESOLVED_TIMING"
    )
    phase03_elig = str(reg.get("phase_03_eligibility", "")).strip()
    ev_src = str(reg.get("evidence_source", "")).strip()
    existing_app = str(reg.get("reviewer_approval", "UNLISTED")).strip()
    clinical_def = (
        str(reg.get("clinical_meaning", "")).strip()
        or (pub_ev.clinical_meaning if pub_ev else "UNDOCUMENTED_IN_REGISTER")
    )
    clinical_cat = (
        str(reg.get("clinical_category", "")).strip()
        or str(meta.get("clinical_category", "")).strip()
        or "Uncategorized"
    )

    doc_lower = doc_time.lower()
    src_docs: list[str] = []
    if pub_ev is not None:
        src_docs.append(f"{pub_ev.evidence_source} [{pub_ev.publication_section}]")
    if doc_time and doc_time.upper() != "UNDOCUMENTED":
        src_docs.append(f"Local dataDictionary timing={doc_time!r}")
    if reg:
        src_docs.append(f"WP01 clinical_feature_approval_register (source={ev_src or 'unspecified'})")
    source_documentation = " | ".join(src_docs) if src_docs else "NO_DOCUMENTED_TIMING_SOURCE"

    # 1. Hard prohibited / outcome / outcome-proxy / identifier / post-discharge / unresolved visit utilization
    is_discharge_measurement = (
        (pub_window == "AT_DISCHARGE" and phase03_elig != "EXCLUDED_OUTCOME_PROXY")
        or any(tok in doc_lower for tok in ("at discharge", "on discharge", "upon discharge"))
        or norm in {"respiratory_support", "oxygen_inhalation"}
    )
    if (
        pub_window == "POST_DISCHARGE"
        or "post-discharge" in doc_lower
        or phase03_elig in {"EXCLUDED_OUTCOME", "EXCLUDED_OUTCOME_PROXY", "EXCLUDED_IDENTIFIER", "EXCLUDED_STRUCTURAL_INDEX"}
        or norm == "visit_times"
        or (is_hard_prohibited_column(feature_name) and not is_discharge_measurement)
    ):
        temporal_eligibility = "OUTCOME_RELATED_OR_LEAKAGE"
        avail_evidence = (
            pub_ev.supporting_timing_statement
            if pub_ev is not None
            else f"Hard-excluded identifier, outcome, proxy, or post-prediction column ({phase03_elig or doc_time})."
        )
        leak_mech = "Identifier, outcome, discharge proxy, or unverified cumulative utilization count (`visit.times`)."
        confidence = "HIGH"
        action = "STRICTLY_EXCLUDE_FROM_ALL_PREDICTORS"
        human_req = False
        human_note = "Prohibited by leakage firewall; cannot be approved."

    # 2. Post-prediction variables (at discharge or inpatient post-baseline treatment)
    elif is_discharge_measurement or phase03_elig == "EXCLUDED_TEMPORAL_LEAKAGE":
        temporal_eligibility = "POST_PREDICTION"
        avail_evidence = (
            pub_ev.supporting_timing_statement
            if pub_ev is not None
            else f"Documented post-baseline or discharge timing ({doc_time})."
        )
        leak_mech = "Discharge-time measurement or inpatient intervention post-dating baseline prediction time."
        confidence = "HIGH"
        action = "EXCLUDE_POST_PREDICTION_DO_NOT_ADMIT_TO_BASELINE"
        human_req = False
        human_note = "Excluded under admission-day baseline protocol v1.0."

    # 3. Variables lacking verified publication OR explicit dictionary admission timing -> INSUFFICIENT_DOCUMENTATION
    elif pub_ev is None and (
        doc_time.upper() == "UNDOCUMENTED"
        or "at admission" not in doc_lower and "on admission" not in doc_lower and "day 1" not in doc_lower and "day one" not in doc_lower
        or phase03_elig in {"ELIGIBLE_CONDITIONAL", "HOLD_CLINICAL_VERIFICATION"}
        or pub_window == "UNRESOLVED_TIMING"
        or str(reg.get("evidence_confidence", "")).upper() == "LOW"
    ):
        temporal_eligibility = "INSUFFICIENT_DOCUMENTATION"
        avail_evidence = (
            f"Absent from Zhang et al. (2021) variable-level timing registry; dictionary timing={doc_time!r}."
        )
        leak_mech = "Measurement time cannot be verified from publication or dictionary; inferring baseline eligibility from variable name is prohibited."
        confidence = "LOW"
        action = "HOLD_OR_EXCLUDE_UNTIL_SOURCE_TIMING_VERIFIED"
        human_req = True
        human_note = "Requires explicit human scientific justification and protocol revision before inclusion."

    # 4. In-hospital unspecified (echocardiography, acute complications) OR oxygenation/blood-gas turnaround uncertainty
    elif (
        pub_window == "IN_HOSPITAL_UNSPECIFIED"
        or phase03_elig == "HOLD_TIMING_VERIFICATION"
        or norm in _BLOOD_GAS_UNCERTAIN_NORMS
    ):
        temporal_eligibility = "TIMING_UNCERTAIN"
        if norm in _BLOOD_GAS_UNCERTAIN_NORMS:
            avail_evidence = (
                "Zhang et al. (2021) reports day-one laboratory panel, but sub-day timestamp relative to "
                "supplemental oxygen administration or acute resuscitation on admission day is not documented."
            )
            leak_mech = (
                "Arterial blood-gas / acid-base / oxygenation analyte (`pH`, `lactate`, blood gas) can reflect "
                "early Day-1 inpatient oxygen therapy or resuscitation prior to specimen collection."
            )
            action = "RETAIN_ONLY_WITH_EXPLICIT_HUMAN_BASELINE_WINDOW_APPROVAL_OR_EXCLUDE_IN_TIMING_SAFE_V1_1"
        else:
            avail_evidence = (
                pub_ev.supporting_timing_statement
                if pub_ev is not None
                else f"In-hospital measurement without verified Day-1 pre-decision timestamp ({doc_time})."
            )
            leak_mech = "Inpatient imaging/complication may occur after admission-day baseline or reflect treatment response."
            action = "EXCLUDE_FROM_PRIMARY_FS_B_RETAIN_HELD_IN_FS_C_ONLY"
        confidence = "MEDIUM"
        human_req = True
        human_note = "Requires explicit human clinical timing confirmation or exclusion in timing-safe v1.1 sensitivity."

    # 5. Verified at Admission Presentation (PRE_ADMISSION_HISTORY / ADMISSION_BASELINE)
    elif pub_window in {"PRE_ADMISSION_HISTORY", "ADMISSION_BASELINE"} or (
        pub_ev is not None and pub_ev.feature_set_scope == "FS_A_AND_FS_B"
    ):
        temporal_eligibility = "VERIFIED_AVAILABLE_AT_PREDICTION"
        avail_evidence = pub_ev.supporting_timing_statement if pub_ev else f"Dictionary timing={doc_time}."
        if norm in _CARE_PATHWAY_NORMS:
            leak_mech = (
                "Recorded at initial admission triage; carries workflow/care-pathway confounding risk "
                "(e.g., ward assignment reflects clinical triage judgment) rather than post-outcome leakage."
            )
        elif norm == "cci_score":
            leak_mech = (
                "Computed from pre-existing admission-note chronic comorbidities; colinear with individual "
                "Charlson components (`COMORBIDITY_CHARLSON_GROUP`)."
            )
        else:
            leak_mech = "No temporal leakage identified; pre-admission demographic or chronic admission-note history."
        confidence = "HIGH"
        action = "RETAIN_APPROVED_FS_A_AND_FS_B"
        human_req = False
        human_note = "Verified available at admission presentation under Protocol v1.0."

    # 6. Available within Defined Admission-Day / Day-1 Baseline Window
    elif pub_window in {"ADMISSION_DAY_MEASUREMENT", "DAY_ONE_LABORATORY"} or "at admission" in doc_lower or "on admission" in doc_lower:
        temporal_eligibility = "AVAILABLE_WITHIN_DEFINED_BASELINE_WINDOW"
        avail_evidence = (
            pub_ev.supporting_timing_statement
            if pub_ev is not None
            else f"Explicitly documented admission timing in dataDictionary ({doc_time})."
        )
        if norm == "spo2":
            leak_mech = (
                "Calendar admission-day vital sign; supplemental O2 status at pulse-oximetry reading is unrecorded "
                "and sub-day specimen/measurement timestamp is absent (Day 0/1 early events cannot be strictly ordered)."
            )
        elif pub_window == "DAY_ONE_LABORATORY":
            leak_mech = (
                "Calendar Day-1 specimen collection documented in Zhang et al. (2021), but laboratory turnaround "
                "completion time vs Day 0/1 discharges or early clinical interventions is undocumented."
            )
        else:
            leak_mech = (
                "Calendar admission-day clinical measurement (does not prove instantaneous Hour-0 triage availability "
                "or intra-day ordering prior to Day 0/1 events)."
            )
        confidence = "HIGH"
        action = "RETAIN_APPROVED_WITH_ADMISSION_DAY_RETROSPECTIVE_DISCLAIMER"
        human_req = False
        human_note = "Eligible under Protocol v1.0 retrospective admission-day window; not hour-zero triage."

    else:
        temporal_eligibility = "INSUFFICIENT_DOCUMENTATION"
        avail_evidence = f"Unresolved timing classification (window={pub_window!r}, doc_time={doc_time!r})."
        leak_mech = "Insufficient documentation to verify admission-day baseline eligibility."
        confidence = "LOW"
        action = "HOLD_PENDING_DOCUMENTATION"
        human_req = True
        human_note = "Requires human scientific verification."

    return {
        "original_feature_name": feature_name,
        "clinical_definition": clinical_def,
        "clinical_category": clinical_cat,
        "source_documentation": source_documentation,
        "documented_measurement_window": pub_window,
        "available_timing_evidence": avail_evidence,
        "temporal_eligibility": temporal_eligibility,
        "potential_leakage_mechanism": leak_mech,
        "evidence_confidence": confidence,
        "existing_approval_status": existing_app,
        "in_fs_a": bool(meta.get("in_fs_a", False)),
        "in_fs_b": True,
        "is_priority_watchlist": is_priority,
        "c03_l1_selection_freq_5fold": c03_l1_freq,
        "c03_l1_nonzero_freq_5fold": c03_l1_nonzero_freq,
        "redundancy_group": str(meta.get("redundancy_group", "NONE")),
        "recommended_action": action,
        "requires_human_approval": human_req,
        "human_approval_requirement": human_note,
    }


def run_e14_timing_audit(
    wp01_bundle: dict[str, Any],
    wp03_bundle: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Run Experiment E14: Prediction-setting adjudication and predictor-level timing audit for all FS-B predictors."""
    data_src = data_source_label(mode)
    approved_fs_b: list[str] = list(wp01_bundle["gate"]["approved_fs_b"])
    approved_fs_a_set = set(wp01_bundle["gate"]["approved_fs_a"])
    feature_meta = wp01_bundle["feature_metadata"]
    reg_df: pd.DataFrame = wp01_bundle["approval_register_df"]
    reg_by_name = {
        str(r["original_feature_name"]).strip(): dict(r)
        for _, r in reg_df.iterrows()
    }

    t13_df: pd.DataFrame = wp03_bundle["t13_df"]
    c03_freq_map = dict(zip(t13_df["feature"], t13_df["selection_frequency_top_k"]))
    c03_nz_map = dict(zip(t13_df["feature"], t13_df["nonzero_frequency"]))
    watchlist = set(config.get("priority_timing_watchlist", []))

    setting_adj = build_prediction_setting_adjudication(wp01_bundle, mode)

    rows: list[dict[str, Any]] = []
    for feat in approved_fs_b:
        meta = dict(feature_meta.get(feat, {}))
        meta["in_fs_a"] = feat in approved_fs_a_set
        rec = classify_predictor_timing(
            feat,
            register_row=reg_by_name.get(feat),
            feature_meta=meta,
            c03_l1_freq=float(c03_freq_map[feat]) if feat in c03_freq_map else None,
            c03_l1_nonzero_freq=float(c03_nz_map[feat]) if feat in c03_nz_map else None,
            is_priority=(feat in watchlist),
        )
        rows.append(rec)

    audit_df = pd.DataFrame(rows)
    counts_by_cat = {
        cat: int((audit_df["temporal_eligibility"] == cat).sum())
        for cat in TIMING_CATEGORIES
    }

    critical_leakage_feats = audit_df.loc[
        audit_df["temporal_eligibility"].isin(["POST_PREDICTION", "OUTCOME_RELATED_OR_LEAKAGE"]),
        "original_feature_name",
    ].tolist()
    uncertain_or_insufficient_feats = audit_df.loc[
        audit_df["temporal_eligibility"].isin(["TIMING_UNCERTAIN", "INSUFFICIENT_DOCUMENTATION"]),
        "original_feature_name",
    ].tolist()
    c03_affected_uncertain = audit_df.loc[
        audit_df["temporal_eligibility"].isin(["TIMING_UNCERTAIN", "INSUFFICIENT_DOCUMENTATION"])
        & (audit_df["c03_l1_selection_freq_5fold"].fillna(0.0) > 0.0),
        "original_feature_name",
    ].tolist()

    # Priority watchlist audit (also inspect held/excluded priority items if any were listed)
    watchlist_summary: list[dict[str, Any]] = []
    for w_feat in config.get("priority_timing_watchlist", []):
        match = audit_df[audit_df["original_feature_name"] == w_feat]
        if len(match) == 1:
            r = match.iloc[0]
            watchlist_summary.append(
                {
                    "feature_name": w_feat,
                    "in_approved_fs_b": True,
                    "temporal_eligibility": r["temporal_eligibility"],
                    "evidence_confidence": r["evidence_confidence"],
                    "c03_l1_selection_freq_5fold": r["c03_l1_selection_freq_5fold"],
                    "requires_human_approval": bool(r["requires_human_approval"]),
                }
            )
        else:
            watchlist_summary.append(
                {
                    "feature_name": w_feat,
                    "in_approved_fs_b": False,
                    "temporal_eligibility": "NOT_IN_CURRENT_FS_B",
                    "evidence_confidence": "N/A",
                    "c03_l1_selection_freq_5fold": None,
                    "requires_human_approval": False,
                }
            )

    # Proposed timing-safe v1.1 specification (strictly unapproved & non-mutating)
    timing_safe_cols = audit_df.loc[
        audit_df["temporal_eligibility"].isin(
            ["VERIFIED_AVAILABLE_AT_PREDICTION", "AVAILABLE_WITHIN_DEFINED_BASELINE_WINDOW"]
        ),
        "original_feature_name",
    ].tolist()
    timing_safe_spec = {
        "schema_version": "wp04a-timing-safe-spec-v1",
        "proposed_feature_set_version": "v1.1-timing-safe-proposed",
        "base_protocol_version": config["protocol_version"],
        "data_mode": mode,
        "scientific_approval_status": "PENDING_HUMAN_APPROVAL",
        "ready_for_actual_modeling": False,
        "modifies_v1_0_fs_b": False,
        "original_fs_b_count": len(approved_fs_b),
        "proposed_timing_safe_count": len(timing_safe_cols),
        "excluded_or_held_for_timing_uncertainty": uncertain_or_insufficient_feats + critical_leakage_feats,
        "proposed_allowlist_columns": timing_safe_cols,
        "affected_candidates": (
            ["C01", "C02", "C03", "C04"]
            if (critical_leakage_feats or uncertain_or_insufficient_feats)
            else []
        ),
        "development_refit_plan": (
            "If the human researcher rejects uncertain predictors (e.g., blood-gas / O2-influenced analytes or "
            "undocumented features), freeze v1.1-timing-safe, refit ONLY affected FS-B candidates strictly on "
            "cohort_A_development.csv under identical WP01 folds, and compare against v1.0 FS-B and FS-A."
        ),
    }

    timing_dir = output_dir / "timing_audit"
    write_json(timing_dir / "proposed_FS_B_timing_safe_v1_1.json", timing_safe_spec)

    t16_df = add_table_metadata(
        audit_df,
        data_source=data_src,
        evaluation_scope="protocol_v1_0_fs_b_predictor_audit",
        applicable_cohort="cohort_A_fs_b_allowlist",
        candidate_configuration="C01_C02_C03_C04_shared_FS_B",
        exploratory_status="scientific_audit_no_automatic_approval",
        result_availability="AVAILABLE",
        statistical_limitations=(
            "Zigong v1.3 provides calendar admission-day and day-one lab panels without sub-day timestamps; "
            "calendar Day-1 documentation does not establish hour-zero triage availability."
        ),
    )
    write_csv_atomic(t16_df, output_dir / "tables" / "T16_clinical_predictor_timing_audit.csv")

    report_doc = {
        "experiment": "E14_clinical_timing_and_leakage_audit",
        "data_mode": mode,
        "prediction_setting_adjudication": setting_adj,
        "n_audited_fs_b_predictors": len(approved_fs_b),
        "n_fs_a_predictors": len(approved_fs_a_set),
        "counts_by_timing_category": counts_by_cat,
        "critical_leakage_predictors": critical_leakage_feats,
        "uncertain_or_insufficient_predictors": uncertain_or_insufficient_feats,
        "c03_selected_uncertain_predictors": c03_affected_uncertain,
        "priority_watchlist_summary": watchlist_summary,
        "requires_human_timing_review": bool(critical_leakage_feats or uncertain_or_insufficient_feats),
        "critical_leakage_blocks_freeze": len(critical_leakage_feats) > 0,
        "proposed_timing_safe_spec_path": "timing_audit/proposed_FS_B_timing_safe_v1_1.json",
        "proposed_timing_safe_count": len(timing_safe_cols),
        "v1_0_artifacts_preserved_unmodified": True,
    }
    write_json(timing_dir / "e14_timing_audit_report.json", report_doc)

    md_lines = [
        "# Experiment E14 — Clinical Timing & Leakage Audit Report",
        "",
        f"- **Data Mode**: `{mode}` (`{data_src}`)",
        f"- **Protocol v1.0 Prediction Setting**: `{setting_adj['adopted_setting_in_v1_0']}`",
        f"- **Clinical Framing**: {setting_adj['clinical_framing']}",
        f"- **Audited FS-B Predictors**: `{len(approved_fs_b)}` (FS-A minimal admission-time subset: `{len(approved_fs_a_set)}`)",
        "",
        "## 1. Prediction-Time Distinction",
        "- **1. Admission-time (Hour 0)**: Supported strictly by `FS-A` (demographics, triage logistics, chronic history).",
        "- **2. Admission-day baseline window (Protocol v1.0)**: `FS-B` clinical assessment and Day-1 labs at calendar-day resolution; retrospective prognostic modeling only.",
        "- **3. Discharge-time (early roadmap)**: Not used in v1.0; discharge variables excluded, while endpoint follow-up origin remains mixed/unresolved.",
        "",
        "## 2. Predictor Timing Classification Counts (FS-B)",
        "",
    ]
    for cat in TIMING_CATEGORIES:
        md_lines.append(f"- `{cat}`: **{counts_by_cat[cat]}**")
    md_lines.extend(
        [
            "",
            "## 3. Critical & Uncertain Predictors Requiring Human Review",
            f"- **Critical Post-Prediction / Leakage in FS-B**: `{critical_leakage_feats}`",
            f"- **Timing Uncertain / Insufficient Documentation in FS-B**: `{uncertain_or_insufficient_feats}`",
            f"- **C03 Top-30 Selected Uncertain Predictors**: `{c03_affected_uncertain}`",
            f"- **Proposed Timing-Safe v1.1 Predictor Count**: `{len(timing_safe_cols)}` (pending explicit human approval; v1.0 FS-A/FS-B untouched)",
            "",
        ]
    )
    (timing_dir / "clinical_timing_audit_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "report": report_doc,
        "t16_df": t16_df,
        "timing_safe_spec": timing_safe_spec,
    }
