"""Phase 03 finalization: consolidated scientific approval, targeted feature review, early-event sensitivity, and immutable freeze."""

from __future__ import annotations

import csv
import html
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from cohort_definition.cohort_rules import decode_binary_target
from cohort_definition.config import Phase03Config, Phase03GovernanceConfig
from cohort_definition.governance import (
    RestrictedDataError,
    RestrictedSafeLogger,
    enforce_offline_runtime,
    snapshot_input_checksums,
    validate_execution_isolation,
    verify_inputs_unmodified,
)
from cohort_definition.leakage_firewall import LeakageFirewallError, is_hard_prohibited_column
from dataset_inspection.config import InspectionConfig, compute_file_sha256
from dataset_inspection.dictionary_schema import normalize_identifier_name
from dataset_inspection.inventory import LoadedTable, discover_and_load_dataset
from dataset_inspection.outcomes import wilson_score_interval

APPROVAL_PROTOCOL_DEFAULT_VERSION = "v1.0"
PLACEHOLDER_REVIEWER_TOKENS = {
    "",
    "pending",
    "tbd",
    "todo",
    "ai",
    "agent",
    "auto",
    "automated",
    "unknown",
    "none",
    "n/a",
}

VALID_DECISION_ACTIONS = ("APPROVED", "APPROVED_WITH_MODIFICATION", "REJECTED")
VALID_FEATURE_APPROVALS = (
    "APPROVE_FS_A_AND_B",
    "APPROVE_FS_B_ONLY",
    "REJECT",
    "HOLD",
    "EXCLUDED_POLICY",
)


@dataclass(frozen=True)
class ResearchDecisionSpec:
    """Single prespecified methodological decision requiring researcher sign-off."""

    decision_id: str
    a2_coverage_topic: str
    topic: str
    proposed_decision: str
    scientific_rationale: str
    evidence_reference: str
    temporal_limitation_note: str


RESEARCH_DECISION_SPECS: tuple[ResearchDecisionSpec, ...] = (
    ResearchDecisionSpec(
        decision_id="RD-01",
        a2_coverage_topic="1. Prediction setting",
        topic="Retrospective Admission-Day Baseline Prognostic Modeling",
        proposed_decision="Adopt Admission-Day Baseline Assessment Prediction (FS-B main, FS-A minimal baseline) as a retrospective prognostic setting; disclaim instantaneous hour-zero triage deployment.",
        scientific_rationale="Zigong v1.3 provides admission-day baseline clinical measurements and day-one laboratory panels at calendar-day granularity without sub-day timestamps.",
        evidence_reference="Zhang et al., Scientific Data 8, 46 (2021); Phase 03 endpoint_adjudication_report.md",
        temporal_limitation_note="Calendar admission day / day-one laboratory collection does not verify hour-zero triage availability or turnaround completion.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-02",
        a2_coverage_topic="2. Primary endpoint",
        topic="Original Dataset-Defined 28-Day Readmission Outcome",
        proposed_decision="Preserve raw binary 're.admission.within.28.days' unaltered and report strictly as 'dataset-defined 28-day readmission outcome'.",
        scientific_rationale="Empirical timing checks show unresolved/mixed follow-up zero-time semantics between dictionary prose and admission-referenced timing columns; preserving raw labels avoids label corruption.",
        evidence_reference="PhysioNet heart-failure-zigong v1.3 dataDictionary.csv; Phase 02/03 outcome audits",
        temporal_limitation_note="Follow-up origin (admission vs discharge) and planned vs unplanned / HF-specific vs all-cause specificity are not fully verified.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-03",
        a2_coverage_topic="3. Primary cohort",
        topic="Cohort A Primary Candidate Population",
        proposed_decision="Freeze Cohort A (EX-01..EX-07) as primary population; retain Cohort B (discharge survival EX-08A/EX-08B) and Cohort C (routine home EX-09/EX-10A/EX-10B) strictly as sensitivity cohorts.",
        scientific_rationale="Cohort A preserves all eligible index HF admissions with valid identifiers and valid binary outcomes without conditioning on post-admission survival or discharge disposition.",
        evidence_reference="Phase 03 cohort_definition_report.md & disposition_reconciliation_report.md",
        temporal_limitation_note="Cohort B and Cohort C condition on future survival/disposition and must never replace Cohort A.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-04",
        a2_coverage_topic="4. Primary estimand & 5. Competing mortality interpretation",
        topic="Observed-Event Binary Prediction Under Competing Mortality",
        proposed_decision="Adopt an observed-event binary prediction estimand in Cohort A under observed competing mortality; reject unverified Fine-Gray/cause-specific survival assumptions.",
        scientific_rationale="Missing last-known censoring dates, unverified endpoint origin, and missing/ambiguous event times preclude valid competing-risk survival modeling; Cohort B checks survival conditioning.",
        evidence_reference="Phase 03 competing_outcomes_report.md (7-criterion survival feasibility audit)",
        temporal_limitation_note="In-hospital deaths and post-discharge deaths within 28 days act as competing events recorded as r28=0 when readmission did not occur first.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-05",
        a2_coverage_topic="6. Main clinical feature specification",
        topic="Approved FS-B Admission-Day Clinical Specification",
        proposed_decision="Adopt researcher-approved FS-B (front-sheet demographics, admission-note history, admission-day vitals/scores, and approved day-one labs) while holding/excluding uncertain temporal or treatment-reactive items.",
        scientific_rationale="All 121 candidate FS-B features must not be rubber-stamped; oxygen/treatment-linked variables (e.g., fio2), acute inpatient complications, echo, and uncertain timing items require explicit clinical review.",
        evidence_reference="Phase 03 FEATURE_TIMING_EVIDENCE_REGISTER.csv & clinical_feature_approval_register.csv",
        temporal_limitation_note="Specimen collection on Day 1 does not guarantee lab result availability before early clinical decisions.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-06",
        a2_coverage_topic="8. Deferred medication features",
        topic="Medication Table (dat_md.csv / FS-M) Deferred",
        proposed_decision="Keep dat_md.csv (FS-M) deferred and excluded from WP01/WP02 primary and baseline modeling.",
        scientific_rationale="dat_md.csv has 1:N patient multiplicity without verified pre-admission vs inpatient order timestamps, risking post-admission treatment leakage and row duplication.",
        evidence_reference="Phase 03 medication_eligibility_report.md",
        temporal_limitation_note="Cannot verify medication orders preceded baseline assessment.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-07",
        a2_coverage_topic="9. Early-event sensitivity analysis",
        topic="Prespecified Day 0 / Day 1 Early-Event Sensitivity Cohort",
        proposed_decision="Freeze conservative sensitivity cohort excluding Cohort A admissions with dischargeDay <= 1, death time <= 1, or readmission time <= 1, without fabricating sub-day landmarks.",
        scientific_rationale="Sub-day event ordering is unavailable; excluding Day 0/Day 1 events tests robustness against intra-day reverse causality while documenting resulting selection bias.",
        evidence_reference="Phase 03 endpoint_adjudication_report.md & WP01 early_event_sensitivity_audit.json",
        temporal_limitation_note="Excluding Day 0/Day 1 events introduces post-admission conditioning and is strictly sensitivity-only.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-08",
        a2_coverage_topic="7. Minimal baseline feature specification",
        topic="Approved FS-A Minimal Baseline Comparison",
        proposed_decision="Adopt researcher-approved FS-A (demographics, front-sheet admission info, and pre-existing chronic admission-note comorbidities) as minimal baseline benchmark.",
        scientific_rationale="Separates pre-admission baseline signal from admission-day vital signs and day-one laboratory panels.",
        evidence_reference="Phase 03 FS_A_minimal_admission_baseline.json",
        temporal_limitation_note="Lower-leakage baseline benchmark compared alongside FS-B in WP02.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-09",
        a2_coverage_topic="11. Patient-level validation design",
        topic="Patient-Level Stratified Development/Holdout & Cross-Validation",
        proposed_decision="Freeze 80/20 patient-grouped stratified development/holdout split (seed 42) with 5-fold stratified outer CV, 5x5 repeated CV for stability, and 3-fold nested inner CV; use cross-fitted OOF calibration.",
        scientific_rationale="With ~140 reported positives (~28 holdout positives), creating a separate calibration split would destabilize training and calibration; cross-fitted OOF predictions preserve power.",
        evidence_reference="WP01 Phase 04 split_manifest.json & fold_registry.json",
        temporal_limitation_note="28-event holdout yields wide confidence intervals; report uncertainty transparently.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-10",
        a2_coverage_topic="11. Patient-level validation design (leakage guard)",
        topic="Training-Fold-Only Preprocessing and Feature Selection",
        proposed_decision="Fit all imputation, scaling, encoding, missingness indicators, rare-category grouping, and future feature selection strictly inside training folds.",
        scientific_rationale="Prevents distribution and target leakage from validation folds or holdout into fitted transformations.",
        evidence_reference="Phase 04 preprocessing/validation.py & leakage_verification_report.json",
        temporal_limitation_note="No global preprocessing matrices or full-development feature selection allowed.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-11",
        a2_coverage_topic="11. Patient-level validation design (metrics)",
        topic="Average Precision Primary Metric with AUROC",
        proposed_decision="Specify Average Precision (distinguished from trapezoidal PR-AUC) alongside AUROC as primary evaluation metrics; treat accuracy as secondary due to ~7% prevalence.",
        scientific_rationale="Under ~7% class imbalance, an all-negative classifier yields ~93% accuracy with zero positive discrimination.",
        evidence_reference="Phase 05 class distribution & WP02 baseline_experiment_registry.yaml",
        temporal_limitation_note="Threshold-dependent metrics reserved for thresholds chosen without holdout access.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-12",
        a2_coverage_topic="11. Patient-level validation design (optimization)",
        topic="Compact Regularized Model Optimization",
        proposed_decision="Pre-specify compact, regularized, CPU-efficient hyperparameter search spaces for WP02.",
        scientific_rationale="With ~112 positive development events, exhaustive hyperparameter grids risk overfitting and excessive variance.",
        evidence_reference="WP02 baseline_experiment_registry.yaml",
        temporal_limitation_note="Nested inner CV used when tuning hyperparameters.",
    ),
    ResearchDecisionSpec(
        decision_id="RD-13",
        a2_coverage_topic="10. Remaining temporal limitations & holdout governance",
        topic="Final Holdout Isolation & Remaining Temporal Limitations",
        proposed_decision="Seal final holdout until all WP02/WP03 modeling decisions are frozen, and explicitly acknowledge remaining Day-1 calendar granularity, lab-result turnaround, and endpoint-origin limitations.",
        scientific_rationale="Prevents researcher degrees-of-freedom overfitting on ~28 positive holdout cases and preserves honest clinical interpretation.",
        evidence_reference="Phase 04 holdout_access_policy.json & FINAL_RESEARCH_DECISIONS.md",
        temporal_limitation_note="Sub-day specimen vs result turnaround and admission vs discharge origin remain open limitations.",
    ),
)

_OXYGEN_BLOOD_GAS_NORMS = {
    "oxygen_saturation",
    "partial_oxygen_pressure",
    "partial_pressure_of_carbon_dioxide",
    "oxyhemoglobin",
    "reduced_hemoglobin",
    "spo2",
    "carbon_dioxide_binding_capacity",
    "total_carbon_dioxide",
    "methemoglobin",
    "carboxyhemoglobin",
}

_DERIVED_SCORE_NORMS = {
    "cci_score",
    "gcs",
    "glasgow_coma_scale",
    "bmi",
    "mean_arterial_pressure",
    "map",
    "glomerular_filtration_rate",
    "white_globulin_ratio",
    "glutamic_acid_aminotransferase_ratio",
    "creatine_kinase_isoenzyme_to_creatine_kinase",
}

_ECHO_NORMS = {
    "lvef",
    "left_ventricular_end_diastolic_diameter_lv",
    "mitral_valve_ems",
    "mitral_valve_ams",
    "ea",
    "tricuspid_valve_return_velocity",
    "tricuspid_valve_return_pressure",
}


def classify_targeted_review_risk(row: dict[str, Any]) -> tuple[str, str, str]:
    """Classify a feature into Part A3 risk groups and return (risk_group, recommended_action, availability_note)."""
    orig = str(row.get("original_column_name", "")).strip()
    norm = normalize_identifier_name(orig)
    phase03_status = str(row.get("final_eligibility_recommendation", "")).strip()
    phase03_fs = str(row.get("feature_set_assignment", "")).strip()
    pub_window = str(row.get("publication_timing_window", "")).strip()

    if is_hard_prohibited_column(orig) or phase03_status.startswith("EXCLUDED_"):
        return (
            "PROHIBITED_IDENTIFIER_OR_OUTCOME_OR_LEAKAGE",
            "EXCLUDED_POLICY",
            "Hard-excluded identifier, outcome, discharge proxy, or structural index.",
        )

    if norm == "fio2" or "fio2" in norm:
        return (
            "TREATMENT_ASSOCIATED_OXYGEN_FIO2",
            "HOLD",
            "Treatment-associated inspired oxygen fraction (FiO2) reflects supplemental oxygen therapy; hold from primary FS-B unless pre-oxygen baseline is verified.",
        )

    if norm in {"acute_renal_failure", "type_ii_respiratory_failure"} or "respiratory_failure" in norm:
        return (
            "ACUTE_INPATIENT_COMPLICATION",
            "HOLD",
            "Acute inpatient complication; cannot verify onset preceded admission assessment window.",
        )

    if norm in {"respiratory_support", "oxygen_inhalation"}:
        return (
            "RESPIRATORY_SUPPORT_TREATMENT",
            "HOLD",
            "Inpatient respiratory/oxygen treatment indicator; risks post-admission treatment leakage.",
        )

    if norm in _ECHO_NORMS:
        return (
            "ECHOCARDIOGRAPHY_TIMING",
            "HOLD",
            "Echocardiography obtained during hospitalization without guaranteed Day 1 pre-decision timing.",
        )

    if norm == "visit_times":
        return (
            "HISTORICAL_UTILIZATION_UNCERTAIN",
            "HOLD",
            "Hospital visit count lacks verified pre-index temporal truncation (cumulative utilization leakage risk).",
        )

    if phase03_status.startswith("HOLD_") or phase03_status == "ELIGIBLE_CONDITIONAL":
        return (
            "UNCERTAIN_COLLECTION_TIME",
            "HOLD",
            "Unverified dictionary/publication timing or duplicate/unresolved status; hold outside primary FS-A/FS-B.",
        )

    if norm in _OXYGEN_BLOOD_GAS_NORMS:
        return (
            "BLOOD_GAS_OR_OXYGEN_RELATED",
            "APPROVE_FS_B_ONLY",
            "Day-one arterial/peripheral oxygenation measurement; confirm clinical acceptability regarding potential supplemental O2 influence before turnaround.",
        )

    if norm in _DERIVED_SCORE_NORMS:
        if phase03_fs == "FS_A_AND_FS_B":
            return (
                "DERIVED_CLINICAL_SCORE",
                "APPROVE_FS_A_AND_B",
                "Derived composite score (e.g., CCI); retain with redundancy group metadata (do not remove solely for collinearity).",
            )
        return (
            "DERIVED_CLINICAL_SCORE",
            "APPROVE_FS_B_ONLY",
            "Derived Day-1 clinical/lab score or ratio; specimen collection day != instantaneous hour-zero result availability.",
        )

    if norm in {"admission_ward", "admission_way", "occupation"}:
        return (
            "ADMINISTRATIVE_WORKFLOW",
            "APPROVE_FS_A_AND_B",
            "Front-sheet administrative/triage field; reflects local hospital care pathways and admission triage.",
        )

    if pub_window == "DAY_ONE_LABORATORY":
        return (
            "ADMISSION_DAY_LAB_SPECIMEN_VS_RESULT",
            "APPROVE_FS_B_ONLY",
            "Day-one laboratory specimen collection documented in Zhang et al. (2021); result turnaround timing vs early clinical events is unverified.",
        )

    if phase03_fs == "FS_A_AND_FS_B":
        return (
            "ADMISSION_BASELINE_OR_HISTORY",
            "APPROVE_FS_A_AND_B",
            "Front-sheet demographic or admission-note chronic comorbidity documented at admission baseline.",
        )

    if phase03_fs == "FS_B_ADMISSION_DAY_MAIN" and phase03_status == "ELIGIBLE_CONFIRMED":
        return (
            "ADMISSION_DAY_CLINICAL_MEASUREMENT",
            "APPROVE_FS_B_ONLY",
            "Admission-day clinical measurement (calendar day granularity; not verified instantaneous hour-zero).",
        )

    return (
        "UNCERTAIN_COLLECTION_TIME",
        "HOLD",
        "Hold pending explicit timing confirmation.",
    )


def _load_raw_primary_table(
    data_dir: Path,
    governance: Phase03GovernanceConfig,
    provisional_tokens: tuple[str, ...],
) -> tuple[LoadedTable, dict[str, str], list[Path]]:
    """Discover and load primary clinical table read-only while capturing SHA-256 checksums."""
    pre_files = sorted(
        (p for p in data_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(data_dir).as_posix(),
    )
    before_checksums = snapshot_input_checksums(pre_files)

    ins_cfg = InspectionConfig(
        project_title="Heart Failure Readmission Prediction",
        phase="WP01 Approval & Freeze",
        data_dir=data_dir,
        reports_dir=data_dir,
        results_dir=data_dir,
    )
    ins_cfg = InspectionConfig(
        project_title=ins_cfg.project_title,
        phase=ins_cfg.phase,
        data_dir=data_dir,
        reports_dir=data_dir,
        results_dir=data_dir,
        governance=ins_cfg.governance.__class__(
            data_mode=governance.data_mode,
            quiet_console=True,
            allow_raw_value_logging=False,
            require_input_immutability_check=True,
            warn_if_inside_workspace=False,
        ),
        missingness=ins_cfg.missingness.__class__(provisional_tokens=provisional_tokens),
    )
    logger = RestrictedSafeLogger(data_mode=governance.data_mode, quiet_console=True)
    inv_result = discover_and_load_dataset(data_dir, ins_cfg, logger)
    candidates = [t for t in inv_result["loaded_tables"] if t.role == "main_clinical_table"]
    if not candidates:
        raise FileNotFoundError(f"No main_clinical_table (dat.csv) found under {data_dir}")
    primary = next(
        (t for t in candidates if Path(t.file_relative_path).name.lower() == "dat.csv"),
        candidates[0],
    )
    return primary, before_checksums, pre_files


def _verify_phase03_source_artifacts(phase03_dir: Path) -> dict[str, str]:
    """Verify required Phase 03 output artifacts exist, pass safety checks, and return their SHA-256 digests."""
    required_files = [
        "cohorts/cohort_A_candidate.csv",
        "cohorts/cohort_B_candidate.csv",
        "cohorts/cohort_C_candidate.csv",
        "feature_sets/FS_A_minimal_admission_baseline.json",
        "feature_sets/FS_B_admission_day_clinical.json",
        "feature_sets/FS_C_extended_conditional_clinical.json",
        "feature_sets/FS_M_medication_deferred.json",
        "reports/clinical_feature_inventory.csv",
        "reports/cohort_comparison.csv",
        "reports/execution_manifest.json",
        "reports/leakage_firewall_report.json",
    ]
    hashes: dict[str, str] = {}
    for rel in required_files:
        path = phase03_dir / rel
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 03 artifact missing: {path}")
        hashes[rel] = compute_file_sha256(path)

    fw = json.loads((phase03_dir / "reports" / "leakage_firewall_report.json").read_text(encoding="utf-8"))
    if fw.get("firewall_status") != "PASS_ZERO_PROHIBITED_COLUMNS_ADMITTED":
        raise LeakageFirewallError(
            f"Phase 03 leakage firewall report did not pass: {fw.get('firewall_status')!r}"
        )

    for cname in ("cohort_A_candidate.csv", "cohort_B_candidate.csv", "cohort_C_candidate.csv"):
        df = pd.read_csv(phase03_dir / "cohorts" / cname, dtype=str, keep_default_na=False)
        pred_cols = [c for c in df.columns if c not in {"inpatient.number", "re.admission.within.28.days"}]
        bad = [c for c in pred_cols if is_hard_prohibited_column(c)]
        if bad:
            raise LeakageFirewallError(f"Prohibited columns in {cname}: {bad}")
        if df["inpatient.number"].duplicated().any():
            raise ValueError(f"Duplicate patient IDs found in Phase 03 {cname}")

    return hashes


def _parse_float_or_none(raw_val: Any, provisional_tokens: set[str]) -> float | None:
    s = ("" if raw_val is None else str(raw_val)).strip()
    if s == "" or s.lower() in provisional_tokens:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if pd.isna(v) or not math.isfinite(v):
        return None
    return v


def compute_early_event_sensitivity_audit(
    primary_table: LoadedTable,
    cohort_a_df: pd.DataFrame,
    config: Phase03Config,
) -> dict[str, Any]:
    """Audit Day 0/Day 1 events in Cohort A and define conservative sensitivity membership."""
    pid_col = config.endpoint.patient_id_column
    tgt_col = config.endpoint.target_column
    provisional_tokens = set(config.provisional_missing_tokens)
    pos_tokens = set(config.endpoint.positive_tokens)
    neg_tokens = set(config.endpoint.negative_tokens)

    col_map = {m.original_name: m.internal_name for m in primary_table.column_mappings}
    pid_int = col_map.get(pid_col)
    if pid_int is None:
        raise ValueError(f"Patient ID column {pid_col!r} not found in raw table.")

    los_int = col_map.get(config.endpoint.los_column)
    death_int = col_map.get(config.endpoint.death_time_column)
    readm_int = col_map.get(config.endpoint.readmission_time_column)

    raw_lookup: dict[str, dict[str, float | None]] = {}
    raw_pids = [("" if v is None else str(v)).strip() for v in primary_table.df[pid_int].tolist()]
    los_vals = primary_table.df[los_int].tolist() if los_int else [None] * len(raw_pids)
    death_vals = primary_table.df[death_int].tolist() if death_int else [None] * len(raw_pids)
    readm_vals = primary_table.df[readm_int].tolist() if readm_int else [None] * len(raw_pids)

    for pid, lv, dv, rv in zip(raw_pids, los_vals, death_vals, readm_vals):
        if pid and pid not in raw_lookup:
            raw_lookup[pid] = {
                "los": _parse_float_or_none(lv, provisional_tokens),
                "death_t": _parse_float_or_none(dv, provisional_tokens),
                "readm_t": _parse_float_or_none(rv, provisional_tokens),
            }

    cohort_a_pids = [str(v).strip() for v in cohort_a_df[pid_col].tolist()]
    cohort_a_tgts: list[int] = []
    for raw_t in cohort_a_df[tgt_col].tolist():
        decoded, _ = decode_binary_target(raw_t, provisional_tokens, pos_tokens, neg_tokens)
        if decoded is None:
            raise ValueError("Invalid target encountered inside Cohort A candidate file.")
        cohort_a_tgts.append(decoded)

    counts = {
        "cohort_a_total": len(cohort_a_pids),
        "cohort_a_positives": sum(cohort_a_tgts),
        "cohort_a_negatives": len(cohort_a_tgts) - sum(cohort_a_tgts),
        "discharge_day_0": {"total": 0, "positive": 0, "negative": 0},
        "discharge_day_1": {"total": 0, "positive": 0, "negative": 0},
        "discharge_day_le_1": {"total": 0, "positive": 0, "negative": 0},
        "death_time_le_1": {"total": 0, "positive": 0, "negative": 0},
        "readmission_time_le_1": {"total": 0, "positive": 0, "negative": 0},
        "any_early_day0_day1_event": {"total": 0, "positive": 0, "negative": 0},
    }

    retained_sensitivity_pids: list[str] = []
    retained_tgts: list[int] = []

    for pid, y in zip(cohort_a_pids, cohort_a_tgts):
        rec = raw_lookup.get(pid)
        if rec is None:
            raise ValueError(f"Cohort A patient ID {pid!r} missing from primary raw table.")
        lv, dv, rv = rec["los"], rec["death_t"], rec["readm_t"]

        is_d0 = lv is not None and lv == 0.0
        is_d1 = lv is not None and lv == 1.0
        is_dle1 = lv is not None and lv <= 1.0
        is_death1 = dv is not None and dv <= 1.0
        is_readm1 = rv is not None and rv <= 1.0
        is_any = is_dle1 or is_death1 or is_readm1

        for key, flag in (
            ("discharge_day_0", is_d0),
            ("discharge_day_1", is_d1),
            ("discharge_day_le_1", is_dle1),
            ("death_time_le_1", is_death1),
            ("readmission_time_le_1", is_readm1),
            ("any_early_day0_day1_event", is_any),
        ):
            if flag:
                counts[key]["total"] += 1
                if y == 1:
                    counts[key]["positive"] += 1
                else:
                    counts[key]["negative"] += 1

        if not is_any:
            retained_sensitivity_pids.append(pid)
            retained_tgts.append(y)

    n_sens = len(retained_sensitivity_pids)
    pos_sens = sum(retained_tgts)
    neg_sens = n_sens - pos_sens
    prev_sens = (pos_sens / n_sens) if n_sens > 0 else 0.0
    ci_sens = wilson_score_interval(pos_sens, n_sens, config.endpoint.confidence_level)

    n_ca = max(1, counts["cohort_a_total"])
    pos_ca = max(1, counts["cohort_a_positives"])
    any_pct = counts["any_early_day0_day1_event"]["total"] / n_ca
    readm1_pos_share = counts["readmission_time_le_1"]["positive"] / pos_ca
    ambiguity_alert = (readm1_pos_share >= 0.20) or (any_pct >= 0.15)

    return {
        "cohort_A_early_event_breakdown": counts,
        "conservative_sensitivity_cohort": {
            "cohort_key": "cohort_A_early_event_sensitivity",
            "definition": (
                "Cohort A excluding patients with dischargeDay <= 1, time.of.death..days.from.admission. <= 1, "
                "or re.admission.time..days.from.admission. <= 1."
            ),
            "n_records": n_sens,
            "excluded_early_event_count": counts["any_early_day0_day1_event"]["total"],
            "positive_count": pos_sens,
            "negative_count": neg_sens,
            "positive_prevalence": round(prev_sens, 6),
            "wilson_ci_95_lower": round(ci_sens[0], 6) if ci_sens else None,
            "wilson_ci_95_upper": round(ci_sens[1], 6) if ci_sens else None,
            "retained_patient_ids": retained_sensitivity_pids,
        },
        "subday_timestamps_available": False,
        "early_event_ambiguity_alert": ambiguity_alert,
        "readm_le_1_share_of_positives": round(readm1_pos_share, 6),
        "any_early_event_share_of_cohort_A": round(any_pct, 6),
        "selection_bias_assessment": (
            "Excluding Day 0/Day 1 discharges, deaths, and readmissions introduces post-admission conditioning "
            "(surviving/remaining hospitalized beyond Day 1) and must strictly remain a sensitivity population, "
            "never replacing Cohort A or serving as a fabricated sub-day landmark."
        ),
        "prespecified_strategy_note": (
            "No future timing columns are retained in any modeling CSV. Primary Cohort A modeling preserves "
            "original 28-day targets under retrospective admission-day baseline framing."
        ),
    }


def _build_offline_review_html(
    decisions: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    early_audit: dict[str, Any],
    data_mode: str,
) -> str:
    """Generate a self-contained offline HTML scientific approval workbench (zero external requests)."""
    decisions_json = json.dumps(decisions, ensure_ascii=False)
    features_json = json.dumps(feature_rows, ensure_ascii=False)
    early_json = json.dumps(
        {
            k: v
            for k, v in early_audit.items()
            if k != "conservative_sensitivity_cohort"
        }
        | {
            "conservative_sensitivity_cohort": {
                k: v
                for k, v in early_audit["conservative_sensitivity_cohort"].items()
                if k != "retained_patient_ids"
            }
        },
        ensure_ascii=False,
    )
    banner_html = (
        "<div class='banner warn'>SYNTHETIC TEST FIXTURE — SOFTWARE VERIFICATION ONLY</div>"
        if data_mode == "synthetic"
        else "<div class='banner caution'>RESTRICTED LOCAL REVIEW WORKBENCH — OFFLINE ONLY (PhysioNet DUA)</div>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Heart Failure Readmission Prediction — WP01 Consolidated Scientific Approval</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; margin: 24px; color: #1f2933; background: #f8fafc; }}
  h1, h2 {{ color: #0f2942; }}
  .banner {{ padding: 10px 14px; border-radius: 6px; font-weight: 700; margin-bottom: 16px; }}
  .warn {{ background: #fff3cd; border: 1px solid #ffca2c; color: #664d03; }}
  .caution {{ background: #fde8e8; border: 1px solid #f05252; color: #771d1d; }}
  .card {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; margin-bottom: 18px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
  label {{ font-weight: 600; display: block; margin-bottom: 4px; font-size: 13px; }}
  input, select, textarea {{ width: 100%; padding: 6px 8px; border: 1px solid #94a3b8; border-radius: 4px; box-sizing: border-box; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 10px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #e2e8f0; position: sticky; top: 0; }}
  .btn {{ background: #0072B2; color: #fff; border: none; padding: 8px 14px; border-radius: 5px; cursor: pointer; font-weight: 600; margin-right: 8px; }}
  .btn.secondary {{ background: #475569; }}
  .btn.success {{ background: #009E73; }}
  .tag {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
  .tag-hold {{ background: #fef3c7; color: #92400e; }}
  .tag-excl {{ background: #fee2e2; color: #991b1b; }}
  .tag-ok {{ background: #d1fae5; color: #065f46; }}
  .tag-warn {{ background: #e0f2fe; color: #075985; }}
</style>
</head>
<body>
{banner_html}
<h1>Consolidated Scientific Approval Workbench — Phase 03 Finalization &amp; WP01 Freeze</h1>
<p>Offline single-pass clinical and methodological sign-off interface. Zero external network requests.</p>

<div class="card">
  <h2>1. Researcher Sign-Off Metadata</h2>
  <div class="grid">
    <div>
      <label for="reviewerId">Reviewer Name / Role (Required)</label>
      <input id="reviewerId" type="text" placeholder="e.g., Principal Investigator / Clinical Researcher">
    </div>
    <div>
      <label for="approvalDate">Approval Date (YYYY-MM-DD, Required)</label>
      <input id="approvalDate" type="date">
    </div>
    <div>
      <label for="protocolVersion">Protocol Version</label>
      <input id="protocolVersion" type="text" value="v1.0">
    </div>
  </div>
  <div style="margin-top:12px;">
    <button class="btn secondary" type="button" onclick="applyRecommendedProtocol()">Apply Recommended Protocol &amp; Feature Review Defaults</button>
    <button class="btn success" type="button" onclick="exportSignedSubmission()">Download signed_approval_submission.json</button>
    <button class="btn" type="button" onclick="exportSignedCsvs()">Download Signed CSVs</button>
  </div>
</div>

<div class="card">
  <h2>2. Early-Event Sensitivity Audit (Day 0 / Day 1 Overlap)</h2>
  <div id="earlyAuditSummary"></div>
</div>

<div class="card">
  <h2>3. Research Decisions (RD-01 through RD-13)</h2>
  <table id="decisionsTable">
    <thead>
      <tr><th>ID</th><th>A2 Topic</th><th>Proposed Decision &amp; Rationale</th><th>Temporal Limitations</th><th>Reviewer Decision</th><th>Notes</th></tr>
    </thead>
    <tbody></tbody>
  </table>
</div>

<div class="card">
  <h2>4. Targeted Clinical Feature Review</h2>
  <div class="grid" style="margin-bottom:10px;">
    <div>
      <label for="riskFilter">Filter by Risk / Review Group</label>
      <select id="riskFilter" onchange="renderFeatures()">
        <option value="ALL">All Features</option>
        <option value="TARGETED_RISKS">Targeted Risks Only (FiO2, O2, Acute, Echo, Resp, Admin, Derived, Uncertain)</option>
        <option value="TREATMENT_ASSOCIATED_OXYGEN_FIO2">FiO2 (Treatment-Associated)</option>
        <option value="BLOOD_GAS_OR_OXYGEN_RELATED">Blood Gas / Oxygen Related</option>
        <option value="ACUTE_INPATIENT_COMPLICATION">Acute Renal / Respiratory Failure</option>
        <option value="ECHOCARDIOGRAPHY_TIMING">Echocardiography</option>
        <option value="RESPIRATORY_SUPPORT_TREATMENT">Respiratory Support / O2 Therapy</option>
        <option value="DERIVED_CLINICAL_SCORE">Derived Clinical Scores</option>
        <option value="ADMINISTRATIVE_WORKFLOW">Administrative Variables</option>
        <option value="HISTORICAL_UTILIZATION_UNCERTAIN">Historical Utilization (visit.times)</option>
        <option value="UNCERTAIN_COLLECTION_TIME">Uncertain Collection Time</option>
      </select>
    </div>
    <div>
      <label for="searchBox">Search Feature Name / Meaning</label>
      <input id="searchBox" type="text" placeholder="Search feature..." oninput="renderFeatures()">
    </div>
  </div>
  <div id="featureCounts" style="font-weight:600; margin-bottom:8px;"></div>
  <table id="featuresTable">
    <thead>
      <tr><th>Feature</th><th>Category &amp; Meaning</th><th>Timing &amp; Specimen vs Result Note</th><th>Risk Group &amp; Evidence</th><th>Recommended</th><th>Reviewer Approval</th><th>Notes</th></tr>
    </thead>
    <tbody></tbody>
  </table>
</div>

<script>
const DECISIONS = {decisions_json};
const FEATURES = {features_json};
const EARLY = {early_json};

function esc(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}}

function renderEarly() {{
  const b = EARLY.cohort_A_early_event_breakdown;
  const s = EARLY.conservative_sensitivity_cohort;
  document.getElementById("earlyAuditSummary").innerHTML =
    `<p><strong>Cohort A:</strong> N=${{b.cohort_a_total}} (Pos=${{b.cohort_a_positives}}, Neg=${{b.cohort_a_negatives}}) | ` +
    `<strong>dischargeDay==0:</strong> ${{b.discharge_day_0.total}} (Pos=${{b.discharge_day_0.positive}}) | ` +
    `<strong>dischargeDay&lt;=1:</strong> ${{b.discharge_day_le_1.total}} (Pos=${{b.discharge_day_le_1.positive}}) | ` +
    `<strong>death_time&lt;=1:</strong> ${{b.death_time_le_1.total}} | ` +
    `<strong>readm_time&lt;=1:</strong> ${{b.readmission_time_le_1.total}} (Pos=${{b.readmission_time_le_1.positive}}) | ` +
    `<strong>Any Day 0/1:</strong> ${{b.any_early_day0_day1_event.total}}</p>` +
    `<p><strong>Conservative Sensitivity Cohort (cohort_A_early_event_sensitivity):</strong> N=${{s.n_records}} ` +
    `(Pos=${{s.positive_count}}, Neg=${{s.negative_count}}, Prevalence=${{(s.positive_prevalence*100).toFixed(2)}}%)</p>` +
    `<p><em>${{esc(EARLY.selection_bias_assessment)}}</em></p>`;
}}

function renderDecisions() {{
  const tb = document.querySelector("#decisionsTable tbody");
  tb.innerHTML = "";
  DECISIONS.forEach((d, idx) => {{
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${{esc(d.decision_id)}}</strong></td>
      <td>${{esc(d.a2_coverage_topic)}}<br><em>${{esc(d.topic)}}</em></td>
      <td>${{esc(d.proposed_decision)}}<br><small>${{esc(d.scientific_rationale)}}</small></td>
      <td><small>${{esc(d.temporal_limitation_note)}}</small></td>
      <td>
        <select onchange="DECISIONS[${{idx}}].reviewer_decision = this.value">
          <option value="PENDING" ${{d.reviewer_decision==="PENDING"?"selected":""}}>PENDING</option>
          <option value="APPROVED" ${{d.reviewer_decision==="APPROVED"?"selected":""}}>APPROVED</option>
          <option value="APPROVED_WITH_MODIFICATION" ${{d.reviewer_decision==="APPROVED_WITH_MODIFICATION"?"selected":""}}>APPROVED_WITH_MODIFICATION</option>
          <option value="REJECTED" ${{d.reviewer_decision==="REJECTED"?"selected":""}}>REJECTED</option>
        </select>
      </td>
      <td><input type="text" value="${{esc(d.reviewer_notes)}}" onchange="DECISIONS[${{idx}}].reviewer_notes = this.value"></td>
    `;
    tb.appendChild(tr);
  }});
}}

function updateCounts() {{
  const fsa = FEATURES.filter(f => f.reviewer_approval === "APPROVE_FS_A_AND_B").length;
  const fsb = FEATURES.filter(f => f.reviewer_approval === "APPROVE_FS_A_AND_B" || f.reviewer_approval === "APPROVE_FS_B_ONLY").length;
  const held = FEATURES.filter(f => f.reviewer_approval === "HOLD").length;
  const rej = FEATURES.filter(f => f.reviewer_approval === "REJECT").length;
  const pend = FEATURES.filter(f => f.reviewer_approval === "PENDING").length;
  document.getElementById("featureCounts").textContent =
    `Summary — Approved FS-A: ${{fsa}} | Approved FS-B: ${{fsb}} | Held: ${{held}} | Rejected: ${{rej}} | Pending: ${{pend}}`;
}}

function renderFeatures() {{
  const rf = document.getElementById("riskFilter").value;
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const tb = document.querySelector("#featuresTable tbody");
  tb.innerHTML = "";
  const targeted = new Set([
    "TREATMENT_ASSOCIATED_OXYGEN_FIO2", "BLOOD_GAS_OR_OXYGEN_RELATED",
    "ACUTE_INPATIENT_COMPLICATION", "RESPIRATORY_SUPPORT_TREATMENT",
    "ECHOCARDIOGRAPHY_TIMING", "DERIVED_CLINICAL_SCORE",
    "ADMINISTRATIVE_WORKFLOW", "HISTORICAL_UTILIZATION_UNCERTAIN",
    "UNCERTAIN_COLLECTION_TIME"
  ]);
  FEATURES.forEach((f, idx) => {{
    if (rf === "TARGETED_RISKS" && !targeted.has(f.targeted_review_risk_group)) return;
    if (rf !== "ALL" && rf !== "TARGETED_RISKS" && f.targeted_review_risk_group !== rf) return;
    if (q && !(f.original_feature_name.toLowerCase().includes(q) || f.clinical_meaning.toLowerCase().includes(q))) return;

    const locked = f.recommended_action === "EXCLUDED_POLICY";
    const opts = locked
      ? `<option value="EXCLUDED_POLICY" selected>EXCLUDED_POLICY (Locked)</option>`
      : ["PENDING","APPROVE_FS_A_AND_B","APPROVE_FS_B_ONLY","HOLD","REJECT"].map(
          v => `<option value="${{v}}" ${{f.reviewer_approval===v?"selected":""}}>${{v}}</option>`
        ).join("");
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${{esc(f.original_feature_name)}}</strong></td>
      <td>${{esc(f.clinical_category)}}<br><small>${{esc(f.clinical_meaning)}}</small></td>
      <td><strong>${{esc(f.measurement_timing)}}</strong><br><small>${{esc(f.specimen_vs_result_availability_note)}}</small></td>
      <td><span class="tag tag-warn">${{esc(f.targeted_review_risk_group)}}</span><br><small>${{esc(f.evidence_source)}} (${{esc(f.evidence_confidence)}})</small></td>
      <td><strong>${{esc(f.recommended_action)}}</strong></td>
      <td><select ${{locked?"disabled":""}} onchange="FEATURES[${{idx}}].reviewer_approval = this.value; updateCounts();">${{opts}}</select></td>
      <td><input type="text" value="${{esc(f.reviewer_notes)}}" onchange="FEATURES[${{idx}}].reviewer_notes = this.value"></td>
    `;
    tb.appendChild(tr);
  }});
  updateCounts();
}}

function applyRecommendedProtocol() {{
  const rid = document.getElementById("reviewerId").value.trim();
  const adate = document.getElementById("approvalDate").value.trim();
  if (!rid || !adate) {{
    alert("Please enter your Reviewer Name/Role and Approval Date first.");
    return;
  }}
  DECISIONS.forEach(d => {{
    d.reviewer_decision = "APPROVED";
    d.reviewer_identity = rid;
    d.approval_date = adate;
  }});
  FEATURES.forEach(f => {{
    f.reviewer_approval = f.recommended_action;
    if (f.recommended_action === "APPROVE_FS_A_AND_B") f.final_eligibility = "ELIGIBLE_CONFIRMED";
    else if (f.recommended_action === "APPROVE_FS_B_ONLY") f.final_eligibility = "ELIGIBLE_CONFIRMED";
    else if (f.recommended_action === "HOLD") f.final_eligibility = "HOLD_TIMING_VERIFICATION";
  }});
  renderDecisions();
  renderFeatures();
}}

function downloadText(filename, content, mime) {{
  const blob = new Blob([content], {{type: mime}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}}

function exportSignedSubmission() {{
  const rid = document.getElementById("reviewerId").value.trim();
  const adate = document.getElementById("approvalDate").value.trim();
  const pver = document.getElementById("protocolVersion").value.trim() || "v1.0";
  if (!rid || !adate) {{
    alert("Reviewer Name/Role and Approval Date are mandatory.");
    return;
  }}
  const payload = {{
    reviewer_identity: rid,
    approval_date: adate,
    protocol_version: pver,
    research_decisions: DECISIONS.map(d => ({{
      decision_id: d.decision_id,
      reviewer_decision: d.reviewer_decision,
      reviewer_notes: d.reviewer_notes || ""
    }})),
    feature_approvals: FEATURES.map(f => ({{
      original_feature_name: f.original_feature_name,
      reviewer_approval: f.reviewer_approval,
      reviewer_notes: f.reviewer_notes || ""
    }}))
  }};
  downloadText("signed_approval_submission.json", JSON.stringify(payload, null, 2), "application/json");
}}

function toCsv(rows, cols) {{
  const cell = v => '"' + String(v ?? "").replace(/"/g, '""') + '"';
  return [cols.join(","), ...rows.map(r => cols.map(c => cell(r[c])).join(","))].join("\\n") + "\\n";
}}

function exportSignedCsvs() {{
  const rid = document.getElementById("reviewerId").value.trim();
  const adate = document.getElementById("approvalDate").value.trim();
  if (!rid || !adate) {{
    alert("Reviewer Name/Role and Approval Date are mandatory.");
    return;
  }}
  const dRows = DECISIONS.map(d => ({{...d, reviewer_identity: rid, approval_date: adate}}));
  downloadText("research_decisions_signed.csv", toCsv(dRows, Object.keys(dRows[0])), "text/csv");
  downloadText("clinical_feature_approval_register_signed.csv", toCsv(FEATURES, Object.keys(FEATURES[0])), "text/csv");
}}

renderEarly();
renderDecisions();
renderFeatures();
</script>
</body>
</html>
"""


def _write_csv(rows: list[dict[str, Any]], columns: list[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def prepare_scientific_approval_package(
    *,
    data_dir: Path,
    phase03_dir: Path,
    output_dir: Path,
    governance: Phase03GovernanceConfig,
    project_root: Path,
    provisional_missing_tokens: tuple[str, ...] = Phase03Config(
        project_title="", phase="", data_dir=Path("."), output_dir=Path(".")
    ).provisional_missing_tokens,
) -> dict[str, Any]:
    """Stage 1: Verify Phase 03 artifacts, audit early events, and generate offline researcher approval package."""
    enforce_offline_runtime()
    data_dir = data_dir.resolve()
    phase03_dir = phase03_dir.resolve()
    output_dir = output_dir.resolve()

    validate_execution_isolation(data_dir, output_dir, project_root, governance)
    if governance.data_mode == "restricted_local":
        validate_execution_isolation(phase03_dir, output_dir, project_root, governance)
        if phase03_dir == output_dir or phase03_dir in output_dir.parents or output_dir in phase03_dir.parents:
            raise RestrictedDataError(
                "WP01 output_dir must remain distinct from phase03_dir."
            )

    p3_hashes = _verify_phase03_source_artifacts(phase03_dir)
    primary_table, before_checksums, pre_files = _load_raw_primary_table(
        data_dir, governance, provisional_missing_tokens
    )

    cohort_a_df = pd.read_csv(
        phase03_dir / "cohorts" / "cohort_A_candidate.csv", dtype=str, keep_default_na=False
    )
    p3_cfg = Phase03Config(
        project_title="Heart Failure Readmission Prediction",
        phase="WP01 Phase 03 Finalization",
        data_dir=data_dir,
        output_dir=output_dir,
        governance=governance,
        provisional_missing_tokens=provisional_missing_tokens,
    )
    early_audit = compute_early_event_sensitivity_audit(primary_table, cohort_a_df, p3_cfg)

    inv_df = pd.read_csv(
        phase03_dir / "reports" / "clinical_feature_inventory.csv", dtype=str, keep_default_na=False
    )
    inv_rows = inv_df.to_dict(orient="records")

    register_rows: list[dict[str, Any]] = []
    for row in inv_rows:
        risk_group, rec_action, avail_note = classify_targeted_review_risk(row)
        is_excluded = rec_action == "EXCLUDED_POLICY"
        register_rows.append(
            {
                "original_feature_name": row.get("original_column_name", ""),
                "clinical_meaning": row.get("clinical_meaning", ""),
                "clinical_category": row.get("clinical_category", ""),
                "measurement_timing": row.get("publication_timing_window", ""),
                "documented_measurement_time": row.get("documented_measurement_time", ""),
                "specimen_vs_result_availability_note": avail_note,
                "evidence_source": row.get("evidence_source", ""),
                "evidence_confidence": row.get("evidence_confidence", ""),
                "leakage_assessment": row.get("potential_leakage_mechanism", ""),
                "targeted_review_risk_group": risk_group,
                "phase_03_eligibility": row.get("final_eligibility_recommendation", ""),
                "phase_03_feature_set": row.get("feature_set_assignment", ""),
                "recommended_action": rec_action,
                "final_eligibility": row.get("final_eligibility_recommendation", "") if is_excluded else "PENDING_REVIEW",
                "reviewer_approval": "EXCLUDED_POLICY" if is_excluded else "PENDING",
                "scientific_rationale": row.get("inclusion_or_exclusion_rationale", ""),
                "reviewer_notes": "",
            }
        )

    decision_rows = [
        {
            "decision_id": d.decision_id,
            "a2_coverage_topic": d.a2_coverage_topic,
            "topic": d.topic,
            "proposed_decision": d.proposed_decision,
            "scientific_rationale": d.scientific_rationale,
            "evidence_reference": d.evidence_reference,
            "temporal_limitation_note": d.temporal_limitation_note,
            "reviewer_decision": "PENDING",
            "reviewer_identity": "",
            "approval_date": "",
            "reviewer_notes": "",
        }
        for d in RESEARCH_DECISION_SPECS
    ]

    pkg_dir = output_dir / "approval_package"
    pkg_dir.mkdir(parents=True, exist_ok=True)

    reg_cols = list(register_rows[0].keys()) if register_rows else []
    dec_cols = list(decision_rows[0].keys())

    reg_path = _write_csv(register_rows, reg_cols, pkg_dir / "clinical_feature_approval_register.csv")
    dec_path = _write_csv(decision_rows, dec_cols, pkg_dir / "research_decisions_template.csv")
    early_path = pkg_dir / "early_event_sensitivity_audit.json"
    early_path.write_text(json.dumps(early_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    html_path = pkg_dir / "scientific_approval_review.html"
    html_path.write_text(
        _build_offline_review_html(decision_rows, register_rows, early_audit, governance.data_mode),
        encoding="utf-8",
    )

    instr_path = pkg_dir / "APPROVAL_INSTRUCTIONS.md"
    instr_path.write_text(
        "# WP01 Consolidated Scientific Approval Instructions\n\n"
        "1. Open `scientific_approval_review.html` locally in your browser (offline, no internet needed) OR edit `research_decisions_template.csv` and `clinical_feature_approval_register.csv`.\n"
        "2. Enter your genuine **Reviewer Name / Role** and **Approval Date (`YYYY-MM-DD`)**.\n"
        "3. Review `RD-01` through `RD-13`, the Day 0/Day 1 Early-Event Sensitivity counts, and targeted clinical risks (`fio2`, oxygen/blood-gas variables, `acute.renal.failure`, `type.II.respiratory.failure`, echo, respiratory support, `visit.times`, derived scores, administrative fields).\n"
        "4. Download `signed_approval_submission.json` (or save signed CSVs) into this folder (`approval_package/`).\n"
        "5. Run `scripts/finalize_phase_03.py` with `--signed-approval <path/to/signed_approval_submission.json>` to freeze Cohort A, sensitivity cohorts, FS-A, and FS-B.\n",
        encoding="utf-8",
    )

    after_checksums = snapshot_input_checksums(pre_files)
    immutability = verify_inputs_unmodified(before_checksums, after_checksums)
    if governance.require_input_immutability_check and not immutability["inputs_unmodified"]:
        raise RestrictedDataError("Raw dataset files were modified during approval preparation.")

    return {
        "approval_package_dir": str(pkg_dir),
        "feature_register_path": str(reg_path),
        "decisions_template_path": str(dec_path),
        "early_event_audit_path": str(early_path),
        "review_html_path": str(html_path),
        "instructions_path": str(instr_path),
        "phase_03_source_hashes": p3_hashes,
        "early_event_audit": early_audit,
        "immutability_check": immutability,
    }


def _validate_reviewer_metadata(
    reviewer_identity: str,
    approval_date: str,
    *,
    is_synthetic_mode: bool,
    synthetic_test_approval: bool,
) -> None:
    if synthetic_test_approval and not is_synthetic_mode:
        raise RestrictedDataError(
            "GOVERNANCE ABORT: --synthetic-test-approval is strictly prohibited in restricted_local mode. "
            "Provide genuine human-signed approval artifacts."
        )
    rid = reviewer_identity.strip()
    if rid.lower() in PLACEHOLDER_REVIEWER_TOKENS or len(rid) < 3:
        raise ValueError(
            f"Invalid or placeholder reviewer_identity: {reviewer_identity!r}. Genuine reviewer name/role required."
        )
    try:
        date.fromisoformat(approval_date.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid ISO approval_date {approval_date!r}; expected YYYY-MM-DD.") from exc


def _load_approval_inputs(
    *,
    pkg_dir: Path,
    signed_submission_json: Path | None,
    decisions_csv: Path | None,
    feature_register_csv: Path | None,
    synthetic_test_approval: bool,
    is_synthetic_mode: bool,
) -> tuple[str, str, str, dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Load reviewer decisions and feature approvals from signed artifacts (or synthetic test helper)."""
    base_reg_path = pkg_dir / "clinical_feature_approval_register.csv"
    if not base_reg_path.is_file():
        raise FileNotFoundError(
            f"Approval package register not found at {base_reg_path}. Run prepare_scientific_approval.py first."
        )
    base_reg_df = pd.read_csv(base_reg_path, dtype=str, keep_default_na=False)
    base_reg_rows = {r["original_feature_name"]: r for r in base_reg_df.to_dict(orient="records")}

    if synthetic_test_approval:
        if not is_synthetic_mode:
            raise RestrictedDataError(
                "GOVERNANCE ABORT: Synthetic test approval cannot be used outside synthetic mode."
            )
        reviewer_identity = "SYNTHETIC_TEST_HARNESS_NOT_HUMAN_CLINICAL_SIGN_OFF"
        approval_date = date.today().isoformat()
        protocol_version = APPROVAL_PROTOCOL_DEFAULT_VERSION
        dec_map = {
            d.decision_id: {
                "decision_id": d.decision_id,
                "reviewer_decision": "APPROVED",
                "reviewer_notes": "Synthetic verification fixture approval only.",
            }
            for d in RESEARCH_DECISION_SPECS
        }
        feat_map = {
            fname: {
                "original_feature_name": fname,
                "reviewer_approval": row["recommended_action"],
                "reviewer_notes": "Synthetic verification recommended clinical review.",
            }
            for fname, row in base_reg_rows.items()
        }
        return reviewer_identity, approval_date, protocol_version, dec_map, feat_map

    if signed_submission_json is not None:
        payload = json.loads(signed_submission_json.read_text(encoding="utf-8"))
        reviewer_identity = str(payload.get("reviewer_identity", "")).strip()
        approval_date = str(payload.get("approval_date", "")).strip()
        protocol_version = str(payload.get("protocol_version", APPROVAL_PROTOCOL_DEFAULT_VERSION)).strip()
        dec_map = {
            str(d["decision_id"]).strip(): {
                "decision_id": str(d["decision_id"]).strip(),
                "reviewer_decision": str(d.get("reviewer_decision", "")).strip().upper(),
                "reviewer_notes": str(d.get("reviewer_notes", "")).strip(),
            }
            for d in payload.get("research_decisions", [])
        }
        feat_map = {
            str(f["original_feature_name"]).strip(): {
                "original_feature_name": str(f["original_feature_name"]).strip(),
                "reviewer_approval": str(f.get("reviewer_approval", "")).strip().upper(),
                "reviewer_notes": str(f.get("reviewer_notes", "")).strip(),
            }
            for f in payload.get("feature_approvals", [])
        }
        return reviewer_identity, approval_date, protocol_version, dec_map, feat_map

    if decisions_csv is not None and feature_register_csv is not None:
        d_df = pd.read_csv(decisions_csv, dtype=str, keep_default_na=False)
        f_df = pd.read_csv(feature_register_csv, dtype=str, keep_default_na=False)
        d_recs = d_df.to_dict(orient="records")
        f_recs = f_df.to_dict(orient="records")
        rids = {str(r.get("reviewer_identity", "")).strip() for r in d_recs if str(r.get("reviewer_identity", "")).strip()}
        adates = {str(r.get("approval_date", "")).strip() for r in d_recs if str(r.get("approval_date", "")).strip()}
        if len(rids) != 1 or len(adates) != 1:
            raise ValueError("decisions_csv must contain consistent single non-empty reviewer_identity and approval_date.")
        dec_map = {
            str(r["decision_id"]).strip(): {
                "decision_id": str(r["decision_id"]).strip(),
                "reviewer_decision": str(r.get("reviewer_decision", "")).strip().upper(),
                "reviewer_notes": str(r.get("reviewer_notes", "")).strip(),
            }
            for r in d_recs
        }
        feat_map = {
            str(r["original_feature_name"]).strip(): {
                "original_feature_name": str(r["original_feature_name"]).strip(),
                "reviewer_approval": str(r.get("reviewer_approval", "")).strip().upper(),
                "reviewer_notes": str(r.get("reviewer_notes", "")).strip(),
            }
            for r in f_recs
        }
        return next(iter(rids)), next(iter(adates)), APPROVAL_PROTOCOL_DEFAULT_VERSION, dec_map, feat_map

    raise ValueError(
        "No signed approval artifact provided. Supply --signed-approval JSON or both "
        "--decisions-csv and --feature-register-csv."
    )


def finalize_scientific_approval_and_freeze(
    *,
    data_dir: Path,
    phase03_dir: Path,
    output_dir: Path,
    governance: Phase03GovernanceConfig,
    project_root: Path,
    signed_submission_json: Path | None = None,
    decisions_csv: Path | None = None,
    feature_register_csv: Path | None = None,
    protocol_version: str | None = None,
    revision_reason: str = "",
    synthetic_test_approval: bool = False,
    provisional_missing_tokens: tuple[str, ...] = Phase03Config(
        project_title="", phase="", data_dir=Path("."), output_dir=Path(".")
    ).provisional_missing_tokens,
) -> dict[str, Any]:
    """Stage 2a: Validate genuine approval, apply clinical feature freeze, and export immutable frozen artifacts."""
    enforce_offline_runtime()
    data_dir = data_dir.resolve()
    phase03_dir = phase03_dir.resolve()
    output_dir = output_dir.resolve()

    validate_execution_isolation(data_dir, output_dir, project_root, governance)
    if governance.data_mode == "restricted_local":
        validate_execution_isolation(phase03_dir, output_dir, project_root, governance)

    is_synthetic_mode = governance.data_mode == "synthetic"
    p3_hashes = _verify_phase03_source_artifacts(phase03_dir)

    pkg_dir = output_dir / "approval_package"
    reviewer_id, approval_date, parsed_ver, dec_map, feat_map = _load_approval_inputs(
        pkg_dir=pkg_dir,
        signed_submission_json=signed_submission_json,
        decisions_csv=decisions_csv,
        feature_register_csv=feature_register_csv,
        synthetic_test_approval=synthetic_test_approval,
        is_synthetic_mode=is_synthetic_mode,
    )
    resolved_version = (protocol_version or parsed_ver or APPROVAL_PROTOCOL_DEFAULT_VERSION).strip()
    if not re.match(r"^[A-Za-z0-9_.-]+$", resolved_version):
        raise ValueError(f"Invalid protocol_version string: {resolved_version!r}")

    _validate_reviewer_metadata(
        reviewer_id,
        approval_date,
        is_synthetic_mode=is_synthetic_mode,
        synthetic_test_approval=synthetic_test_approval,
    )

    # Validate all RD-01..RD-13 decisions are explicitly approved
    approved_decisions: list[dict[str, Any]] = []
    for spec in RESEARCH_DECISION_SPECS:
        entry = dec_map.get(spec.decision_id)
        if entry is None:
            raise ValueError(f"Missing decision {spec.decision_id} in approval submission.")
        status = entry["reviewer_decision"]
        if status not in {"APPROVED", "APPROVED_WITH_MODIFICATION"}:
            raise ValueError(
                f"Decision {spec.decision_id} is not approved (status={status!r}). "
                "All RD-01..RD-13 must be approved before freezing."
            )
        approved_decisions.append(
            {
                "decision_id": spec.decision_id,
                "a2_coverage_topic": spec.a2_coverage_topic,
                "topic": spec.topic,
                "approved_decision": spec.proposed_decision,
                "reviewer_decision": status,
                "reviewer_notes": entry.get("reviewer_notes", ""),
                "evidence_reference": spec.evidence_reference,
                "temporal_limitation_note": spec.temporal_limitation_note,
            }
        )

    # Validate every feature from package register
    base_reg_df = pd.read_csv(
        pkg_dir / "clinical_feature_approval_register.csv", dtype=str, keep_default_na=False
    )
    base_reg_rows = base_reg_df.to_dict(orient="records")

    approved_fs_a: list[str] = []
    approved_fs_b: list[str] = []
    rejected_features: list[dict[str, str]] = []
    held_features: list[dict[str, str]] = []
    excluded_policy_features: list[dict[str, str]] = []
    signed_register_rows: list[dict[str, Any]] = []

    for row in base_reg_rows:
        fname = row["original_feature_name"]
        sub = feat_map.get(fname)
        if sub is None:
            raise ValueError(f"Feature {fname!r} missing from signed feature approval register.")
        action = sub["reviewer_approval"]
        if action not in VALID_FEATURE_APPROVALS:
            raise ValueError(
                f"Feature {fname!r} has unapproved/invalid status {action!r}. Must be one of {VALID_FEATURE_APPROVALS}."
            )

        if is_hard_prohibited_column(fname):
            if action in {"APPROVE_FS_A_AND_B", "APPROVE_FS_B_ONLY"}:
                raise LeakageFirewallError(
                    f"LEAKAGE FIREWALL BLOCKED approval of prohibited column {fname!r}!"
                )
            action = "EXCLUDED_POLICY"

        if action == "APPROVE_FS_A_AND_B":
            approved_fs_a.append(fname)
            approved_fs_b.append(fname)
            final_elig = "ELIGIBLE_CONFIRMED"
        elif action == "APPROVE_FS_B_ONLY":
            approved_fs_b.append(fname)
            final_elig = "ELIGIBLE_CONFIRMED"
        elif action == "REJECT":
            rejected_features.append(
                {
                    "feature_name": fname,
                    "reason": sub.get("reviewer_notes") or row.get("scientific_rationale", "Rejected during clinical review"),
                }
            )
            final_elig = "EXCLUDED_CLINICAL_REVIEW"
        elif action == "HOLD":
            held_features.append(
                {
                    "feature_name": fname,
                    "reason": sub.get("reviewer_notes") or row.get("specimen_vs_result_availability_note", "Held pending timing verification"),
                }
            )
            final_elig = "HOLD_TIMING_VERIFICATION"
        else:
            excluded_policy_features.append(
                {"feature_name": fname, "reason": row.get("scientific_rationale", "")}
            )
            final_elig = row.get("phase_03_eligibility", "EXCLUDED_POLICY")

        updated_row = dict(row)
        updated_row["final_eligibility"] = final_elig
        updated_row["reviewer_approval"] = action
        updated_row["reviewer_notes"] = sub.get("reviewer_notes", "")
        signed_register_rows.append(updated_row)

    if not approved_fs_a or not approved_fs_b:
        raise ValueError("Both approved FS-A and approved FS-B must contain at least 1 predictor.")

    # Load raw table read-only + verify candidate cohorts and early-event sensitivity
    primary_table, before_checksums, pre_files = _load_raw_primary_table(
        data_dir, governance, provisional_missing_tokens
    )
    p3_cfg = Phase03Config(
        project_title="Heart Failure Readmission Prediction",
        phase="WP01 Cohort & Feature Freeze",
        data_dir=data_dir,
        output_dir=output_dir,
        governance=governance,
        provisional_missing_tokens=provisional_missing_tokens,
    )
    cohort_a_cand = pd.read_csv(phase03_dir / "cohorts" / "cohort_A_candidate.csv", dtype=str, keep_default_na=False)
    cohort_b_cand = pd.read_csv(phase03_dir / "cohorts" / "cohort_B_candidate.csv", dtype=str, keep_default_na=False)
    cohort_c_cand = pd.read_csv(phase03_dir / "cohorts" / "cohort_C_candidate.csv", dtype=str, keep_default_na=False)

    early_audit = compute_early_event_sensitivity_audit(primary_table, cohort_a_cand, p3_cfg)
    sens_pids = set(early_audit["conservative_sensitivity_cohort"]["retained_patient_ids"])
    cohort_a_es_cand = cohort_a_cand[
        cohort_a_cand["inpatient.number"].astype(str).str.strip().isin(sens_pids)
    ].reset_index(drop=True)

    # Assemble frozen cohort DataFrames with ONLY [inpatient.number, re.admission.within.28.days] + approved_fs_b
    pid_col = "inpatient.number"
    tgt_col = "re.admission.within.28.days"
    ordered_cols = [pid_col, tgt_col] + approved_fs_b

    raw_col_map = {m.original_name: m.internal_name for m in primary_table.column_mappings}
    raw_pid_int = raw_col_map[pid_col]
    raw_df = primary_table.df.copy()
    raw_df["__stripped_pid__"] = raw_df[raw_pid_int].astype(str).str.strip()
    raw_by_pid = raw_df.drop_duplicates(subset=["__stripped_pid__"]).set_index("__stripped_pid__")

    def _build_frozen_df(cand_df: pd.DataFrame) -> pd.DataFrame:
        pids_stripped = cand_df[pid_col].astype(str).str.strip()
        out = pd.DataFrame({pid_col: pids_stripped, tgt_col: cand_df[tgt_col].astype(str).str.strip()})
        for col in approved_fs_b:
            if col in cand_df.columns:
                out[col] = cand_df[col].astype(str)
            elif col in raw_col_map:
                int_col = raw_col_map[col]
                out[col] = [str(raw_by_pid.at[p, int_col]) for p in out[pid_col]]
            else:
                raise KeyError(f"Approved predictor {col!r} not found in candidate cohort or raw dataset.")
        bad_cols = [c for c in approved_fs_b if is_hard_prohibited_column(c)]
        if bad_cols:
            raise LeakageFirewallError(f"Prohibited columns attempted into frozen cohort: {bad_cols}")
        return out[ordered_cols]

    frozen_cohorts = {
        "cohort_A": _build_frozen_df(cohort_a_cand),
        "cohort_B": _build_frozen_df(cohort_b_cand),
        "cohort_C": _build_frozen_df(cohort_c_cand),
        "cohort_A_early_event_sensitivity": _build_frozen_df(cohort_a_es_cand),
    }

    # Immutable version check before writing
    frozen_dir = output_dir / "frozen"
    approval_dir = output_dir / "approval"
    existing_manifest_path = frozen_dir / "frozen_dataset_manifest.json"

    # Compute deterministic hashes in-memory via temp serialization for comparison
    prospective_hashes: dict[str, str] = {}
    cohort_stats: dict[str, dict[str, Any]] = {}
    import hashlib

    for cname, cdf in frozen_cohorts.items():
        csv_bytes = cdf.to_csv(index=False, lineterminator="\n").encode("utf-8")
        prospective_hashes[f"cohorts/{cname}_frozen.csv"] = hashlib.sha256(csv_bytes).hexdigest()
        pos_cnt = sum(1 for v in cdf[tgt_col] if v.strip().lower() in set(p3_cfg.endpoint.positive_tokens))
        neg_cnt = len(cdf) - pos_cnt
        cohort_stats[cname] = {
            "n_records": int(len(cdf)),
            "n_unique_patients": int(cdf[pid_col].nunique()),
            "positive_count": int(pos_cnt),
            "negative_count": int(neg_cnt),
            "positive_prevalence": round(pos_cnt / max(1, len(cdf)), 6),
        }

    fs_a_payload = {
        "feature_set_id": "FS-A",
        "name": "Approved Minimal Admission Baseline",
        "feature_set_version": resolved_version,
        "scientific_approval_status": "APPROVED",
        "ready_for_actual_modeling": True,
        "available_for_modeling": True,
        "synthetic_test_approval": bool(synthetic_test_approval),
        "reviewer_identity": reviewer_id,
        "approval_date": approval_date,
        "predictor_count": len(approved_fs_a),
        "allowlist_columns": approved_fs_a,
    }
    fs_b_payload = {
        "feature_set_id": "FS-B",
        "name": "Approved Admission-Day Clinical Features",
        "feature_set_version": resolved_version,
        "scientific_approval_status": "APPROVED",
        "ready_for_actual_modeling": True,
        "available_for_modeling": True,
        "synthetic_test_approval": bool(synthetic_test_approval),
        "reviewer_identity": reviewer_id,
        "approval_date": approval_date,
        "predictor_count": len(approved_fs_b),
        "allowlist_columns": approved_fs_b,
        "added_over_fs_a": [c for c in approved_fs_b if c not in set(approved_fs_a)],
    }

    prospective_hashes["feature_sets/FS_A_approved.json"] = hashlib.sha256(
        (json.dumps(fs_a_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    ).hexdigest()
    prospective_hashes["feature_sets/FS_B_approved.json"] = hashlib.sha256(
        (json.dumps(fs_b_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    ).hexdigest()

    if existing_manifest_path.is_file():
        prev = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        prev_ver = prev.get("dataset_version")
        prev_hashes = prev.get("frozen_artifact_hashes", {})
        if prev_ver == resolved_version and prev_hashes != prospective_hashes:
            raise FileExistsError(
                f"IMMUTABLE FREEZE PROTECTION: Frozen cohort/feature version {resolved_version!r} already exists "
                "with different hashes. Do NOT silently overwrite a frozen cohort; pass a new --protocol-version "
                "with --revision-reason."
            )
        if prev_ver != resolved_version and not revision_reason.strip():
            raise ValueError(
                "Changing frozen dataset version requires an explicit --revision-reason."
            )

    # Write approved & frozen artifacts atomically into both primary folders and immutable version snapshot
    approval_dir.mkdir(parents=True, exist_ok=True)
    (frozen_dir / "cohorts").mkdir(parents=True, exist_ok=True)
    (frozen_dir / "feature_sets").mkdir(parents=True, exist_ok=True)
    version_snapshot_dir = frozen_dir / "versions" / resolved_version
    (version_snapshot_dir / "cohorts").mkdir(parents=True, exist_ok=True)
    (version_snapshot_dir / "feature_sets").mkdir(parents=True, exist_ok=True)

    for cname, cdf in frozen_cohorts.items():
        p = frozen_dir / "cohorts" / f"{cname}_frozen.csv"
        cdf.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
        cdf.to_csv(version_snapshot_dir / "cohorts" / f"{cname}_frozen.csv", index=False, encoding="utf-8", lineterminator="\n")

    fs_a_text = json.dumps(fs_a_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fs_b_text = json.dumps(fs_b_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (frozen_dir / "feature_sets" / "FS_A_approved.json").write_bytes(fs_a_text.encode("utf-8"))
    (frozen_dir / "feature_sets" / "FS_B_approved.json").write_bytes(fs_b_text.encode("utf-8"))
    (version_snapshot_dir / "feature_sets" / "FS_A_approved.json").write_bytes(fs_a_text.encode("utf-8"))
    (version_snapshot_dir / "feature_sets" / "FS_B_approved.json").write_bytes(fs_b_text.encode("utf-8"))

    # Verify written file SHA-256 digests on disk
    actual_frozen_hashes = {
        rel: compute_file_sha256(frozen_dir / rel)
        for rel in sorted(prospective_hashes)
    }

    reg_cols = list(signed_register_rows[0].keys())
    signed_reg_path = _write_csv(
        signed_register_rows, reg_cols, approval_dir / "clinical_feature_approval_register.csv"
    )
    signed_reg_sha = compute_file_sha256(signed_reg_path)

    approval_manifest = {
        "approval_status": "APPROVED",
        "data_mode": governance.data_mode,
        "synthetic_test_approval": bool(synthetic_test_approval),
        "reviewer_identity": reviewer_id,
        "approval_date": approval_date,
        "approval_recorded_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": resolved_version,
        "revision_reason": revision_reason.strip(),
        "decisions": approved_decisions,
        "approved_fs_a": approved_fs_a,
        "approved_fs_b": approved_fs_b,
        "approved_fs_a_count": len(approved_fs_a),
        "approved_fs_b_count": len(approved_fs_b),
        "rejected_features": rejected_features,
        "held_features": held_features,
        "excluded_policy_features_count": len(excluded_policy_features),
        "early_event_sensitivity_summary": {
            k: v for k, v in early_audit["cohort_A_early_event_breakdown"].items()
        }
        | {
            "conservative_sensitivity_cohort": {
                k: v
                for k, v in early_audit["conservative_sensitivity_cohort"].items()
                if k != "retained_patient_ids"
            }
        },
        "evidence_references": [
            "https://physionet.org/content/heart-failure-zigong/1.3/",
            "https://doi.org/10.1038/s41597-021-00835-9",
        ],
        "phase_03_source_hashes": p3_hashes,
        "frozen_artifact_hashes": actual_frozen_hashes,
        "clinical_feature_approval_register_sha256": signed_reg_sha,
    }
    manifest_path = approval_dir / "scientific_approval_manifest.json"
    manifest_path.write_text(
        json.dumps(approval_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    decisions_md_lines = [
        "# Final Approved Research Decisions — Heart Failure Readmission Prediction",
        "",
        f"- **Data Mode:** `{governance.data_mode}`",
        f"- **Synthetic Test Approval:** `{bool(synthetic_test_approval)}`",
        f"- **Reviewer Identity / Role:** {reviewer_id}",
        f"- **Approval Date:** {approval_date}",
        f"- **Protocol Version:** `{resolved_version}`",
        "",
        "## Approved Methodological Decisions",
        "",
        "| ID | Topic | Decision | Status |",
        "| :--- | :--- | :--- | :---: |",
    ]
    for d in approved_decisions:
        decisions_md_lines.append(
            f"| `{d['decision_id']}` | {d['topic']} | {d['approved_decision']} | `{d['reviewer_decision']}` |"
        )
    decisions_md_lines.extend(
        [
            "",
            "## Frozen Cohort & Feature-Set Summary",
            "",
            f"- **Approved FS-A Predictors:** {len(approved_fs_a)}",
            f"- **Approved FS-B Predictors:** {len(approved_fs_b)}",
            f"- **Held Predictors:** {len(held_features)} | **Rejected Predictors:** {len(rejected_features)}",
            f"- **Cohort A:** N={cohort_stats['cohort_A']['n_records']} (Pos={cohort_stats['cohort_A']['positive_count']}, Neg={cohort_stats['cohort_A']['negative_count']})",
            f"- **Cohort B (Discharge Alive):** N={cohort_stats['cohort_B']['n_records']} (Pos={cohort_stats['cohort_B']['positive_count']})",
            f"- **Cohort C (Routine Home):** N={cohort_stats['cohort_C']['n_records']} (Pos={cohort_stats['cohort_C']['positive_count']})",
            f"- **Cohort A Early-Event Sensitivity:** N={cohort_stats['cohort_A_early_event_sensitivity']['n_records']} (Pos={cohort_stats['cohort_A_early_event_sensitivity']['positive_count']})",
            "",
        ]
    )
    decisions_md_path = approval_dir / "FINAL_RESEARCH_DECISIONS.md"
    decisions_md_path.write_text("\n".join(decisions_md_lines), encoding="utf-8")

    frozen_manifest = {
        "dataset_version": resolved_version,
        "feature_set_version": resolved_version,
        "freeze_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_mode": governance.data_mode,
        "synthetic_test_approval": bool(synthetic_test_approval),
        "primary_cohort": "cohort_A",
        "sensitivity_cohorts": ["cohort_B", "cohort_C", "cohort_A_early_event_sensitivity"],
        "target_column": tgt_col,
        "patient_id_column": pid_col,
        "endpoint_interpretation": (
            "Dataset-defined 28-day readmission outcome under retrospective admission-day baseline "
            "prognostic modeling and observed-event competing mortality."
        ),
        "cohort_inclusion_exclusion_summary": "EX-01..EX-07 for Cohort A; EX-08A/B for Cohort B; EX-09/10A/10B for Cohort C; Day<=1 early-event filter for Cohort A-ES.",
        "cohort_statistics": cohort_stats,
        "approved_fs_a_count": len(approved_fs_a),
        "approved_fs_b_count": len(approved_fs_b),
        "frozen_artifact_hashes": actual_frozen_hashes,
        "scientific_approval_manifest_sha256": compute_file_sha256(manifest_path),
        "protected_artifact_inventory": sorted(list(actual_frozen_hashes.keys())),
    }
    frozen_manifest_text = json.dumps(frozen_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    frozen_manifest_path = frozen_dir / "frozen_dataset_manifest.json"
    frozen_manifest_path.write_text(frozen_manifest_text, encoding="utf-8")
    (version_snapshot_dir / "frozen_dataset_manifest.json").write_text(frozen_manifest_text, encoding="utf-8")

    after_checksums = snapshot_input_checksums(pre_files)
    immutability = verify_inputs_unmodified(before_checksums, after_checksums)
    if governance.require_input_immutability_check and not immutability["inputs_unmodified"]:
        raise RestrictedDataError("Raw dataset files were modified during cohort/feature freeze.")

    return {
        "approval_manifest_path": str(manifest_path),
        "frozen_manifest_path": str(frozen_manifest_path),
        "final_decisions_md_path": str(decisions_md_path),
        "signed_feature_register_path": str(signed_reg_path),
        "dataset_version": resolved_version,
        "cohort_statistics": cohort_stats,
        "approved_fs_a_count": len(approved_fs_a),
        "approved_fs_b_count": len(approved_fs_b),
        "immutability_check": immutability,
    }
