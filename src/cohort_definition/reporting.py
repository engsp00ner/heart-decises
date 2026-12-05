"""Stage M: Cohort CSVs, feature-set JSONs, Markdown/CSV/JSON reports, and execution manifest."""

from __future__ import annotations

import json
import platform
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from cohort_definition import __version__
from cohort_definition.publication_evidence import export_feature_timing_evidence_register
from dataset_inspection.config import compute_file_sha256
from dataset_inspection.governance import RestrictedSafeLogger

REPORT_FILENAMES = (
    "cohort_definition_report.md",
    "endpoint_adjudication_report.md",
    "cohort_comparison.csv",
    "cohort_exclusion_log.csv",
    "competing_outcomes_report.md",
    "disposition_reconciliation_report.md",
    "disposition_crosstab.csv",
    "clinical_feature_inventory.csv",
    "feature_eligibility_register.csv",
    "FEATURE_TIMING_EVIDENCE_REGISTER.csv",
    "excluded_features.csv",
    "unresolved_features.csv",
    "leakage_firewall_report.json",
    "medication_eligibility_report.md",
    "execution_manifest.json",
)


def _write_csv(rows: list[dict[str, Any]], columns: list[str], path: Path) -> Path:
    """Write deterministic UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def _mode_banner(mode: str) -> str:
    if mode == "synthetic":
        return (
            "> [!WARNING]\n"
            "> **SYNTHETIC TEST DATA ONLY** — Generated for software verification. "
            "Do NOT interpret these figures or counts as actual Zigong Heart Failure Dataset findings.\n"
        )
    return (
        "> [!CAUTION]\n"
        "> **RESTRICTED CLINICAL OUTPUT** — Governed by PhysioNet DUA. "
        "Do NOT upload to cloud AI services, Notion, or external repositories without authorization.\n"
    )


def _build_cohort_definition_markdown(payload: dict[str, Any]) -> str:
    mode = payload["governance"]["data_mode"]
    banner = _mode_banner(mode)
    comps = payload["cohort_comparison"]
    ex_rows = payload["exclusion_log"]
    integrity = payload["integrity_verification"]

    lines = [
        f"# Cohort Definition Report — {payload['project_title']}",
        "",
        banner,
        f"- **Phase:** {payload['phase']}",
        f"- **Data Mode:** `{mode}`",
        f"- **Recommended Primary Candidate Cohort:** `{payload['recommended_primary_cohort']}`",
        f"- **Cohort Freeze Status:** `{payload['freeze_status']}`",
        f"- **Integrity Verification Passed:** `{integrity['overall_integrity_passed']}`",
        "",
        "## 1. Candidate Cohort Comparison",
        "",
        "| Cohort | Role | N | Unique IDs | r28=1 | r28=0 | Prevalence | 95% Wilson CI | Reconciled Deaths | DAMA | Doc Transfers | Unknown/Other |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for c in comps:
        ci_str = (
            f"[{c['wilson_ci_95_lower']*100:.2f}%, {c['wilson_ci_95_upper']*100:.2f}%]"
            if c["wilson_ci_95_lower"] is not None
            else "N/A"
        )
        lines.append(
            f"| `{c['cohort_key']}` | `{c['role']}` | {c['n_records']} | {c['n_unique_patients']} | "
            f"{c['positive_count']} | {c['negative_count']} | {c['positive_prevalence']*100:.2f}% | "
            f"{ci_str} | {c['in_hospital_death_count']} | {c['dama_count']} | "
            f"{c['documented_transfer_count']} | {c['unknown_or_other_disposition_count']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Deterministic Exclusion Log (Non-Overlapping)",
            "",
            "| Order | Rule ID | Rule Name | Applicable Cohorts | Pred-Time Info Only? | Evaluated | Excluded | Remaining | Excl Pos | Excl Neg | Excl Miss/Inv |",
            "| ---: | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in ex_rows:
        lines.append(
            f"| {r['execution_order']} | `{r['rule_id']}` | `{r['rule_name']}` | `{r['applicable_cohorts']}` | "
            f"{'YES' if r['uses_prediction_time_only_info'] else 'NO'} | {r['n_evaluated']} | "
            f"{r['n_excluded']} | {r['n_remaining']} | {r['excluded_pos_count']} | "
            f"{r['excluded_neg_count']} | {r['excluded_missing_or_invalid_target_count']} |"
        )

    lines.extend(["", "## 3. Estimand & Selection-Bias Assessment", ""])
    for c in comps:
        lines.extend(
            [
                f"### {c['cohort_label']}",
                f"- **Prediction Time:** {c['prediction_time']}",
                f"- **Population:** {c['population_definition']}",
                f"- **Estimand:** {c['estimand']}",
                f"- **Selection Bias:** {c['selection_bias_assessment']}",
                f"- **Generalization:** {c['generalization_implications']}",
                "",
            ]
        )

    return "\n".join(lines) + "\n"


def _build_endpoint_adjudication_markdown(payload: dict[str, Any]) -> str:
    mode = payload["governance"]["data_mode"]
    banner = _mode_banner(mode)
    ep = payload["endpoint_specification"]
    concepts = payload["endpoint_concepts"]
    hyps = payload["endpoint_hypotheses"]
    early = payload["early_event_window_audit"]

    lines = [
        f"# Endpoint & Prediction-Setting Adjudication Report — {payload['project_title']}",
        "",
        banner,
        f"- **Prediction Setting:** {ep['prediction_setting_name']}",
        f"- **Deployment Readiness Disclaimer:** {ep['deployment_readiness_disclaimer']}",
        "",
        "## 1. Separation of Prediction Time, Assessment Window, Origin, and Horizon",
        "",
        "| Methodological Concept | Operational Definition | Sensitivity Alternative | Rule |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for c in concepts:
        lines.append(
            f"| **{c['concept']}** | {c['operational_definition']} | {c['sensitivity_alternative']} | {c['scientific_rule']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Early Assessment-Window Event Overlap Audit (Day 0 / Day 1)",
            "",
            f"- **Sub-Day Timestamp Columns Detected:** `{early['subday_timestamp_columns_detected']}`",
            f"- **Precise Intra-Day Landmark Verifiable:** `{early['precise_intraday_landmark_verifiable']}`",
            f"- **Study Paradigm Classification:** `{early['study_paradigm_classification']}`",
            f"- **Cohort A Early Events:** `dischargeDay==0`: {early['cohort_A_early_events']['discharge_day_0_count']}, "
            f"`dischargeDay<=1`: {early['cohort_A_early_events']['discharge_day_le_1_count']}, "
            f"`death_time<=1`: {early['cohort_A_early_events']['death_time_le_1_day_count']}, "
            f"`readm_time<=1`: {early['cohort_A_early_events']['readmission_time_le_1_day_count']}",
            f"- **Scientific Interpretation:** {early['scientific_interpretation']}",
            "",
            "## 3. Temporal Origin Hypothesis Evaluation",
            "",
            "| Hypothesis | Definition | Paired Counts Summary | Methodological Implication |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for h in hyps:
        lines.append(
            f"| **{h['hypothesis']}** | {h['definition']} | `{json.dumps(h['paired_counts_summary'], sort_keys=True)}` | {h['implication']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Complete Endpoint Specification",
            "",
            f"- **Target Variable:** `{ep['target_variable']}`",
            f"- **Outcome Definition:** {ep['outcome_definition']}",
            f"- **Encoding:** {ep['positive_and_negative_encoding']}",
            f"- **Proposed Prediction Time:** {ep['proposed_prediction_time']}",
            f"- **Assessment Window:** {ep['assessment_window']}",
            f"- **Follow-Up Origin:** {ep['follow_up_origin']}",
            f"- **Empirical Origin Diagnostic:** `{ep['follow_up_origin_empirical_diagnostic']}`",
            f"- **Observation Horizon:** {ep['observation_horizon']}",
            f"- **Outcome Specificity:** {ep['outcome_specificity']}",
            f"- **Competing Event Handling:** {ep['competing_event_handling']}",
            f"- **Confidence Level:** `{ep['confidence_level']}`",
            "",
            "### Evidence Sources",
            *[f"- {src}" for src in ep["evidence_sources"]],
            "",
            "### Remaining Limitations",
            *[f"- {lim}" for lim in ep["remaining_limitations"]],
            "",
            "### Required Researcher Approvals",
            *[f"- {req}" for req in ep["required_researcher_approvals"]],
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_competing_outcomes_markdown(payload: dict[str, Any]) -> str:
    mode = payload["governance"]["data_mode"]
    banner = _mode_banner(mode)
    comp = payload["competing_outcomes"]
    ord_counts = comp["event_ordering_counts_cohort_A"]
    feas = comp["competing_risk_survival_feasibility"]

    lines = [
        f"# Competing Mortality & Survival Feasibility Report — {payload['project_title']}",
        "",
        banner,
        "## 1. Reconciled Disposition vs 28-Day Readmission",
        "",
        "| Reconciled Disposition Group | Initial Total | Retained Cohort A | Cohort A r28=1 | Cohort A r28=0 | Initial Missing/Invalid r28 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in comp["disposition_summary"]:
        lines.append(
            f"| `{d['disposition_group']}` | {d['initial_total_count']} | {d['cohort_A_retained_count']} | "
            f"{d['cohort_A_r28_positive']} | {d['cohort_A_r28_negative']} | {d['initial_r28_missing_or_invalid']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Cohort A Mortality Event Ordering Within & Beyond 28 Days",
            "",
            "| Event Ordering Category | Count |",
            "| :--- | ---: |",
            *[f"| `{k}` | {v} |" for k, v in ord_counts.items()],
            "",
            "## 3. Seven-Criterion Competing-Risk Survival Feasibility Audit",
            "",
            f"- **Feasibility Verdict:** `{feas['feasibility_verdict']}`",
            f"- **Formal Fine-Gray / Cause-Specific Feasible Without Unverified Censoring Assumptions:** `{feas['formal_fine_gray_or_csh_feasible_without_censoring_assumptions']}`",
            f"- **1. Endpoint Time Origin Verified:** `{feas['criterion_1_endpoint_time_origin_verified']}`",
            f"- **2. Event Ordering Verified:** `{feas['criterion_2_event_ordering_verified']}` (unknown ordering={feas['unknown_ordering_28d_deaths']})",
            f"- **3. Follow-Up Completeness Verified:** `{feas['criterion_3_follow_up_completeness_verified']}` (lost/missing={feas['follow_up_lost_or_missing_count']})",
            f"- **4. Last-Known Follow-Up Censoring Column Present:** `{feas['criterion_4_last_known_follow_up_time_column_present']}`",
            f"- **5. Administrative Censoring Verified:** `{feas['criterion_5_administrative_censoring_verified']}`",
            f"- **6. Event-Positive Missing Event Times:** r28_pos_missing_time={feas['criterion_6_r28_positive_missing_event_time_count']}, d28_pos_missing_time={feas['criterion_6_d28_positive_missing_death_time_count']}, inhosp_missing_time={feas['criterion_6_inhosp_death_missing_death_time_count']}",
            f"- **7. Absence Ambiguity:** r28=0 without timing={feas['criterion_7_r28_negative_without_time_count_ambiguous_vs_no_event']}",
            f"- **Absence Interpretation:** {feas['absence_of_event_time_interpretation']}",
            f"- **Recommended Policy:** {feas['recommended_modeling_policy']}",
            "",
            "## 4. Secondary Horizon Policy",
            "",
            f"- {comp['secondary_horizon_policy']}",
            f"- **Cross-Horizon Contradictions Detected:** `{comp['cross_horizon_total_contradictions']}`",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_disposition_reconciliation_markdown(payload: dict[str, Any]) -> str:
    mode = payload["governance"]["data_mode"]
    banner = _mode_banner(mode)
    rec = payload["disposition_reconciliation"]
    ca_mort = rec["cohort_A"]["mortality_reconciliation"]
    init_mort = rec["initial_dataset"]["mortality_reconciliation"]

    lines = [
        f"# In-Hospital Mortality & Disposition Reconciliation Report — {payload['project_title']}",
        "",
        banner,
        "## 1. Phase 02 vs Phase 03 Mortality Discrepancy Explanation",
        "",
        rec["phase_02_vs_phase_03_discrepancy_explanation"],
        "",
        "## 2. Mortality Source Counts (Initial Dataset vs Cohort A)",
        "",
        "| Mortality Source Definition | Initial Dataset | Cohort A |",
        "| :--- | ---: | ---: |",
        f"| `outcome.during.hospitalization == Dead` (Phase 02 source) | {init_mort['death_count_outcome_column_only_phase02']} | {ca_mort['death_count_outcome_column_only_phase02']} |",
        f"| `DestinationDischarge == Died` | {init_mort['death_count_destination_column_only']} | {ca_mort['death_count_destination_column_only']} |",
        f"| Concordant in BOTH columns | {init_mort['death_count_concordant_both_columns']} | {ca_mort['death_count_concordant_both_columns']} |",
        f"| Discordant (`outcome` Dead only) | {init_mort['death_count_discordant_outcome_only']} | {ca_mort['death_count_discordant_outcome_only']} |",
        f"| Discordant (`Destination` Died only) | {init_mort['death_count_discordant_destination_only']} | {ca_mort['death_count_discordant_destination_only']} |",
        f"| Union (either source) | {init_mort['death_count_union_either_source']} | {ca_mort['death_count_union_either_source']} |",
        "",
        "## 3. Cohort A Raw Disposition Cross-Tabulation",
        "",
        "| `outcome.during.hospitalization` | `DestinationDischarge` | Reconciled State | Count |",
        "| :--- | :--- | :--- | ---: |",
    ]
    for row in rec["cohort_A"]["crosstab"]:
        lines.append(
            f"| `{row['outcome_during_hospitalization']}` | `{row['DestinationDischarge']}` | "
            f"`{row['reconciled_state']}` | {row['record_count']} |"
        )
    return "\n".join(lines) + "\n"


def _build_medication_report_markdown(payload: dict[str, Any]) -> str:
    mode = payload["governance"]["data_mode"]
    banner = _mode_banner(mode)
    med = payload["medication_strategy"]

    lines = [
        f"# Medication Data Eligibility Report (FS-M Deferred Specification) — {payload['project_title']}",
        "",
        banner,
        f"- **Medication Table Present:** `{med['medication_table_present']}`",
        f"- **Pre-Prediction Timing Verified:** `{med['pre_prediction_timing_verified']}`",
        f"- **Eligible for Primary Admission Model:** `{med['eligible_for_primary_admission_model']}`",
        f"- **FS-M Status:** `{med['fs_c_status']}`",
        f"- **Primary Recommendation:** {med['primary_recommendation']}",
        f"- **Join Safety Policy:** {med['join_safety_policy']}",
        "",
    ]
    for tbl in med.get("table_summaries", []):
        lines.extend(
            [
                f"## Table `{tbl['table_name']}`",
                f"- **Dimensions:** {tbl['row_count']} rows x {tbl['column_count']} columns",
                f"- **Columns:** {', '.join(f'`{c}`' for c in tbl['columns'])}",
                f"- **Observed Cardinality vs Primary Clinical Table:** `{tbl['observed_cardinality']}` "
                f"(distinct keys={tbl['distinct_join_keys']}, median rows/patient={tbl['median_rows_per_patient']}, max rows/patient={tbl['max_rows_per_patient']})",
                f"- **Timing Columns Detected:** `{tbl['timing_columns_detected']}`",
                f"- **Dictionary Confirms Pre-Admission Timing:** `{tbl['dictionary_confirms_pre_admission_timing']}`",
                f"- **Clinical Interpretation:** {tbl['clinical_interpretation']}",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def export_phase_03_artifacts(
    *,
    payload: dict[str, Any],
    cohort_dfs: dict[str, pd.DataFrame],
    output_dir: Path,
    logger: RestrictedSafeLogger | None = None,
) -> dict[str, Path]:
    """Write candidate cohort CSVs, all 4 feature-set JSONs, and all reports."""
    written: dict[str, Path] = {}

    cohorts_dir = output_dir / "cohorts"
    cohorts_dir.mkdir(parents=True, exist_ok=True)
    for c_key, filename in (
        ("cohort_A", "cohort_A_candidate.csv"),
        ("cohort_B", "cohort_B_candidate.csv"),
        ("cohort_C", "cohort_C_candidate.csv"),
    ):
        path = cohorts_dir / filename
        cohort_dfs[c_key].to_csv(path, index=False, encoding="utf-8")
        written[f"cohorts/{filename}"] = path

    fs_dir = output_dir / "feature_sets"
    fs_dir.mkdir(parents=True, exist_ok=True)
    for fs_key, filename in (
        ("FS_A", "FS_A_minimal_admission_baseline.json"),
        ("FS_B", "FS_B_admission_day_clinical.json"),
        ("FS_C", "FS_C_extended_conditional_clinical.json"),
        ("FS_M", "FS_M_medication_deferred.json"),
    ):
        path = fs_dir / filename
        path.write_text(
            json.dumps(payload["feature_sets"][fs_key], indent=2, sort_keys=True, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        written[f"feature_sets/{filename}"] = path

    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    for name, content in (
        ("cohort_definition_report.md", _build_cohort_definition_markdown(payload)),
        ("endpoint_adjudication_report.md", _build_endpoint_adjudication_markdown(payload)),
        ("competing_outcomes_report.md", _build_competing_outcomes_markdown(payload)),
        ("disposition_reconciliation_report.md", _build_disposition_reconciliation_markdown(payload)),
        ("medication_eligibility_report.md", _build_medication_report_markdown(payload)),
    ):
        p = reports_dir / name
        p.write_text(content, encoding="utf-8")
        written[f"reports/{name}"] = p

    written["reports/cohort_comparison.csv"] = _write_csv(
        payload["cohort_comparison"],
        list(payload["cohort_comparison"][0].keys()) if payload["cohort_comparison"] else [],
        reports_dir / "cohort_comparison.csv",
    )

    written["reports/cohort_exclusion_log.csv"] = _write_csv(
        payload["exclusion_log"],
        list(payload["exclusion_log"][0].keys()) if payload["exclusion_log"] else [],
        reports_dir / "cohort_exclusion_log.csv",
    )

    crosstab_rows = []
    for scope_name in ("initial_dataset", "cohort_A"):
        for r in payload["disposition_reconciliation"][scope_name]["crosstab"]:
            crosstab_rows.append({"scope": scope_name, **r})
    written["reports/disposition_crosstab.csv"] = _write_csv(
        crosstab_rows,
        [
            "scope",
            "outcome_during_hospitalization",
            "DestinationDischarge",
            "outcome_group",
            "destination_group",
            "reconciled_state",
            "record_count",
        ],
        reports_dir / "disposition_crosstab.csv",
    )

    inv_rows = payload["inventory_dicts"]
    inv_cols = list(inv_rows[0].keys()) if inv_rows else []
    written["reports/clinical_feature_inventory.csv"] = _write_csv(
        inv_rows, inv_cols, reports_dir / "clinical_feature_inventory.csv"
    )

    written["reports/FEATURE_TIMING_EVIDENCE_REGISTER.csv"] = export_feature_timing_evidence_register(
        payload["publication_timing_evidence"],
        reports_dir / "FEATURE_TIMING_EVIDENCE_REGISTER.csv",
    )

    reg_cols = [
        "original_column_name",
        "clinical_category",
        "variable_type",
        "documented_measurement_time",
        "publication_timing_window",
        "publication_evidence_citation",
        "final_eligibility_recommendation",
        "feature_set_assignment",
        "evidence_source",
        "evidence_confidence",
        "inclusion_or_exclusion_rationale",
        "approval_status",
        "reviewer_id",
        "review_timestamp",
        "reviewer_notes",
    ]
    written["reports/feature_eligibility_register.csv"] = _write_csv(
        inv_rows, reg_cols, reports_dir / "feature_eligibility_register.csv"
    )

    excluded_rows = [
        r for r in inv_rows if r["final_eligibility_recommendation"].startswith("EXCLUDED_")
    ]
    written["reports/excluded_features.csv"] = _write_csv(
        excluded_rows, inv_cols, reports_dir / "excluded_features.csv"
    )

    unresolved_rows = [
        r for r in inv_rows if r["final_eligibility_recommendation"].startswith("HOLD_")
    ]
    written["reports/unresolved_features.csv"] = _write_csv(
        unresolved_rows, inv_cols, reports_dir / "unresolved_features.csv"
    )

    fw_path = reports_dir / "leakage_firewall_report.json"
    fw_path.write_text(
        json.dumps(payload["leakage_firewall"], indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    written["reports/leakage_firewall_report.json"] = fw_path

    if logger is not None:
        logger.info("STAGE", f"Stage M reports & cohorts exported under {output_dir.name}.")
    return written


def write_phase_03_manifest(
    *,
    reports_dir: Path,
    execution_timestamp_utc: str,
    data_mode: str,
    config_path: Path | None,
    config_sha256: str,
    input_immutability: dict[str, Any],
    workspace_isolation: dict[str, Any],
    integrity_verification: dict[str, Any],
    generated_files: list[Path],
    output_root: Path,
    logger: RestrictedSafeLogger | None = None,
) -> Path:
    """Write execution_manifest.json with SHA-256 digests of all generated artifacts."""
    pkg_versions: dict[str, str] = {}
    for pkg in ("pandas", "numpy", "scipy", "matplotlib", "openpyxl", "PyYAML", "pytest"):
        try:
            pkg_versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not_installed"

    output_inventory = [
        {
            "relative_path": p.relative_to(output_root).as_posix(),
            "sha256": compute_file_sha256(p),
            "size_bytes": p.stat().st_size,
        }
        for p in sorted(generated_files, key=lambda x: x.relative_to(output_root).as_posix())
        if p.exists() and p.is_file()
    ]

    manifest = {
        "package_version": __version__,
        "execution_timestamp_utc": execution_timestamp_utc,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": pkg_versions,
        "data_mode": data_mode,
        "config_filename": config_path.name if config_path else None,
        "config_sha256": config_sha256,
        "input_immutability_verification": input_immutability,
        "workspace_isolation_check": workspace_isolation,
        "integrity_verification": integrity_verification,
        "offline_safeguards": {
            "external_api_calls": False,
            "telemetry_enabled": False,
            "matplotlib_backend": "Agg",
        },
        "generated_outputs_inventory": output_inventory,
    }

    manifest_path = reports_dir / "execution_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if logger is not None:
        logger.info("PIPELINE", f"Phase 03 execution manifest written to {manifest_path.name}.")
    return manifest_path
