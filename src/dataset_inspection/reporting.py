"""Stage J: Local report generation (JSON, Markdown, CSV audits, and execution manifest)."""

from __future__ import annotations

import json
import platform
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from dataset_inspection import __version__
from dataset_inspection.config import compute_file_sha256
from dataset_inspection.governance import RestrictedSafeLogger

REPORT_FILENAMES = (
    "dataset_inspection.json",
    "dataset_validation_report.md",
    "outcome_validation_report.md",
    "data_dictionary_audit.csv",
    "feature_inventory.csv",
    "missingness_report.csv",
    "identifier_audit.csv",
    "leakage_candidates.csv",
    "data_quality_issues.csv",
    "execution_manifest.json",
)


def _write_csv(rows: list[dict[str, Any]], columns: list[str], path: Path) -> Path:
    """Write deterministic UTF-8 CSV report file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def _fmt_pct(val: float | None) -> str:
    """Format floating proportion or percentage cleanly."""
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%"


def _build_dataset_validation_markdown(payload: dict[str, Any]) -> str:
    """Render comprehensive dataset validation Markdown report from inspection payload."""
    gov = payload.get("governance", {})
    mode = gov.get("data_mode", "restricted_local")
    banner = (
        "> [!WARNING]\n"
        "> **SYNTHETIC TEST DATA ONLY** — Generated for software validation. "
        "Do NOT interpret these numbers as real Zigong Heart Failure Dataset findings.\n"
        if mode == "synthetic"
        else "> [!CAUTION]\n"
        "> **RESTRICTED CLINICAL OUTPUT** — Governed by PhysioNet DUA. "
        "Do NOT upload to cloud AI services, Notion, or external repositories without human authorization.\n"
    )

    dim = payload.get("dimension_comparison", {})
    inv_rows = payload.get("file_inventory", [])
    ident = payload.get("identity_and_integrity", {})
    patient_eval = ident.get("patient_identity_assessment", {})
    rel_checks = ident.get("relational_integrity_checks", [])
    miss = payload.get("missingness", {})
    qual = payload.get("quality", {})
    leak = payload.get("leakage", {})
    dict_only = payload.get("dictionary_only_variables", [])

    lines: list[str] = [
        f"# Dataset Validation Report — {payload.get('project_title', 'Heart Failure Readmission Prediction')}",
        "",
        banner,
        f"- **Phase:** {payload.get('phase', 'Step 02 — Dataset Inspection and Validation')}",
        f"- **Data Mode:** `{mode}`",
        f"- **Published Reference:** {dim.get('published_source', '')}",
        f"- **Observed Primary Table:** `{dim.get('primary_table_name')}` "
        f"(rows = `{dim.get('observed_primary_rows')}`, columns = `{dim.get('observed_primary_columns')}`)",
        f"- **Dimension Comparison Status:** `{dim.get('comparison_status')}`",
        "",
        "## 1. File Inventory & Format Audit (Stage C)",
        "",
        "| File | Role | Load Status | Rows | Cols | Dup Headers | Blank Headers |",
        "| :--- | :--- | :--- | ---: | ---: | :---: | ---: |",
    ]
    for r in inv_rows:
        lines.append(
            f"| `{r['relative_path']}` | `{r['file_role']}` | `{r['load_status']}` | "
            f"{r['row_count'] if r['row_count'] is not None else '-'} | "
            f"{r['column_count'] if r['column_count'] is not None else '-'} | "
            f"{'YES' if r['duplicate_headers_detected'] else 'NO'} | "
            f"{r['blank_or_malformed_headers_count']} |"
        )

    if dim.get("notes"):
        lines.extend(["", "### Dimension Comparison Notes", ""])
        for note in dim["notes"]:
            lines.append(f"- {note}")

    lines.extend(
        [
            "",
            "## 2. Schema & Clinical Dictionary Summary (Stage D)",
            "",
            f"- **Dictionary Tables Detected:** {payload.get('dictionary_summary', {}).get('dictionary_tables_count', 0)}",
            f"- **Dictionary Entries Loaded:** {payload.get('dictionary_summary', {}).get('dictionary_entries_count', 0)}",
            f"- **Total Variables Audited:** {len(payload.get('schema_audit', []))}",
            f"- **Dictionary-Only Variables Missing From Data:** {len(dict_only)}",
            "",
            "| Provisional Clinical Category | Variable Count |",
            "| :--- | ---: |",
        ]
    )
    for cat, cnt in sorted(payload.get("category_summary", {}).items()):
        lines.append(f"| {cat} | {cnt} |")

    lines.extend(
        [
            "",
            "### Classification Provenance",
            "",
        ]
    )
    for src, cnt in sorted(payload.get("provenance_summary", {}).items()):
        lines.append(f"- `{src}`: {cnt} variables")

    lines.extend(
        [
            "",
            "## 3. Patient Identity & Relational Integrity (Stage E)",
            "",
            f"- **Patient ID Verified:** `{patient_eval.get('patient_id_verified')}` (evidence source: `{patient_eval.get('patient_id_evidence_source', 'none')}`)",
            f"- **Observed Primary Table ID Unique (0 duplicates, 0 missing):** `{patient_eval.get('observed_primary_table_id_unique')}`",
            f"- **Repeated Records Per Patient (Clinical Tables):** `{patient_eval.get('repeated_records_per_patient')}`",
            f"- **Hospitalization-ID-Only Limitation:** `{patient_eval.get('hospitalization_id_only_limitation')}`",
            f"- **Patient-Grouped Evaluation Feasibility:** `{patient_eval.get('patient_grouped_evaluation_feasibility')}`",
            f"- **Methodological Assessment:** {patient_eval.get('methodological_note', '')}",
            f"- **Uniqueness vs Underlying Identity Distinction:** {patient_eval.get('distinction_note', '')}",
            "",
            "| Table | Observational Unit | Identifier Column | Kind | Evidence Source | Unique in Table? | Total Rows | Distinct IDs | Missing IDs | Repeated IDs (>1) | Exact Dups (Excl Index) |",
            "| :--- | :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rec in ident.get("identifier_audit_records", []):
        lines.append(
            f"| `{rec['table_name']}` | `{rec['inferred_observational_unit']}` | "
            f"`{rec['identifier_column']}` | `{rec['identifier_kind']}` | "
            f"`{rec.get('identifier_evidence_source', '')}` | "
            f"{'YES' if rec.get('observed_uniqueness_in_table') else 'NO'} | "
            f"{rec['total_records']} | {rec['distinct_identifiers']} | "
            f"{rec['missing_identifier_count']} | {rec['repeated_identifiers_gt1_count']} | "
            f"{rec['exact_duplicate_rows_excl_index']} |"
        )

    if rel_checks:
        lines.extend(
            [
                "",
                "### Cross-Table Relational Integrity",
                "",
                "| Left Table | Right Table | Join Key | Cardinality | Matched Keys | Left Unmatched | Right Unmatched |",
                "| :--- | :--- | :--- | :---: | ---: | ---: | ---: |",
            ]
        )
        for chk in rel_checks:
            lines.append(
                f"| `{chk['left_table']}` | `{chk['right_table']}` | `{chk['join_key_normalized']}` | "
                f"`{chk['observed_cardinality']}` | {chk['matched_keys']} | "
                f"{chk['left_only_unmatched_keys']} | {chk['right_only_unmatched_keys']} |"
            )

    lines.extend(
        [
            "",
            "## 4. Descriptive Missingness Summary (Stage G)",
            "",
            f"- **Governance Note:** `{miss.get('missingness_mechanism_note', '')}`",
            f"- **Completely Missing Columns:** {len(miss.get('completely_missing_variables', []))}",
            f"- **Exact Co-Missingness Clusters:** {len(miss.get('co_missing_clusters', []))}",
            f"- **High-Jaccard Co-Missing Pairs:** {len(miss.get('co_missing_high_jaccard_pairs', []))}",
            "",
            "| Missingness Tier | Variable Count |",
            "| :--- | ---: |",
        ]
    )
    tier_order = ("Complete", "Low", "Moderate", "Substantial", "High", "Very high")
    tier_counts = miss.get("tier_counts", {})
    for tier in tier_order:
        lines.append(f"| {tier} | {tier_counts.get(tier, 0)} |")

    lines.extend(
        [
            "",
            "## 5. Data Quality Audit Summary (Stage H)",
            "",
            f"- **Total Issues Flagged:** {len(qual.get('quality_issues', []))}",
            "",
            "| Issue Category | Count |",
            "| :--- | ---: |",
        ]
    )
    for cat, cnt in sorted(qual.get("summary_by_category", {}).items()):
        lines.append(f"| `{cat}` | {cnt} |")

    lines.extend(
        [
            "",
            "## 6. Preliminary Discharge-Time Leakage Summary (Stage I)",
            "",
            f"- **Reference Prediction Time:** {leak.get('reference_prediction_time', 'Hospital discharge')}",
            f"- **Scientific Caveat:** {leak.get('caveat', '')}",
            "",
            "| Preliminary Leakage Classification | Variable Count |",
            "| :--- | ---: |",
        ]
    )
    for cls_name, cnt in sorted(leak.get("summary_by_classification", {}).items()):
        lines.append(f"| `{cls_name}` | {cnt} |")

    return "\n".join(lines) + "\n"


def _build_outcome_validation_markdown(payload: dict[str, Any]) -> str:
    """Render outcome validation Markdown report from inspection payload."""
    gov = payload.get("governance", {})
    mode = gov.get("data_mode", "restricted_local")
    banner = (
        "> [!WARNING]\n"
        "> **SYNTHETIC TEST DATA ONLY** — Software validation fixture metrics; NOT clinical findings.\n"
        if mode == "synthetic"
        else "> [!CAUTION]\n"
        "> **RESTRICTED CLINICAL OUTPUT** — Governed by PhysioNet DUA.\n"
    )
    out = payload.get("outcomes", {})
    records = out.get("outcome_records", [])
    temp_diags = out.get("temporal_origin_diagnostics", [])
    checks = out.get("cross_horizon_checks", [])
    multi_disps = out.get("multicategorical_dispositions", [])
    overlaps = out.get("mortality_readmission_overlap", [])

    lines = [
        "# Outcome Validation Report — Phase 02",
        "",
        banner,
        f"- **Primary Candidate Endpoint:** {out.get('primary_endpoint_note', '')}",
        "",
        "## 1. Candidate Outcome Endpoints",
        "",
        "| Column | Domain | Primary? | Follow-Up Origin | Specificity | Pos / Death | Neg / Alive | Alt Disch | Missing | Unrec Code | Valid Denom | Prevalence | Wilson 95% CI / Status |",
        "| :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in records:
        if r.get("wilson_ci_95_lower") is not None and r.get("wilson_ci_95_upper") is not None:
            ci_str = f"[{_fmt_pct(r['wilson_ci_95_lower'])}, {_fmt_pct(r['wilson_ci_95_upper'])}]"
        else:
            ci_str = str(r.get("ci_status", ""))
        lines.append(
            f"| `{r['exact_column_name']}` | `{r['outcome_domain']}` | "
            f"{'YES' if r['is_primary_candidate_endpoint'] else 'NO'} | "
            f"{r['follow_up_starting_point']} | `{r['readmission_specificity']}` | "
            f"{r['positive_count'] if r['positive_count'] is not None else '-'} | "
            f"{r['negative_count'] if r['negative_count'] is not None else '-'} | "
            f"{r['alternative_discharge_count'] if r.get('alternative_discharge_count') is not None else '-'} | "
            f"{r['total_missing_count']} | {r['unrecognized_code_count']} | "
            f"{r['valid_outcome_denominator']} | {_fmt_pct(r['positive_prevalence'])} | {ci_str} |"
        )

    lines.extend(["", "## 2. Primary 28-Day Readmission Temporal Origin Diagnostics", ""])
    if temp_diags:
        for td in temp_diags:
            adm_h = td.get("admission_origin_hypothesis", {})
            dis_h = td.get("discharge_origin_hypothesis", {})
            neg_h = td.get("negative_label_audit", {})
            lines.extend(
                [
                    f"### Table `{td['table_name']}` — `{td['primary_outcome_column']}`",
                    f"- **Timing Column:** `{td.get('timing_column')}` | **LOS Column:** `{td.get('los_column')}`",
                    f"- **Empirical Diagnostic:** `{td.get('empirical_origin_diagnostic')}`",
                    f"- **Target Preservation:** {td.get('target_preservation_note')}",
                    f"- **Positive r28 (n={td.get('n_r28_positive')}) w/ Timing (n={td.get('n_r28_pos_with_timing')}):** "
                    f"Admission-origin (`0 <= T_adm <= 28`: {adm_h.get('n_time_from_admission_0_to_28')}, `T_adm > 28`: {adm_h.get('n_time_from_admission_gt_28')}, `T_adm < 0`: {adm_h.get('n_time_from_admission_negative')}) | "
                    f"Discharge-origin (`n_paired={dis_h.get('n_paired_timing_and_los')}`, `0 <= T_adm - LOS <= 28`: {dis_h.get('n_delta_from_discharge_0_to_28')}, `> 28`: {dis_h.get('n_delta_from_discharge_gt_28')}, `< 0`: {dis_h.get('n_delta_from_discharge_negative')})",
                    f"- **Negative r28 w/ Timing (n={neg_h.get('n_r28_neg_with_timing')}):** `0 <= T_adm <= 28`: {neg_h.get('n_r28_neg_time_from_admission_0_to_28')}, `0 <= T_adm - LOS <= 28`: {neg_h.get('n_r28_neg_delta_from_discharge_0_to_28')}",
                    "",
                ]
            )
    else:
        lines.append("- No primary 28-day readmission column available for temporal origin checks.")

    lines.extend(["", "## 3. Cross-Horizon Logical Consistency Diagnostics", ""])
    if checks:
        lines.extend(
            [
                "| Table | Check | Valid Pairs | Both=1 | Contradictions (Early=1,Late=0) | Late-Only (0,1) | Early=1/Late Miss | Justification | Discordant w/ Death (28d/3m/6m/InHosp) | Status |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |",
            ]
        )
        for c in checks:
            dd = c.get("discordant_diagnostics", {})
            death_summary = (
                f"{dd.get('discordant_with_28d_mortality', 0)}/"
                f"{dd.get('discordant_with_3m_mortality', 0)}/"
                f"{dd.get('discordant_with_6m_mortality', 0)}/"
                f"{dd.get('discordant_with_in_hospital_death', 0)}"
            )
            lines.append(
                f"| `{c['table_name']}` | {c['check_name']} | {c['valid_pair_denominator']} | "
                f"{c.get('both_positive_1_1', '-')} | {c['contradiction_count']} | "
                f"{c.get('late_only_early0_late1', '-')} | {c['early_positive_late_missing_count']} | "
                f"`{c.get('cumulative_check_justified_by_definition', '')}` | "
                f"{death_summary} | `{c['status']}` |"
            )
    else:
        lines.append("- No paired cumulative horizons available for cross-horizon checking.")

    lines.extend(["", "## 4. Multicategorical In-Hospital Outcome vs 28-Day Readmission", ""])
    if multi_disps:
        lines.extend(
            [
                "| Table | In-Hospital Outcome Group | Total | r28 = 1 | r28 = 0 | r28 Missing |",
                "| :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in multi_disps:
            lines.append(
                f"| `{m['table_name']}` | `{m['in_hospital_group']}` | {m['count']} | "
                f"{m['with_r28_1']} | {m['with_r28_0']} | {m['with_r28_missing']} |"
            )
    else:
        lines.append("- No multicategorical hospitalization outcome paired with 28-day readmission.")

    lines.extend(["", "## 5. Mortality vs Readmission Competing-Risk Descriptive Overlap", ""])
    if overlaps:
        lines.extend(
            [
                "| Table | Mortality Endpoint | Readmission Endpoint | Deceased | Deceased w/ Readm=1 | Deceased w/ Readm=0 | Deceased w/ Readm Missing |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for o in overlaps:
            lines.append(
                f"| `{o['table_name']}` | `{o['mortality_endpoint']}` | `{o['readmission_endpoint']}` | "
                f"{o['deceased_count']} | {o['deceased_with_readmission_1']} | "
                f"{o['deceased_with_readmission_0']} | {o['deceased_with_readmission_missing']} |"
            )
    else:
        lines.append("- No mortality-readmission paired columns detected.")

    return "\n".join(lines) + "\n"


def generate_local_reports(
    inspection_payload: dict[str, Any],
    reports_dir: Path,
    logger: RestrictedSafeLogger | None = None,
) -> dict[str, Path]:
    """Generate the JSON payload, Markdown validation reports, and 6 CSV audit files."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    json_path = reports_dir / "dataset_inspection.json"
    json_path.write_text(
        json.dumps(inspection_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    written["dataset_inspection.json"] = json_path

    val_md_path = reports_dir / "dataset_validation_report.md"
    val_md_path.write_text(_build_dataset_validation_markdown(inspection_payload), encoding="utf-8")
    written["dataset_validation_report.md"] = val_md_path

    out_md_path = reports_dir / "outcome_validation_report.md"
    out_md_path.write_text(_build_outcome_validation_markdown(inspection_payload), encoding="utf-8")
    written["outcome_validation_report.md"] = out_md_path

    schema_rows = list(inspection_payload.get("schema_audit", []))
    written["data_dictionary_audit.csv"] = _write_csv(
        schema_rows,
        [
            "table_name",
            "original_column_name",
            "normalized_name",
            "dictionary_matched",
            "dictionary_match_type",
            "dictionary_definition",
            "documented_unit",
            "documented_measurement_timing",
            "documented_encoding",
            "clinical_category",
            "variable_type",
            "identifier_status",
            "outcome_status",
            "potential_leakage_status",
            "evidence_source",
            "confidence_level",
            "classification_source",
            "validation_warnings",
        ],
        reports_dir / "data_dictionary_audit.csv",
    )

    written["feature_inventory.csv"] = _write_csv(
        schema_rows,
        [
            "table_name",
            "original_column_name",
            "internal_column_name",
            "normalized_name",
            "column_index",
            "raw_dtype_profile",
            "variable_type",
            "n_total",
            "n_non_missing",
            "n_missing",
            "pct_missing",
            "n_distinct_values",
            "numeric_parse_success_rate",
            "potential_categorical_or_ordinal",
            "identifier_status",
            "clinical_category",
            "documented_measurement_timing",
            "outcome_status",
            "potential_leakage_status",
            "evidence_source",
            "confidence_level",
            "classification_source",
            "step_03_eligibility_status",
            "validation_warnings",
        ],
        reports_dir / "feature_inventory.csv",
    )

    written["missingness_report.csv"] = _write_csv(
        list(inspection_payload.get("missingness", {}).get("variable_missingness", [])),
        [
            "table_name",
            "original_column_name",
            "normalized_name",
            "provisional_category",
            "n_total",
            "n_empty_blank",
            "n_provisional_tokens",
            "n_total_missing",
            "pct_missing",
            "missingness_tier",
            "is_completely_missing",
            "has_substantial_missingness",
            "provisional_tokens_detected",
        ],
        reports_dir / "missingness_report.csv",
    )

    written["identifier_audit.csv"] = _write_csv(
        list(
            inspection_payload.get("identity_and_integrity", {}).get(
                "identifier_audit_records", []
            )
        ),
        [
            "table_name",
            "table_role",
            "inferred_observational_unit",
            "identifier_column",
            "identifier_kind",
            "identifier_evidence_source",
            "dictionary_definition",
            "observed_uniqueness_in_table",
            "total_records",
            "distinct_identifiers",
            "missing_identifier_count",
            "duplicate_identifier_keys",
            "duplicate_identifier_excess_rows",
            "records_per_id_min",
            "records_per_id_median",
            "records_per_id_p95",
            "records_per_id_max",
            "records_per_id_mean",
            "repeated_identifiers_gt1_count",
            "exact_duplicate_rows_all_cols",
            "exact_duplicate_rows_excl_index",
            "notes",
        ],
        reports_dir / "identifier_audit.csv",
    )

    written["leakage_candidates.csv"] = _write_csv(
        list(inspection_payload.get("leakage", {}).get("leakage_records", [])),
        [
            "table_name",
            "original_column_name",
            "normalized_name",
            "clinical_category",
            "variable_type",
            "documented_measurement_timing",
            "identifier_status",
            "outcome_status",
            "potential_leakage_status",
            "evidence_source",
            "confidence_level",
            "classification_basis",
            "rationale",
            "step_03_action",
            "scientific_caveat",
        ],
        reports_dir / "leakage_candidates.csv",
    )

    written["data_quality_issues.csv"] = _write_csv(
        list(inspection_payload.get("quality", {}).get("quality_issues", [])),
        [
            "issue_id",
            "table_name",
            "column_name",
            "issue_category",
            "severity",
            "confidence_level",
            "finding_interpretation",
            "affected_count",
            "affected_pct",
            "evidence_summary",
            "clinical_reference_used",
        ],
        reports_dir / "data_quality_issues.csv",
    )

    if logger is not None:
        logger.info("STAGE", f"Stage J reports generated: {len(written)} files in {reports_dir.name}.")
    return written


def write_execution_manifest(
    *,
    reports_dir: Path,
    execution_timestamp_utc: str,
    data_mode: str,
    config_path: Path | None,
    config_sha256: str,
    input_immutability: dict[str, Any],
    workspace_isolation: dict[str, Any],
    generated_files: list[Path],
    logger: RestrictedSafeLogger | None = None,
) -> Path:
    """Write execution_manifest.json documenting runtime environment, hashes, and safeguards."""
    pkg_versions: dict[str, str] = {}
    for pkg in ("pandas", "numpy", "scipy", "matplotlib", "openpyxl", "PyYAML", "pytest"):
        try:
            pkg_versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not_installed"

    output_inventory = [
        {
            "filename": p.name,
            "sha256": compute_file_sha256(p),
            "size_bytes": p.stat().st_size,
        }
        for p in sorted(generated_files, key=lambda x: x.name)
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
        logger.info("PIPELINE", f"Execution manifest written to {manifest_path.name}.")
    return manifest_path
