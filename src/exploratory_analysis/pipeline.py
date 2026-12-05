"""Phase 05 orchestrator: development-only exploratory and statistical analysis pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from cohort_definition.governance import (
    RestrictedDataError,
    RestrictedSafeLogger,
    enforce_offline_runtime,
    snapshot_input_checksums,
    validate_execution_isolation,
    verify_inputs_unmodified,
)
from dataset_inspection.config import compute_file_sha256
from exploratory_analysis.config import Phase05Config
from exploratory_analysis.correlations import analyze_development_correlations
from exploratory_analysis.descriptive import analyze_class_distribution, compute_descriptive_statistics
from exploratory_analysis.figures import generate_phase_05_figures
from exploratory_analysis.missingness import analyze_development_missingness
from exploratory_analysis.statistical_tests import run_outcome_group_comparisons
from exploratory_analysis.tables import generate_phase_05_tables
from preprocessing.approval_gate import verify_scientific_approval_and_freeze
from preprocessing.feature_types import FeatureTypeRecord
from preprocessing.splitting import _encode_targets, load_development_dataset


def _load_feature_type_records(phase04_dir: Path) -> list[FeatureTypeRecord]:
    reg_path = phase04_dir / "feature_type_register.csv"
    if not reg_path.is_file():
        raise FileNotFoundError(f"Phase 04 feature_type_register.csv not found: {reg_path}")
    df = pd.read_csv(reg_path, dtype=str, keep_default_na=False)
    records: list[FeatureTypeRecord] = []
    for r in df.to_dict(orient="records"):
        ord_raw = str(r.get("ordinal_order", "")).strip()
        records.append(
            FeatureTypeRecord(
                feature_name=r["feature_name"],
                normalized_name=r["normalized_name"],
                clinical_category=r["clinical_category"],
                in_fs_a=str(r["in_fs_a"]).lower() == "true",
                in_fs_b=str(r["in_fs_b"]).lower() == "true",
                clinical_data_type=r["clinical_data_type"],
                allowed_values_or_convention=r["allowed_values_or_convention"],
                ordinal_order=tuple(ord_raw.split("|")) if ord_raw else (),
                redundancy_group=r["redundancy_group"],
                redundancy_note=r["redundancy_note"],
                encoding_flag=r["encoding_flag"],
                dev_observed_non_missing=int(r["dev_observed_non_missing"]),
                dev_observed_distinct=int(r["dev_observed_distinct"]),
            )
        )
    return records


def _build_exploratory_report_md(
    *,
    config: Phase05Config,
    class_dist: dict[str, Any],
    desc_res: dict[str, Any],
    stat_res: dict[str, Any],
    miss_res: dict[str, Any],
    corr_res: dict[str, Any],
    feature_type_records: list[FeatureTypeRecord],
) -> str:
    banner = (
        "> [!WARNING]\n> **SYNTHETIC TEST DATA ONLY** — Software verification artifact; not actual clinical findings.\n"
        if config.governance.data_mode == "synthetic"
        else "> [!CAUTION]\n> **RESTRICTED CLINICAL OUTPUT** — Development-only EDA under PhysioNet DUA.\n"
    )
    tested = [r for r in stat_res["univariate_results"] if r.get("raw_p_value") is not None]
    fdr_lt_05 = [r for r in tested if (r.get("fdr_adjusted_p_overall") or 1.0) < 0.05]
    top_miss = miss_res["missingness_ranking"][:5]
    top_corr = corr_res["all_high_association_pairs"][:8]
    ref = class_dist["prevalence_only_reference"]

    lines = [
        f"# Phase 05 Exploratory and Statistical Analysis Report — {config.project_title}",
        "",
        banner,
        f"- **Data Mode:** `{config.governance.data_mode}`",
        "- **Analysis Scope:** Development partition ONLY (sealed holdout features never accessed).",
        f"- **Approved Predictors Analyzed (FS-B):** {len(feature_type_records)} (FS-A subset: {sum(1 for r in feature_type_records if r.in_fs_a)})",
        "",
        "## 1. Class Distribution & Prevalence-Only Reference",
        "",
        f"- **Primary Cohort Total:** {class_dist['primary_cohort_total']} (Pos={class_dist['primary_cohort_positive']}, Neg={class_dist['primary_cohort_negative']})",
        f"- **Development Partition:** N = {class_dist['development_total']} | Pos = {class_dist['development_positive']} ({class_dist['development_prevalence']*100:.2f}%) | Neg = {class_dist['development_negative']} | Imbalance ratio = {class_dist['development_imbalance_ratio_neg_to_pos']}:1",
        f"- **Holdout Partition Allocation (Aggregate Only):** N = {class_dist['holdout_allocation_total']} | Pos = {class_dist['holdout_allocation_positive']} | Neg = {class_dist['holdout_allocation_negative']}",
        f"- **Prevalence-Only No-Skill Reference:** All-negative accuracy = `{ref['all_negative_accuracy']:.4f}`, No-skill AP = `{ref['no_skill_average_precision']:.4f}`, No-skill AUROC = `{ref['no_skill_auroc']:.2f}`, No-skill Brier = `{ref['no_skill_brier_score']:.4f}`",
        f"- **Methodological Note:** {class_dist['accuracy_inadequacy_explanation']}",
        "",
        "## 2. Exploratory Outcome Comparisons & Multiple Testing (Development Only)",
        "",
        f"- Tested predictors: {len(tested)} / {len(feature_type_records)} (BH-FDR < 0.05 overall: {len(fdr_lt_05)}; exploratory only, NOT used for feature elimination or causal inference).",
        "",
        "## 3. Missingness Highlights (Development Only)",
        "",
        f"- Completely missing features (100%): `{miss_res['completely_missing_features']}`",
        f"- Co-missing pairs (Jaccard >= 0.70): {len(miss_res['co_missing_pairs'])}",
        f"- Caveat: {miss_res['mechanism_caveat']}",
        "",
        "| Feature | Missing Count | Missing % | Bias Warning |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for r in top_miss:
        lines.append(
            f"| `{r['feature_name']}` | {r['n_missing']} | {r['pct_missing']:.2f}% | `{r['measurement_bias_warning']}` |"
        )
    lines.extend(
        [
            "",
            "## 4. Redundancy & High Association Pairs (Development Only)",
            "",
            f"- High Spearman / Cramér's V pairs: {len(corr_res['all_high_association_pairs'])}",
            f"- Populated clinical redundancy groups: {len(corr_res['redundancy_groups_summary'])}",
            f"- Outlier & distribution findings logged: {len(desc_res['outlier_review'])} (zero rows deleted or winsorized).",
            "",
        ]
    )
    if top_corr:
        lines.extend(["| Feature 1 | Feature 2 | Metric | Value |", "| :--- | :--- | :--- | ---: |"])
        for p in top_corr:
            lines.append(f"| `{p['feature_1']}` | `{p['feature_2']}` | {p['association_metric']} | {p['value']} |")
    return "\n".join(lines) + "\n"


def run_phase_05_pipeline(
    config: Phase05Config,
    *,
    source_population_count: int | None = None,
) -> dict[str, Any]:
    """Execute Phase 05 development-only statistical analysis, tables, and figures."""
    enforce_offline_runtime()
    project_root = (
        config.config_path.resolve().parent.parent
        if config.config_path is not None and config.config_path.parent.name == "configs"
        else Path.cwd().resolve()
    )
    isolation = validate_execution_isolation(
        config.data_dir, config.output_dir, project_root, config.governance
    )
    pre_files = sorted(
        (p for p in config.data_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(config.data_dir).as_posix(),
    )
    before_checksums = snapshot_input_checksums(pre_files)

    logger = RestrictedSafeLogger(
        data_mode=config.governance.data_mode,
        quiet_console=config.governance.quiet_console,
        log_file=(config.output_dir / "phase_05" / "phase_05_execution.log")
        if config.governance.data_mode == "restricted_local"
        else None,
    )
    logger.info("GOVERNANCE", f"Phase 05 isolation verified={isolation['isolation_verified']}.")

    # Gate checks: approval + frozen manifest + Phase 04 splits/validation
    approval_ver = verify_scientific_approval_and_freeze(config.wp01_dir, config.governance)
    frozen_manifest = approval_ver["frozen_manifest"]

    phase04_dir = config.output_dir / "phase_04"
    split_manifest_path = phase04_dir / "split_manifest.json"
    leak_path = phase04_dir / "leakage_verification_report.json"
    if not split_manifest_path.is_file() or not leak_path.is_file():
        raise FileNotFoundError("Phase 04 outputs missing; run Phase 04 before Phase 05.")
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    leakage_report = json.loads(leak_path.read_text(encoding="utf-8"))
    if not leakage_report.get("overall_passed"):
        raise RuntimeError("Phase 04 leakage verification did not pass; aborting Phase 05.")

    # STRICT DEVELOPMENT-ONLY LOADING (holdout is NEVER opened!)
    dev_df = load_development_dataset(phase04_dir, "cohort_A")
    dev_y = _encode_targets(
        dev_df,
        config.target_column,
        config.provisional_missing_tokens,
        config.positive_tokens,
        config.negative_tokens,
    )
    feature_type_records = _load_feature_type_records(phase04_dir)

    class_dist = analyze_class_distribution(dev_y, split_manifest)
    desc_res = compute_descriptive_statistics(dev_df, feature_type_records, config.provisional_missing_tokens)
    stat_res = run_outcome_group_comparisons(dev_df, dev_y, feature_type_records, config.provisional_missing_tokens)
    miss_res = analyze_development_missingness(dev_df, dev_y, feature_type_records, config.provisional_missing_tokens)
    corr_res = analyze_development_correlations(
        dev_df,
        feature_type_records,
        config.provisional_missing_tokens,
        corr_thresh=config.correlation_threshold,
        v_thresh=config.cramers_v_threshold,
    )

    phase05_dir = config.output_dir / "phase_05"
    phase05_dir.mkdir(parents=True, exist_ok=True)

    written_tables = generate_phase_05_tables(
        phase05_dir=phase05_dir,
        frozen_manifest=frozen_manifest,
        split_manifest=split_manifest,
        leakage_report=leakage_report,
        class_dist=class_dist,
        desc_res=desc_res,
        stat_res=stat_res,
        miss_res=miss_res,
        corr_res=corr_res,
        feature_type_records=feature_type_records,
        source_population_count=source_population_count,
    )

    written_figures: list[Path] = []
    if config.generate_figures:
        written_figures = generate_phase_05_figures(
            phase05_dir=phase05_dir,
            data_mode=config.governance.data_mode,
            dpi=config.figures_dpi,
            formats=config.figure_formats,
            split_manifest=split_manifest,
            class_dist=class_dist,
            miss_res=miss_res,
            corr_res=corr_res,
            stat_res=stat_res,
            dev_df=dev_df,
            dev_y=dev_y,
            feature_type_records=feature_type_records,
            provisional_tokens=config.provisional_missing_tokens,
            source_population_count=source_population_count,
        )

    report_md = _build_exploratory_report_md(
        config=config,
        class_dist=class_dist,
        desc_res=desc_res,
        stat_res=stat_res,
        miss_res=miss_res,
        corr_res=corr_res,
        feature_type_records=feature_type_records,
    )
    report_path = phase05_dir / "exploratory_analysis_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    # Save structured class distribution + no-skill reference JSON
    class_dist_path = phase05_dir / "class_distribution_and_reference.json"
    class_dist_path.write_text(json.dumps(class_dist, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    after_checksums = snapshot_input_checksums(pre_files)
    immutability = verify_inputs_unmodified(before_checksums, after_checksums)
    if config.governance.require_input_immutability_check and not immutability["inputs_unmodified"]:
        raise RestrictedDataError("Raw input checksums changed during Phase 05 execution.")

    all_paths = [report_path, class_dist_path] + list(written_tables.values()) + written_figures
    p5_manifest = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_mode": config.governance.data_mode,
        "dataset_version": frozen_manifest.get("dataset_version"),
        "development_only_scope": True,
        "holdout_accessed": False,
        "immutability_check": immutability,
        "artifact_hashes": {
            p.relative_to(phase05_dir).as_posix(): compute_file_sha256(p)
            for p in sorted(all_paths, key=lambda x: x.as_posix())
            if p.is_file()
        },
    }
    p5_manifest_path = phase05_dir / "phase_05_manifest.json"
    p5_manifest_path.write_text(json.dumps(p5_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info("STAGE", "Phase 05 exploratory and statistical analysis completed (development-only).")

    return {
        "phase05_dir": str(phase05_dir),
        "report_path": str(report_path),
        "class_distribution_path": str(class_dist_path),
        "written_tables": {k: str(v) for k, v in written_tables.items()},
        "written_figures": [str(p) for p in written_figures],
        "phase_05_manifest_path": str(p5_manifest_path),
        "immutability_check": immutability,
        "class_distribution": class_dist,
    }
