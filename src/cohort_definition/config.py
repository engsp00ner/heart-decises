"""Configuration loading, validation, and Phase 02 config bridging for Step 03."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from dataset_inspection.config import (
    DEFAULT_CLINICAL_REFERENCE_RANGES,
    ExpectedDocumentationConfig,
    FigureConfig as Phase02FigureConfig,
    GovernanceConfig as Phase02GovernanceConfig,
    IdentityConfig,
    InspectionConfig,
    MissingnessConfig,
    OutcomeConfig,
    QualityConfig,
    VALID_DATA_MODES,
    compute_file_sha256,
)


@dataclass(frozen=True)
class Phase03GovernanceConfig:
    """Data governance and fail-closed isolation settings for Phase 03."""

    data_mode: str = "restricted_local"
    quiet_console: bool = True
    allow_raw_value_logging: bool = False
    require_input_immutability_check: bool = True
    fail_closed_isolation: bool = True
    reject_cloud_sync_paths: bool = True
    allow_workspace_override: bool = False


@dataclass(frozen=True)
class EndpointConfig:
    """Primary endpoint, identifier, and prediction-time configuration."""

    target_column: str = "re.admission.within.28.days"
    patient_id_column: str = "inpatient.number"
    in_hospital_outcome_column: str = "outcome.during.hospitalization"
    destination_discharge_column: str = "DestinationDischarge"
    los_column: str = "dischargeDay"
    readmission_time_column: str = "re.admission.time..days.from.admission."
    death_time_column: str = "time.of.death..days.from.admission."
    positive_tokens: tuple[str, ...] = ("1", "1.0")
    negative_tokens: tuple[str, ...] = ("0", "0.0")
    proposed_prediction_time: str = (
        "Admission-Day Baseline Assessment Prediction (Retrospective Baseline Prognostic Modeling)"
    )
    assessment_window: str = (
        "Calendar day of index hospital admission (baseline characteristics, admission-note history, day-one labs)"
    )
    extended_landmark_window: str = (
        "Conditional inpatient sensitivity only (requires verified specimen/imaging timestamps)"
    )
    confidence_level: float = 0.95


@dataclass(frozen=True)
class CohortRuleConfig:
    """Deterministic cohort inclusion/exclusion configuration."""

    deduplicate_exact_rows: bool = True
    exclude_conflicting_duplicate_ids: bool = True
    enforce_incompatible_population_flag: bool = True
    incompatible_population_column: str = "source.population.flag"
    incompatible_population_tokens: tuple[str, ...] = (
        "incompatible",
        "excluded_population",
        "non_hf",
        "pediatric",
    )


@dataclass(frozen=True)
class FigureConfig:
    """Publication figure export settings."""

    dpi: int = 300
    formats: tuple[str, ...] = ("png", "svg")
    generate_figures: bool = True


@dataclass(frozen=True)
class Phase03Config:
    """Top-level configuration for Step 03 Cohort Definition and Clinical Feature Screening."""

    project_title: str
    phase: str
    data_dir: Path
    output_dir: Path
    config_path: Path | None = None
    config_sha256: str = ""
    recursive_discovery: bool = True
    supported_extensions: tuple[str, ...] = (
        ".csv",
        ".tsv",
        ".txt",
        ".xlsx",
        ".xls",
        ".md",
        ".json",
        ".pdf",
        ".zip",
    )
    governance: Phase03GovernanceConfig = field(default_factory=Phase03GovernanceConfig)
    endpoint: EndpointConfig = field(default_factory=EndpointConfig)
    cohort_rules: CohortRuleConfig = field(default_factory=CohortRuleConfig)
    provisional_missing_tokens: tuple[str, ...] = MissingnessConfig().provisional_tokens
    figures: FigureConfig = field(default_factory=FigureConfig)


def _infer_project_root(config_path: Path | None) -> Path:
    """Infer repository root from config location or current working directory."""
    if config_path is not None:
        resolved = config_path.resolve()
        if resolved.parent.name == "configs":
            return resolved.parent.parent
        return resolved.parent
    return Path.cwd().resolve()


def _resolve_path(raw_path: str | Path, base_dir: Path) -> Path:
    """Resolve relative paths against the inferred project root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


def load_phase_03_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> Phase03Config:
    """Load, validate, and normalize a Phase 03 YAML configuration file."""
    cfg_path = Path(config_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    raw_text = cfg_path.read_text(encoding="utf-8")
    raw_data = yaml.safe_load(raw_text) or {}
    if not isinstance(raw_data, dict):
        raise ValueError("Configuration root must be a YAML mapping.")

    overrides = overrides or {}
    project_root = _infer_project_root(cfg_path)

    gov_raw = raw_data.get("governance", {}) or {}
    data_mode = str(overrides.get("data_mode") or gov_raw.get("data_mode", "restricted_local"))
    if data_mode not in VALID_DATA_MODES:
        raise ValueError(f"Unsupported governance.data_mode: {data_mode!r}")

    governance = Phase03GovernanceConfig(
        data_mode=data_mode,
        quiet_console=bool(
            overrides["quiet_console"]
            if overrides.get("quiet_console") is not None
            else gov_raw.get("quiet_console", data_mode == "restricted_local")
        ),
        allow_raw_value_logging=bool(gov_raw.get("allow_raw_value_logging", False)),
        require_input_immutability_check=bool(
            gov_raw.get("require_input_immutability_check", True)
        ),
        fail_closed_isolation=bool(
            overrides["fail_closed_isolation"]
            if overrides.get("fail_closed_isolation") is not None
            else gov_raw.get("fail_closed_isolation", data_mode == "restricted_local")
        ),
        reject_cloud_sync_paths=bool(
            gov_raw.get("reject_cloud_sync_paths", data_mode == "restricted_local")
        ),
        allow_workspace_override=bool(gov_raw.get("allow_workspace_override", False)),
    )

    ep_raw = raw_data.get("endpoint", {}) or {}
    endpoint = EndpointConfig(
        target_column=str(ep_raw.get("target_column", "re.admission.within.28.days")),
        patient_id_column=str(ep_raw.get("patient_id_column", "inpatient.number")),
        in_hospital_outcome_column=str(
            ep_raw.get("in_hospital_outcome_column", "outcome.during.hospitalization")
        ),
        destination_discharge_column=str(
            ep_raw.get("destination_discharge_column", "DestinationDischarge")
        ),
        los_column=str(ep_raw.get("los_column", "dischargeDay")),
        readmission_time_column=str(
            ep_raw.get("readmission_time_column", "re.admission.time..days.from.admission.")
        ),
        death_time_column=str(
            ep_raw.get("death_time_column", "time.of.death..days.from.admission.")
        ),
        positive_tokens=tuple(
            str(x).lower() for x in ep_raw.get("positive_tokens", EndpointConfig().positive_tokens)
        ),
        negative_tokens=tuple(
            str(x).lower() for x in ep_raw.get("negative_tokens", EndpointConfig().negative_tokens)
        ),
        proposed_prediction_time=str(
            ep_raw.get("proposed_prediction_time", EndpointConfig().proposed_prediction_time)
        ),
        assessment_window=str(
            ep_raw.get("assessment_window", EndpointConfig().assessment_window)
        ),
        extended_landmark_window=str(
            ep_raw.get("extended_landmark_window", EndpointConfig().extended_landmark_window)
        ),
        confidence_level=float(ep_raw.get("confidence_level", 0.95)),
    )

    cr_raw = raw_data.get("cohort_rules", {}) or {}
    cohort_rules = CohortRuleConfig(
        deduplicate_exact_rows=bool(cr_raw.get("deduplicate_exact_rows", True)),
        exclude_conflicting_duplicate_ids=bool(
            cr_raw.get("exclude_conflicting_duplicate_ids", True)
        ),
        enforce_incompatible_population_flag=bool(
            cr_raw.get("enforce_incompatible_population_flag", True)
        ),
        incompatible_population_column=str(
            cr_raw.get("incompatible_population_column", "source.population.flag")
        ),
        incompatible_population_tokens=tuple(
            str(x).lower()
            for x in cr_raw.get(
                "incompatible_population_tokens",
                CohortRuleConfig().incompatible_population_tokens,
            )
        ),
    )

    fig_raw = raw_data.get("figures", {}) or {}
    generate_figures = (
        bool(overrides["generate_figures"])
        if overrides.get("generate_figures") is not None
        else bool(fig_raw.get("generate_figures", True))
    )
    figures = FigureConfig(
        dpi=max(300, int(fig_raw.get("dpi", 300))),
        formats=tuple(str(f).lower() for f in fig_raw.get("formats", ["png", "svg"])),
        generate_figures=generate_figures,
    )

    data_dir = _resolve_path(overrides.get("data_dir") or raw_data["data_dir"], project_root)
    output_dir = _resolve_path(overrides.get("output_dir") or raw_data["output_dir"], project_root)

    supported_ext = tuple(
        str(ext).lower()
        for ext in raw_data.get("supported_extensions", Phase03Config.supported_extensions)
    )
    provisional_tokens = tuple(
        str(tok).lower()
        for tok in raw_data.get("provisional_missing_tokens", MissingnessConfig().provisional_tokens)
    )

    return Phase03Config(
        project_title=str(raw_data.get("project_title", "Heart Failure Readmission Prediction")),
        phase=str(raw_data.get("phase", "Step 03 — Cohort Definition and Clinical Feature Screening")),
        data_dir=data_dir,
        output_dir=output_dir,
        config_path=cfg_path,
        config_sha256=compute_file_sha256(cfg_path),
        recursive_discovery=bool(raw_data.get("recursive_discovery", True)),
        supported_extensions=supported_ext,
        governance=governance,
        endpoint=endpoint,
        cohort_rules=cohort_rules,
        provisional_missing_tokens=provisional_tokens,
        figures=figures,
    )


def to_inspection_config(config: Phase03Config) -> InspectionConfig:
    """Bridge Phase03Config to Phase 02 InspectionConfig for safe reuse of Stage C-H modules."""
    return InspectionConfig(
        project_title=config.project_title,
        phase=config.phase,
        data_dir=config.data_dir,
        reports_dir=config.output_dir / "reports",
        results_dir=config.output_dir,
        config_path=config.config_path,
        config_sha256=config.config_sha256,
        recursive_discovery=config.recursive_discovery,
        supported_extensions=config.supported_extensions,
        governance=Phase02GovernanceConfig(
            data_mode=config.governance.data_mode,
            quiet_console=config.governance.quiet_console,
            allow_raw_value_logging=config.governance.allow_raw_value_logging,
            require_input_immutability_check=config.governance.require_input_immutability_check,
            warn_if_inside_workspace=True,
        ),
        expected_documentation=ExpectedDocumentationConfig(),
        missingness=MissingnessConfig(provisional_tokens=config.provisional_missing_tokens),
        quality=QualityConfig(clinical_reference_ranges=dict(DEFAULT_CLINICAL_REFERENCE_RANGES)),
        outcomes=OutcomeConfig(confidence_level=config.endpoint.confidence_level),
        identity=IdentityConfig(),
        figures=Phase02FigureConfig(
            dpi=config.figures.dpi,
            formats=config.figures.formats,
            generate_figures=config.figures.generate_figures,
        ),
    )
