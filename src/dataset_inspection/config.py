"""Configuration loading, validation, and cryptographic hashing utilities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_DATA_MODES = ("synthetic", "restricted_local")


@dataclass(frozen=True)
class GovernanceConfig:
    """Data governance and privacy-preserving execution settings."""

    data_mode: str = "restricted_local"
    quiet_console: bool = True
    allow_raw_value_logging: bool = False
    require_input_immutability_check: bool = True
    warn_if_inside_workspace: bool = True


@dataclass(frozen=True)
class ExpectedDocumentationConfig:
    """Reference metadata from official documentation for non-coercive comparison."""

    published_source: str = (
        "Zhang et al., Scientific Data 2021 (10.1038/s41597-021-00835-9) & "
        "PhysioNet heart-failure-zigong v1.3"
    )
    expected_patient_count: int | None = 2008
    expected_variable_range: tuple[int, int] | None = (166, 168)
    primary_candidate_endpoint: str = "28-day hospital readmission"


@dataclass(frozen=True)
class MissingnessConfig:
    """Configuration for missing-value token recognition and co-missingness."""

    provisional_tokens: tuple[str, ...] = (
        "na",
        "n/a",
        "null",
        "none",
        "unknown",
        "unk",
        "?",
        "-",
        "--",
        ".",
        "missing",
        "nan",
    )
    co_missing_jaccard_threshold: float = 0.80


@dataclass(frozen=True)
class QualityConfig:
    """Configuration for data quality checks and unit-verified clinical ranges."""

    near_constant_threshold: float = 0.99
    high_cardinality_unique_count: int = 50
    high_cardinality_unique_ratio: float = 0.50
    iqr_extreme_multiplier: float = 3.0
    unit_magnitude_ratio_threshold: float = 1000.0
    min_date_year: int = 1900
    max_date_year: int = 2100
    clinical_reference_ranges: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class OutcomeConfig:
    """Configuration for outcome detection and encoding validation."""

    positive_tokens: tuple[str, ...] = ("1", "1.0", "yes", "true", "y", "readmitted", "dead", "death")
    negative_tokens: tuple[str, ...] = ("0", "0.0", "no", "false", "n", "alive", "survived")
    in_hospital_death_tokens: tuple[str, ...] = ("dead", "death", "died", "deceased", "1", "1.0")
    confidence_level: float = 0.95


@dataclass(frozen=True)
class IdentityConfig:
    """Configuration for dictionary-first patient/episode identity verification."""

    prioritize_dictionary_semantics: bool = True
    dictionary_patient_id_overrides: tuple[str, ...] = (
        "inpatient.number",
        "inpatient_number",
        "patient_id",
        "subject_id",
    )
    patient_id_definition_patterns: tuple[str, ...] = (
        "patient unique id",
        "unique patient id",
        "unique id of patient",
        "patient identifier",
        "unique patient identifier",
    )


@dataclass(frozen=True)
class FigureConfig:
    """Configuration for academic publication figure rendering."""

    dpi: int = 300
    formats: tuple[str, ...] = ("png", "svg")
    generate_figures: bool = True


@dataclass(frozen=True)
class InspectionConfig:
    """Top-level Phase 02 pipeline configuration."""

    project_title: str
    phase: str
    data_dir: Path
    reports_dir: Path
    results_dir: Path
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
    governance: GovernanceConfig = field(default_factory=GovernanceConfig)
    expected_documentation: ExpectedDocumentationConfig = field(
        default_factory=ExpectedDocumentationConfig
    )
    missingness: MissingnessConfig = field(default_factory=MissingnessConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    outcomes: OutcomeConfig = field(default_factory=OutcomeConfig)
    identity: IdentityConfig = field(default_factory=IdentityConfig)
    figures: FigureConfig = field(default_factory=FigureConfig)


DEFAULT_CLINICAL_REFERENCE_RANGES: dict[str, dict[str, Any]] = {
    "age": {
        "aliases": ["age", "age_years"],
        "accepted_units": ["years", "year", "yr", "yrs"],
        "min": 0.0,
        "max": 120.0,
        "reference": "Physiological human age bounds [0, 120] years",
    },
    "heart_rate": {
        "aliases": ["heart_rate", "pulse", "hr"],
        "accepted_units": ["bpm", "beats/min", "/min"],
        "min": 15.0,
        "max": 300.0,
        "reference": "Clinical physiological heart rate bounds [15, 300] bpm",
    },
    "systolic_bp": {
        "aliases": ["systolic_blood_pressure", "sbp", "systolic_bp"],
        "accepted_units": ["mmhg"],
        "min": 30.0,
        "max": 300.0,
        "reference": "Clinical physiological systolic BP bounds [30, 300] mmHg",
    },
    "diastolic_bp": {
        "aliases": ["diastolic_blood_pressure", "dbp", "diastolic_bp"],
        "accepted_units": ["mmhg"],
        "min": 10.0,
        "max": 200.0,
        "reference": "Clinical physiological diastolic BP bounds [10, 200] mmHg",
    },
    "lvef": {
        "aliases": ["lvef", "left_ventricular_ejection_fraction", "ejection_fraction"],
        "accepted_units": ["%", "percent"],
        "min": 0.0,
        "max": 100.0,
        "reference": "Percentage bounded [0, 100] %",
    },
    "spo2": {
        "aliases": ["spo2", "oxygen_saturation"],
        "accepted_units": ["%", "percent"],
        "min": 0.0,
        "max": 100.0,
        "reference": "Percentage bounded [0, 100] %",
    },
    "temperature_c": {
        "aliases": ["body_temperature", "temperature", "temp"],
        "accepted_units": ["c", "°c", "celsius", "degc"],
        "min": 25.0,
        "max": 45.0,
        "reference": "Survivable core body temperature bounds [25, 45] °C",
    },
    "bmi": {
        "aliases": ["bmi", "body_mass_index"],
        "accepted_units": ["kg/m2", "kg/m^2", "kg/m²"],
        "min": 8.0,
        "max": 100.0,
        "reference": "Physiological adult BMI bounds [8, 100] kg/m2",
    },
    "length_of_stay": {
        "aliases": ["discharge_day", "dischargeday", "length_of_stay", "los"],
        "accepted_units": ["days", "day", "d"],
        "min": 0.0,
        "max": 3650.0,
        "reference": "Non-negative hospitalization duration [0, 3650] days",
    },
}


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file using streaming read-only chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(raw_path: str | Path, base_dir: Path) -> Path:
    """Resolve relative paths against the project root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


def _infer_project_root(config_path: Path | None) -> Path:
    """Infer the repository root from config location or current working directory."""
    if config_path is not None:
        resolved = config_path.resolve()
        if resolved.parent.name == "configs":
            return resolved.parent.parent
        return resolved.parent
    return Path.cwd().resolve()


def load_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> InspectionConfig:
    """Load, validate, and normalize a Phase 02 YAML configuration file."""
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

    governance = GovernanceConfig(
        data_mode=data_mode,
        quiet_console=bool(
            overrides.get("quiet_console")
            if overrides.get("quiet_console") is not None
            else gov_raw.get("quiet_console", data_mode == "restricted_local")
        ),
        allow_raw_value_logging=bool(gov_raw.get("allow_raw_value_logging", False)),
        require_input_immutability_check=bool(
            gov_raw.get("require_input_immutability_check", True)
        ),
        warn_if_inside_workspace=bool(gov_raw.get("warn_if_inside_workspace", True)),
    )

    exp_raw = raw_data.get("expected_documentation", {}) or {}
    var_range_raw = exp_raw.get("expected_variable_range", [166, 168])
    var_range = (
        (int(var_range_raw[0]), int(var_range_raw[1]))
        if isinstance(var_range_raw, (list, tuple)) and len(var_range_raw) == 2
        else None
    )
    expected_doc = ExpectedDocumentationConfig(
        published_source=str(
            exp_raw.get("published_source", ExpectedDocumentationConfig.published_source)
        ),
        expected_patient_count=(
            int(exp_raw["expected_patient_count"])
            if exp_raw.get("expected_patient_count") is not None
            else None
        ),
        expected_variable_range=var_range,
        primary_candidate_endpoint=str(
            exp_raw.get("primary_candidate_endpoint", "28-day hospital readmission")
        ),
    )

    miss_raw = raw_data.get("missingness", {}) or {}
    missingness = MissingnessConfig(
        provisional_tokens=tuple(
            str(tok).lower()
            for tok in miss_raw.get("provisional_tokens", MissingnessConfig().provisional_tokens)
        ),
        co_missing_jaccard_threshold=float(
            miss_raw.get("co_missing_jaccard_threshold", 0.80)
        ),
    )

    qual_raw = raw_data.get("quality", {}) or {}
    custom_ranges = qual_raw.get("clinical_reference_ranges")
    merged_ranges = dict(DEFAULT_CLINICAL_REFERENCE_RANGES)
    if isinstance(custom_ranges, dict):
        merged_ranges.update(custom_ranges)

    quality = QualityConfig(
        near_constant_threshold=float(qual_raw.get("near_constant_threshold", 0.99)),
        high_cardinality_unique_count=int(qual_raw.get("high_cardinality_unique_count", 50)),
        high_cardinality_unique_ratio=float(qual_raw.get("high_cardinality_unique_ratio", 0.50)),
        iqr_extreme_multiplier=float(qual_raw.get("iqr_extreme_multiplier", 3.0)),
        unit_magnitude_ratio_threshold=float(
            qual_raw.get("unit_magnitude_ratio_threshold", 1000.0)
        ),
        min_date_year=int(qual_raw.get("min_date_year", 1900)),
        max_date_year=int(qual_raw.get("max_date_year", 2100)),
        clinical_reference_ranges=merged_ranges,
    )

    out_raw = raw_data.get("outcomes", {}) or {}
    outcomes = OutcomeConfig(
        positive_tokens=tuple(
            str(tok).lower()
            for tok in out_raw.get("positive_tokens", OutcomeConfig().positive_tokens)
        ),
        negative_tokens=tuple(
            str(tok).lower()
            for tok in out_raw.get("negative_tokens", OutcomeConfig().negative_tokens)
        ),
        in_hospital_death_tokens=tuple(
            str(tok).lower()
            for tok in out_raw.get(
                "in_hospital_death_tokens", OutcomeConfig().in_hospital_death_tokens
            )
        ),
        confidence_level=float(out_raw.get("confidence_level", 0.95)),
    )

    ident_raw = raw_data.get("identity", {}) or {}
    identity = IdentityConfig(
        prioritize_dictionary_semantics=bool(
            ident_raw.get("prioritize_dictionary_semantics", True)
        ),
        dictionary_patient_id_overrides=tuple(
            str(x).lower()
            for x in ident_raw.get(
                "dictionary_patient_id_overrides",
                IdentityConfig().dictionary_patient_id_overrides,
            )
        ),
        patient_id_definition_patterns=tuple(
            str(x).lower()
            for x in ident_raw.get(
                "patient_id_definition_patterns",
                IdentityConfig().patient_id_definition_patterns,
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
    reports_dir = _resolve_path(
        overrides.get("reports_dir") or raw_data.get("reports_dir", "reports/phase_02/local"),
        project_root,
    )
    results_dir = _resolve_path(
        overrides.get("results_dir") or raw_data.get("results_dir", "results/phase_02"),
        project_root,
    )

    supported_ext = tuple(
        str(ext).lower()
        for ext in raw_data.get("supported_extensions", InspectionConfig.__dataclass_fields__["supported_extensions"].default)  # type: ignore[index]
    )

    return InspectionConfig(
        project_title=str(raw_data.get("project_title", "Heart Failure Readmission Prediction")),
        phase=str(raw_data.get("phase", "Step 02 — Dataset Inspection and Validation")),
        data_dir=data_dir,
        reports_dir=reports_dir,
        results_dir=results_dir,
        config_path=cfg_path,
        config_sha256=compute_file_sha256(cfg_path),
        recursive_discovery=bool(raw_data.get("recursive_discovery", True)),
        supported_extensions=supported_ext,
        governance=governance,
        expected_documentation=expected_doc,
        missingness=missingness,
        quality=quality,
        outcomes=outcomes,
        identity=identity,
        figures=figures,
    )
