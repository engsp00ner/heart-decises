"""Configuration schema and loading for Phase 04 Data Splitting and Preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from cohort_definition.config import Phase03GovernanceConfig
from dataset_inspection.config import VALID_DATA_MODES, MissingnessConfig, compute_file_sha256


@dataclass(frozen=True)
class ValidationDesignConfig:
    """Internal validation design parameters (frozen before modeling)."""

    random_seed: int = 42
    development_fraction: float = 0.80
    holdout_fraction: float = 0.20
    outer_cv_folds: int = 5
    repeated_cv_repeats: int = 5
    nested_inner_cv_folds: int = 3
    calibration_strategy: str = "cross_fitted_development_oof"


@dataclass(frozen=True)
class PreprocessingPolicyConfig:
    """Fold-local preprocessing policy settings."""

    numeric_imputation: str = "median"
    add_missing_indicators: bool = True
    missing_indicator_min_rate: float = 0.05
    missing_indicator_max_rate: float = 0.95
    nominal_missing_strategy: str = "explicit_missing"
    rare_category_min_count: int = 5
    rare_category_min_freq: float = 0.01
    logistic_scaling: str = "standard"
    tree_missing_strategy: str = "native_nan"


@dataclass(frozen=True)
class Phase04Config:
    """Top-level configuration for Phase 04 Data Splitting and Preprocessing."""

    project_title: str
    phase: str
    data_dir: Path
    output_dir: Path
    wp01_dir: Path
    config_path: Path | None = None
    config_sha256: str = ""
    patient_id_column: str = "inpatient.number"
    target_column: str = "re.admission.within.28.days"
    positive_tokens: tuple[str, ...] = ("1", "1.0")
    negative_tokens: tuple[str, ...] = ("0", "0.0")
    provisional_missing_tokens: tuple[str, ...] = MissingnessConfig().provisional_tokens
    governance: Phase03GovernanceConfig = field(default_factory=Phase03GovernanceConfig)
    validation: ValidationDesignConfig = field(default_factory=ValidationDesignConfig)
    preprocessing: PreprocessingPolicyConfig = field(default_factory=PreprocessingPolicyConfig)


def _infer_project_root(config_path: Path | None) -> Path:
    if config_path is not None:
        resolved = config_path.resolve()
        if resolved.parent.name == "configs":
            return resolved.parent.parent
        return resolved.parent
    return Path.cwd().resolve()


def _resolve_path(raw_path: str | Path, base_dir: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


def load_phase_04_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> Phase04Config:
    """Load, validate, and normalize a Phase 04 YAML configuration file."""
    cfg_path = Path(config_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Phase 04 configuration file not found: {cfg_path}")

    raw_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_data, dict):
        raise ValueError("Phase 04 configuration root must be a YAML mapping.")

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
        require_input_immutability_check=bool(gov_raw.get("require_input_immutability_check", True)),
        fail_closed_isolation=bool(
            overrides["fail_closed_isolation"]
            if overrides.get("fail_closed_isolation") is not None
            else gov_raw.get("fail_closed_isolation", data_mode == "restricted_local")
        ),
        reject_cloud_sync_paths=bool(gov_raw.get("reject_cloud_sync_paths", data_mode == "restricted_local")),
        allow_workspace_override=bool(gov_raw.get("allow_workspace_override", False)),
    )

    val_raw = raw_data.get("validation", {}) or {}
    dev_frac = float(val_raw.get("development_fraction", 0.80))
    hold_frac = float(val_raw.get("holdout_fraction", 0.20))
    if abs((dev_frac + hold_frac) - 1.0) > 1e-6 or not (0.5 <= dev_frac <= 0.95):
        raise ValueError(f"Invalid development/holdout split fractions: {dev_frac}, {hold_frac}")

    validation = ValidationDesignConfig(
        random_seed=int(val_raw.get("random_seed", 42)),
        development_fraction=dev_frac,
        holdout_fraction=hold_frac,
        outer_cv_folds=int(val_raw.get("outer_cv_folds", 5)),
        repeated_cv_repeats=int(val_raw.get("repeated_cv_repeats", 5)),
        nested_inner_cv_folds=int(val_raw.get("nested_inner_cv_folds", 3)),
        calibration_strategy=str(val_raw.get("calibration_strategy", "cross_fitted_development_oof")),
    )

    prep_raw = raw_data.get("preprocessing", {}) or {}
    preprocessing = PreprocessingPolicyConfig(
        numeric_imputation=str(prep_raw.get("numeric_imputation", "median")),
        add_missing_indicators=bool(prep_raw.get("add_missing_indicators", True)),
        missing_indicator_min_rate=float(prep_raw.get("missing_indicator_min_rate", 0.05)),
        missing_indicator_max_rate=float(prep_raw.get("missing_indicator_max_rate", 0.95)),
        nominal_missing_strategy=str(prep_raw.get("nominal_missing_strategy", "explicit_missing")),
        rare_category_min_count=int(prep_raw.get("rare_category_min_count", 5)),
        rare_category_min_freq=float(prep_raw.get("rare_category_min_freq", 0.01)),
        logistic_scaling=str(prep_raw.get("logistic_scaling", "standard")),
        tree_missing_strategy=str(prep_raw.get("tree_missing_strategy", "native_nan")),
    )

    data_dir = _resolve_path(overrides.get("data_dir") or raw_data["data_dir"], project_root)
    output_dir = _resolve_path(overrides.get("output_dir") or raw_data["output_dir"], project_root)
    wp01_raw = overrides.get("wp01_dir") or raw_data.get("wp01_dir") or str(output_dir)
    wp01_dir = _resolve_path(wp01_raw, project_root)

    provisional_tokens = tuple(
        str(tok).lower()
        for tok in raw_data.get("provisional_missing_tokens", MissingnessConfig().provisional_tokens)
    )

    return Phase04Config(
        project_title=str(raw_data.get("project_title", "Heart Failure Readmission Prediction")),
        phase=str(raw_data.get("phase", "Step 04 — Patient-Level Splitting and Leakage-Safe Preprocessing")),
        data_dir=data_dir,
        output_dir=output_dir,
        wp01_dir=wp01_dir,
        config_path=cfg_path,
        config_sha256=compute_file_sha256(cfg_path),
        patient_id_column=str(raw_data.get("patient_id_column", "inpatient.number")),
        target_column=str(raw_data.get("target_column", "re.admission.within.28.days")),
        positive_tokens=tuple(str(x).lower() for x in raw_data.get("positive_tokens", ("1", "1.0"))),
        negative_tokens=tuple(str(x).lower() for x in raw_data.get("negative_tokens", ("0", "0.0"))),
        provisional_missing_tokens=provisional_tokens,
        governance=governance,
        validation=validation,
        preprocessing=preprocessing,
    )
