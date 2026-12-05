"""Configuration loading and validation for Phase 05 Exploratory and Statistical Analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from cohort_definition.config import Phase03GovernanceConfig
from dataset_inspection.config import VALID_DATA_MODES, MissingnessConfig, compute_file_sha256


@dataclass(frozen=True)
class Phase05Config:
    """Top-level configuration for Phase 05 Development-Only Exploratory & Statistical Analysis."""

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
    correlation_threshold: float = 0.70
    cramers_v_threshold: float = 0.50
    figures_dpi: int = 300
    figure_formats: tuple[str, ...] = ("png", "svg")
    generate_figures: bool = True
    governance: Phase03GovernanceConfig = field(default_factory=Phase03GovernanceConfig)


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


def load_phase_05_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> Phase05Config:
    """Load, validate, and normalize a Phase 05 YAML configuration file."""
    cfg_path = Path(config_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Phase 05 configuration file not found: {cfg_path}")

    raw_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_data, dict):
        raise ValueError("Phase 05 configuration root must be a YAML mapping.")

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

    fig_raw = raw_data.get("figures", {}) or {}
    generate_figures = (
        bool(overrides["generate_figures"])
        if overrides.get("generate_figures") is not None
        else bool(fig_raw.get("generate_figures", True))
    )

    data_dir = _resolve_path(overrides.get("data_dir") or raw_data["data_dir"], project_root)
    output_dir = _resolve_path(overrides.get("output_dir") or raw_data["output_dir"], project_root)
    wp01_raw = overrides.get("wp01_dir") or raw_data.get("wp01_dir") or str(output_dir)
    wp01_dir = _resolve_path(wp01_raw, project_root)

    provisional_tokens = tuple(
        str(tok).lower()
        for tok in raw_data.get("provisional_missing_tokens", MissingnessConfig().provisional_tokens)
    )

    return Phase05Config(
        project_title=str(raw_data.get("project_title", "Heart Failure Readmission Prediction")),
        phase=str(raw_data.get("phase", "Step 05 — Development-Only Exploratory and Statistical Analysis")),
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
        correlation_threshold=float(raw_data.get("correlation_threshold", 0.70)),
        cramers_v_threshold=float(raw_data.get("cramers_v_threshold", 0.50)),
        figures_dpi=max(300, int(fig_raw.get("dpi", 300))),
        figure_formats=tuple(str(f).lower() for f in fig_raw.get("formats", ["png", "svg"])),
        generate_figures=generate_figures,
        governance=governance,
    )
