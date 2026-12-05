"""Shared pytest fixtures for Phase 02 dataset inspection tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataset_inspection.config import (
    DEFAULT_CLINICAL_REFERENCE_RANGES,
    ExpectedDocumentationConfig,
    FigureConfig,
    GovernanceConfig,
    InspectionConfig,
    MissingnessConfig,
    OutcomeConfig,
    QualityConfig,
)
from dataset_inspection.governance import RestrictedSafeLogger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_ROOT = PROJECT_ROOT / "tests" / "fixtures"


@pytest.fixture
def fixtures_root() -> Path:
    """Return root directory containing synthetic and edge-case test fixtures."""
    return FIXTURES_ROOT


@pytest.fixture
def make_test_config(tmp_path: Path):
    """Factory creating isolated InspectionConfig instances pointing to tmp outputs."""

    def _factory(
        data_dir: Path,
        *,
        data_mode: str = "synthetic",
        quiet_console: bool = False,
        generate_figures: bool = False,
    ) -> InspectionConfig:
        return InspectionConfig(
            project_title="Heart Failure Readmission Prediction",
            phase="Step 02 — Dataset Inspection and Validation (Test)",
            data_dir=data_dir,
            reports_dir=tmp_path / "reports",
            results_dir=tmp_path / "results",
            config_path=PROJECT_ROOT / "configs" / "phase_02_synthetic.yaml",
            config_sha256="test_sha256",
            governance=GovernanceConfig(
                data_mode=data_mode,
                quiet_console=quiet_console,
                allow_raw_value_logging=False,
                require_input_immutability_check=True,
                warn_if_inside_workspace=False,
            ),
            expected_documentation=ExpectedDocumentationConfig(),
            missingness=MissingnessConfig(),
            quality=QualityConfig(clinical_reference_ranges=dict(DEFAULT_CLINICAL_REFERENCE_RANGES)),
            outcomes=OutcomeConfig(),
            figures=FigureConfig(dpi=300, formats=("png", "svg"), generate_figures=generate_figures),
        )

    return _factory


@pytest.fixture
def silent_logger() -> RestrictedSafeLogger:
    """Return a non-printing logger for unit-level module tests."""
    return RestrictedSafeLogger(data_mode="synthetic", quiet_console=True)
