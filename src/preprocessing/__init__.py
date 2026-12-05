"""Phase 04 Patient-Level Splitting and Leakage-Safe Preprocessing Package."""

from __future__ import annotations

__version__ = "0.4.0"

from preprocessing.approval_gate import (
    ApprovalGateError,
    load_verified_frozen_cohort,
    verify_scientific_approval_and_freeze,
)
from preprocessing.config import Phase04Config, load_phase_04_config
from preprocessing.pipeline import run_phase_04_pipeline
from preprocessing.pipeline_factory import build_model_pipeline, build_preprocessor
from preprocessing.splitting import (
    HoldoutAccessViolationError,
    load_development_dataset,
    load_sealed_holdout_dataset,
)
from preprocessing.transformers import (
    ClinicalColumnPreprocessor,
    ClinicalSchemaGuardTransformer,
    MixedClinicalNaiveBayes,
)

__all__ = [
    "__version__",
    "ApprovalGateError",
    "ClinicalColumnPreprocessor",
    "ClinicalSchemaGuardTransformer",
    "HoldoutAccessViolationError",
    "MixedClinicalNaiveBayes",
    "Phase04Config",
    "build_model_pipeline",
    "build_preprocessor",
    "load_development_dataset",
    "load_phase_04_config",
    "load_sealed_holdout_dataset",
    "load_verified_frozen_cohort",
    "run_phase_04_pipeline",
    "verify_scientific_approval_and_freeze",
]
