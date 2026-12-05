"""Phase 05 Development-Only Exploratory and Statistical Analysis Package."""

from __future__ import annotations

__version__ = "0.5.0"

from exploratory_analysis.config import Phase05Config, load_phase_05_config
from exploratory_analysis.pipeline import run_phase_05_pipeline

__all__ = [
    "__version__",
    "Phase05Config",
    "load_phase_05_config",
    "run_phase_05_pipeline",
]
