"""Reusable model-specific preprocessing and pipeline factory (unfitted specifications for WP02)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from preprocessing.config import PreprocessingPolicyConfig, ValidationDesignConfig
from preprocessing.feature_types import FeatureTypeRecord
from preprocessing.transformers import ClinicalColumnPreprocessor, MixedClinicalNaiveBayes

SUPPORTED_MODELS = (
    "prevalence_baseline",
    "naive_bayes",
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
)


def build_preprocessor(
    model_family: str,
    feature_type_records: list[FeatureTypeRecord] | tuple[FeatureTypeRecord, ...],
    *,
    policy: PreprocessingPolicyConfig | None = None,
    missing_strategy: str | None = None,
    scaling_strategy: str | None = None,
) -> ClinicalColumnPreprocessor:
    """Create an unfitted, leakage-safe ClinicalColumnPreprocessor tailored to model_family."""
    pol = policy or PreprocessingPolicyConfig()
    recs = tuple(feature_type_records)

    if model_family == "naive_bayes":
        return ClinicalColumnPreprocessor(
            feature_type_records=recs,
            mode="naive_bayes_mixed",
            missing_strategy="harmonized_median",
            scaling_strategy="none",
            nominal_missing_strategy=pol.nominal_missing_strategy,
            add_missing_indicators=False,
            rare_category_min_count=pol.rare_category_min_count,
            rare_category_min_freq=pol.rare_category_min_freq,
            drop_constant_in_train=True,
            return_dataframe=True,
        )

    if model_family == "logistic_regression":
        return ClinicalColumnPreprocessor(
            feature_type_records=recs,
            mode="logistic_regression",
            missing_strategy=missing_strategy or "harmonized_median",
            scaling_strategy=scaling_strategy or pol.logistic_scaling,
            nominal_missing_strategy=pol.nominal_missing_strategy,
            add_missing_indicators=pol.add_missing_indicators,
            missing_indicator_min_rate=pol.missing_indicator_min_rate,
            missing_indicator_max_rate=pol.missing_indicator_max_rate,
            rare_category_min_count=pol.rare_category_min_count,
            rare_category_min_freq=pol.rare_category_min_freq,
            drop_constant_in_train=True,
            return_dataframe=False,
        )

    if model_family == "random_forest":
        return ClinicalColumnPreprocessor(
            feature_type_records=recs,
            mode="random_forest",
            missing_strategy="harmonized_median",
            scaling_strategy="none",
            nominal_missing_strategy=pol.nominal_missing_strategy,
            add_missing_indicators=pol.add_missing_indicators,
            missing_indicator_min_rate=pol.missing_indicator_min_rate,
            missing_indicator_max_rate=pol.missing_indicator_max_rate,
            rare_category_min_count=pol.rare_category_min_count,
            rare_category_min_freq=pol.rare_category_min_freq,
            drop_constant_in_train=True,
            return_dataframe=False,
        )

    if model_family in {"xgboost", "lightgbm"}:
        return ClinicalColumnPreprocessor(
            feature_type_records=recs,
            mode=model_family,
            missing_strategy=missing_strategy or pol.tree_missing_strategy,
            scaling_strategy="none",
            nominal_missing_strategy=pol.nominal_missing_strategy,
            add_missing_indicators=pol.add_missing_indicators,
            missing_indicator_min_rate=pol.missing_indicator_min_rate,
            missing_indicator_max_rate=pol.missing_indicator_max_rate,
            rare_category_min_count=pol.rare_category_min_count,
            rare_category_min_freq=pol.rare_category_min_freq,
            drop_constant_in_train=True,
            return_dataframe=False,
        )

    if model_family == "prevalence_baseline":
        return ClinicalColumnPreprocessor(
            feature_type_records=recs,
            mode="logistic_regression",
            missing_strategy="harmonized_median",
            scaling_strategy="none",
            add_missing_indicators=False,
            drop_constant_in_train=True,
            return_dataframe=False,
        )

    raise ValueError(f"Unsupported model_family: {model_family!r}. Supported: {SUPPORTED_MODELS}")


def build_model_pipeline(
    model_family: str,
    feature_type_records: list[FeatureTypeRecord] | tuple[FeatureTypeRecord, ...],
    *,
    imbalance_strategy: str = "unweighted",
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
    policy: PreprocessingPolicyConfig | None = None,
    missing_strategy: str | None = None,
    model_params: dict[str, Any] | None = None,
) -> Pipeline:
    """Assemble an unfitted deterministic sklearn Pipeline ready for WP02 training/CV/calibration."""
    if imbalance_strategy not in {"unweighted", "cost_sensitive"}:
        raise ValueError(f"Unsupported imbalance_strategy: {imbalance_strategy!r}")

    recs = tuple(feature_type_records)
    preprocessor = build_preprocessor(
        model_family,
        recs,
        policy=policy,
        missing_strategy=missing_strategy,
    )
    params = dict(model_params or {})

    if model_family == "prevalence_baseline":
        est = DummyClassifier(strategy="prior")
    elif model_family == "naive_bayes":
        priors = "balanced" if imbalance_strategy == "cost_sensitive" else None
        est = MixedClinicalNaiveBayes(
            feature_type_records=recs,
            var_smoothing=float(params.get("var_smoothing", 1e-6)),
            alpha=float(params.get("alpha", 1.0)),
            priors=params.get("priors", priors),
        )
    elif model_family == "logistic_regression":
        class_weight = "balanced" if imbalance_strategy == "cost_sensitive" else None
        est = LogisticRegression(
            C=float(params.get("C", 0.5)),
            l1_ratio=float(params.get("l1_ratio", 0.0)),
            solver=params.get("solver", "lbfgs"),
            class_weight=params.get("class_weight", class_weight),
            max_iter=int(params.get("max_iter", 2000)),
            random_state=random_state,
        )
    elif model_family == "random_forest":
        class_weight = "balanced_subsample" if imbalance_strategy == "cost_sensitive" else None
        est = RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 300)),
            max_depth=params.get("max_depth", 6),
            min_samples_leaf=int(params.get("min_samples_leaf", 5)),
            max_features=params.get("max_features", "sqrt"),
            class_weight=params.get("class_weight", class_weight),
            n_jobs=1,
            random_state=random_state,
        )
    elif model_family == "xgboost":
        from xgboost import XGBClassifier

        spw = float(scale_pos_weight) if imbalance_strategy == "cost_sensitive" else 1.0
        est = XGBClassifier(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=int(params.get("max_depth", 3)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            reg_lambda=float(params.get("reg_lambda", 5.0)),
            min_child_weight=float(params.get("min_child_weight", 3.0)),
            scale_pos_weight=float(params.get("scale_pos_weight", spw)),
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            n_jobs=1,
            random_state=random_state,
        )
    elif model_family == "lightgbm":
        from lightgbm import LGBMClassifier

        class_weight = "balanced" if imbalance_strategy == "cost_sensitive" else None
        est = LGBMClassifier(
            n_estimators=int(params.get("n_estimators", 200)),
            num_leaves=int(params.get("num_leaves", 15)),
            max_depth=int(params.get("max_depth", 4)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            min_child_samples=int(params.get("min_child_samples", 15)),
            reg_lambda=float(params.get("reg_lambda", 5.0)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            class_weight=params.get("class_weight", class_weight),
            n_jobs=1,
            random_state=random_state,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unsupported model_family: {model_family!r}")

    return Pipeline([("preprocessor", preprocessor), ("model", est)])


def export_preprocessing_specification(
    feature_type_records: list[FeatureTypeRecord],
    val_config: ValidationDesignConfig,
    preproc_config: PreprocessingPolicyConfig,
    phase04_dir: Path,
) -> Path:
    """Export unfitted model-specific preprocessing specifications and redundancy metadata."""
    model_specs = {
        "naive_bayes": {
            "implementation": "MixedClinicalNaiveBayes (Gaussian continuous + Lidstone-smoothed Categorical)",
            "rationale": "Avoids applying Gaussian likelihood blindly to binary, ordinal, and nominal clinical variables.",
            "numeric_handling": "Training-fold median imputation (unscaled Gaussian likelihood with var_smoothing=1e-6).",
            "categorical_handling": "Integer category codes including explicit __MISSING__ and __UNKNOWN__ states with Laplace alpha=1.0.",
            "imbalance_options": ["unweighted (empirical training priors)", "cost_sensitive (balanced [0.5, 0.5] priors)"],
        },
        "logistic_regression": {
            "implementation": "Regularized LogisticRegression (L2/L1)",
            "rationale": "Standard scaling + one-hot encoding + missingness indicators prevent scale domination and unregularized overfitting.",
            "numeric_handling": f"Training-fold median imputation + {preproc_config.logistic_scaling} scaling + missingness indicators (5%-95%).",
            "categorical_handling": f"Training-only rare grouping + one-hot encoding ({preproc_config.nominal_missing_strategy}); ordered ordinal rank scaled.",
            "imbalance_options": ["unweighted", "cost_sensitive (class_weight='balanced')"],
        },
        "random_forest": {
            "implementation": "RandomForestClassifier",
            "rationale": "Tree splits are scale-invariant; omit unnecessary numeric scaling while harmonizing missing imputation.",
            "numeric_handling": "Training-fold median imputation without scaling + missingness indicators.",
            "categorical_handling": "Ordinal rank (unscaled) + one-hot nominal encoding.",
            "imbalance_options": ["unweighted", "cost_sensitive (class_weight='balanced_subsample')"],
        },
        "xgboost": {
            "implementation": "XGBClassifier (CPU hist)",
            "rationale": "Supports both native NaN sparsity-aware splitting and harmonized median baseline for fair cross-model comparison.",
            "numeric_handling": f"Primary: {preproc_config.tree_missing_strategy}; harmonized comparison: harmonized_median.",
            "categorical_handling": "Ordinal rank + one-hot nominal encoding (unscaled).",
            "imbalance_options": ["unweighted", "cost_sensitive (training-fold scale_pos_weight)"],
        },
        "lightgbm": {
            "implementation": "LGBMClassifier (CPU)",
            "rationale": "Supports native NaN splitting and regularized shallow leaves suited for ~112 development positives.",
            "numeric_handling": f"Primary: {preproc_config.tree_missing_strategy}; harmonized comparison: harmonized_median.",
            "categorical_handling": "Ordinal rank + one-hot nominal encoding (unscaled).",
            "imbalance_options": ["unweighted", "cost_sensitive (class_weight='balanced')"],
        },
    }

    redundancy_groups: dict[str, list[str]] = {}
    for rec in feature_type_records:
        if rec.redundancy_group != "NONE":
            redundancy_groups.setdefault(rec.redundancy_group, []).append(rec.feature_name)

    spec = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fold_local_policy": "All imputation, scaling, missingness indicators, rare-category grouping, and feature selection are fitted strictly inside training folds. No globally preprocessed dataset is stored.",
        "calibration_policy": {
            "strategy": val_config.calibration_strategy,
            "rationale": "Preserves development sample size while guaranteeing out-of-fold probabilities exclude each evaluated observation from fitting, tuning, and feature selection.",
        },
        "class_imbalance_policy": {
            "prespecified_candidates": ["unweighted", "cost_sensitive"],
            "deferred_resampling_note": "Global SMOTE and mixed-type naive SMOTE are prohibited; any future training-only resampling must keep validation/holdout prevalence unchanged.",
        },
        "model_specific_preprocessing": model_specs,
        "feature_redundancy_groups": redundancy_groups,
        "features": [r.to_dict() for r in feature_type_records],
    }

    out_path = phase04_dir / "preprocessing_specification.json"
    out_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path
