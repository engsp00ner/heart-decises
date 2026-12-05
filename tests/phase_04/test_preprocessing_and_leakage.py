"""Tests for fold-local preprocessing, edge cases, feature mapping, MixedClinicalNaiveBayes, and all 5 model pipelines."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from cohort_definition.leakage_firewall import LeakageFirewallError
from dataset_inspection.config import MissingnessConfig
from preprocessing.feature_types import FeatureTypeRecord, build_feature_type_register
from preprocessing.pipeline_factory import build_model_pipeline, build_preprocessor
from preprocessing.transformers import MixedClinicalNaiveBayes


def _sample_feature_df(n: int = 80) -> tuple[pd.DataFrame, np.ndarray, list[FeatureTypeRecord]]:
    rng = np.random.default_rng(123)
    df = pd.DataFrame(
        {
            "age": [str(int(x)) for x in rng.integers(45, 92, size=n)],
            "ageCat": [rng.choice(["(59,69]", "(69,79]", "(79,89]"]) for _ in range(n)],
            "gender": ["Male" if i % 2 == 0 else "Female" for i in range(n)],
            "NYHA.cardiac.function.classification": [rng.choice(["II", "III", "IV"]) for _ in range(n)],
            "admission.ward": [
                "RareWard" if i == 0 else rng.choice(["Cardiology", "General Medicine"]) for i in range(n)
            ],
            "CCI.score": [str(int(x)) for x in rng.integers(1, 6, size=n)],
            "BNP": ["" if i % 5 == 0 else ("inf" if i == 1 else ("bad_str" if i == 2 else str(round(float(rng.uniform(100, 2000)), 1)))) for i in range(n)],
            "lactate": [""] * n,  # 100% missing
            "hypertension": ["1"] * n,  # constant
            "mystery.code": [str(int(x)) for x in rng.integers(1, 4, size=n)],
        }
    )
    y = np.array([1 if i % 5 == 0 else 0 for i in range(n)], dtype=int)
    recs = [
        FeatureTypeRecord("age", "age", "Demographics", True, True, "continuous_numeric", "", (), "NONE", "", "VERIFIED", n, 30),
        FeatureTypeRecord("ageCat", "agecat", "Demographics", True, True, "ordinal_categorical", "", ("(59,69]", "(69,79]", "(79,89]"), "NONE", "", "VERIFIED", n, 3),
        FeatureTypeRecord("gender", "gender", "Demographics", True, True, "binary_categorical", "", (), "NONE", "", "VERIFIED", n, 2),
        FeatureTypeRecord("NYHA.cardiac.function.classification", "nyha_cardiac_function_classification", "HF", True, True, "ordinal_categorical", "", ("I", "II", "III", "IV"), "NONE", "", "VERIFIED", n, 3),
        FeatureTypeRecord("admission.ward", "admission_ward", "Hospital", True, True, "nominal_categorical", "", (), "NONE", "", "VERIFIED", n, 3),
        FeatureTypeRecord("CCI.score", "cci_score", "Comorb", True, True, "derived_clinical_score", "", (), "NONE", "", "VERIFIED", n, 5),
        FeatureTypeRecord("BNP", "bnp", "Cardiac", False, True, "continuous_numeric", "", (), "NONE", "", "VERIFIED", n - 16, 40),
        FeatureTypeRecord("lactate", "lactate", "Blood gas", False, True, "continuous_numeric", "", (), "NONE", "", "ALL_MISSING", 0, 0),
        FeatureTypeRecord("hypertension", "hypertension", "Comorb", True, True, "binary_categorical", "", (), "NONE", "", "VERIFIED", n, 1),
        FeatureTypeRecord("mystery.code", "mystery_code", "Unresolved", False, True, "other_documented", "", (), "NONE", "", "UNCERTAIN_NUMERIC_CODE_REVIEW", n, 3),
    ]
    return df, y, recs


def test_adversarial_training_only_imputation_scaling_encoding(tmp_path: Path) -> None:
    df, _, recs = _sample_feature_df(80)
    tr_df = df.iloc[:60].reset_index(drop=True)
    va_clean = df.iloc[60:].reset_index(drop=True)
    va_adv = va_clean.copy()
    va_adv["age"] = "999999.0"
    va_adv["BNP"] = "8888888.0"
    va_adv["admission.ward"] = "__COMPLETELY_UNSEEN_WARD__"
    va_adv["NYHA.cardiac.function.classification"] = "UNSEEN_CLASS"

    pre1 = build_preprocessor("logistic_regression", recs)
    pre2 = build_preprocessor("logistic_regression", recs)
    pre1.fit(tr_df)
    pre2.fit(tr_df)
    _ = pre1.transform(va_clean)
    arr_adv = pre2.transform(va_adv)

    assert pre1.numeric_params_ == pre2.numeric_params_
    assert pre1.nominal_params_ == pre2.nominal_params_
    assert pre1.ordinal_params_ == pre2.ordinal_params_
    assert "lactate" in pre1.dropped_all_missing_columns_
    assert "hypertension" in pre1.dropped_constant_columns_
    assert np.all(np.isfinite(arr_adv))

    # Feature mapping tracks every dummy and missingness indicator back to original clinical feature
    mapping = pre1.get_original_feature_mapping()
    assert mapping["BNP__ismissing"] == "BNP"
    assert any(k.startswith("admission.ward__") and v == "admission.ward" for k, v in mapping.items())
    assert set(mapping.keys()) == set(pre1.get_feature_names_out().tolist())


def test_low_cardinality_numeric_code_not_inferred_continuous(tmp_path: Path) -> None:
    df, _, _ = _sample_feature_df(60)
    recs, _ = build_feature_type_register(
        df, ["age"], ["age", "mystery.code"], {}, MissingnessConfig().provisional_tokens, tmp_path
    )
    m_rec = next(r for r in recs if r.feature_name == "mystery.code")
    assert m_rec.clinical_data_type != "continuous_numeric"
    assert m_rec.encoding_flag == "UNCERTAIN_NUMERIC_CODE_REVIEW"


def test_prohibited_column_rejection() -> None:
    df, _, recs = _sample_feature_df(30)
    pre = build_preprocessor("random_forest", recs)
    for bad_col in ("inpatient.number", "re.admission.within.28.days", "dischargeDay", "DestinationDischarge"):
        bad_df = df.copy()
        bad_df[bad_col] = "1"
        with pytest.raises(LeakageFirewallError):
            pre.fit(bad_df)


def test_mixed_naive_bayes_and_all_five_model_pipelines(tmp_path: Path) -> None:
    df, y, recs = _sample_feature_df(90)
    tr_X, va_X = df.iloc[:70].reset_index(drop=True), df.iloc[70:].reset_index(drop=True)
    tr_y = y[:70]
    va_X.loc[0, "admission.ward"] = "__UNSEEN_NB_CAT__"

    for model_name in ("prevalence_baseline", "naive_bayes", "logistic_regression", "random_forest", "xgboost", "lightgbm"):
        pipe = build_model_pipeline(model_name, recs, imbalance_strategy="cost_sensitive", scale_pos_weight=4.0, random_state=42)
        pipe.fit(tr_X, tr_y)
        probs = pipe.predict_proba(va_X)
        assert probs.shape == (len(va_X), 2)
        assert np.all(np.isfinite(probs))
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

        # Round-trip serialization
        pkl_path = tmp_path / f"{model_name}.joblib"
        joblib.dump(pipe, pkl_path)
        loaded = joblib.load(pkl_path)
        assert np.allclose(probs, loaded.predict_proba(va_X), atol=1e-7)
