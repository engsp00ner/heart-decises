"""Leakage-safe sklearn-compatible clinical preprocessing transformers and MixedClinicalNaiveBayes."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin

from cohort_definition.leakage_firewall import LeakageFirewallError, is_hard_prohibited_column
from dataset_inspection.config import MissingnessConfig
from preprocessing.feature_types import FeatureTypeRecord

DEFAULT_PROVISIONAL_TOKENS = MissingnessConfig().provisional_tokens
_NUMERIC_TYPES = {"continuous_numeric", "integer_count", "derived_clinical_score"}
_CAT_TYPES = {"binary_categorical", "nominal_categorical", "ordinal_categorical", "other_documented"}


def _clean_cell_to_str(val: Any, prov_tokens: set[str]) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip()
    if s == "" or s.lower() in prov_tokens:
        return None
    return s


def _to_finite_float(val: Any, prov_tokens: set[str]) -> float:
    s = _clean_cell_to_str(val, prov_tokens)
    if s is None:
        return np.nan
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return v if np.isfinite(v) else np.nan


def _parse_age_interval_rank(token: str) -> float:
    m = re.search(r"(\d+)", token)
    return float(m.group(1)) if m else np.nan


class ClinicalSchemaGuardTransformer(BaseEstimator, TransformerMixin):
    """Enforce approved feature allowlist, reject prohibited columns, and sanitize raw missing/infinite tokens."""

    def __init__(
        self,
        feature_names: tuple[str, ...] | list[str],
        numeric_features: tuple[str, ...] | list[str] = (),
        provisional_tokens: tuple[str, ...] = DEFAULT_PROVISIONAL_TOKENS,
    ) -> None:
        self.feature_names = feature_names
        self.numeric_features = numeric_features
        self.provisional_tokens = provisional_tokens

    def _validate_dataframe(self, X: Any) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=list(self.feature_names))
        prohibited = [c for c in X.columns if is_hard_prohibited_column(str(c))]
        if prohibited:
            raise LeakageFirewallError(
                f"LEAKAGE FIREWALL BLOCKED prohibited columns in predictor input: {prohibited}"
            )
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            raise ValueError(f"Expected approved predictors missing from input: {missing}")
        return X[list(self.feature_names)].copy()

    def fit(self, X: Any, y: Any = None) -> "ClinicalSchemaGuardTransformer":
        self._validate_dataframe(X)
        self.feature_names_in_ = np.asarray(list(self.feature_names), dtype=object)
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        df = self._validate_dataframe(X)
        prov = set(self.provisional_tokens)
        num_set = set(self.numeric_features)
        out = {}
        for col in self.feature_names:
            if col in num_set:
                out[col] = pd.Series(
                    [_to_finite_float(v, prov) for v in df[col].tolist()],
                    index=df.index,
                    dtype="float64",
                )
            else:
                out[col] = pd.Series(
                    [_clean_cell_to_str(v, prov) for v in df[col].tolist()],
                    index=df.index,
                    dtype=object,
                )
        return pd.DataFrame(out, index=df.index)


class ClinicalColumnPreprocessor(BaseEstimator, TransformerMixin):
    """Training-fold-only clinical preprocessor with original-feature provenance mapping."""

    def __init__(
        self,
        feature_type_records: tuple[FeatureTypeRecord, ...] | list[FeatureTypeRecord],
        mode: str = "logistic_regression",
        missing_strategy: str = "harmonized_median",
        scaling_strategy: str = "standard",
        nominal_missing_strategy: str = "explicit_missing",
        add_missing_indicators: bool = True,
        missing_indicator_min_rate: float = 0.05,
        missing_indicator_max_rate: float = 0.95,
        rare_category_min_count: int = 5,
        rare_category_min_freq: float = 0.01,
        drop_constant_in_train: bool = True,
        return_dataframe: bool = False,
        provisional_tokens: tuple[str, ...] = DEFAULT_PROVISIONAL_TOKENS,
    ) -> None:
        self.feature_type_records = feature_type_records
        self.mode = mode
        self.missing_strategy = missing_strategy
        self.scaling_strategy = scaling_strategy
        self.nominal_missing_strategy = nominal_missing_strategy
        self.add_missing_indicators = add_missing_indicators
        self.missing_indicator_min_rate = missing_indicator_min_rate
        self.missing_indicator_max_rate = missing_indicator_max_rate
        self.rare_category_min_count = rare_category_min_count
        self.rare_category_min_freq = rare_category_min_freq
        self.drop_constant_in_train = drop_constant_in_train
        self.return_dataframe = return_dataframe
        self.provisional_tokens = provisional_tokens

    def _sanitize_input(self, X: Any) -> pd.DataFrame:
        feature_names = [r.feature_name for r in self.feature_type_records]
        numeric_names = [r.feature_name for r in self.feature_type_records if r.clinical_data_type in _NUMERIC_TYPES]
        guard = ClinicalSchemaGuardTransformer(
            feature_names=feature_names,
            numeric_features=numeric_names,
            provisional_tokens=self.provisional_tokens,
        )
        return guard.fit_transform(X)

    def _map_binary_series(self, s: pd.Series, fallback_tokens: tuple[str, ...] | None = None) -> pd.Series:
        out: list[float] = []
        pos_toks = {"1", "1.0", "yes", "true", "male", "m"}
        neg_toks = {"0", "0.0", "no", "false", "female", "f"}
        extra_map: dict[str, float] = {}
        if fallback_tokens is not None and len(fallback_tokens) == 2:
            extra_map = {fallback_tokens[0]: 0.0, fallback_tokens[1]: 1.0}
        for raw in s.tolist():
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                out.append(np.nan)
                continue
            low = str(raw).strip().lower()
            if low in pos_toks:
                out.append(1.0)
            elif low in neg_toks:
                out.append(0.0)
            elif low in extra_map:
                out.append(extra_map[low])
            else:
                out.append(np.nan)
        return pd.Series(out, index=s.index, dtype="float64")

    def _map_ordinal_series(self, s: pd.Series, order_map: dict[str, float], is_age_cat: bool) -> pd.Series:
        out: list[float] = []
        for raw in s.tolist():
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                out.append(np.nan)
                continue
            tok = str(raw).strip()
            key = tok.lower()
            if key in order_map:
                out.append(order_map[key])
            elif is_age_cat:
                out.append(_parse_age_interval_rank(tok))
            else:
                try:
                    v = float(tok)
                    out.append(v if np.isfinite(v) else np.nan)
                except ValueError:
                    out.append(np.nan)
        return pd.Series(out, index=s.index, dtype="float64")

    def fit(self, X: Any, y: Any = None) -> "ClinicalColumnPreprocessor":
        df = self._sanitize_input(X)
        n_rows = len(df)

        self.dropped_all_missing_columns_: list[str] = []
        self.dropped_constant_columns_: list[str] = []
        self.numeric_params_: dict[str, dict[str, Any]] = {}
        self.binary_params_: dict[str, dict[str, Any]] = {}
        self.ordinal_params_: dict[str, dict[str, Any]] = {}
        self.nominal_params_: dict[str, dict[str, Any]] = {}
        self.active_records_: list[FeatureTypeRecord] = []
        self.output_feature_names_: list[str] = []
        self.original_feature_mapping_: dict[str, str] = {}
        self.output_types_: list[str] = []

        use_indicators = (
            self.add_missing_indicators
            and self.mode != "naive_bayes_mixed"
            and self.missing_strategy != "native_nan"
        )

        for rec in self.feature_type_records:
            col = rec.feature_name
            ctype = rec.clinical_data_type
            series = df[col]
            miss_mask = series.isna()
            miss_rate = float(miss_mask.mean()) if n_rows > 0 else 1.0

            if bool(miss_mask.all()):
                self.dropped_all_missing_columns_.append(col)
                continue

            add_ind = (
                use_indicators
                and (self.missing_indicator_min_rate <= miss_rate <= self.missing_indicator_max_rate)
            )

            if ctype in _NUMERIC_TYPES:
                vals = series.to_numpy(dtype="float64")
                median_val = float(np.nanmedian(vals))
                if not np.isfinite(median_val):
                    self.dropped_all_missing_columns_.append(col)
                    continue
                filled = np.where(np.isnan(vals), median_val, vals)
                n_uniq_obs = int(pd.Series(vals).dropna().nunique())
                if self.drop_constant_in_train and n_uniq_obs <= 1 and not add_ind:
                    self.dropped_constant_columns_.append(col)
                    continue

                if self.scaling_strategy == "standard" and self.mode in {"logistic_regression", "naive_bayes_mixed"}:
                    center = float(np.mean(filled))
                    scale = float(np.std(filled, ddof=0))
                    scale = scale if scale > 1e-12 else 1.0
                elif self.scaling_strategy == "robust" and self.mode in {"logistic_regression", "naive_bayes_mixed"}:
                    center = float(np.median(filled))
                    q75, q25 = np.percentile(filled, [75, 25])
                    scale = float(q75 - q25)
                    scale = scale if scale > 1e-12 else 1.0
                else:
                    center = 0.0
                    scale = 1.0

                self.numeric_params_[col] = {
                    "median": median_val,
                    "center": center,
                    "scale": scale,
                    "add_indicator": add_ind,
                }
                self.active_records_.append(rec)
                self.output_feature_names_.append(col)
                self.original_feature_mapping_[col] = col
                self.output_types_.append("continuous")
                if add_ind:
                    ind_name = f"{col}__ismissing"
                    self.output_feature_names_.append(ind_name)
                    self.original_feature_mapping_[ind_name] = col
                    self.output_types_.append("indicator")

            elif ctype == "binary_categorical":
                non_miss_lower = sorted({str(v).strip().lower() for v in series.dropna().tolist()})
                fallback = tuple(non_miss_lower) if len(non_miss_lower) == 2 else None
                mapped = self._map_binary_series(series, fallback)
                obs = mapped.dropna()
                if len(obs) == 0:
                    self.dropped_all_missing_columns_.append(col)
                    continue
                if self.drop_constant_in_train and obs.nunique() <= 1 and not add_ind:
                    self.dropped_constant_columns_.append(col)
                    continue
                mode_val = float(obs.mode().iloc[0])

                if self.mode == "naive_bayes_mixed":
                    vocab = ["0", "1", "__MISSING__", "__UNKNOWN__"]
                    self.binary_params_[col] = {
                        "fallback_tokens": fallback,
                        "mode_val": mode_val,
                        "add_indicator": False,
                        "nb_vocab": vocab,
                    }
                    self.active_records_.append(rec)
                    self.output_feature_names_.append(col)
                    self.original_feature_mapping_[col] = col
                    self.output_types_.append("categorical")
                else:
                    self.binary_params_[col] = {
                        "fallback_tokens": fallback,
                        "mode_val": mode_val,
                        "add_indicator": add_ind,
                        "nb_vocab": None,
                    }
                    self.active_records_.append(rec)
                    self.output_feature_names_.append(col)
                    self.original_feature_mapping_[col] = col
                    self.output_types_.append("binary")
                    if add_ind:
                        ind_name = f"{col}__ismissing"
                        self.output_feature_names_.append(ind_name)
                        self.original_feature_mapping_[ind_name] = col
                        self.output_types_.append("indicator")

            elif ctype == "ordinal_categorical":
                is_age_cat = rec.normalized_name == "agecat"
                order_tokens = list(rec.ordinal_order)
                if not order_tokens:
                    obs_strs = sorted({str(v).strip() for v in series.dropna().tolist()})
                    order_tokens = obs_strs
                order_map = {tok.lower(): float(idx) for idx, tok in enumerate(order_tokens)}
                mapped = self._map_ordinal_series(series, order_map, is_age_cat)
                obs = mapped.dropna()
                if len(obs) == 0:
                    self.dropped_all_missing_columns_.append(col)
                    continue
                if self.drop_constant_in_train and obs.nunique() <= 1 and not add_ind:
                    self.dropped_constant_columns_.append(col)
                    continue
                med_rank = float(np.median(obs.to_numpy(dtype="float64")))

                if self.mode == "naive_bayes_mixed":
                    nb_cats = [tok for tok in order_tokens] + ["__MISSING__", "__UNKNOWN__"]
                    self.ordinal_params_[col] = {
                        "order_map": order_map,
                        "is_age_cat": is_age_cat,
                        "median_rank": med_rank,
                        "center": 0.0,
                        "scale": 1.0,
                        "add_indicator": False,
                        "nb_categories": nb_cats,
                    }
                    self.active_records_.append(rec)
                    self.output_feature_names_.append(col)
                    self.original_feature_mapping_[col] = col
                    self.output_types_.append("categorical")
                else:
                    filled = mapped.fillna(med_rank).to_numpy(dtype="float64")
                    if self.mode == "logistic_regression" and self.scaling_strategy == "standard":
                        center = float(np.mean(filled))
                        scale = float(np.std(filled, ddof=0))
                        scale = scale if scale > 1e-12 else 1.0
                    else:
                        center = 0.0
                        scale = 1.0
                    self.ordinal_params_[col] = {
                        "order_map": order_map,
                        "is_age_cat": is_age_cat,
                        "median_rank": med_rank,
                        "center": center,
                        "scale": scale,
                        "add_indicator": add_ind,
                        "nb_categories": None,
                    }
                    self.active_records_.append(rec)
                    self.output_feature_names_.append(col)
                    self.original_feature_mapping_[col] = col
                    self.output_types_.append("ordinal")
                    if add_ind:
                        ind_name = f"{col}__ismissing"
                        self.output_feature_names_.append(ind_name)
                        self.original_feature_mapping_[ind_name] = col
                        self.output_types_.append("indicator")

            else:
                # nominal_categorical / other_documented
                non_miss = series.dropna().astype(str)
                if len(non_miss) == 0:
                    self.dropped_all_missing_columns_.append(col)
                    continue
                mode_cat = str(non_miss.mode().iloc[0])
                if self.nominal_missing_strategy == "most_frequent":
                    prep = series.fillna(mode_cat).astype(str)
                else:
                    prep = series.fillna("__MISSING__").astype(str)

                counts = prep.value_counts()
                # Apply training-only rare category grouping when >2 categories exist
                rare_set: set[str] = set()
                if len(counts) > 2:
                    min_cnt = max(2, int(self.rare_category_min_count))
                    min_freq_cnt = max(1, int(np.ceil(self.rare_category_min_freq * n_rows)))
                    thresh = min(min_cnt, min_freq_cnt)
                    for cat_val, cnt in counts.items():
                        if cat_val != "__MISSING__" and int(cnt) < thresh:
                            rare_set.add(str(cat_val))

                grouped = prep.apply(lambda v: "__RARE__" if v in rare_set else v)
                cats = sorted(grouped.unique().tolist())
                if self.drop_constant_in_train and len(cats) <= 1 and not add_ind:
                    self.dropped_constant_columns_.append(col)
                    continue

                if self.mode == "naive_bayes_mixed":
                    nb_cats = cats + (["__MISSING__"] if "__MISSING__" not in cats else []) + ["__UNKNOWN__"]
                    nb_cats = list(dict.fromkeys(nb_cats))
                    self.nominal_params_[col] = {
                        "mode_cat": mode_cat,
                        "rare_set": rare_set,
                        "categories": nb_cats,
                    }
                    self.active_records_.append(rec)
                    self.output_feature_names_.append(col)
                    self.original_feature_mapping_[col] = col
                    self.output_types_.append("categorical")
                else:
                    self.nominal_params_[col] = {
                        "mode_cat": mode_cat,
                        "rare_set": rare_set,
                        "categories": cats,
                    }
                    self.active_records_.append(rec)
                    for cat_val in cats:
                        oh_name = f"{col}__{cat_val}"
                        self.output_feature_names_.append(oh_name)
                        self.original_feature_mapping_[oh_name] = col
                        self.output_types_.append("onehot")

        return self

    def transform(self, X: Any) -> np.ndarray | pd.DataFrame:
        df = self._sanitize_input(X)
        cols_data: dict[str, np.ndarray] = {}

        for rec in self.active_records_:
            col = rec.feature_name
            ctype = rec.clinical_data_type
            series = df[col]
            miss_mask = series.isna().to_numpy(dtype=bool)

            if ctype in _NUMERIC_TYPES:
                p = self.numeric_params_[col]
                vals = series.to_numpy(dtype="float64")
                if self.missing_strategy == "native_nan" and self.mode in {"xgboost", "lightgbm"}:
                    arr = vals
                else:
                    filled = np.where(np.isnan(vals), p["median"], vals)
                    arr = (filled - p["center"]) / p["scale"]
                cols_data[col] = arr
                if p["add_indicator"]:
                    cols_data[f"{col}__ismissing"] = miss_mask.astype("float64")

            elif ctype == "binary_categorical":
                p = self.binary_params_[col]
                mapped = self._map_binary_series(series, p["fallback_tokens"])
                if self.mode == "naive_bayes_mixed":
                    vocab = {tok: float(i) for i, tok in enumerate(p["nb_vocab"])}
                    codes: list[float] = []
                    for raw, mv in zip(series.tolist(), mapped.tolist()):
                        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                            codes.append(vocab["__MISSING__"])
                        elif mv == 0.0:
                            codes.append(vocab["0"])
                        elif mv == 1.0:
                            codes.append(vocab["1"])
                        else:
                            codes.append(vocab["__UNKNOWN__"])
                    cols_data[col] = np.asarray(codes, dtype="float64")
                else:
                    if self.missing_strategy == "native_nan" and self.mode in {"xgboost", "lightgbm"}:
                        cols_data[col] = mapped.to_numpy(dtype="float64")
                    else:
                        cols_data[col] = mapped.fillna(p["mode_val"]).to_numpy(dtype="float64")
                    if p["add_indicator"]:
                        cols_data[f"{col}__ismissing"] = miss_mask.astype("float64")

            elif ctype == "ordinal_categorical":
                p = self.ordinal_params_[col]
                mapped = self._map_ordinal_series(series, p["order_map"], p["is_age_cat"])
                if self.mode == "naive_bayes_mixed":
                    cats = p["nb_categories"]
                    cat_idx = {c.lower(): float(i) for i, c in enumerate(cats)}
                    miss_i = float(cats.index("__MISSING__"))
                    unk_i = float(cats.index("__UNKNOWN__"))
                    codes = []
                    for raw in series.tolist():
                        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                            codes.append(miss_i)
                        else:
                            k = str(raw).strip().lower()
                            codes.append(cat_idx.get(k, unk_i))
                    cols_data[col] = np.asarray(codes, dtype="float64")
                else:
                    if self.missing_strategy == "native_nan" and self.mode in {"xgboost", "lightgbm"}:
                        cols_data[col] = mapped.to_numpy(dtype="float64")
                    else:
                        filled = mapped.fillna(p["median_rank"]).to_numpy(dtype="float64")
                        cols_data[col] = (filled - p["center"]) / p["scale"]
                    if p["add_indicator"]:
                        cols_data[f"{col}__ismissing"] = miss_mask.astype("float64")

            else:
                p = self.nominal_params_[col]
                cats = p["categories"]
                if self.nominal_missing_strategy == "most_frequent":
                    prep = series.fillna(p["mode_cat"]).astype(str)
                else:
                    prep = series.fillna("__MISSING__").astype(str)
                rare_set = p["rare_set"]
                cat_set = set(cats)

                if self.mode == "naive_bayes_mixed":
                    cat_idx = {c: float(i) for i, c in enumerate(cats)}
                    unk_i = float(cats.index("__UNKNOWN__"))
                    codes = []
                    for val in prep.tolist():
                        mapped_val = "__RARE__" if val in rare_set else val
                        codes.append(cat_idx.get(mapped_val, unk_i))
                    cols_data[col] = np.asarray(codes, dtype="float64")
                else:
                    mapped_vals = [
                        ("__RARE__" if v in rare_set else v)
                        for v in prep.tolist()
                    ]
                    if rare_set:
                        mapped_vals = [
                            (v if v in cat_set else ("__RARE__" if "__RARE__" in cat_set else "__UNSEEN__"))
                            for v in mapped_vals
                        ]
                    for cat_val in cats:
                        cols_data[f"{col}__{cat_val}"] = np.asarray(
                            [1.0 if mv == cat_val else 0.0 for mv in mapped_vals],
                            dtype="float64",
                        )

        out_df = pd.DataFrame(cols_data, columns=self.output_feature_names_, index=df.index)
        if self.return_dataframe:
            return out_df
        return out_df.to_numpy(dtype="float64")

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_feature_names_, dtype=object)

    def get_original_feature_mapping(self) -> dict[str, str]:
        return dict(self.original_feature_mapping_)

    def get_mixed_nb_metadata(self) -> dict[str, Any]:
        """Return continuous indices, categorical indices, and categorical cardinalities for MixedClinicalNaiveBayes."""
        cont_idx = [i for i, t in enumerate(self.output_types_) if t == "continuous"]
        cat_idx = [i for i, t in enumerate(self.output_types_) if t == "categorical"]
        cards: list[int] = []
        for i in cat_idx:
            name = self.output_feature_names_[i]
            if name in self.binary_params_:
                cards.append(len(self.binary_params_[name]["nb_vocab"]))
            elif name in self.ordinal_params_:
                cards.append(len(self.ordinal_params_[name]["nb_categories"]))
            elif name in self.nominal_params_:
                cards.append(len(self.nominal_params_[name]["categories"]))
            else:
                cards.append(4)
        return {
            "continuous_indices": cont_idx,
            "categorical_indices": cat_idx,
            "categorical_cardinalities": cards,
            "continuous_columns": [self.output_feature_names_[i] for i in cont_idx],
            "categorical_columns": [self.output_feature_names_[i] for i in cat_idx],
        }


class MixedClinicalNaiveBayes(BaseEstimator, ClassifierMixin):
    """Numerically stable mixed Gaussian + smoothed Categorical Naive Bayes classifier."""

    def __init__(
        self,
        continuous_indices: tuple[int, ...] | list[int] = (),
        categorical_indices: tuple[int, ...] | list[int] = (),
        categorical_cardinalities: tuple[int, ...] | list[int] = (),
        continuous_columns: tuple[str, ...] | list[str] = (),
        categorical_columns: tuple[str, ...] | list[str] = (),
        feature_type_records: tuple[FeatureTypeRecord, ...] | list[FeatureTypeRecord] = (),
        var_smoothing: float = 1e-6,
        alpha: float = 1.0,
        priors: str | tuple[float, ...] | None = None,
    ) -> None:
        self.continuous_indices = continuous_indices
        self.categorical_indices = categorical_indices
        self.categorical_cardinalities = categorical_cardinalities
        self.continuous_columns = continuous_columns
        self.categorical_columns = categorical_columns
        self.feature_type_records = feature_type_records
        self.var_smoothing = var_smoothing
        self.alpha = alpha
        self.priors = priors

    def _resolve_columns(self, X: Any) -> tuple[np.ndarray, list[int], list[int], list[int]]:
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            cont_set = set(self.continuous_columns)
            cat_set = set(self.categorical_columns)
            if not cont_set and not cat_set and self.feature_type_records:
                cont_set = {
                    r.feature_name for r in self.feature_type_records if r.clinical_data_type in _NUMERIC_TYPES
                }
                cat_set = {
                    r.feature_name for r in self.feature_type_records if r.clinical_data_type in _CAT_TYPES
                }
            if cont_set or cat_set:
                cont_idx = [i for i, c in enumerate(cols) if c in cont_set]
                cat_idx = [i for i, c in enumerate(cols) if c in cat_set]
            else:
                cont_idx = [i for i in self.continuous_indices if i < len(cols)]
                cat_idx = [i for i in self.categorical_indices if i < len(cols)]
            arr = X.to_numpy(dtype="float64")
        else:
            arr = np.asarray(X, dtype="float64")
            cont_idx = list(self.continuous_indices)
            cat_idx = list(self.categorical_indices)

        cards = list(self.categorical_cardinalities)
        if len(cards) != len(cat_idx):
            cards = [int(max(4, np.nanmax(arr[:, j]) + 2)) for j in cat_idx] if len(arr) > 0 else [4] * len(cat_idx)
        return arr, cont_idx, cat_idx, cards

    def fit(self, X: Any, y: Any, sample_weight: np.ndarray | None = None) -> "MixedClinicalNaiveBayes":
        arr, cont_idx, cat_idx, cards = self._resolve_columns(X)
        y_arr = np.asarray(y, dtype=int)
        if len(arr) != len(y_arr):
            raise ValueError("X and y must have identical sample counts.")

        sw = np.ones(len(y_arr), dtype="float64") if sample_weight is None else np.asarray(sample_weight, dtype="float64")
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)
        self.n_features_in_ = arr.shape[1]
        self.cont_idx_ = cont_idx
        self.cat_idx_ = cat_idx
        self.cat_cards_ = cards

        # Class priors
        class_weights = np.array([sw[y_arr == c].sum() for c in self.classes_], dtype="float64")
        if self.priors == "balanced":
            priors = np.full(n_classes, 1.0 / n_classes, dtype="float64")
        elif self.priors is not None and not isinstance(self.priors, str):
            p = np.asarray(self.priors, dtype="float64")
            priors = p / p.sum()
        else:
            priors = class_weights / max(1e-12, class_weights.sum())
        self.class_log_prior_ = np.log(np.clip(priors, 1e-12, 1.0))

        # Gaussian parameters for continuous features
        self.theta_ = np.zeros((n_classes, len(cont_idx)), dtype="float64")
        self.var_ = np.ones((n_classes, len(cont_idx)), dtype="float64")
        if cont_idx:
            sub_cont = arr[:, cont_idx]
            global_var = np.nanvar(sub_cont, axis=0)
            eps = float(self.var_smoothing) * np.maximum(np.where(np.isfinite(global_var), global_var, 1.0), 1e-9)
            for ci, c in enumerate(self.classes_):
                mask = y_arr == c
                wc = sw[mask]
                xc = sub_cont[mask]
                w_sum = max(1e-12, float(wc.sum()))
                mu = np.sum(xc * wc[:, None], axis=0) / w_sum
                var = np.sum(((xc - mu) ** 2) * wc[:, None], axis=0) / w_sum
                self.theta_[ci] = mu
                self.var_[ci] = np.maximum(var + eps, 1e-9)

        # Categorical smoothed log-probabilities for categorical features
        self.cat_log_probs_: list[np.ndarray] = []
        for pos, j in enumerate(cat_idx):
            observed_max = int(np.nanmax(arr[:, j])) if len(arr) > 0 else 0
            k_j = max(cards[pos], observed_max + 2)
            log_p = np.zeros((n_classes, k_j), dtype="float64")
            col_vals = np.where(np.isnan(arr[:, j]), k_j - 1, arr[:, j].astype(int))
            for ci, c in enumerate(self.classes_):
                mask = y_arr == c
                wc = sw[mask]
                vc = col_vals[mask]
                counts = np.bincount(np.clip(vc, 0, k_j - 1), weights=wc, minlength=k_j).astype("float64")
                denom = float(counts.sum()) + float(self.alpha) * k_j
                probs = (counts + float(self.alpha)) / max(1e-12, denom)
                log_p[ci] = np.log(np.clip(probs, 1e-12, 1.0))
            self.cat_log_probs_.append(log_p)

        return self

    def _joint_log_likelihood(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            arr = X.to_numpy(dtype="float64")
        else:
            arr = np.asarray(X, dtype="float64")

        n_samples = arr.shape[0]
        n_classes = len(self.classes_)
        jll = np.tile(self.class_log_prior_, (n_samples, 1))

        if self.cont_idx_:
            sub_cont = arr[:, self.cont_idx_]
            for ci in range(n_classes):
                mu = self.theta_[ci]
                var = self.var_[ci]
                ll = -0.5 * (np.log(2.0 * np.pi * var) + ((sub_cont - mu) ** 2) / var)
                jll[:, ci] += np.sum(np.where(np.isfinite(ll), ll, 0.0), axis=1)

        for pos, j in enumerate(self.cat_idx_):
            log_p = self.cat_log_probs_[pos]
            k_j = log_p.shape[1]
            codes = np.where(np.isnan(arr[:, j]), k_j - 1, arr[:, j].astype(int))
            codes = np.where((codes < 0) | (codes >= k_j), k_j - 1, codes)
            for ci in range(n_classes):
                jll[:, ci] += log_p[ci, codes]

        return jll

    def predict_proba(self, X: Any) -> np.ndarray:
        jll = self._joint_log_likelihood(X)
        norm = logsumexp(jll, axis=1, keepdims=True)
        probs = np.exp(jll - norm)
        probs = probs / np.sum(probs, axis=1, keepdims=True)
        return probs

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
