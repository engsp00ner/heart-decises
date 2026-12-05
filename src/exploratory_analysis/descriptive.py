"""Development-only descriptive statistics, class imbalance baseline, and outlier review."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import skew

from dataset_inspection.config import DEFAULT_CLINICAL_REFERENCE_RANGES
from dataset_inspection.outcomes import wilson_score_interval
from preprocessing.feature_types import FeatureTypeRecord

_NUMERIC_TYPES = {"continuous_numeric", "integer_count", "derived_clinical_score"}


def analyze_class_distribution(
    dev_y: np.ndarray,
    split_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Summarize class distribution, imbalance, and prevalence-only reference without touching holdout features."""
    n_dev = int(len(dev_y))
    pos_dev = int(np.sum(dev_y == 1))
    neg_dev = int(n_dev - pos_dev)
    prev_dev = float(pos_dev / n_dev) if n_dev > 0 else 0.0
    ci_dev = wilson_score_interval(pos_dev, n_dev, 0.95)

    ca_meta = split_manifest.get("cohort_A", {})
    full_sum = ca_meta.get("full_summary", {})
    hold_sum = ca_meta.get("holdout_summary", {})

    no_skill_acc = 1.0 - prev_dev
    no_skill_brier = prev_dev * (1.0 - prev_dev)

    return {
        "primary_cohort_total": full_sum.get("n_records"),
        "primary_cohort_positive": full_sum.get("positive_count"),
        "primary_cohort_negative": full_sum.get("negative_count"),
        "primary_cohort_prevalence": full_sum.get("positive_prevalence"),
        "development_total": n_dev,
        "development_positive": pos_dev,
        "development_negative": neg_dev,
        "development_prevalence": round(prev_dev, 6),
        "development_wilson_95_lower": round(ci_dev[0], 6) if ci_dev else None,
        "development_wilson_95_upper": round(ci_dev[1], 6) if ci_dev else None,
        "development_imbalance_ratio_neg_to_pos": round(neg_dev / pos_dev, 4) if pos_dev > 0 else None,
        "holdout_allocation_total": hold_sum.get("n_records"),
        "holdout_allocation_positive": hold_sum.get("positive_count"),
        "holdout_allocation_negative": hold_sum.get("negative_count"),
        "prevalence_only_reference": {
            "all_negative_accuracy": round(no_skill_acc, 6),
            "no_skill_average_precision": round(prev_dev, 6),
            "no_skill_auroc": 0.50,
            "no_skill_brier_score": round(no_skill_brier, 6),
        },
        "accuracy_inadequacy_explanation": (
            f"With development positive prevalence of {prev_dev * 100:.2f}%, a trivial all-negative classifier "
            f"achieves {no_skill_acc * 100:.2f}% accuracy while identifying 0% of readmissions (sensitivity = 0.0). "
            "Therefore Average Precision and AUROC are prioritized over accuracy."
        ),
    }


def _lookup_clinical_bounds(norm_name: str) -> tuple[float, float] | None:
    """Resolve clinical physiological bounds from DEFAULT_CLINICAL_REFERENCE_RANGES via aliases."""
    for entry in DEFAULT_CLINICAL_REFERENCE_RANGES.values():
        if norm_name in entry.get("aliases", []):
            return float(entry["min"]), float(entry["max"])
    return None


def compute_descriptive_statistics(
    dev_df: pd.DataFrame,
    feature_type_records: list[FeatureTypeRecord],
    provisional_tokens: tuple[str, ...],
) -> dict[str, Any]:
    """Compute clinically appropriate descriptive statistics and outlier review strictly on dev_df."""
    prov = set(provisional_tokens)
    n_total = len(dev_df)

    numeric_rows: list[dict[str, Any]] = []
    categorical_rows: list[dict[str, Any]] = []
    outlier_rows: list[dict[str, Any]] = []

    for rec in feature_type_records:
        col = rec.feature_name
        raw_vals = dev_df[col].tolist()
        clean_strs: list[str] = []
        for raw in raw_vals:
            s = ("" if raw is None else str(raw)).strip()
            if s != "" and s.lower() not in prov:
                clean_strs.append(s)
        n_non_miss = len(clean_strs)
        n_miss = n_total - n_non_miss
        pct_miss = round((n_miss / max(1, n_total)) * 100.0, 2)

        if rec.clinical_data_type in _NUMERIC_TYPES:
            valid_nums: list[float] = []
            parse_err = 0
            inf_err = 0
            for s in clean_strs:
                try:
                    v = float(s)
                    if np.isfinite(v):
                        valid_nums.append(v)
                    else:
                        inf_err += 1
                except ValueError:
                    parse_err += 1

            arr = np.asarray(valid_nums, dtype="float64")
            n_val = int(len(arr))
            if n_val > 0:
                mean_v = float(np.mean(arr))
                sd_v = float(np.std(arr, ddof=1)) if n_val > 1 else 0.0
                q25, med_v, q75 = [float(x) for x in np.percentile(arr, [25, 50, 75])]
                iqr_v = q75 - q25
                min_v = float(np.min(arr))
                max_v = float(np.max(arr))
                skew_v = float(skew(arr, bias=False)) if n_val >= 3 and np.std(arr) > 1e-12 else 0.0
            else:
                mean_v = sd_v = med_v = q25 = q75 = iqr_v = min_v = max_v = skew_v = None

            numeric_rows.append(
                {
                    "feature_name": col,
                    "clinical_category": rec.clinical_category,
                    "clinical_data_type": rec.clinical_data_type,
                    "in_fs_a": rec.in_fs_a,
                    "n_total": n_total,
                    "n_valid": n_val,
                    "n_missing": n_miss + parse_err + inf_err,
                    "pct_missing": round(((n_miss + parse_err + inf_err) / max(1, n_total)) * 100.0, 2),
                    "mean": round(mean_v, 4) if mean_v is not None else None,
                    "sd": round(sd_v, 4) if sd_v is not None else None,
                    "median": round(med_v, 4) if med_v is not None else None,
                    "q1": round(q25, 4) if q25 is not None else None,
                    "q3": round(q75, 4) if q75 is not None else None,
                    "iqr": round(iqr_v, 4) if iqr_v is not None else None,
                    "minimum": round(min_v, 4) if min_v is not None else None,
                    "maximum": round(max_v, 4) if max_v is not None else None,
                    "skewness": round(skew_v, 4) if skew_v is not None else None,
                    "parse_error_count": parse_err,
                    "infinite_count": inf_err,
                }
            )

            # Outlier & distribution review (never delete or winsorize!)
            if parse_err > 0 or inf_err > 0:
                outlier_rows.append(
                    {
                        "feature_name": col,
                        "finding_bucket": "CONFIRMED_PARSE_ERROR",
                        "detail": f"parse_errors={parse_err}, infinite_values={inf_err}",
                        "policy": "Convert invalid/infinite tokens to NaN inside fold-safe schema guard; do not drop patients.",
                    }
                )
            ref_bounds = _lookup_clinical_bounds(rec.normalized_name)
            if ref_bounds is not None and n_val > 0:
                lo, hi = ref_bounds
                out_bounds = int(np.sum((arr < lo) | (arr > hi)))
                if out_bounds > 0:
                    outlier_rows.append(
                        {
                            "feature_name": col,
                            "finding_bucket": "SUSPECTED_UNIT_INCONSISTENCY",
                            "detail": f"{out_bounds} observations outside expected clinical range [{lo}, {hi}] (min={min_v:.3g}, max={max_v:.3g})",
                            "policy": "Inspect units in clinical dictionary; do NOT automatically delete extreme values.",
                        }
                    )
            if n_val > 0 and iqr_v is not None and iqr_v > 0:
                ext_cnt = int(np.sum((arr < q25 - 3.0 * iqr_v) | (arr > q75 + 3.0 * iqr_v)))
                if ext_cnt > 0 or (skew_v is not None and abs(skew_v) >= 2.0):
                    outlier_rows.append(
                        {
                            "feature_name": col,
                            "finding_bucket": "CLINICALLY_PLAUSIBLE_EXTREME",
                            "detail": f"heavy_tail_skew={skew_v:.2f}, extreme_3xIQR_count={ext_cnt}",
                            "policy": "Retain clinically plausible heavy-tailed biomarkers; use robust summaries (median/IQR) and tree/regularized models.",
                        }
                    )
        else:
            # Categorical / binary / ordinal / other_documented
            counts: dict[str, int] = {}
            for s in clean_strs:
                counts[s] = counts.get(s, 0) + 1

            order_rank = {tok.lower(): idx for idx, tok in enumerate(rec.ordinal_order)}
            sorted_cats = sorted(counts.keys(), key=lambda c: (order_rank.get(c.lower(), 999), -counts[c], c))
            for cat in sorted_cats:
                cnt = counts[cat]
                categorical_rows.append(
                    {
                        "feature_name": col,
                        "clinical_category": rec.clinical_category,
                        "clinical_data_type": rec.clinical_data_type,
                        "in_fs_a": rec.in_fs_a,
                        "category": cat,
                        "count": cnt,
                        "pct_of_valid": round((cnt / max(1, n_non_miss)) * 100.0, 2) if n_non_miss > 0 else 0.0,
                        "pct_of_total": round((cnt / max(1, n_total)) * 100.0, 2),
                        "valid_denominator": n_non_miss,
                        "missing_count": n_miss,
                        "total_denominator": n_total,
                    }
                )
            if n_non_miss == 0:
                categorical_rows.append(
                    {
                        "feature_name": col,
                        "clinical_category": rec.clinical_category,
                        "clinical_data_type": rec.clinical_data_type,
                        "in_fs_a": rec.in_fs_a,
                        "category": "<ALL_MISSING>",
                        "count": 0,
                        "pct_of_valid": 0.0,
                        "pct_of_total": 0.0,
                        "valid_denominator": 0,
                        "missing_count": n_miss,
                        "total_denominator": n_total,
                    }
                )

            rare_cats = [c for c, cnt in counts.items() if cnt < 5 or (cnt / max(1, n_total)) < 0.01]
            if rare_cats:
                outlier_rows.append(
                    {
                        "feature_name": col,
                        "finding_bucket": "CLINICALLY_PLAUSIBLE_EXTREME",
                        "detail": f"{len(rare_cats)} rare category levels (<5 obs or <1% in dev)",
                        "policy": "Group rare nominal categories exclusively inside training folds.",
                    }
                )
            if rec.encoding_flag == "UNCERTAIN_NUMERIC_CODE_REVIEW":
                outlier_rows.append(
                    {
                        "feature_name": col,
                        "finding_bucket": "UNRESOLVED_DATA_PROBLEM",
                        "detail": rec.allowed_values_or_convention,
                        "policy": "Verify encoding dictionary before treating as continuous.",
                    }
                )

        if pct_miss == 100.0:
            outlier_rows.append(
                {
                    "feature_name": col,
                    "finding_bucket": "UNRESOLVED_DATA_PROBLEM",
                    "detail": "100% missing in development split.",
                    "policy": "Handled deterministically by fold-local all-missing drop.",
                }
            )

    return {
        "numeric_summaries": numeric_rows,
        "categorical_details": categorical_rows,
        "outlier_review": outlier_rows,
    }
