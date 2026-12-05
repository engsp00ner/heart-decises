"""Development-only correlation, categorical association, redundancy group, and restricted VIF analysis."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from exploratory_analysis.effect_sizes import compute_cramers_v
from preprocessing.feature_types import FeatureTypeRecord

_NUMERIC_TYPES = {"continuous_numeric", "integer_count", "derived_clinical_score"}


def analyze_development_correlations(
    dev_df: pd.DataFrame,
    feature_type_records: list[FeatureTypeRecord],
    provisional_tokens: tuple[str, ...],
    *,
    corr_thresh: float = 0.70,
    v_thresh: float = 0.50,
) -> dict[str, Any]:
    """Compute Spearman correlations, categorical Cramér's V, redundancy groups, and restricted numeric VIF."""
    prov = set(provisional_tokens)

    # Build clean numeric + ordinal rank series on development set only
    numeric_series: dict[str, np.ndarray] = {}
    strict_continuous_cols: list[str] = []
    cat_series: dict[str, list[str | None]] = {}

    for rec in feature_type_records:
        col = rec.feature_name
        raw_vals = dev_df[col].tolist()
        if rec.clinical_data_type in _NUMERIC_TYPES:
            nums: list[float] = []
            for v in raw_vals:
                s = ("" if v is None else str(v)).strip()
                if s == "" or s.lower() in prov:
                    nums.append(np.nan)
                else:
                    try:
                        f = float(s)
                        nums.append(f if np.isfinite(f) else np.nan)
                    except ValueError:
                        nums.append(np.nan)
            arr = np.asarray(nums, dtype="float64")
            obs = arr[np.isfinite(arr)]
            if len(obs) >= 10 and float(np.std(obs)) > 1e-12:
                numeric_series[col] = arr
                if rec.clinical_data_type == "continuous_numeric" and float(np.mean(np.isnan(arr))) < 0.50:
                    strict_continuous_cols.append(col)
        elif rec.clinical_data_type == "ordinal_categorical" and rec.ordinal_order:
            ord_map = {t.lower(): float(i) for i, t in enumerate(rec.ordinal_order)}
            ranks = []
            for v in raw_vals:
                s = ("" if v is None else str(v)).strip()
                ranks.append(ord_map.get(s.lower(), np.nan) if (s != "" and s.lower() not in prov) else np.nan)
            arr = np.asarray(ranks, dtype="float64")
            obs = arr[np.isfinite(arr)]
            if len(obs) >= 10 and float(np.std(obs)) > 1e-12:
                numeric_series[col] = arr
        else:
            cleaned = [
                None if (v is None or str(v).strip() == "" or str(v).strip().lower() in prov) else str(v).strip()
                for v in raw_vals
            ]
            uniq = {x for x in cleaned if x is not None}
            if len(uniq) >= 2:
                cat_series[col] = cleaned

    num_cols = sorted(numeric_series.keys())
    spearman_matrix = pd.DataFrame(np.eye(len(num_cols)), index=num_cols, columns=num_cols)
    high_corr_pairs: list[dict[str, Any]] = []

    for i in range(len(num_cols)):
        c1 = num_cols[i]
        a1 = numeric_series[c1]
        for j in range(i + 1, len(num_cols)):
            c2 = num_cols[j]
            a2 = numeric_series[c2]
            mask = np.isfinite(a1) & np.isfinite(a2)
            if int(mask.sum()) >= 10 and np.std(a1[mask]) > 1e-12 and np.std(a2[mask]) > 1e-12:
                rho, pval = spearmanr(a1[mask], a2[mask])
                if np.isfinite(rho):
                    rho_r = round(float(rho), 4)
                    spearman_matrix.loc[c1, c2] = rho_r
                    spearman_matrix.loc[c2, c1] = rho_r
                    if abs(rho) >= corr_thresh:
                        high_corr_pairs.append(
                            {
                                "feature_1": c1,
                                "feature_2": c2,
                                "association_metric": "Spearman rho",
                                "value": rho_r,
                                "p_value": round(float(pval), 6),
                                "n_paired": int(mask.sum()),
                            }
                        )

    cat_cols = sorted(cat_series.keys())
    high_cat_pairs: list[dict[str, Any]] = []
    for i in range(len(cat_cols)):
        c1 = cat_cols[i]
        s1 = cat_series[c1]
        for j in range(i + 1, len(cat_cols)):
            c2 = cat_cols[j]
            s2 = cat_series[c2]
            paired = [(a, b) for a, b in zip(s1, s2) if a is not None and b is not None]
            if len(paired) >= 10:
                ct = pd.crosstab(pd.Series([p[0] for p in paired]), pd.Series([p[1] for p in paired]))
                v = compute_cramers_v(ct.to_numpy())
                if v is not None and v >= v_thresh:
                    high_cat_pairs.append(
                        {
                            "feature_1": c1,
                            "feature_2": c2,
                            "association_metric": "Cramér's V",
                            "value": v,
                            "p_value": None,
                            "n_paired": len(paired),
                        }
                    )

    # Redundancy group summary (Table 5)
    grp_members: dict[str, list[FeatureTypeRecord]] = defaultdict(list)
    for rec in feature_type_records:
        if rec.redundancy_group != "NONE":
            grp_members[rec.redundancy_group].append(rec)

    redundancy_summary: list[dict[str, Any]] = []
    for gid, recs in sorted(grp_members.items()):
        names = [r.feature_name for r in recs]
        max_rho = None
        for idx1 in range(len(names)):
            for idx2 in range(idx1 + 1, len(names)):
                n1, n2 = names[idx1], names[idx2]
                if n1 in spearman_matrix.index and n2 in spearman_matrix.columns:
                    val = abs(float(spearman_matrix.loc[n1, n2]))
                    if max_rho is None or val > max_rho:
                        max_rho = val
        redundancy_summary.append(
            {
                "redundancy_group": gid,
                "member_count": len(names),
                "members": "; ".join(names),
                "max_abs_spearman_rho": round(max_rho, 4) if max_rho is not None else None,
                "clinical_rationale": recs[0].redundancy_note,
                "wp02_policy": "Metadata preserved for fold-local feature selection & SHAP grouping; NO full-dev removal.",
            }
        )

    # Restricted numeric VIF (only continuous_numeric with <50% missing, never on mixed one-hot features)
    vif_rows: list[dict[str, Any]] = []
    if 2 <= len(strict_continuous_cols) <= 80:
        mat_df = pd.DataFrame({c: numeric_series[c] for c in strict_continuous_cols})
        mat_df = mat_df.apply(lambda col: col.fillna(col.median()))
        # Drop exact zero-variance columns after median fill
        mat_df = mat_df.loc[:, mat_df.std() > 1e-12]
        if mat_df.shape[1] >= 2 and mat_df.shape[0] > mat_df.shape[1] + 2:
            X = mat_df.to_numpy(dtype="float64")
            X = (X - X.mean(axis=0)) / X.std(axis=0)
            cols_vif = list(mat_df.columns)
            for idx, cname in enumerate(cols_vif):
                y_j = X[:, idx]
                X_other = np.delete(X, idx, axis=1)
                X_design = np.column_stack([np.ones(len(y_j)), X_other])
                coef, _, _, _ = np.linalg.lstsq(X_design, y_j, rcond=None)
                y_hat = X_design @ coef
                ss_res = float(np.sum((y_j - y_hat) ** 2))
                ss_tot = float(np.sum((y_j - np.mean(y_j)) ** 2))
                r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
                vif = float("inf") if r2 >= 1.0 - 1e-8 else (1.0 / max(1e-8, 1.0 - r2))
                vif_rows.append(
                    {
                        "feature_name": cname,
                        "vif": round(vif, 3) if np.isfinite(vif) else 999999.0,
                        "caveat": "Computed on dev continuous-numeric subset (median-imputed for descriptive check only).",
                    }
                )

    all_pairs = sorted(high_corr_pairs + high_cat_pairs, key=lambda r: (-abs(float(r["value"])), r["feature_1"]))
    return {
        "spearman_matrix": spearman_matrix,
        "high_correlation_pairs": high_corr_pairs,
        "high_categorical_pairs": high_cat_pairs,
        "all_high_association_pairs": all_pairs,
        "redundancy_groups_summary": redundancy_summary,
        "restricted_numeric_vif": sorted(vif_rows, key=lambda r: -r["vif"]),
    }
