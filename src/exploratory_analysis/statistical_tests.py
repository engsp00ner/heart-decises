"""Development-only outcome-group statistical tests, BH-FDR correction, and clinical Table 2."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, skew, ttest_ind
from statsmodels.stats.multitest import multipletests

from exploratory_analysis.effect_sizes import (
    compute_cramers_v,
    compute_hedges_g,
    compute_odds_ratio_2x2,
    compute_rank_biserial_correlation,
)
from preprocessing.feature_types import FeatureTypeRecord

_NUMERIC_TYPES = {"continuous_numeric", "integer_count", "derived_clinical_score"}


def _clean_vals(series: pd.Series, prov_tokens: set[str]) -> list[str | None]:
    out: list[str | None] = []
    for raw in series.tolist():
        s = ("" if raw is None else str(raw)).strip()
        out.append(None if (s == "" or s.lower() in prov_tokens) else s)
    return out


def _to_floats(vals: list[str | None]) -> np.ndarray:
    arr: list[float] = []
    for v in vals:
        if v is None:
            arr.append(np.nan)
        else:
            try:
                f = float(v)
                arr.append(f if np.isfinite(f) else np.nan)
            except ValueError:
                arr.append(np.nan)
    return np.asarray(arr, dtype="float64")


def _sparse_safe_rx2_test(table: np.ndarray) -> tuple[str, float, float]:
    """Run Pearson chi-square when Cochran's criteria hold, else deterministic Monte-Carlo permutation."""
    chi2, p_asym, _, expected = chi2_contingency(table, correction=False)
    min_exp = float(np.min(expected))
    pct_ge_5 = float(np.mean(expected >= 5.0))
    if min_exp >= 1.0 and pct_ge_5 >= 0.80:
        return "Pearson chi-square", float(chi2), float(p_asym)

    # Deterministic permutation test on fixed-marginal contingency table
    rng = np.random.default_rng(42)
    row_totals = table.sum(axis=1).astype(int)
    col_totals = table.sum(axis=0).astype(int)
    n_total = int(table.sum())
    if n_total == 0:
        return "Skipped (empty)", 0.0, 1.0

    # Expand labels and permute outcome column
    labels = np.repeat(np.arange(len(row_totals)), row_totals)
    outcomes = np.concatenate([np.ones(col_totals[0], dtype=int), np.zeros(col_totals[1], dtype=int)])
    n_perm = 2000
    exceed = 0
    for _ in range(n_perm):
        perm_out = rng.permutation(outcomes)
        c1 = np.bincount(labels[perm_out == 1], minlength=len(row_totals))
        c0 = row_totals - c1
        perm_tab = np.column_stack([c1, c0]).astype("float64")
        row_s = perm_tab.sum(axis=1, keepdims=True)
        col_s = perm_tab.sum(axis=0, keepdims=True)
        exp_p = (row_s @ col_s) / n_total
        valid = exp_p > 0
        stat_p = float(np.sum(((perm_tab[valid] - exp_p[valid]) ** 2) / exp_p[valid]))
        if stat_p >= chi2 - 1e-12:
            exceed += 1
    p_perm = (exceed + 1.0) / (n_perm + 1.0)
    return "Sparse-safe permutation chi-square (2000 resamples)", float(chi2), float(p_perm)


def _apply_bh_fdr(rows: list[dict[str, Any]], family_name: str, target_key: str) -> None:
    indices = [
        i
        for i, r in enumerate(rows)
        if r.get("comparison_family") == family_name and r.get("raw_p_value") is not None
    ]
    if not indices:
        return
    pvals = [float(rows[i]["raw_p_value"]) for i in indices]
    _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
    for idx, q in zip(indices, qvals):
        rows[idx][target_key] = round(float(q), 6)


def run_outcome_group_comparisons(
    dev_df: pd.DataFrame,
    dev_y: np.ndarray,
    feature_type_records: list[FeatureTypeRecord],
    provisional_tokens: tuple[str, ...],
) -> dict[str, Any]:
    """Compare r28=1 vs r28=0 strictly on development data with effect sizes and BH-FDR."""
    prov = set(provisional_tokens)
    pos_mask = dev_y == 1
    neg_mask = dev_y == 0
    n_total = len(dev_df)

    univariate_rows: list[dict[str, Any]] = []
    effect_rows: list[dict[str, Any]] = []
    table2_rows: list[dict[str, Any]] = []

    for rec in feature_type_records:
        col = rec.feature_name
        cleaned = _clean_vals(dev_df[col], prov)
        n_valid_all = sum(1 for v in cleaned if v is not None)
        miss_pct = round(((n_total - n_valid_all) / max(1, n_total)) * 100.0, 2)

        if rec.clinical_data_type in _NUMERIC_TYPES:
            arr = _to_floats(cleaned)
            all_v = arr[np.isfinite(arr)]
            pos_v = arr[pos_mask & np.isfinite(arr)]
            neg_v = arr[neg_mask & np.isfinite(arr)]

            def _fmt_num(x: np.ndarray) -> str:
                if len(x) == 0:
                    return "N/A (n=0)"
                med = np.median(x)
                q1, q3 = np.percentile(x, [25, 75])
                mu = np.mean(x)
                sd = np.std(x, ddof=1) if len(x) > 1 else 0.0
                return f"{med:.2f} [{q1:.2f}, {q3:.2f}] | {mu:.2f}±{sd:.2f} (n={len(x)})"

            if len(pos_v) < 2 or len(neg_v) < 2 or (np.std(all_v) < 1e-12):
                univariate_rows.append(
                    {
                        "feature_name": col,
                        "clinical_category": rec.clinical_category,
                        "clinical_data_type": rec.clinical_data_type,
                        "comparison_family": "numeric_and_scores",
                        "statistical_method": "Skipped (insufficient variance or observations)",
                        "test_status": "SKIPPED_DEGENERATE",
                        "n_valid_pos": int(len(pos_v)),
                        "n_valid_neg": int(len(neg_v)),
                        "effect_size_metric": "Rank-biserial / Hedges' g",
                        "effect_size_value": None,
                        "hedges_g": None,
                        "rank_biserial_r": None,
                        "raw_p_value": None,
                        "mann_whitney_p": None,
                        "welch_t_p": None,
                        "fdr_adjusted_p_family": None,
                        "fdr_adjusted_p_overall": None,
                    }
                )
                table2_rows.append(
                    {
                        "characteristic": col,
                        "clinical_category": rec.clinical_category,
                        "clinical_data_type": rec.clinical_data_type,
                        "overall_summary": _fmt_num(all_v),
                        "readmission_negative_r28_0": _fmt_num(neg_v),
                        "readmission_positive_r28_1": _fmt_num(pos_v),
                        "missing_pct": miss_pct,
                        "effect_size": "N/A",
                        "statistical_method": "Skipped",
                        "raw_p_value": None,
                        "fdr_adjusted_p": None,
                    }
                )
                continue

            mw_res = mannwhitneyu(pos_v, neg_v, alternative="two-sided")
            mw_p = float(mw_res.pvalue)
            t_res = ttest_ind(pos_v, neg_v, equal_var=False)
            welch_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else None

            abs_skew = abs(float(skew(all_v, bias=False))) if len(all_v) >= 3 else 2.0
            use_welch = (abs_skew < 1.0) and (len(pos_v) >= 20) and (len(neg_v) >= 20) and (welch_p is not None)
            primary_method = "Welch's t-test (Mann-Whitney U reported)" if use_welch else "Mann-Whitney U test (Welch's t reported)"
            primary_p = welch_p if use_welch else mw_p

            hg = compute_hedges_g(pos_v, neg_v)
            rb = compute_rank_biserial_correlation(pos_v, neg_v)
            primary_es = hg["hedges_g"] if use_welch else rb
            primary_es_name = "Hedges' g" if use_welch else "Rank-biserial r"

            univariate_rows.append(
                {
                    "feature_name": col,
                    "clinical_category": rec.clinical_category,
                    "clinical_data_type": rec.clinical_data_type,
                    "comparison_family": "numeric_and_scores",
                    "statistical_method": primary_method,
                    "test_status": "TESTED",
                    "n_valid_pos": int(len(pos_v)),
                    "n_valid_neg": int(len(neg_v)),
                    "effect_size_metric": primary_es_name,
                    "effect_size_value": primary_es,
                    "hedges_g": hg["hedges_g"],
                    "rank_biserial_r": rb,
                    "raw_p_value": round(float(primary_p), 6),
                    "mann_whitney_p": round(mw_p, 6),
                    "welch_t_p": round(welch_p, 6) if welch_p is not None else None,
                    "fdr_adjusted_p_family": None,
                    "fdr_adjusted_p_overall": None,
                }
            )
            effect_rows.append(
                {
                    "feature_name": col,
                    "clinical_category": rec.clinical_category,
                    "effect_size_type": primary_es_name,
                    "effect_size": primary_es,
                    "ci_95_lower": hg["ci_lower"] if use_welch else None,
                    "ci_95_upper": hg["ci_upper"] if use_welch else None,
                    "hedges_g": hg["hedges_g"],
                    "rank_biserial_r": rb,
                    "odds_ratio": None,
                    "cramers_v": None,
                    "note": "Univariate association on development set only; not a causal risk factor.",
                }
            )
            table2_rows.append(
                {
                    "characteristic": col,
                    "clinical_category": rec.clinical_category,
                    "clinical_data_type": rec.clinical_data_type,
                    "overall_summary": _fmt_num(all_v),
                    "readmission_negative_r28_0": _fmt_num(neg_v),
                    "readmission_positive_r28_1": _fmt_num(pos_v),
                    "missing_pct": miss_pct,
                    "effect_size": f"{primary_es_name}={primary_es}",
                    "statistical_method": primary_method,
                    "raw_p_value": round(float(primary_p), 6),
                    "fdr_adjusted_p": None,
                }
            )

        else:
            # Categorical / binary / ordinal
            valid_pairs = [(v, int(y)) for v, y in zip(cleaned, dev_y.tolist()) if v is not None]
            pos_vals = [v for v, y in valid_pairs if y == 1]
            neg_vals = [v for v, y in valid_pairs if y == 0]
            levels = sorted({v for v, _ in valid_pairs})

            def _fmt_cat(vals: list[str]) -> str:
                if not vals:
                    return "N/A (n=0)"
                vc = pd.Series(vals).value_counts()
                top_parts = [f"{k}: {cnt} ({cnt/len(vals)*100:.1f}%)" for k, cnt in vc.head(3).items()]
                return "; ".join(top_parts) + f" [n={len(vals)}]"

            if len(levels) < 2 or len(pos_vals) == 0 or len(neg_vals) == 0:
                univariate_rows.append(
                    {
                        "feature_name": col,
                        "clinical_category": rec.clinical_category,
                        "clinical_data_type": rec.clinical_data_type,
                        "comparison_family": "categorical_and_ordinal",
                        "statistical_method": "Skipped (fewer than 2 observed levels)",
                        "test_status": "SKIPPED_DEGENERATE",
                        "n_valid_pos": len(pos_vals),
                        "n_valid_neg": len(neg_vals),
                        "effect_size_metric": "Cramér's V",
                        "effect_size_value": None,
                        "hedges_g": None,
                        "rank_biserial_r": None,
                        "raw_p_value": None,
                        "mann_whitney_p": None,
                        "welch_t_p": None,
                        "fdr_adjusted_p_family": None,
                        "fdr_adjusted_p_overall": None,
                    }
                )
                table2_rows.append(
                    {
                        "characteristic": col,
                        "clinical_category": rec.clinical_category,
                        "clinical_data_type": rec.clinical_data_type,
                        "overall_summary": _fmt_cat([v for v, _ in valid_pairs]),
                        "readmission_negative_r28_0": _fmt_cat(neg_vals),
                        "readmission_positive_r28_1": _fmt_cat(pos_vals),
                        "missing_pct": miss_pct,
                        "effect_size": "N/A",
                        "statistical_method": "Skipped",
                        "raw_p_value": None,
                        "fdr_adjusted_p": None,
                    }
                )
                continue

            table = np.zeros((len(levels), 2), dtype=int)
            lvl_idx = {lv: i for i, lv in enumerate(levels)}
            for v, y in valid_pairs:
                table[lvl_idx[v], 0 if y == 1 else 1] += 1

            cram_v = compute_cramers_v(table)
            or_info: dict[str, Any] = {"odds_ratio": None, "ci_lower": None, "ci_upper": None, "continuity_correction_applied": False}
            rb_ord: float | None = None

            if len(levels) == 2:
                a, b = int(table[1, 0]), int(table[1, 1])
                c, d = int(table[0, 0]), int(table[0, 1])
                or_info = compute_odds_ratio_2x2(a, b, c, d)
                _, _, _, expected = chi2_contingency(table, correction=False)
                if float(np.min(expected)) < 5.0:
                    method = "Fisher's exact test"
                    _, raw_p = fisher_exact(table)
                else:
                    method = "Pearson chi-square (2x2)"
                    _, raw_p, _, _ = chi2_contingency(table, correction=False)
                es_name = "Odds ratio" if or_info["odds_ratio"] is not None else "Cramér's V"
                es_val = or_info["odds_ratio"] if or_info["odds_ratio"] is not None else cram_v
            else:
                method, _, raw_p = _sparse_safe_rx2_test(table)
                es_name = "Cramér's V"
                es_val = cram_v
                if rec.clinical_data_type == "ordinal_categorical" and rec.ordinal_order:
                    ord_map = {tok.lower(): float(idx) for idx, tok in enumerate(rec.ordinal_order)}
                    pos_r = np.asarray([ord_map[v.lower()] for v in pos_vals if v.lower() in ord_map], dtype="float64")
                    neg_r = np.asarray([ord_map[v.lower()] for v in neg_vals if v.lower() in ord_map], dtype="float64")
                    if len(pos_r) > 0 and len(neg_r) > 0:
                        rb_ord = compute_rank_biserial_correlation(pos_r, neg_r)

            univariate_rows.append(
                {
                    "feature_name": col,
                    "clinical_category": rec.clinical_category,
                    "clinical_data_type": rec.clinical_data_type,
                    "comparison_family": "categorical_and_ordinal",
                    "statistical_method": method,
                    "test_status": "TESTED",
                    "n_valid_pos": len(pos_vals),
                    "n_valid_neg": len(neg_vals),
                    "effect_size_metric": es_name,
                    "effect_size_value": es_val,
                    "hedges_g": None,
                    "rank_biserial_r": rb_ord,
                    "raw_p_value": round(float(raw_p), 6),
                    "mann_whitney_p": None,
                    "welch_t_p": None,
                    "fdr_adjusted_p_family": None,
                    "fdr_adjusted_p_overall": None,
                }
            )
            effect_rows.append(
                {
                    "feature_name": col,
                    "clinical_category": rec.clinical_category,
                    "effect_size_type": es_name,
                    "effect_size": es_val,
                    "ci_95_lower": or_info["ci_lower"],
                    "ci_95_upper": or_info["ci_upper"],
                    "hedges_g": None,
                    "rank_biserial_r": rb_ord,
                    "odds_ratio": or_info["odds_ratio"],
                    "cramers_v": cram_v,
                    "note": (
                        "Haldane-Anscombe +0.5 correction applied for sparse cell."
                        if or_info["continuity_correction_applied"]
                        else "Univariate categorical association on development set only."
                    ),
                }
            )
            table2_rows.append(
                {
                    "characteristic": col,
                    "clinical_category": rec.clinical_category,
                    "clinical_data_type": rec.clinical_data_type,
                    "overall_summary": _fmt_cat([v for v, _ in valid_pairs]),
                    "readmission_negative_r28_0": _fmt_cat(neg_vals),
                    "readmission_positive_r28_1": _fmt_cat(pos_vals),
                    "missing_pct": miss_pct,
                    "effect_size": f"{es_name}={es_val}" + (f", V={cram_v}" if es_name == "Odds ratio" else ""),
                    "statistical_method": method,
                    "raw_p_value": round(float(raw_p), 6),
                    "fdr_adjusted_p": None,
                }
            )

    # Apply Benjamini-Hochberg FDR within each family and overall
    _apply_bh_fdr(univariate_rows, "numeric_and_scores", "fdr_adjusted_p_family")
    _apply_bh_fdr(univariate_rows, "categorical_and_ordinal", "fdr_adjusted_p_family")

    tested_idx = [i for i, r in enumerate(univariate_rows) if r.get("raw_p_value") is not None]
    if tested_idx:
        all_p = [float(univariate_rows[i]["raw_p_value"]) for i in tested_idx]
        _, all_q, _, _ = multipletests(all_p, method="fdr_bh")
        q_by_feat = {}
        for idx, q in zip(tested_idx, all_q):
            q_round = round(float(q), 6)
            univariate_rows[idx]["fdr_adjusted_p_overall"] = q_round
            q_by_feat[univariate_rows[idx]["feature_name"]] = q_round
        for t2 in table2_rows:
            if t2["characteristic"] in q_by_feat:
                t2["fdr_adjusted_p"] = q_by_feat[t2["characteristic"]]

    return {
        "univariate_results": univariate_rows,
        "effect_sizes": effect_rows,
        "clinical_characteristics": table2_rows,
    }
