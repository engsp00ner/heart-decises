"""Development-only missingness ranking, domain summary, co-missingness, and outcome-missingness checks."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

from preprocessing.feature_types import FeatureTypeRecord


def analyze_development_missingness(
    dev_df: pd.DataFrame,
    dev_y: np.ndarray,
    feature_type_records: list[FeatureTypeRecord],
    provisional_tokens: tuple[str, ...],
) -> dict[str, Any]:
    """Audit feature missingness, domain distribution, co-missingness, and outcome differentials on dev only."""
    prov = set(provisional_tokens)
    n_total = len(dev_df)
    pos_mask = dev_y == 1
    neg_mask = dev_y == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    miss_matrix: dict[str, np.ndarray] = {}
    summary_rows: list[dict[str, Any]] = []
    domain_buckets: dict[str, list[float]] = defaultdict(list)

    for rec in feature_type_records:
        col = rec.feature_name
        flags = np.asarray(
            [
                1 if (v is None or str(v).strip() == "" or str(v).strip().lower() in prov) else 0
                for v in dev_df[col].tolist()
            ],
            dtype=int,
        )
        miss_matrix[col] = flags
        n_miss = int(flags.sum())
        n_valid = n_total - n_miss
        pct_miss = round((n_miss / max(1, n_total)) * 100.0, 2)
        domain_buckets[rec.clinical_category].append(pct_miss)

        pos_miss = int(flags[pos_mask].sum())
        neg_miss = int(flags[neg_mask].sum())
        pos_rate = round((pos_miss / max(1, n_pos)) * 100.0, 2)
        neg_rate = round((neg_miss / max(1, n_neg)) * 100.0, 2)

        p_val: float | None = None
        if 0 < n_miss < n_total and n_pos > 0 and n_neg > 0:
            tab = np.array([[pos_miss, neg_miss], [n_pos - pos_miss, n_neg - neg_miss]], dtype=int)
            _, p_val = fisher_exact(tab)

        gap_pct = round(abs(pos_rate - neg_rate), 2)
        bias_warn = (
            "SUBSTANTIAL_OUTCOME_MISSINGNESS_GAP"
            if gap_pct >= 15.0
            else ("COMPLETELY_MISSING" if n_miss == n_total else "NONE")
        )
        summary_rows.append(
            {
                "feature_name": col,
                "clinical_category": rec.clinical_category,
                "clinical_data_type": rec.clinical_data_type,
                "in_fs_a": rec.in_fs_a,
                "n_total": n_total,
                "n_valid": n_valid,
                "n_missing": n_miss,
                "pct_missing": pct_miss,
                "is_completely_missing": n_miss == n_total,
                "missing_pct_r28_pos": pos_rate,
                "missing_pct_r28_neg": neg_rate,
                "abs_outcome_missing_gap_pct": gap_pct,
                "missingness_vs_outcome_p": round(float(p_val), 6) if p_val is not None else None,
                "missingness_vs_outcome_fdr": None,
                "measurement_bias_warning": bias_warn,
            }
        )

    tested = [i for i, r in enumerate(summary_rows) if r["missingness_vs_outcome_p"] is not None]
    if tested:
        pvals = [float(summary_rows[i]["missingness_vs_outcome_p"]) for i in tested]
        _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
        for idx, q in zip(tested, qvals):
            summary_rows[idx]["missingness_vs_outcome_fdr"] = round(float(q), 6)

    summary_rows.sort(key=lambda r: (-r["pct_missing"], r["feature_name"]))

    domain_summary = [
        {
            "clinical_category": cat,
            "feature_count": len(rates),
            "mean_missing_pct": round(float(np.mean(rates)), 2),
            "max_missing_pct": round(float(np.max(rates)), 2),
        }
        for cat, rates in sorted(domain_buckets.items())
    ]

    # Co-missingness analysis across features with >= 5% missingness
    cand_cols = [r["feature_name"] for r in summary_rows if 5.0 <= r["pct_missing"] <= 99.9]
    co_missing_pairs: list[dict[str, Any]] = []
    for i in range(len(cand_cols)):
        c1 = cand_cols[i]
        m1 = miss_matrix[c1]
        for j in range(i + 1, len(cand_cols)):
            c2 = cand_cols[j]
            m2 = miss_matrix[c2]
            inter = int(np.sum((m1 == 1) & (m2 == 1)))
            union = int(np.sum((m1 == 1) | (m2 == 1)))
            if union > 0:
                jacc = inter / union
                if jacc >= 0.70:
                    co_missing_pairs.append(
                        {
                            "feature_1": c1,
                            "feature_2": c2,
                            "jaccard_similarity": round(jacc, 4),
                            "co_missing_count": inter,
                        }
                    )

    return {
        "missingness_ranking": summary_rows,
        "domain_summary": domain_summary,
        "completely_missing_features": [r["feature_name"] for r in summary_rows if r["is_completely_missing"]],
        "co_missing_pairs": co_missing_pairs,
        "mechanism_caveat": (
            "Descriptive missingness patterns and outcome differentials do NOT establish MCAR/MAR/MNAR causality; "
            "use training-fold imputation with optional missingness indicators."
        ),
    }
