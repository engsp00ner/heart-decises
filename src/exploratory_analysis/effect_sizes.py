"""Effect size computations for continuous, ordinal, binary, and multi-level categorical comparisons."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu


def compute_hedges_g(x_pos: np.ndarray, x_neg: np.ndarray) -> dict[str, Any]:
    """Compute small-sample-corrected Hedges' g (pos - neg) with approximate 95% CI."""
    n1, n0 = int(len(x_pos)), int(len(x_neg))
    if n1 < 2 or n0 < 2:
        return {"hedges_g": None, "ci_lower": None, "ci_upper": None}

    m1, m0 = float(np.mean(x_pos)), float(np.mean(x_neg))
    v1, v0 = float(np.var(x_pos, ddof=1)), float(np.var(x_neg, ddof=1))
    df = n1 + n0 - 2
    s_pooled = math.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / max(1, df))
    if s_pooled <= 1e-12:
        return {"hedges_g": 0.0, "ci_lower": None, "ci_upper": None}

    d = (m1 - m0) / s_pooled
    j = 1.0 - (3.0 / (4.0 * df - 1.0)) if df > 1 else 1.0
    g = j * d
    se = math.sqrt((n1 + n0) / (n1 * n0) + (g * g) / (2.0 * (n1 + n0)))
    return {
        "hedges_g": round(g, 4),
        "ci_lower": round(g - 1.96 * se, 4),
        "ci_upper": round(g + 1.96 * se, 4),
    }


def compute_rank_biserial_correlation(x_pos: np.ndarray, x_neg: np.ndarray) -> float | None:
    """Compute rank-biserial correlation (equivalent to Cliff's delta) bounded in [-1, 1]."""
    n1, n0 = int(len(x_pos)), int(len(x_neg))
    if n1 == 0 or n0 == 0:
        return None
    res = mannwhitneyu(x_pos, x_neg, alternative="two-sided")
    u = float(res.statistic)
    r_rb = (2.0 * u) / (n1 * n0) - 1.0
    return round(float(np.clip(r_rb, -1.0, 1.0)), 4)


def compute_odds_ratio_2x2(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Compute 2x2 odds ratio (a*d)/(b*c) with Haldane-Anscombe +0.5 correction on zero cells."""
    total = a + b + c + d
    if total == 0:
        return {"odds_ratio": None, "ci_lower": None, "ci_upper": None, "continuity_correction_applied": False}
    zero_cell = min(a, b, c, d) == 0
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if zero_cell else (float(a), float(b), float(c), float(d))
    or_val = (aa * dd) / (bb * cc)
    se_log = math.sqrt((1.0 / aa) + (1.0 / bb) + (1.0 / cc) + (1.0 / dd))
    log_or = math.log(or_val)
    return {
        "odds_ratio": round(or_val, 4),
        "ci_lower": round(math.exp(log_or - 1.96 * se_log), 4),
        "ci_upper": round(math.exp(log_or + 1.96 * se_log), 4),
        "continuity_correction_applied": zero_cell,
    }


def compute_cramers_v(contingency_table: np.ndarray, chi2_stat: float | None = None) -> float | None:
    """Compute Cramér's V bounded in [0, 1] for contingency tables with >=2 rows and >=2 cols."""
    arr = np.asarray(contingency_table, dtype="float64")
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return None
    n = float(arr.sum())
    if n <= 0:
        return None
    k_min = min(arr.shape[0] - 1, arr.shape[1] - 1)
    if k_min <= 0:
        return None
    if chi2_stat is None:
        row_sums = arr.sum(axis=1, keepdims=True)
        col_sums = arr.sum(axis=0, keepdims=True)
        expected = (row_sums @ col_sums) / n
        valid = expected > 0
        chi2_stat = float(np.sum(((arr[valid] - expected[valid]) ** 2) / expected[valid]))
    v = math.sqrt(max(0.0, chi2_stat) / (n * k_min))
    return round(float(min(1.0, v)), 4)
