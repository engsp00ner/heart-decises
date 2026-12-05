"""Stage G: Descriptive missingness analysis across tables, variables, records, and co-missing patterns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from dataset_inspection.config import InspectionConfig
from dataset_inspection.dictionary_schema import VariableSchemaRecord
from dataset_inspection.governance import RestrictedSafeLogger
from dataset_inspection.inventory import LoadedTable


@dataclass
class VariableMissingnessRecord:
    """Descriptive missingness metrics for a single dataset variable."""

    table_name: str
    original_column_name: str
    normalized_name: str
    provisional_category: str
    n_total: int
    n_empty_blank: int
    n_provisional_tokens: int
    n_total_missing: int
    pct_missing: float
    missingness_tier: str
    is_completely_missing: bool
    has_substantial_missingness: bool
    provisional_tokens_detected: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize missingness row for CSV and JSON outputs."""
        return {
            "table_name": self.table_name,
            "original_column_name": self.original_column_name,
            "normalized_name": self.normalized_name,
            "provisional_category": self.provisional_category,
            "n_total": self.n_total,
            "n_empty_blank": self.n_empty_blank,
            "n_provisional_tokens": self.n_provisional_tokens,
            "n_total_missing": self.n_total_missing,
            "pct_missing": round(self.pct_missing, 4),
            "missingness_tier": self.missingness_tier,
            "is_completely_missing": self.is_completely_missing,
            "has_substantial_missingness": self.has_substantial_missingness,
            "provisional_tokens_detected": self.provisional_tokens_detected,
        }


def classify_missingness_tier(pct_missing: float) -> str:
    """Classify percentage missingness into the 6 descriptive tiers."""
    if pct_missing <= 0.0:
        return "Complete"
    if pct_missing <= 5.0:
        return "Low"
    if pct_missing <= 20.0:
        return "Moderate"
    if pct_missing <= 40.0:
        return "Substantial"
    if pct_missing <= 70.0:
        return "High"
    return "Very high"


def _compute_quantiles(values: list[float]) -> dict[str, float]:
    """Summarize numeric vector via descriptive quantiles without exposing raw records."""
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
    }


def analyze_missingness(
    loaded_tables: list[LoadedTable],
    schema_records: list[VariableSchemaRecord],
    config: InspectionConfig,
    logger: RestrictedSafeLogger,
) -> dict[str, Any]:
    """Compute descriptive missingness metrics without dropping, imputing, or claiming mechanisms."""
    provisional_tokens = set(config.missingness.provisional_tokens)
    jaccard_thresh = config.missingness.co_missing_jaccard_threshold
    data_tables = {t.table_name: t for t in loaded_tables if t.role != "data_dictionary"}
    schema_lookup = {(r.table_name, r.internal_column_name): r for r in schema_records}

    variable_records: list[VariableMissingnessRecord] = []
    table_summaries: list[dict[str, Any]] = []
    co_missing_clusters: list[dict[str, Any]] = []
    co_missing_pairs: list[dict[str, Any]] = []

    for table_name, table in data_tables.items():
        if table.row_count == 0 or table.column_count == 0:
            table_summaries.append(
                {
                    "table_name": table_name,
                    "row_count": table.row_count,
                    "column_count": table.column_count,
                    "overall_missing_pct": 0.0,
                    "completely_missing_columns": 0,
                    "record_missingness_quantiles": {},
                    "records_with_0_pct_missing": 0,
                    "records_gt_20_pct_missing": 0,
                    "records_gt_50_pct_missing": 0,
                }
            )
            continue

        n_rows = table.row_count
        n_cols = table.column_count
        mask_matrix = np.zeros((n_rows, n_cols), dtype=bool)
        total_empty_cells = 0
        total_token_cells = 0

        col_names_orig: list[str] = []
        col_pct_missing: list[float] = []

        for idx, mapping in enumerate(table.column_mappings):
            raw_vals = [("" if v is None else str(v)).strip() for v in table.df[mapping.internal_name].tolist()]
            empty_mask = np.array([v == "" for v in raw_vals], dtype=bool)
            token_mask = np.array([v != "" and v.lower() in provisional_tokens for v in raw_vals], dtype=bool)
            miss_mask = empty_mask | token_mask
            mask_matrix[:, idx] = miss_mask

            n_empty = int(empty_mask.sum())
            n_tok = int(token_mask.sum())
            n_miss = n_empty + n_tok
            pct = (n_miss / n_rows * 100.0) if n_rows > 0 else 0.0

            total_empty_cells += n_empty
            total_token_cells += n_tok
            col_names_orig.append(mapping.original_name)
            col_pct_missing.append(pct)

            s_rec = schema_lookup.get((table_name, mapping.internal_name))
            variable_records.append(
                VariableMissingnessRecord(
                    table_name=table_name,
                    original_column_name=mapping.original_name,
                    normalized_name=s_rec.normalized_name if s_rec else mapping.internal_name,
                    provisional_category=s_rec.provisional_category if s_rec else "Unknown or unresolved",
                    n_total=n_rows,
                    n_empty_blank=n_empty,
                    n_provisional_tokens=n_tok,
                    n_total_missing=n_miss,
                    pct_missing=pct,
                    missingness_tier=classify_missingness_tier(pct),
                    is_completely_missing=(n_miss == n_rows),
                    has_substantial_missingness=(pct > 20.0),
                    provisional_tokens_detected=(n_tok > 0),
                )
            )

        # Record-level aggregate missingness (no row identifiers or individual vectors exposed).
        row_miss_pcts = (mask_matrix.sum(axis=1) / n_cols * 100.0).tolist()
        overall_pct = ((total_empty_cells + total_token_cells) / (n_rows * n_cols)) * 100.0

        table_summaries.append(
            {
                "table_name": table_name,
                "row_count": n_rows,
                "column_count": n_cols,
                "total_cells": n_rows * n_cols,
                "empty_cells": total_empty_cells,
                "provisional_token_cells": total_token_cells,
                "overall_missing_pct": round(overall_pct, 4),
                "completely_missing_columns": sum(1 for p in col_pct_missing if p >= 100.0),
                "record_missingness_quantiles": _compute_quantiles(row_miss_pcts),
                "records_with_0_pct_missing": sum(1 for p in row_miss_pcts if p == 0.0),
                "records_gt_20_pct_missing": sum(1 for p in row_miss_pcts if p > 20.0),
                "records_gt_50_pct_missing": sum(1 for p in row_miss_pcts if p > 50.0),
            }
        )

        # Co-missingness clusters (exact identical missing masks among partially missing columns).
        partial_indices = [
            i for i, p in enumerate(col_pct_missing) if 0.0 < p < 100.0
        ]
        sig_groups: dict[bytes, list[int]] = {}
        for i in partial_indices:
            sig = mask_matrix[:, i].tobytes()
            sig_groups.setdefault(sig, []).append(i)

        for idxs in sig_groups.values():
            if len(idxs) >= 2:
                co_missing_clusters.append(
                    {
                        "table_name": table_name,
                        "variable_count": len(idxs),
                        "variables": [col_names_orig[i] for i in idxs],
                        "missing_count_shared": int(mask_matrix[:, idxs[0]].sum()),
                        "pct_missing_shared": round(col_pct_missing[idxs[0]], 4),
                    }
                )

        # High Jaccard co-missingness pairs.
        for a_pos in range(len(partial_indices)):
            i = partial_indices[a_pos]
            m_i = mask_matrix[:, i]
            for b_pos in range(a_pos + 1, len(partial_indices)):
                j = partial_indices[b_pos]
                m_j = mask_matrix[:, j]
                union = int(np.logical_or(m_i, m_j).sum())
                if union == 0:
                    continue
                inter = int(np.logical_and(m_i, m_j).sum())
                jacc = inter / union
                if jacc >= jaccard_thresh:
                    co_missing_pairs.append(
                        {
                            "table_name": table_name,
                            "variable_a": col_names_orig[i],
                            "variable_b": col_names_orig[j],
                            "jaccard_similarity": round(jacc, 4),
                            "both_missing_rows": inter,
                        }
                    )

    tier_counts: dict[str, int] = {
        "Complete": 0,
        "Low": 0,
        "Moderate": 0,
        "Substantial": 0,
        "High": 0,
        "Very high": 0,
    }
    for rec in variable_records:
        tier_counts[rec.missingness_tier] += 1

    var_quantiles = _compute_quantiles([r.pct_missing for r in variable_records])

    logger.info(
        "STAGE",
        f"Stage G completed: audited missingness across {len(variable_records)} variables "
        f"({len(co_missing_clusters)} exact co-missingness clusters).",
    )

    return {
        "variable_missingness": variable_records,
        "table_summaries": table_summaries,
        "tier_counts": tier_counts,
        "variable_missingness_quantiles": var_quantiles,
        "completely_missing_variables": [
            {"table_name": r.table_name, "column_name": r.original_column_name}
            for r in variable_records
            if r.is_completely_missing
        ],
        "co_missing_clusters": co_missing_clusters,
        "co_missing_high_jaccard_pairs": co_missing_pairs,
        "missingness_mechanism_note": (
            "DESCRIPTIVE_ONLY_NO_MCAR_MAR_MNAR_CLAIM_AND_NO_OUTCOME_CONDITIONED_ANALYSIS"
        ),
    }
