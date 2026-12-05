"""Stage H: Preliminary data quality, type integrity, and nuanced clinical interpretation audit."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from scipy.stats import skew

from dataset_inspection.config import InspectionConfig
from dataset_inspection.dictionary_schema import VariableSchemaRecord
from dataset_inspection.governance import RestrictedSafeLogger
from dataset_inspection.inventory import LoadedTable

_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_NUM_WITH_UNIT_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?\s*[a-zA-Z/%°]+$")
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M", "%d/%m/%Y", "%m/%d/%Y")


@dataclass
class DataQualityIssue:
    """Structured data quality finding with evidence summary, confidence, and clinical interpretation."""

    issue_id: str
    table_name: str
    column_name: str
    issue_category: str
    severity: str
    confidence_level: str
    finding_interpretation: str
    affected_count: int
    affected_pct: float
    evidence_summary: str
    clinical_reference_used: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue row for CSV and JSON outputs."""
        return {
            "issue_id": self.issue_id,
            "table_name": self.table_name,
            "column_name": self.column_name,
            "issue_category": self.issue_category,
            "severity": self.severity,
            "confidence_level": self.confidence_level,
            "finding_interpretation": self.finding_interpretation,
            "affected_count": self.affected_count,
            "affected_pct": round(self.affected_pct, 4),
            "evidence_summary": self.evidence_summary,
            "clinical_reference_used": self.clinical_reference_used,
        }


def _try_parse_date(val: str) -> datetime | None:
    """Parse common clinical date/datetime string formats."""
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(val, fmt)
        except ValueError:
            continue
    return None


def _matches_alias_token(norm_name: str, alias: str) -> bool:
    """Match normalized column names by full token boundaries rather than arbitrary substrings."""
    return (
        norm_name == alias
        or norm_name.startswith(alias + "_")
        or norm_name.endswith("_" + alias)
        or f"_{alias}_" in norm_name
    )


def _match_clinical_rule(
    norm_name: str,
    documented_unit: str,
    rules: dict[str, dict[str, Any]],
) -> tuple[str | None, dict[str, Any] | None, bool]:
    """Check if column matches a configured physiological domain and has a matching documented unit."""
    unit_low = documented_unit.strip().lower()
    for rule_name, rule in rules.items():
        aliases = [a.lower() for a in rule.get("aliases", [])]
        if any(_matches_alias_token(norm_name, a) for a in aliases):
            accepted = [u.lower() for u in rule.get("accepted_units", [])]
            unit_verified = bool(unit_low) and any(u == unit_low or u in unit_low for u in accepted)
            return rule_name, rule, unit_verified
    return None, None, False


def audit_data_quality(
    loaded_tables: list[LoadedTable],
    schema_records: list[VariableSchemaRecord],
    config: InspectionConfig,
    logger: RestrictedSafeLogger,
) -> dict[str, Any]:
    """Audit type anomalies, duplicates, unit-verified clinical bounds, and nuanced distributional flags."""
    provisional_tokens = set(config.missingness.provisional_tokens)
    table_map = {t.table_name: t for t in loaded_tables if t.role != "data_dictionary"}
    schema_by_table: dict[str, list[VariableSchemaRecord]] = {}
    for rec in schema_records:
        schema_by_table.setdefault(rec.table_name, []).append(rec)

    issues: list[DataQualityIssue] = []
    counter = 0

    def add_issue(
        table_name: str,
        column_name: str,
        category: str,
        severity: str,
        confidence: str,
        interpretation: str,
        affected_count: int,
        n_total: int,
        evidence: str,
        clinical_ref: str = "",
    ) -> None:
        nonlocal counter
        counter += 1
        pct = (affected_count / n_total * 100.0) if n_total > 0 else 0.0
        issues.append(
            DataQualityIssue(
                issue_id=f"DQ-{counter:04d}",
                table_name=table_name,
                column_name=column_name,
                issue_category=category,
                severity=severity,
                confidence_level=confidence,
                finding_interpretation=interpretation,
                affected_count=affected_count,
                affected_pct=pct,
                evidence_summary=evidence,
                clinical_reference_used=clinical_ref,
            )
        )

    clinical_sparse_domains = {
        "Comorbidities",
        "Medical history",
        "Clinical assessments",
        "Medication information",
        "Laboratory tests",
    }

    for table_name, table in table_map.items():
        recs = schema_by_table.get(table_name, [])
        col_hashes: dict[str, list[str]] = {}

        for rec in recs:
            raw_vals = [("" if v is None else str(v)).strip() for v in table.df[rec.internal_column_name].tolist()]
            non_missing = [v for v in raw_vals if v != "" and v.lower() not in provisional_tokens]
            n_total = len(raw_vals)
            n_non_missing = len(non_missing)
            if n_non_missing == 0:
                continue

            col_digest = hashlib.sha256("\x1f".join(raw_vals).encode("utf-8")).hexdigest()
            col_hashes.setdefault(col_digest, []).append(rec.original_column_name)

            # 1. Mixed types & numeric parse failures (plus inline unit-text contamination)
            if 0.0 < rec.numeric_parse_success_rate < 1.0:
                fail_count = sum(1 for v in non_missing if not _FLOAT_RE.match(v))
                unit_suffix_count = sum(1 for v in non_missing if _NUM_WITH_UNIT_RE.match(v))
                add_issue(
                    table_name,
                    rec.original_column_name,
                    "MIXED_DATA_TYPES",
                    "HIGH" if rec.numeric_parse_success_rate >= 0.5 else "MEDIUM",
                    "HIGH",
                    "TRUE_TYPE_CONTAMINATION_REQUIRES_PARSING_FIX",
                    fail_count,
                    n_total,
                    f"Numeric parse succeeded on {rec.numeric_parse_success_rate * 100:.1f}% of non-missing cells; {fail_count} failed numeric parsing.",
                )
                if unit_suffix_count > 0:
                    add_issue(
                        table_name,
                        rec.original_column_name,
                        "POTENTIAL_UNIT_INCONSISTENCY",
                        "HIGH",
                        "HIGH",
                        "INLINE_UNIT_TEXT_CONTAMINATION",
                        unit_suffix_count,
                        n_total,
                        f"Detected {unit_suffix_count} numeric values carrying inline unit suffixes in a numeric column.",
                    )

            # 2. Constant & near-constant variables (distinguishing low-prevalence clinical features from errors)
            val_counts = Counter(non_missing)
            if len(val_counts) == 1:
                is_clinical_sparse = rec.provisional_category in clinical_sparse_domains
                add_issue(
                    table_name,
                    rec.original_column_name,
                    "CONSTANT_COLUMN",
                    "INFO" if is_clinical_sparse else "MEDIUM",
                    "HIGH",
                    (
                        "LOW_PREVALENCE_OR_ZERO_VARIANCE_CLINICAL_OBSERVATION_NOT_DATA_ERROR"
                        if is_clinical_sparse
                        else "ZERO_VARIANCE_FEATURE_REVIEW_IN_STEP_03"
                    ),
                    n_non_missing,
                    n_total,
                    (
                        "Zero-variance clinical observation (all non-missing entries share 1 value; reflects cohort prevalence rather than data corruption)."
                        if is_clinical_sparse
                        else "Column takes only 1 distinct non-missing value; review utility prior to modeling."
                    ),
                )
            elif n_non_missing >= 20:
                top_freq = val_counts.most_common(1)[0][1] / n_non_missing
                if top_freq >= config.quality.near_constant_threshold:
                    is_clinical_sparse = rec.provisional_category in clinical_sparse_domains
                    add_issue(
                        table_name,
                        rec.original_column_name,
                        "NEAR_CONSTANT_COLUMN",
                        "INFO",
                        "HIGH",
                        (
                            "LOW_PREVALENCE_OR_ZERO_VARIANCE_CLINICAL_OBSERVATION_NOT_DATA_ERROR"
                            if is_clinical_sparse
                            else "NEAR_ZERO_VARIANCE_FEATURE_REVIEW_IN_STEP_03"
                        ),
                        val_counts.most_common(1)[0][1],
                        n_total,
                        f"Dominant value accounts for {top_freq * 100:.2f}% of non-missing observations (low-prevalence observation, not automatically a data error).",
                    )

            # 3. Categorical encoding & formatting checks
            # Do NOT flag valid descriptive categorical strings (e.g. Emergency / Non-emergency) as errors.
            lower_distinct = {v.lower() for v in val_counts}
            has_numeric_bool = bool(lower_distinct & {"0", "1", "0.0", "1.0"})
            has_text_bool = bool(lower_distinct & {"yes", "no", "true", "false", "y", "n"})
            if has_numeric_bool and has_text_bool:
                add_issue(
                    table_name,
                    rec.original_column_name,
                    "NON_STANDARD_CATEGORICAL_OR_BINARY_ENCODING",
                    "MEDIUM",
                    "HIGH",
                    "MIXED_NUMERIC_AND_TEXT_BOOLEAN_TOKENS",
                    n_non_missing,
                    n_total,
                    "Column mixes numeric {0, 1} and textual boolean tokens within the same variable.",
                )
            elif "0=no" in rec.documented_encoding.lower() and "1=yes" in rec.documented_encoding.lower():
                if not lower_distinct <= {"0", "1", "0.0", "1.0"}:
                    add_issue(
                        table_name,
                        rec.original_column_name,
                        "NON_STANDARD_CATEGORICAL_OR_BINARY_ENCODING",
                        "MEDIUM",
                        "HIGH",
                        "DOCUMENTED_0_1_VARIABLE_HAS_UNEXPECTED_CODES",
                        n_non_missing,
                        n_total,
                        "Dictionary documents 0/1 binary encoding, but observed values include tokens outside {0, 1}.",
                    )

            if len(val_counts) > len(lower_distinct):
                variant_diff = len(val_counts) - len(lower_distinct)
                add_issue(
                    table_name,
                    rec.original_column_name,
                    "UNEXPECTED_CATEGORICAL_VALUE",
                    "LOW",
                    "HIGH",
                    "CASE_VARIANT_NORMALIZATION_NEEDED",
                    variant_diff,
                    n_total,
                    f"Detected {variant_diff} case-inconsistent categorical level variants.",
                )

            ws_count = sum(
                1
                for v in table.df[rec.internal_column_name].tolist()
                if isinstance(v, str) and v != v.strip() and v.strip() != ""
            )
            if ws_count > 0:
                add_issue(
                    table_name,
                    rec.original_column_name,
                    "UNEXPECTED_CATEGORICAL_VALUE",
                    "LOW",
                    "HIGH",
                    "WHITESPACE_TRIMMING_NEEDED",
                    ws_count,
                    n_total,
                    f"Detected {ws_count} cells with leading or trailing whitespace.",
                )

            # 4. Date format & year bounds check
            if rec.inferred_data_type == "datetime" or any(k in rec.normalized_name for k in ("date", "_dt", "timestamp")):
                parsed_dates = [_try_parse_date(v) for v in non_missing]
                invalid_cnt = sum(1 for d in parsed_dates if d is None)
                if invalid_cnt > 0:
                    add_issue(
                        table_name,
                        rec.original_column_name,
                        "INVALID_DATE_FORMAT",
                        "HIGH",
                        "HIGH",
                        "TRUE_DATE_PARSE_FAILURE",
                        invalid_cnt,
                        n_total,
                        f"{invalid_cnt} non-missing values failed standard date format parsing.",
                    )
                bad_year_cnt = sum(
                    1
                    for d in parsed_dates
                    if d is not None and (d.year < config.quality.min_date_year or d.year > config.quality.max_date_year)
                )
                if bad_year_cnt > 0:
                    add_issue(
                        table_name,
                        rec.original_column_name,
                        "IMPLAUSIBLE_DATE_YEAR",
                        "HIGH",
                        "HIGH",
                        "TRUE_IMPLAUSIBLE_CALENDAR_YEAR",
                        bad_year_cnt,
                        n_total,
                        f"{bad_year_cnt} parsed dates fall outside [{config.quality.min_date_year}, {config.quality.max_date_year}].",
                    )

            # 5. Numeric clinical plausibility (ONLY when unit is documented) vs statistical tails
            parsed_nums = [float(v) for v in non_missing if _FLOAT_RE.match(v)]
            if len(parsed_nums) >= 5:
                arr = np.asarray(parsed_nums, dtype=float)
                rule_name, rule, unit_verified = _match_clinical_rule(
                    rec.normalized_name, rec.documented_unit, config.quality.clinical_reference_ranges
                )
                if rule is not None:
                    if unit_verified:
                        r_min = float(rule["min"])
                        r_max = float(rule["max"])
                        impossible_cnt = int(np.sum((arr < r_min) | (arr > r_max)))
                        if impossible_cnt > 0:
                            add_issue(
                                table_name,
                                rec.original_column_name,
                                "POTENTIALLY_IMPOSSIBLE_CLINICAL_VALUE",
                                "HIGH",
                                "HIGH",
                                "PHYSIOLOGICALLY_IMPOSSIBLE_UNDER_DOCUMENTED_UNIT",
                                impossible_cnt,
                                n_total,
                                f"{impossible_cnt} values fall outside unit-verified bounds [{r_min}, {r_max}] ({rec.documented_unit}).",
                                clinical_ref=str(rule.get("reference", rule_name)),
                            )
                    else:
                        add_issue(
                            table_name,
                            rec.original_column_name,
                            "UNDOCUMENTED_UNIT_CLINICAL_RANGE_SKIPPED",
                            "INFO",
                            "LOW",
                            "CLINICAL_BOUNDS_SKIPPED_DUE_TO_MISSING_UNIT",
                            0,
                            n_total,
                            f"Clinical plausibility range check skipped for '{rule_name}' because measurement unit is undocumented.",
                        )

                # Separate statistical tail check (3xIQR + skewness) — NOT treated as data errors
                if len(set(parsed_nums)) > 5 and rec.inferred_data_type in {"continuous_numeric", "integer", "numeric_with_parse_failures"}:
                    q1, q3 = np.percentile(arr, [25, 75])
                    iqr = float(q3 - q1)
                    if iqr > 0:
                        k = config.quality.iqr_extreme_multiplier
                        ext_cnt = int(np.sum((arr < q1 - k * iqr) | (arr > q3 + k * iqr)))
                        if ext_cnt > 0:
                            skew_val = float(skew(arr)) if np.std(arr) > 0 else 0.0
                            add_issue(
                                table_name,
                                rec.original_column_name,
                                "STATISTICAL_EXTREME_VALUE",
                                "INFO",
                                "MEDIUM",
                                "HEAVY_TAILED_BIOMARKER_OR_STATISTICAL_TAIL_NOT_DATA_ERROR",
                                ext_cnt,
                                n_total,
                                f"{ext_cnt} values lie beyond Q1/Q3 +/- {k}xIQR (skewness={skew_val:.2f}). Expected in skewed clinical biomarkers; do NOT automatically treat as errors or clip.",
                            )

                # Dynamic range check (>1000x span): informational for wide-dynamic-range biomarkers
                pos_arr = arr[arr > 0]
                if len(pos_arr) >= 10:
                    p01 = float(np.percentile(pos_arr, 1))
                    p99 = float(np.percentile(pos_arr, 99))
                    if p01 > 0 and (p99 / p01) > config.quality.unit_magnitude_ratio_threshold:
                        add_issue(
                            table_name,
                            rec.original_column_name,
                            "POTENTIAL_UNIT_INCONSISTENCY",
                            "INFO",
                            "LOW",
                            "WIDE_DYNAMIC_RANGE_BIOMARKER_NOT_AUTOMATIC_UNIT_ERROR",
                            len(pos_arr),
                            n_total,
                            f"99th/1st percentile positive span exceeds {config.quality.unit_magnitude_ratio_threshold:g}x (documented unit: {rec.documented_unit or 'UNDOCUMENTED'}). Physiologically plausible for skewed biomarkers (e.g., BNP, troponin, transaminases); confirm uniform unit in dictionary rather than treating as error.",
                        )

            # 6. High cardinality & identifier-like columns outside designated Identifier category
            if rec.provisional_category != "Identifiers" and rec.inferred_data_type == "categorical_or_text":
                uniq_ratio = rec.n_distinct_values / n_non_missing if n_non_missing > 0 else 0.0
                if (
                    rec.n_distinct_values > config.quality.high_cardinality_unique_count
                    and uniq_ratio > config.quality.high_cardinality_unique_ratio
                ):
                    add_issue(
                        table_name,
                        rec.original_column_name,
                        "HIGH_CARDINALITY_VARIABLE",
                        "MEDIUM",
                        "HIGH",
                        "HIGH_CARDINALITY_CATEGORICAL_REVIEW_ENCODING",
                        rec.n_distinct_values,
                        n_total,
                        f"Categorical/text column has {rec.n_distinct_values} distinct values ({uniq_ratio * 100:.1f}% unique).",
                    )
            if (
                rec.provisional_category != "Identifiers"
                and n_non_missing >= 20
                and rec.n_distinct_values == n_non_missing
                and rec.inferred_data_type in {"integer", "categorical_or_text"}
            ):
                add_issue(
                    table_name,
                    rec.original_column_name,
                    "IDENTIFIER_LIKE_VARIABLE",
                    "MEDIUM",
                    "MEDIUM",
                    "UNIQUE_VALUES_OUTSIDE_IDENTIFIER_CATEGORY",
                    n_non_missing,
                    n_total,
                    "100% unique non-missing integer/text values outside designated Identifier category.",
                )

        # 7. Suspicious duplicate columns within the same table
        for cols in col_hashes.values():
            if len(cols) > 1:
                add_issue(
                    table_name,
                    ", ".join(cols),
                    "SUSPICIOUS_DUPLICATE_COLUMN",
                    "HIGH",
                    "HIGH",
                    "TRUE_REDUNDANT_DUPLICATE_COLUMN",
                    table.row_count,
                    table.row_count,
                    f"Columns contain identical normalized value sequences across all rows ({len(cols)} columns).",
                )

    by_category = dict(Counter(i.issue_category for i in issues))
    by_severity = dict(Counter(i.severity for i in issues))

    logger.info(
        "STAGE",
        f"Stage H completed: logged {len(issues)} data quality findings across {len(table_map)} tables.",
    )

    return {
        "quality_issues": issues,
        "summary_by_category": by_category,
        "summary_by_severity": by_severity,
    }
