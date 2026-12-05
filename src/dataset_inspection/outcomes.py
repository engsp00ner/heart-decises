"""Stage F: Outcome validation, temporal origin diagnostics, multicategorical audit, and cross-horizon checks."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import norm

from dataset_inspection.config import InspectionConfig
from dataset_inspection.dictionary_schema import DictionaryEntry, VariableSchemaRecord
from dataset_inspection.governance import RestrictedSafeLogger
from dataset_inspection.inventory import LoadedTable

_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


@dataclass
class OutcomeAuditRecord:
    """Validation summary for a candidate readmission, mortality, disposition, or timing endpoint."""

    table_name: str
    exact_column_name: str
    outcome_domain: str
    outcome_type: str
    is_primary_candidate_endpoint: bool
    official_definition: str
    follow_up_starting_point: str
    observation_window: str
    documented_encoding: str
    readmission_specificity: str
    total_records: int
    positive_count: int | None
    negative_count: int | None
    alternative_discharge_count: int | None
    empty_missing_count: int
    provisional_missing_token_count: int
    total_missing_count: int
    unrecognized_code_count: int
    valid_outcome_denominator: int
    positive_prevalence: float | None
    wilson_ci_95_lower: float | None
    wilson_ci_95_upper: float | None
    ci_status: str
    category_breakdown: dict[str, int] | None = None
    continuous_summary: dict[str, float] | None = None
    inconsistencies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize outcome audit row for Table 4 and JSON reports."""
        return {
            "table_name": self.table_name,
            "exact_column_name": self.exact_column_name,
            "outcome_domain": self.outcome_domain,
            "outcome_type": self.outcome_type,
            "is_primary_candidate_endpoint": self.is_primary_candidate_endpoint,
            "official_definition": self.official_definition,
            "follow_up_starting_point": self.follow_up_starting_point,
            "observation_window": self.observation_window,
            "documented_encoding": self.documented_encoding,
            "readmission_specificity": self.readmission_specificity,
            "total_records": self.total_records,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "alternative_discharge_count": self.alternative_discharge_count,
            "empty_missing_count": self.empty_missing_count,
            "provisional_missing_token_count": self.provisional_missing_token_count,
            "total_missing_count": self.total_missing_count,
            "unrecognized_code_count": self.unrecognized_code_count,
            "valid_outcome_denominator": self.valid_outcome_denominator,
            "positive_prevalence": round(self.positive_prevalence, 6)
            if self.positive_prevalence is not None
            else None,
            "wilson_ci_95_lower": round(self.wilson_ci_95_lower, 6)
            if self.wilson_ci_95_lower is not None
            else None,
            "wilson_ci_95_upper": round(self.wilson_ci_95_upper, 6)
            if self.wilson_ci_95_upper is not None
            else None,
            "ci_status": self.ci_status,
            "category_breakdown": self.category_breakdown,
            "continuous_summary": self.continuous_summary,
            "inconsistencies": "; ".join(self.inconsistencies),
        }


def wilson_score_interval(
    successes: int,
    trials: int,
    confidence_level: float = 0.95,
) -> tuple[float, float] | None:
    """Compute Wilson score binomial confidence interval for independent observations."""
    if trials <= 0:
        return None
    z = float(norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))
    p_hat = successes / trials
    denom = 1.0 + (z * z) / trials
    center = (p_hat + (z * z) / (2.0 * trials)) / denom
    half_width = (
        z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * trials)) / trials)
    ) / denom
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _classify_outcome_domain(norm_name: str) -> tuple[str, str, str, bool] | None:
    """Identify candidate readmission, mortality, timing, and follow-up outcome variables."""
    is_timing = any(k in norm_name for k in ("time", "days_to", "days_from", "duration", "interval", "date"))

    if any(k in norm_name for k in ("readmission", "re_admission")):
        if is_timing and "28" not in norm_name and "3_month" not in norm_name and "6_month" not in norm_name:
            return ("readmission_timing", "continuous_timing", "Unspecified window", False)
        if "28" in norm_name:
            return ("28_day_readmission", "binary_or_categorical", "28 days", True)
        if "3_month" in norm_name or "90" in norm_name:
            return ("3_month_readmission", "binary_or_categorical", "3 months", False)
        if "6_month" in norm_name or "180" in norm_name:
            return ("6_month_readmission", "binary_or_categorical", "6 months", False)
        return ("other_readmission_outcome", "binary_or_categorical", "Unspecified", False)

    if any(k in norm_name for k in ("death", "mortality", "expired", "survival")):
        if is_timing and "28" not in norm_name and "3_month" not in norm_name and "6_month" not in norm_name:
            return ("mortality_timing", "continuous_timing", "Unspecified window", False)
        if "in_hospital" in norm_name or "hospitalization" in norm_name:
            return ("in_hospital_mortality", "binary_or_categorical", "During index hospitalization", False)
        if "28" in norm_name:
            return ("28_day_mortality", "binary_or_categorical", "28 days", False)
        if "3_month" in norm_name or "90" in norm_name:
            return ("3_month_mortality", "binary_or_categorical", "3 months", False)
        if "6_month" in norm_name or "180" in norm_name:
            return ("6_month_mortality", "binary_or_categorical", "6 months", False)
        return ("other_mortality_outcome", "binary_or_categorical", "Unspecified", False)

    if "outcome_during_hospitalization" in norm_name or norm_name == "hospital_outcome":
        return ("in_hospital_outcome", "multicategorical_in_hospital_outcome", "During index hospitalization", False)

    if any(k in norm_name for k in ("return_to_emergency", "ed_visit")):
        if is_timing:
            return ("ed_return_timing", "continuous_timing", "Unspecified window", False)
        return ("ed_return_outcome", "binary_or_categorical", "Follow-up period", False)

    if any(k in norm_name for k in ("follow_up", "followup")):
        return ("follow_up_completeness", "categorical_follow_up", "Follow-up period", False)

    return None


def _infer_follow_up_origin(dict_entry: DictionaryEntry | None) -> str:
    """Extract documented follow-up starting point strictly from the variable's own definition."""
    if dict_entry is None:
        return "UNSPECIFIED_NO_DICTIONARY_MATCH"
    def_low = dict_entry.definition.lower()
    if not def_low:
        return "AMBIGUOUS_IN_DICTIONARY_ORIGIN_UNSPECIFIED"

    if any(p in def_low for p in ("from admission", "since admission", "after admission")):
        return "Hospital admission (explicit in dictionary)"
    if any(p in def_low for p in ("after discharge", "from discharge", "since discharge", "post-discharge", "post discharge")):
        return "Hospital discharge (explicit in dictionary)"
    if "during hospitalization" in def_low or "during stay" in def_low:
        return "During index hospitalization (explicit in dictionary)"
    return "AMBIGUOUS_IN_DICTIONARY_ORIGIN_UNSPECIFIED"


def _infer_readmission_specificity(domain: str, dict_entry: DictionaryEntry | None) -> str:
    """Verify whether readmission is explicitly all-cause, HF-specific, or unplanned."""
    if "readmission" not in domain:
        return "NOT_APPLICABLE"
    if dict_entry is None:
        return "UNKNOWN_NOT_ESTABLISHED_IN_DOCUMENTATION"
    text = f"{dict_entry.definition} {dict_entry.documented_encoding}".lower()
    if "heart failure" in text or "hf-specific" in text or "hf specific" in text:
        return "HEART_FAILURE_SPECIFIC_DOCUMENTED"
    if "all-cause" in text or "all cause" in text:
        return "ALL_CAUSE_DOCUMENTED"
    if "unplanned" in text:
        return "UNPLANNED_DOCUMENTED"
    return "UNKNOWN_NOT_ESTABLISHED_IN_DOCUMENTATION"


def _decode_binary_series(
    raw_values: list[str],
    provisional_tokens: set[str],
    pos_tokens: set[str],
    neg_tokens: set[str],
) -> tuple[list[int | None], int, int, int]:
    """Decode binary outcome values without equating missing or unknown codes to negative."""
    decoded: list[int | None] = []
    empty_cnt = 0
    prov_cnt = 0
    unk_cnt = 0

    for raw in raw_values:
        val = raw.strip()
        if val == "":
            empty_cnt += 1
            decoded.append(None)
            continue
        low = val.lower()
        if low in provisional_tokens:
            prov_cnt += 1
            decoded.append(None)
            continue
        if low in pos_tokens:
            decoded.append(1)
        elif low in neg_tokens:
            decoded.append(0)
        else:
            unk_cnt += 1
            decoded.append(None)

    return decoded, empty_cnt, prov_cnt, unk_cnt


def _audit_multicategorical_in_hospital_outcome(
    raw_values: list[str],
    provisional_tokens: set[str],
    dict_entry: DictionaryEntry | None,
) -> tuple[list[str | None], dict[str, int], int, int, int]:
    """Parse multicategorical hospitalization outcome into 4 explicit clinical groups without binary coercion."""
    doc_enc = (dict_entry.documented_encoding if dict_entry else "").lower()
    doc_def = (dict_entry.definition if dict_entry else "").lower()
    doc_combined = f"{doc_enc} {doc_def}"
    numeric_zero_is_alive = "0" in doc_combined and any(w in doc_combined for w in ("alive", "survived", "discharge"))
    numeric_one_is_dead = "1" in doc_combined and any(w in doc_combined for w in ("dead", "death", "died"))

    alive_tokens = {"alive", "survived", "cured", "improved", "dischargedalive", "home", "discharged"}
    death_tokens = {"dead", "death", "died", "deceased", "expired", "inhospitaldeath"}
    alt_tokens = {
        "dischargeagainstorder",
        "dischargeagainstmedicaladvice",
        "againstmedicaladvice",
        "dama",
        "ama",
        "autodischarge",
        "transfer",
        "transferred",
        "otherfacility",
        "rehabilitation",
        "healthcarefacility",
        "nursingfacility",
        "other",
    }

    parsed_groups: list[str | None] = []
    breakdown: dict[str, int] = {
        "alive_at_discharge": 0,
        "in_hospital_death": 0,
        "transfer_or_alternative_discharge": 0,
        "unknown_or_unsupported_category": 0,
    }
    empty_cnt = 0
    prov_cnt = 0

    for raw in raw_values:
        val = raw.strip()
        if val == "":
            empty_cnt += 1
            parsed_groups.append(None)
            continue
        low = val.lower()
        if low in provisional_tokens:
            prov_cnt += 1
            parsed_groups.append(None)
            continue

        compact = re.sub(r"[^a-z0-9]+", "", low)
        if compact in alive_tokens or (numeric_zero_is_alive and low in {"0", "0.0"}):
            group = "alive_at_discharge"
        elif compact in death_tokens or (numeric_one_is_dead and low in {"1", "1.0"}):
            group = "in_hospital_death"
        elif (
            compact in alt_tokens
            or "againstorder" in compact
            or "againstmedicaladvice" in compact
            or compact.startswith("transfer")
            or compact.endswith("transfer")
        ):
            group = "transfer_or_alternative_discharge"
        else:
            group = "unknown_or_unsupported_category"

        breakdown[group] += 1
        parsed_groups.append(group)

    return (
        parsed_groups,
        breakdown,
        empty_cnt,
        prov_cnt,
        breakdown["unknown_or_unsupported_category"],
    )


def _summarize_floats(vals: list[float]) -> dict[str, float] | None:
    """Compute aggregate quartiles/min/max for numeric diagnostic vectors."""
    if not vals:
        return None
    arr = np.asarray(vals, dtype=float)
    return {
        "min": round(float(np.min(arr)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.median(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _evaluate_readmission_temporal_consistency(
    *,
    table: LoadedTable,
    schema_records: list[VariableSchemaRecord],
    r28: list[int | None] | None,
    r_time: list[float | None] | None,
    provisional_tokens: set[str],
) -> dict[str, Any] | None:
    """Test admission-origin vs discharge-origin hypotheses for 28-day readmission without overwriting data."""
    if r28 is None:
        return None

    los_rec = next(
        (
            rec
            for rec in schema_records
            if rec.table_name == table.table_name
            and rec.normalized_name in {"dischargeday", "discharge_day", "length_of_stay", "los"}
        ),
        None,
    )
    los_vals: list[float | None] | None = None
    if los_rec is not None:
        los_vals = []
        for raw in table.df[los_rec.internal_column_name].tolist():
            s = ("" if raw is None else str(raw)).strip()
            if s != "" and s.lower() not in provisional_tokens and _FLOAT_RE.match(s):
                los_vals.append(float(s))
            else:
                los_vals.append(None)

    pos_indices = [idx for idx, val in enumerate(r28) if val == 1]
    neg_indices = [idx for idx, val in enumerate(r28) if val == 0]

    n_r28_pos = len(pos_indices)
    n_r28_pos_with_timing = 0
    pos_t_le_28 = 0
    pos_t_gt_28 = 0
    pos_t_negative = 0

    n_r28_pos_with_timing_and_los = 0
    pos_delta_0_28 = 0
    pos_delta_gt_28 = 0
    pos_delta_negative = 0

    pos_t_vals: list[float] = []
    pos_los_vals: list[float] = []
    pos_delta_vals: list[float] = []

    if r_time is not None:
        for idx in pos_indices:
            t = r_time[idx]
            if t is None:
                continue
            n_r28_pos_with_timing += 1
            pos_t_vals.append(t)
            if t < 0:
                pos_t_negative += 1
            elif t <= 28.0:
                pos_t_le_28 += 1
            else:
                pos_t_gt_28 += 1

            if los_vals is not None and los_vals[idx] is not None:
                los = los_vals[idx]
                assert los is not None
                delta = t - los
                n_r28_pos_with_timing_and_los += 1
                pos_los_vals.append(los)
                pos_delta_vals.append(delta)
                if delta < 0:
                    pos_delta_negative += 1
                elif delta <= 28.0:
                    pos_delta_0_28 += 1
                else:
                    pos_delta_gt_28 += 1

    n_r28_neg_with_timing = 0
    neg_t_le_28 = 0
    neg_delta_0_28 = 0
    if r_time is not None:
        for idx in neg_indices:
            t = r_time[idx]
            if t is None:
                continue
            n_r28_neg_with_timing += 1
            if 0.0 <= t <= 28.0:
                neg_t_le_28 += 1
            if los_vals is not None and los_vals[idx] is not None:
                los = los_vals[idx]
                assert los is not None
                if 0.0 <= (t - los) <= 28.0:
                    neg_delta_0_28 += 1

    if r_time is None or n_r28_pos_with_timing == 0:
        empirical_diag = "INSUFFICIENT_PAIRED_TIMING_RECORDS"
    elif pos_t_gt_28 > 0 and n_r28_pos_with_timing_and_los > 0 and pos_delta_gt_28 == 0 and pos_delta_negative == 0:
        empirical_diag = "CONSISTENT_WITH_DISCHARGE_ORIGIN_NOT_ADMISSION_ORIGIN"
    elif pos_t_gt_28 == 0 and pos_delta_gt_28 == 0 and pos_delta_negative == 0 and pos_t_negative == 0:
        empirical_diag = "COMPATIBLE_WITH_BOTH_ADMISSION_AND_DISCHARGE_WINDOWS"
    elif pos_t_gt_28 == 0 and pos_t_negative == 0 and pos_delta_negative > 0:
        empirical_diag = "CONSISTENT_WITH_ADMISSION_ORIGIN_OR_SHORT_LOS_OFFSET"
    else:
        empirical_diag = "MIXED_OR_DISCORDANT_REQUIRES_RESEARCHER_RESOLUTION"

    return {
        "table_name": table.table_name,
        "primary_outcome_column": "re.admission.within.28.days",
        "timing_column": "re.admission.time..days.from.admission." if r_time is not None else None,
        "los_column": los_rec.original_column_name if los_rec is not None else None,
        "n_r28_positive": n_r28_pos,
        "n_r28_pos_with_timing": n_r28_pos_with_timing,
        "admission_origin_hypothesis": {
            "n_time_from_admission_0_to_28": pos_t_le_28,
            "n_time_from_admission_gt_28": pos_t_gt_28,
            "n_time_from_admission_negative": pos_t_negative,
        },
        "discharge_origin_hypothesis": {
            "n_paired_timing_and_los": n_r28_pos_with_timing_and_los,
            "n_delta_from_discharge_0_to_28": pos_delta_0_28,
            "n_delta_from_discharge_gt_28": pos_delta_gt_28,
            "n_delta_from_discharge_negative": pos_delta_negative,
        },
        "negative_label_audit": {
            "n_r28_neg_with_timing": n_r28_neg_with_timing,
            "n_r28_neg_time_from_admission_0_to_28": neg_t_le_28,
            "n_r28_neg_delta_from_discharge_0_to_28": neg_delta_0_28,
        },
        "positive_timing_summary": _summarize_floats(pos_t_vals),
        "positive_los_summary": _summarize_floats(pos_los_vals),
        "positive_delta_discharge_summary": _summarize_floats(pos_delta_vals),
        "empirical_origin_diagnostic": empirical_diag,
        "target_preservation_note": (
            "Primary target re.admission.within.28.days was NOT reconstructed or overwritten. "
            "28-day horizon is preserved; confirm origin semantics before Step 03."
        ),
    }


def _diagnose_cross_horizon_consistency(
    *,
    early_vals: list[int | None],
    late_vals: list[int | None],
    early_label: str,
    late_label: str,
    early_def: str,
    late_def: str,
    inhosp_groups: list[str | None] | None = None,
    m28: list[int | None] | None = None,
    m3m: list[int | None] | None = None,
    m6m: list[int | None] | None = None,
    r_time: list[float | None] | None = None,
) -> dict[str, Any]:
    """Compute complete 2x2 horizon contingency table and auxiliary diagnostics for discordant cases."""
    both_pos = 0
    contradictions = 0
    late_only = 0
    both_neg = 0
    early_pos_late_miss = 0
    early_miss_late_pos = 0
    discordant_indices: list[int] = []

    for idx, (e, l) in enumerate(zip(early_vals, late_vals)):
        if e == 1 and l == 1:
            both_pos += 1
        elif e == 1 and l == 0:
            contradictions += 1
            discordant_indices.append(idx)
        elif e == 0 and l == 1:
            late_only += 1
        elif e == 0 and l == 0:
            both_neg += 1
        elif e == 1 and l is None:
            early_pos_late_miss += 1
        elif e is None and l == 1:
            early_miss_late_pos += 1

    both_valid = both_pos + contradictions + late_only + both_neg
    def_says_within = ("within" in early_def.lower() and "within" in late_def.lower()) or (
        early_def == "UNDOCUMENTED" or late_def == "UNDOCUMENTED"
    )
    if both_pos > 0 and def_says_within:
        justification = (
            "CUMULATIVE_NESTING_SUPPORTED_EMPIRICALLY_AND_BY_NAMING "
            f"(both_positive_1_1={both_pos} confirms overlapping cumulative coding rather than mutually exclusive intervals)"
        )
    elif both_pos == 0 and contradictions > 0 and late_only > 0:
        justification = "POSSIBLE_NON_CUMULATIVE_INTERVAL_CODING_VERIFY_DEFINITIONS"
    else:
        justification = "CUMULATIVE_CHECK_CONDITIONAL_ON_SHARED_FOLLOW_UP_ORIGIN"

    disc_inhosp_death = 0
    disc_alt_discharge = 0
    disc_m28 = 0
    disc_m3m = 0
    disc_m6m = 0
    disc_times: list[float] = []

    for idx in discordant_indices:
        if inhosp_groups is not None:
            if inhosp_groups[idx] == "in_hospital_death":
                disc_inhosp_death += 1
            elif inhosp_groups[idx] == "transfer_or_alternative_discharge":
                disc_alt_discharge += 1
        if m28 is not None and m28[idx] == 1:
            disc_m28 += 1
        if m3m is not None and m3m[idx] == 1:
            disc_m3m += 1
        if m6m is not None and m6m[idx] == 1:
            disc_m6m += 1
        if r_time is not None and r_time[idx] is not None:
            disc_times.append(float(r_time[idx]))

    return {
        "check_name": f"{early_label} == 1 implies {late_label} == 1 (cumulative check)",
        "valid_pair_denominator": both_valid,
        "both_positive_1_1": both_pos,
        "contradiction_count": contradictions,
        "late_only_early0_late1": late_only,
        "both_negative_0_0": both_neg,
        "early_positive_late_missing_count": early_pos_late_miss,
        "early_missing_late_positive_count": early_miss_late_pos,
        "cumulative_check_justified_by_definition": justification,
        "discordant_diagnostics": {
            "discordant_with_in_hospital_death": disc_inhosp_death,
            "discordant_with_alternative_discharge": disc_alt_discharge,
            "discordant_with_28d_mortality": disc_m28,
            "discordant_with_3m_mortality": disc_m3m,
            "discordant_with_6m_mortality": disc_m6m,
            "discordant_with_valid_timing": len(disc_times),
            "discordant_timing_summary": _summarize_floats(disc_times),
        },
        "methodological_implications": (
            "Labels are preserved unaltered. Contradictions indicate distinct follow-up ascertainment, "
            "competing mortality/censoring, or source coding discrepancy; do NOT use 3m/6m labels to "
            "silently overwrite 28-day primary endpoints without researcher adjudication."
            if contradictions > 0
            else "No discordant early=1/late=0 records observed."
        ),
        "status": "CONSISTENT" if contradictions == 0 else "CONTRADICTION_DETECTED",
    }


def validate_outcomes(
    loaded_tables: list[LoadedTable],
    schema_records: list[VariableSchemaRecord],
    dictionary_index: dict[str, Any],
    identity_report: dict[str, Any],
    config: InspectionConfig,
    logger: RestrictedSafeLogger,
) -> dict[str, Any]:
    """Validate candidate outcomes, temporal origins, multicategorical outcomes, CIs, and horizon logic."""
    provisional_tokens = set(config.missingness.provisional_tokens)
    pos_tokens = set(config.outcomes.positive_tokens)
    neg_tokens = set(config.outcomes.negative_tokens)

    table_map = {t.table_name: t for t in loaded_tables if t.role != "data_dictionary"}
    patient_eval = identity_report["patient_identity_assessment"]
    patient_id_verified = bool(patient_eval["patient_id_verified"])
    repeated_per_patient = bool(patient_eval["repeated_records_per_patient"])

    audit_records: list[OutcomeAuditRecord] = []
    decoded_by_domain: dict[tuple[str, str], list[int | None]] = {}
    inhosp_groups_by_table: dict[str, list[str | None]] = {}
    timing_by_domain: dict[tuple[str, str], list[float | None]] = {}
    def_by_domain: dict[tuple[str, str], str] = {}

    for rec in schema_records:
        classified = _classify_outcome_domain(rec.normalized_name)
        if classified is None:
            continue
        domain, out_type, obs_window, is_primary = classified
        table = table_map.get(rec.table_name)
        if table is None:
            continue

        dict_entry: DictionaryEntry | None = (
            dictionary_index["by_exact"].get(rec.original_column_name)
            or dictionary_index["by_normalized"].get(rec.normalized_name)
        )
        raw_values = [("" if v is None else str(v)).strip() for v in table.df[rec.internal_column_name].tolist()]
        follow_up_origin = _infer_follow_up_origin(dict_entry)
        specificity = _infer_readmission_specificity(domain, dict_entry)
        official_def = dict_entry.definition if dict_entry and dict_entry.definition else "UNDOCUMENTED"
        doc_enc = dict_entry.documented_encoding if dict_entry and dict_entry.documented_encoding else "UNDOCUMENTED"
        def_by_domain[(rec.table_name, domain)] = official_def

        inconsistencies: list[str] = []
        if "28" in rec.normalized_name and "30" in official_def:
            inconsistencies.append("Column refers to 28-day window while definition mentions 30-day.")
        if dict_entry is None:
            inconsistencies.append("Outcome variable is not documented in local data dictionary.")

        if out_type == "continuous_timing":
            empty_cnt = 0
            prov_cnt = 0
            unk_cnt = 0
            parsed_nums: list[float] = []
            aligned_vals: list[float | None] = []
            for raw in raw_values:
                if raw == "":
                    empty_cnt += 1
                    aligned_vals.append(None)
                elif raw.lower() in provisional_tokens:
                    prov_cnt += 1
                    aligned_vals.append(None)
                elif _FLOAT_RE.match(raw):
                    val = float(raw)
                    parsed_nums.append(val)
                    aligned_vals.append(val)
                else:
                    unk_cnt += 1
                    aligned_vals.append(None)

            neg_time_count = sum(1 for x in parsed_nums if x < 0)
            if neg_time_count > 0:
                inconsistencies.append(f"Negative event timing values detected ({neg_time_count} records).")
            if unk_cnt > 0:
                inconsistencies.append(f"Non-numeric timing codes detected ({unk_cnt} records).")

            cont_summary = _summarize_floats(parsed_nums)
            if cont_summary is not None:
                cont_summary["negative_count"] = float(neg_time_count)

            timing_by_domain[(rec.table_name, domain)] = aligned_vals
            audit_records.append(
                OutcomeAuditRecord(
                    table_name=rec.table_name,
                    exact_column_name=rec.original_column_name,
                    outcome_domain=domain,
                    outcome_type=out_type,
                    is_primary_candidate_endpoint=is_primary,
                    official_definition=official_def,
                    follow_up_starting_point=follow_up_origin,
                    observation_window=obs_window,
                    documented_encoding=doc_enc,
                    readmission_specificity=specificity,
                    total_records=len(raw_values),
                    positive_count=None,
                    negative_count=None,
                    alternative_discharge_count=None,
                    empty_missing_count=empty_cnt,
                    provisional_missing_token_count=prov_cnt,
                    total_missing_count=empty_cnt + prov_cnt,
                    unrecognized_code_count=unk_cnt,
                    valid_outcome_denominator=len(parsed_nums),
                    positive_prevalence=None,
                    wilson_ci_95_lower=None,
                    wilson_ci_95_upper=None,
                    ci_status="NOT_APPLICABLE_CONTINUOUS_TIMING",
                    continuous_summary=cont_summary,
                    inconsistencies=inconsistencies,
                )
            )
            continue

        if out_type == "categorical_follow_up":
            empty_cnt = sum(1 for raw in raw_values if raw == "")
            prov_cnt = sum(1 for raw in raw_values if raw != "" and raw.lower() in provisional_tokens)
            total_miss = empty_cnt + prov_cnt
            valid_denom = len(raw_values) - total_miss
            audit_records.append(
                OutcomeAuditRecord(
                    table_name=rec.table_name,
                    exact_column_name=rec.original_column_name,
                    outcome_domain=domain,
                    outcome_type=out_type,
                    is_primary_candidate_endpoint=is_primary,
                    official_definition=official_def,
                    follow_up_starting_point=follow_up_origin,
                    observation_window=obs_window,
                    documented_encoding=doc_enc,
                    readmission_specificity=specificity,
                    total_records=len(raw_values),
                    positive_count=None,
                    negative_count=None,
                    alternative_discharge_count=None,
                    empty_missing_count=empty_cnt,
                    provisional_missing_token_count=prov_cnt,
                    total_missing_count=total_miss,
                    unrecognized_code_count=0,
                    valid_outcome_denominator=valid_denom,
                    positive_prevalence=None,
                    wilson_ci_95_lower=None,
                    wilson_ci_95_upper=None,
                    ci_status="NOT_APPLICABLE_CATEGORICAL_FOLLOW_UP",
                    inconsistencies=inconsistencies,
                )
            )
            continue

        if out_type == "multicategorical_in_hospital_outcome":
            parsed_groups, breakdown, empty_cnt, prov_cnt, unk_cnt = _audit_multicategorical_in_hospital_outcome(
                raw_values, provisional_tokens, dict_entry
            )
            inhosp_groups_by_table[rec.table_name] = parsed_groups
            # Also store binary death indicator ONLY for descriptive overlap (1 = death, 0 = alive/alt).
            decoded_by_domain[(rec.table_name, domain)] = [
                1 if g == "in_hospital_death" else (0 if g in {"alive_at_discharge", "transfer_or_alternative_discharge"} else None)
                for g in parsed_groups
            ]
            alive_cnt = breakdown["alive_at_discharge"]
            death_cnt = breakdown["in_hospital_death"]
            alt_cnt = breakdown["transfer_or_alternative_discharge"]
            valid_denom = alive_cnt + death_cnt + alt_cnt
            death_prev = (death_cnt / valid_denom) if valid_denom > 0 else None

            if alt_cnt > 0:
                inconsistencies.append(
                    f"Multicategorical hospitalization outcome includes {alt_cnt} transfer/alternative discharge records (NOT silently coerced to 0 or 1)."
                )
            if unk_cnt > 0:
                inconsistencies.append(
                    f"Unsupported/unrecognized in-hospital outcome categories ({unk_cnt} records); excluded from valid denominator."
                )

            if valid_denom == 0:
                ci_low, ci_high, ci_status = None, None, "UNAVAILABLE_ZERO_VALID_DENOMINATOR"
            elif not patient_id_verified:
                ci_low, ci_high, ci_status = None, None, "OMITTED_PATIENT_CLUSTERING_UNVERIFIED"
            elif repeated_per_patient:
                ci_low, ci_high, ci_status = None, None, "OMITTED_CLUSTERED_REQUIRES_CLUSTER_AWARE_CI"
            else:
                ci = wilson_score_interval(death_cnt, valid_denom, config.outcomes.confidence_level)
                ci_low, ci_high = (ci[0], ci[1]) if ci is not None else (None, None)
                ci_status = "WILSON_95_INDEPENDENT_JUSTIFIED"

            audit_records.append(
                OutcomeAuditRecord(
                    table_name=rec.table_name,
                    exact_column_name=rec.original_column_name,
                    outcome_domain=domain,
                    outcome_type=out_type,
                    is_primary_candidate_endpoint=False,
                    official_definition=official_def,
                    follow_up_starting_point=follow_up_origin,
                    observation_window=obs_window,
                    documented_encoding=doc_enc,
                    readmission_specificity="NOT_APPLICABLE",
                    total_records=len(raw_values),
                    positive_count=death_cnt,
                    negative_count=alive_cnt,
                    alternative_discharge_count=alt_cnt,
                    empty_missing_count=empty_cnt,
                    provisional_missing_token_count=prov_cnt,
                    total_missing_count=empty_cnt + prov_cnt,
                    unrecognized_code_count=unk_cnt,
                    valid_outcome_denominator=valid_denom,
                    positive_prevalence=death_prev,
                    wilson_ci_95_lower=ci_low,
                    wilson_ci_95_upper=ci_high,
                    ci_status=ci_status,
                    category_breakdown=breakdown,
                    inconsistencies=inconsistencies,
                )
            )
            continue

        decoded, empty_cnt, prov_cnt, unk_cnt = _decode_binary_series(
            raw_values,
            provisional_tokens,
            pos_tokens,
            neg_tokens,
        )
        decoded_by_domain[(rec.table_name, domain)] = decoded

        pos_cnt = sum(1 for v in decoded if v == 1)
        neg_cnt = sum(1 for v in decoded if v == 0)
        valid_denom = pos_cnt + neg_cnt
        prevalence = (pos_cnt / valid_denom) if valid_denom > 0 else None

        if domain == "28_day_readmission" and follow_up_origin.startswith("AMBIGUOUS"):
            inconsistencies.append(
                "Primary 28-day endpoint origin (admission vs discharge) is not explicitly specified in dictionary definition."
            )
        if unk_cnt > 0:
            inconsistencies.append(
                f"Unrecognized non-missing outcome codes detected ({unk_cnt} records); excluded from valid denominator."
            )
        if (empty_cnt + prov_cnt) > 0:
            inconsistencies.append(
                f"Missing outcomes ({empty_cnt + prov_cnt} records) kept separate from negative outcomes."
            )

        if valid_denom == 0:
            ci_low, ci_high = None, None
            ci_status = "UNAVAILABLE_ZERO_VALID_DENOMINATOR"
        elif not patient_id_verified:
            ci_low, ci_high = None, None
            ci_status = "OMITTED_PATIENT_CLUSTERING_UNVERIFIED"
            inconsistencies.append(
                "Wilson CI omitted: patient identity cannot be verified from dictionary or identifiers."
            )
        elif repeated_per_patient:
            ci_low, ci_high = None, None
            ci_status = "OMITTED_CLUSTERED_REQUIRES_CLUSTER_AWARE_CI"
            inconsistencies.append(
                "Wilson CI omitted: repeated records per patient detected; cluster-aware variance estimation required."
            )
        else:
            ci = wilson_score_interval(pos_cnt, valid_denom, config.outcomes.confidence_level)
            ci_low, ci_high = (ci[0], ci[1]) if ci is not None else (None, None)
            ci_status = "WILSON_95_INDEPENDENT_JUSTIFIED"

        audit_records.append(
            OutcomeAuditRecord(
                table_name=rec.table_name,
                exact_column_name=rec.original_column_name,
                outcome_domain=domain,
                outcome_type=out_type,
                is_primary_candidate_endpoint=is_primary,
                official_definition=official_def,
                follow_up_starting_point=follow_up_origin,
                observation_window=obs_window,
                documented_encoding=doc_enc,
                readmission_specificity=specificity,
                total_records=len(raw_values),
                positive_count=pos_cnt,
                negative_count=neg_cnt,
                alternative_discharge_count=None,
                empty_missing_count=empty_cnt,
                provisional_missing_token_count=prov_cnt,
                total_missing_count=empty_cnt + prov_cnt,
                unrecognized_code_count=unk_cnt,
                valid_outcome_denominator=valid_denom,
                positive_prevalence=prevalence,
                wilson_ci_95_lower=ci_low,
                wilson_ci_95_upper=ci_high,
                ci_status=ci_status,
                inconsistencies=inconsistencies,
            )
        )

    # Cross-horizon, temporal origin, and mortality overlap diagnostics per table.
    cross_horizon_checks: list[dict[str, Any]] = []
    mortality_readmission_overlap: list[dict[str, Any]] = []
    temporal_origin_diagnostics: list[dict[str, Any]] = []
    multicategorical_dispositions: list[dict[str, Any]] = []
    tables_with_outcomes = sorted({r.table_name for r in audit_records})

    for tbl in tables_with_outcomes:
        r28 = decoded_by_domain.get((tbl, "28_day_readmission"))
        r3m = decoded_by_domain.get((tbl, "3_month_readmission"))
        r6m = decoded_by_domain.get((tbl, "6_month_readmission"))
        m28 = decoded_by_domain.get((tbl, "28_day_mortality"))
        m3m = decoded_by_domain.get((tbl, "3_month_mortality"))
        m6m = decoded_by_domain.get((tbl, "6_month_mortality"))
        r_time = timing_by_domain.get((tbl, "readmission_timing"))
        inhosp_groups = inhosp_groups_by_table.get(tbl)

        if r28:
            t_diag = _evaluate_readmission_temporal_consistency(
                table=table_map[tbl],
                schema_records=schema_records,
                r28=r28,
                r_time=r_time,
                provisional_tokens=provisional_tokens,
            )
            if t_diag is not None:
                temporal_origin_diagnostics.append(t_diag)

        if r28 and r3m:
            cross_horizon_checks.append(
                {
                    "table_name": tbl,
                    **_diagnose_cross_horizon_consistency(
                        early_vals=r28,
                        late_vals=r3m,
                        early_label="28_day_readmission",
                        late_label="3_month_readmission",
                        early_def=def_by_domain.get((tbl, "28_day_readmission"), ""),
                        late_def=def_by_domain.get((tbl, "3_month_readmission"), ""),
                        inhosp_groups=inhosp_groups,
                        m28=m28,
                        m3m=m3m,
                        m6m=m6m,
                        r_time=r_time,
                    ),
                }
            )
        if r3m and r6m:
            cross_horizon_checks.append(
                {
                    "table_name": tbl,
                    **_diagnose_cross_horizon_consistency(
                        early_vals=r3m,
                        late_vals=r6m,
                        early_label="3_month_readmission",
                        late_label="6_month_readmission",
                        early_def=def_by_domain.get((tbl, "3_month_readmission"), ""),
                        late_def=def_by_domain.get((tbl, "6_month_readmission"), ""),
                        inhosp_groups=inhosp_groups,
                        m28=m28,
                        m3m=m3m,
                        m6m=m6m,
                        r_time=r_time,
                    ),
                }
            )
        if r28 and r6m:
            cross_horizon_checks.append(
                {
                    "table_name": tbl,
                    **_diagnose_cross_horizon_consistency(
                        early_vals=r28,
                        late_vals=r6m,
                        early_label="28_day_readmission",
                        late_label="6_month_readmission",
                        early_def=def_by_domain.get((tbl, "28_day_readmission"), ""),
                        late_def=def_by_domain.get((tbl, "6_month_readmission"), ""),
                        inhosp_groups=inhosp_groups,
                        m28=m28,
                        m3m=m3m,
                        m6m=m6m,
                        r_time=r_time,
                    ),
                }
            )

        if m28 and m3m:
            cross_horizon_checks.append(
                {
                    "table_name": tbl,
                    **_diagnose_cross_horizon_consistency(
                        early_vals=m28,
                        late_vals=m3m,
                        early_label="28_day_mortality",
                        late_label="3_month_mortality",
                        early_def=def_by_domain.get((tbl, "28_day_mortality"), ""),
                        late_def=def_by_domain.get((tbl, "3_month_mortality"), ""),
                    ),
                }
            )
        if m3m and m6m:
            cross_horizon_checks.append(
                {
                    "table_name": tbl,
                    **_diagnose_cross_horizon_consistency(
                        early_vals=m3m,
                        late_vals=m6m,
                        early_label="3_month_mortality",
                        late_label="6_month_mortality",
                        early_def=def_by_domain.get((tbl, "3_month_mortality"), ""),
                        late_def=def_by_domain.get((tbl, "6_month_mortality"), ""),
                    ),
                }
            )
        if m28 and m6m:
            cross_horizon_checks.append(
                {
                    "table_name": tbl,
                    **_diagnose_cross_horizon_consistency(
                        early_vals=m28,
                        late_vals=m6m,
                        early_label="28_day_mortality",
                        late_label="6_month_mortality",
                        early_def=def_by_domain.get((tbl, "28_day_mortality"), ""),
                        late_def=def_by_domain.get((tbl, "6_month_mortality"), ""),
                    ),
                }
            )

        # Multicategorical in-hospital outcome cross-tabulation vs 28-day readmission (NO exclusions).
        if inhosp_groups and r28:
            for grp in (
                "alive_at_discharge",
                "in_hospital_death",
                "transfer_or_alternative_discharge",
                "unknown_or_unsupported_category",
            ):
                cnt = sum(1 for g in inhosp_groups if g == grp)
                multicategorical_dispositions.append(
                    {
                        "table_name": tbl,
                        "in_hospital_group": grp,
                        "count": cnt,
                        "with_r28_1": sum(1 for g, r in zip(inhosp_groups, r28) if g == grp and r == 1),
                        "with_r28_0": sum(1 for g, r in zip(inhosp_groups, r28) if g == grp and r == 0),
                        "with_r28_missing": sum(1 for g, r in zip(inhosp_groups, r28) if g == grp and r is None),
                    }
                )

        # Mortality vs readmission competing-risk descriptive overlap.
        inhosp_bin = decoded_by_domain.get((tbl, "in_hospital_mortality")) or decoded_by_domain.get(
            (tbl, "in_hospital_outcome")
        )
        if inhosp_bin and r28:
            died_hosp = sum(1 for d in inhosp_bin if d == 1)
            mortality_readmission_overlap.append(
                {
                    "table_name": tbl,
                    "mortality_endpoint": "in_hospital_death",
                    "readmission_endpoint": "28_day_readmission",
                    "deceased_count": died_hosp,
                    "deceased_with_readmission_1": sum(
                        1 for d, r in zip(inhosp_bin, r28) if d == 1 and r == 1
                    ),
                    "deceased_with_readmission_0": sum(
                        1 for d, r in zip(inhosp_bin, r28) if d == 1 and r == 0
                    ),
                    "deceased_with_readmission_missing": sum(
                        1 for d, r in zip(inhosp_bin, r28) if d == 1 and r is None
                    ),
                }
            )
        if m28 and r28:
            d28 = sum(1 for d in m28 if d == 1)
            mortality_readmission_overlap.append(
                {
                    "table_name": tbl,
                    "mortality_endpoint": "28_day_mortality",
                    "readmission_endpoint": "28_day_readmission",
                    "deceased_count": d28,
                    "deceased_with_readmission_1": sum(
                        1 for d, r in zip(m28, r28) if d == 1 and r == 1
                    ),
                    "deceased_with_readmission_0": sum(
                        1 for d, r in zip(m28, r28) if d == 1 and r == 0
                    ),
                    "deceased_with_readmission_missing": sum(
                        1 for d, r in zip(m28, r28) if d == 1 and r is None
                    ),
                }
            )

    logger.info(
        "STAGE",
        f"Stage F completed: audited {len(audit_records)} candidate outcome columns, "
        f"{len(temporal_origin_diagnostics)} temporal diagnostics, and {len(cross_horizon_checks)} cross-horizon checks.",
    )

    return {
        "outcome_records": audit_records,
        "temporal_origin_diagnostics": temporal_origin_diagnostics,
        "cross_horizon_checks": cross_horizon_checks,
        "multicategorical_dispositions": multicategorical_dispositions,
        "mortality_readmission_overlap": mortality_readmission_overlap,
        "primary_endpoint_note": (
            "Primary candidate endpoint is 28-day hospital readmission "
            "(strictly preserved as 28-day without relabeling or target reconstruction; "
            "admission vs discharge zero-time must be verified against temporal diagnostics prior to Step 03)."
        ),
    }
