"""Stage C/E: Auditable reconciliation of outcome.during.hospitalization and DestinationDischarge."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

# Mutually exclusive reconciled disposition categories (preserving Unknown/Other distinctly from Transfers)
RECON_DEATH_CONCORDANT = "CONFIRMED_IN_HOSPITAL_DEATH_CONCORDANT"
RECON_DEATH_OUTCOME_ONLY = "DISCORDANT_DEATH_OUTCOME_ONLY"
RECON_DEATH_DESTINATION_ONLY = "DISCORDANT_DEATH_DESTINATION_ONLY"
RECON_ROUTINE_HOME = "CONFIRMED_ROUTINE_HOME_DISCHARGE"
RECON_FACILITY_TRANSFER = "ALIVE_HEALTHCARE_FACILITY_TRANSFER"
RECON_ALIVE_UNKNOWN_DEST = "ALIVE_UNKNOWN_DESTINATION"
RECON_ALIVE_OTHER_DEST = "ALIVE_OTHER_NON_ROUTINE_DESTINATION"
RECON_DAMA = "DISCHARGE_AGAINST_MEDICAL_ADVICE"
RECON_UNKNOWN_OUTCOME = "UNKNOWN_OR_UNMAPPED_OUTCOME"

RECONCILED_DISPOSITION_ORDER = (
    RECON_ROUTINE_HOME,
    RECON_DEATH_CONCORDANT,
    RECON_DEATH_OUTCOME_ONLY,
    RECON_DEATH_DESTINATION_ONLY,
    RECON_DAMA,
    RECON_FACILITY_TRANSFER,
    RECON_ALIVE_UNKNOWN_DEST,
    RECON_ALIVE_OTHER_DEST,
    RECON_UNKNOWN_OUTCOME,
)

DEATH_RECONCILED_STATES = {
    RECON_DEATH_CONCORDANT,
    RECON_DEATH_OUTCOME_ONLY,
    RECON_DEATH_DESTINATION_ONLY,
}

# Outcome tokens
_DEATH_TOKENS = {"dead", "death", "died", "deceased", "expired", "inhospitaldeath"}
_DAMA_TOKENS = {
    "dischargeagainstorder",
    "dischargeagainstmedicaladvice",
    "againstmedicaladvice",
    "againstorder",
    "dama",
    "ama",
    "autodischarge",
    "selfdischarge",
}
_ALIVE_TOKENS = {"alive", "survived", "cured", "improved", "dischargedalive", "discharged"}

# DestinationDischarge tokens (strictly preserving Unknown separately from HealthcareFacility!)
_HOME_TOKENS = {"home", "routine", "normal", "homeroutine"}
_TRANSFER_TOKENS = {
    "healthcarefacility",
    "transfer",
    "transferred",
    "otherfacility",
    "rehabilitation",
    "nursingfacility",
    "nursinghome",
    "hospice",
}
_UNKNOWN_STR_TOKENS = {"unknown", "unk", "missing", "na", "n/a", "null", "none", "?", "-", "--", "."}


def _compact(val: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", ("" if val is None else str(val)).strip().lower())


def parse_outcome_during_hospitalization(
    raw_val: Any,
    provisional_tokens: set[str],
) -> tuple[str, str]:
    """Parse outcome.during.hospitalization into (canonical_group, display_raw_token)."""
    raw = ("" if raw_val is None else str(raw_val)).strip()
    if raw == "":
        return "MISSING_BLANK", "<MISSING_BLANK>"
    low = raw.lower()
    if low in _UNKNOWN_STR_TOKENS or low in provisional_tokens:
        return "UNKNOWN_OR_MISSING_TOKEN", raw
    comp = _compact(raw)
    if comp in _DEATH_TOKENS:
        return "DEAD", raw
    if comp in _DAMA_TOKENS or "againstorder" in comp or "againstmedicaladvice" in comp:
        return "DAMA", raw
    if comp in _ALIVE_TOKENS:
        return "ALIVE", raw
    return "UNMAPPED_OUTCOME", raw


def parse_destination_discharge(
    raw_val: Any,
    provisional_tokens: set[str],
) -> tuple[str, str]:
    """Parse DestinationDischarge strictly without merging Unknown into HealthcareFacility."""
    raw = ("" if raw_val is None else str(raw_val)).strip()
    if raw == "":
        return "MISSING_BLANK", "<MISSING_BLANK>"
    low = raw.lower()
    if low in _UNKNOWN_STR_TOKENS or low in provisional_tokens:
        return "UNKNOWN_DEST", raw
    comp = _compact(raw)
    if comp in _DEATH_TOKENS:
        return "DIED_DEST", raw
    if comp in _HOME_TOKENS:
        return "HOME_DEST", raw
    if comp in _TRANSFER_TOKENS or comp.startswith("transfer") or comp.endswith("transfer"):
        return "FACILITY_TRANSFER_DEST", raw
    return "OTHER_NON_ROUTINE_DEST", raw


def reconcile_single_disposition(
    hosp_outcome_val: Any,
    dest_discharge_val: Any,
    provisional_tokens: set[str],
) -> dict[str, str]:
    """Apply explicit auditable adjudication rule across outcome.during.hospitalization and DestinationDischarge."""
    out_grp, out_tok = parse_outcome_during_hospitalization(hosp_outcome_val, provisional_tokens)
    dest_grp, dest_tok = parse_destination_discharge(dest_discharge_val, provisional_tokens)

    out_is_dead = out_grp == "DEAD"
    dest_is_died = dest_grp == "DIED_DEST"

    if out_is_dead and dest_is_died:
        state = RECON_DEATH_CONCORDANT
        rule = "Rule R1: Both outcome.during.hospitalization and DestinationDischarge report death."
    elif out_is_dead and not dest_is_died:
        state = RECON_DEATH_OUTCOME_ONLY
        rule = (
            "Rule R2 (Discordant): outcome.during.hospitalization reports death while "
            "DestinationDischarge does not report Died."
        )
    elif (not out_is_dead) and dest_is_died:
        state = RECON_DEATH_DESTINATION_ONLY
        rule = (
            "Rule R3 (Discordant): DestinationDischarge reports Died while "
            "outcome.during.hospitalization does not report Dead."
        )
    elif out_grp == "DAMA":
        state = RECON_DAMA
        rule = "Rule R4: outcome.during.hospitalization indicates DischargeAgainstOrder / DAMA."
    elif out_grp == "ALIVE":
        if dest_grp == "HOME_DEST":
            state = RECON_ROUTINE_HOME
            rule = "Rule R5: Alive in outcome.during.hospitalization and Home in DestinationDischarge."
        elif dest_grp == "FACILITY_TRANSFER_DEST":
            state = RECON_FACILITY_TRANSFER
            rule = "Rule R6: Alive with documented HealthcareFacility/transfer DestinationDischarge."
        elif dest_grp in {"UNKNOWN_DEST", "MISSING_BLANK"}:
            state = RECON_ALIVE_UNKNOWN_DEST
            rule = (
                "Rule R7: Alive with Unknown or blank DestinationDischarge "
                "(kept strictly separate from facility transfers)."
            )
        else:
            state = RECON_ALIVE_OTHER_DEST
            rule = "Rule R8: Alive with other documented non-routine DestinationDischarge."
    else:
        state = RECON_UNKNOWN_OUTCOME
        rule = "Rule R9: Unmapped or missing outcome.during.hospitalization without death code."

    return {
        "reconciled_state": state,
        "outcome_group": out_grp,
        "outcome_token": out_tok,
        "destination_group": dest_grp,
        "destination_token": dest_tok,
        "adjudication_rule": rule,
    }


def build_disposition_reconciliation_audit(
    hosp_vals: list[Any],
    dest_vals: list[Any],
    cohort_a_indices: list[int],
    provisional_tokens: set[str],
) -> dict[str, Any]:
    """Cross-tabulate raw disposition variables and quantify Phase 02 vs Phase 03 mortality discrepancies."""
    records = [
        reconcile_single_disposition(h, d, provisional_tokens)
        for h, d in zip(hosp_vals, dest_vals)
    ]
    cohort_a_set = set(cohort_a_indices)

    def _summarize_pool(pool_indices: list[int]) -> dict[str, Any]:
        crosstab_counter: Counter[tuple[str, str, str, str, str]] = Counter()
        state_counts: Counter[str] = Counter()
        death_outcome_col = 0
        death_dest_col = 0
        death_union = 0

        for idx in pool_indices:
            rec = records[idx]
            st = rec["reconciled_state"]
            state_counts[st] += 1
            crosstab_counter[
                (
                    rec["outcome_token"],
                    rec["destination_token"],
                    rec["outcome_group"],
                    rec["destination_group"],
                    st,
                )
            ] += 1
            if rec["outcome_group"] == "DEAD":
                death_outcome_col += 1
            if rec["destination_group"] == "DIED_DEST":
                death_dest_col += 1
            if st in DEATH_RECONCILED_STATES:
                death_union += 1

        crosstab_rows = [
            {
                "outcome_during_hospitalization": out_tok,
                "DestinationDischarge": dest_tok,
                "outcome_group": out_grp,
                "destination_group": dest_grp,
                "reconciled_state": st,
                "record_count": cnt,
            }
            for (out_tok, dest_tok, out_grp, dest_grp, st), cnt in sorted(
                crosstab_counter.items(), key=lambda kv: (-kv[1], kv[0])
            )
        ]

        return {
            "n_records": len(pool_indices),
            "crosstab": crosstab_rows,
            "state_counts": {st: state_counts.get(st, 0) for st in RECONCILED_DISPOSITION_ORDER},
            "mortality_reconciliation": {
                "death_count_outcome_column_only_phase02": death_outcome_col,
                "death_count_destination_column_only": death_dest_col,
                "death_count_concordant_both_columns": state_counts.get(RECON_DEATH_CONCORDANT, 0),
                "death_count_discordant_outcome_only": state_counts.get(RECON_DEATH_OUTCOME_ONLY, 0),
                "death_count_discordant_destination_only": state_counts.get(
                    RECON_DEATH_DESTINATION_ONLY, 0
                ),
                "death_count_union_either_source": death_union,
                "total_discordant_mortality_records": (
                    state_counts.get(RECON_DEATH_OUTCOME_ONLY, 0)
                    + state_counts.get(RECON_DEATH_DESTINATION_ONLY, 0)
                ),
            },
        }

    return {
        "per_record_reconciliation": records,
        "initial_dataset": _summarize_pool(list(range(len(records)))),
        "cohort_A": _summarize_pool([i for i in range(len(records)) if i in cohort_a_set]),
        "phase_02_vs_phase_03_discrepancy_explanation": (
            "Phase 02 evaluated in-hospital mortality strictly from outcome.during.hospitalization alone, "
            "whereas initial Phase 03 pooled outcome.during.hospitalization and DestinationDischarge into a single union flag "
            "and conflated Unknown DestinationDischarge with HealthcareFacility transfers. "
            "The reconciled pipeline preserves raw values, tracks discordant records separately via EX-08A/EX-08B, "
            "and strictly separates HealthcareFacility transfers (EX-10A) from Unknown/Other destinations (EX-10B)."
        ),
    }
