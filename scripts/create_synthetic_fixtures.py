"""Deterministic synthetic Zigong-like and edge-case fixture generator for Phase 02 testing."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import openpyxl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_ROOT = PROJECT_ROOT / "tests" / "fixtures"


def _write_csv(path: Path, headers: list[str], rows: list[list[object]], delimiter: str = ",") -> None:
    """Write a deterministic UTF-8 CSV/TSV fixture file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=delimiter)
        writer.writerow(headers)
        for row in rows:
            writer.writerow(row)


def build_synthetic_zigong(target_dir: Path, seed: int = 42) -> None:
    """Generate synthetic Zigong-like clinical, medication, dictionary, and Excel fixtures."""
    rng = random.Random(seed)
    target_dir.mkdir(parents=True, exist_ok=True)

    headers = [
        "inpatient.number",
        "age",
        "gender",
        "BMI",
        "systolic.blood.pressure",
        "heart.rate",
        "temperature",
        "LVEF",
        "NYHA.cardiac.function.classification",
        "creatinine.enzymatic.method",
        "BNP",
        "troponin",
        "prothrombin.time",
        "white.blood.cell",
        "lactate",
        "provisional.missing.lab",
        "diabetes",
        "hypertension",
        "rare.comorbidity",
        "liver.disease",
        "congestive.heart.failure",
        "leukemia",
        "admission.date",
        "admission.way",
        "admission.ward",
        "discharge.department",
        "dischargeDay",
        "DestinationDischarge",
        "outcome.during.hospitalization",
        "re.admission.within.28.days",
        "re.admission.within.3.months",
        "re.admission.within.6.months",
        "death.within.28.days",
        "death.within.3.months",
        "death.within.6.months",
        "re.admission.time..days.from.admission.",
        "follow.up.status",
        "LVEF.duplicate.copy",
        "undocumented.mystery.field",
        "unusual.binary.flag",
    ]

    n_rows = 120
    rows: list[list[object]] = []
    hosp_ids: list[str] = []

    for i in range(n_rows):
        if i in {10, 11}:
            hosp_id = "SYNTH-HOSP-0001"
        elif i in {20, 21}:
            hosp_id = "SYNTH-HOSP-0002"
        elif i in {98, 99}:
            hosp_id = ""
        else:
            hosp_id = f"SYNTH-HOSP-{1000 + i}"
        hosp_ids.append(hosp_id)

        age_val: object = rng.randint(45, 92)
        if i == 5:
            age_val = -5  # Impossible negative age (unit-verified)
        elif i == 6:
            age_val = 150  # Impossible age > 120

        gender_val = "Male" if i % 2 == 0 else "Female"
        if i == 3:
            gender_val = "male"
        elif i == 4:
            gender_val = " Female "

        bmi_val = round(rng.uniform(18.0, 34.0), 1)
        sbp_val = rng.randint(95, 165)
        hr_val = rng.randint(58, 118)
        temp_val = round(rng.uniform(36.1, 37.8), 1)
        if i == 7:
            temp_val = 98.6  # Undocumented unit -> clinical bounds skipped

        lvef_val: object = "" if i % 4 == 0 else rng.randint(25, 65)
        nyha_val = rng.choice(["II", "III", "IV"])

        creat_val: object = round(rng.uniform(60.0, 160.0), 1)
        if i == 8:
            creat_val = "120 umol/L"  # Mixed type + inline unit
        elif i == 9:
            creat_val = 950.0  # Heavy-tailed extreme (>3xIQR)

        # Wide dynamic range biomarker (BNP) + exact co-missingness with troponin
        bnp_missing = (i % 9 < 5)
        bnp_val: object = "" if bnp_missing else round(rng.uniform(150.0, 2200.0), 1)
        if not bnp_missing and i in {15, 16}:
            bnp_val = 12.0  # Low normal baseline BNP
        elif not bnp_missing and i in {17, 24}:
            bnp_val = 32000.0  # Acute decompensated HF peak BNP (>1000x span)
        trop_val: object = "" if bnp_missing else round(rng.uniform(0.01, 0.90), 3)

        pt_val = round(rng.uniform(10.5, 18.5), 1)
        wbc_val = round(rng.uniform(4.0, 14.0), 2)
        lactate_val = ""  # 100% missing

        if i % 10 == 0:
            prov_lab: object = "?"
        elif i % 10 == 1:
            prov_lab = "Unknown"
        elif i % 10 == 2:
            prov_lab = "N/A"
        elif i % 10 == 3:
            prov_lab = ""
        else:
            prov_lab = round(rng.uniform(3.5, 5.2), 2)

        diabetes = 1 if rng.random() < 0.30 else 0
        hypertension = 1  # Constant clinical comorbidity (0-variance observation)
        rare_comorb = 1 if i == 0 else 0  # Near-constant clinical comorbidity
        liver_dis = 1 if i % 15 == 0 else 0
        chf_comorb = 1 if i % 2 == 0 else 0
        leukemia_comorb = 0  # Zero prevalence Charlson comorbidity

        month = (i % 12) + 1
        day = (i % 28) + 1
        adm_date = f"2018-{month:02d}-{day:02d}"
        if i in {12, 13}:
            adm_date = "invalid-date"
        elif i == 14:
            adm_date = "1850-01-01"

        adm_way = "Emergency" if i % 3 == 0 else "Non-emergency"
        ward = rng.choice(["Cardiology", "General Medicine", "ICU"])
        disch_dept = rng.choice(["Cardiology", "General Medicine"])
        discharge_day = rng.randint(4, 14)
        if i == 3:
            discharge_day = 10
        dest_discharge = "Home" if i not in {40, 41} else "Died"
        if i in {38, 39, 43}:
            dest_discharge = "HealthcareFacility"

        in_hosp_out: object = "Alive"
        if i in {40, 41}:
            in_hosp_out = "Dead"
        elif i in {38, 39, 43}:
            in_hosp_out = "DischargeAgainstOrder"
        elif i == 42:
            in_hosp_out = "UnmappedStatusCode"

        r28: object = "1" if i < 18 else "0"
        r3m: object = "1" if i < 30 else "0"
        r6m: object = "1" if i < 45 else "0"
        if i == 15:
            r3m = "0"  # Cross-horizon contradiction: 28d=1, 3m=0
        if i in {90, 91}:
            r28 = ""
        if i == 92:
            r28 = "9"

        d28: object = "1" if i in {15, 50, 51, 52} else "0"
        d3m: object = "1" if i in {15, 50, 51, 52, 53, 54} else "0"
        d6m: object = "1" if i in {15, 50, 51, 52, 53, 54, 55, 56} else "0"
        if i in {40, 41}:
            r28 = ""  # In-hospital death
        if i == 41:
            d28 = "1"

        r_time: object = ""
        if r28 == "1":
            r_time = rng.randint(3, 27)
            if i == 2:
                r_time = -2
            elif i == 3:
                r_time = 32  # 32 days from admission, LOS=10 -> 22 days from discharge!
        elif r6m == "1":
            r_time = rng.randint(29, 175)

        follow_up = "Completed" if i % 6 != 0 else "Lost"
        lvef_copy = lvef_val
        mystery = round(rng.uniform(1.0, 10.0), 2)
        unusual_bin = "alpha" if i % 3 == 0 else "beta"

        rows.append(
            [
                hosp_id,
                age_val,
                gender_val,
                bmi_val,
                sbp_val,
                hr_val,
                temp_val,
                lvef_val,
                nyha_val,
                creat_val,
                bnp_val,
                trop_val,
                pt_val,
                wbc_val,
                lactate_val,
                prov_lab,
                diabetes,
                hypertension,
                rare_comorb,
                liver_dis,
                chf_comorb,
                leukemia_comorb,
                adm_date,
                adm_way,
                ward,
                disch_dept,
                discharge_day,
                dest_discharge,
                in_hosp_out,
                r28,
                r3m,
                r6m,
                d28,
                d3m,
                d6m,
                r_time,
                follow_up,
                lvef_copy,
                mystery,
                unusual_bin,
            ]
        )

    rows[-1] = list(rows[-2])
    _write_csv(target_dir / "dat.csv", headers, rows)

    med_headers = ["inpatient.number", "Drug_name", "dose_mg", "frequency"]
    med_rows: list[list[object]] = []
    drugs = ["Furosemide", "Spironolactone", "Metoprolol", "Enalapril", "Digoxin"]
    for h_id in hosp_ids[:60]:
        if not h_id:
            continue
        for d_idx in range(2):
            med_rows.append([h_id, drugs[(len(med_rows) + d_idx) % len(drugs)], 20 + d_idx * 5, "QD"])
    med_rows.append(["SYNTH-HOSP-UNMATCHED-1", "Furosemide", 40, "BID"])
    med_rows.append(["SYNTH-HOSP-UNMATCHED-2", "Digoxin", 0.25, "QD"])
    med_rows.append(["SYNTH-HOSP-UNMATCHED-3", "Metoprolol", 25, "BID"])
    _write_csv(target_dir / "dat_md.csv", med_headers, med_rows)

    # Dictionary matching official Zigong semantics (e.g. inpatient.number = "The patient unique ID",
    # embedded units/timing inside definitions, comorbidities, labs, admin, and outcome encodings)
    dict_headers = ["Variable", "Definition", "Unit", "Timing", "Encoding", "Category"]
    dict_rows = [
        ["inpatient.number", "The patient unique ID", "", "", "Unique string identifier", ""],
        ["age", "Patient age at admission", "years", "At admission", "Continuous integer", ""],
        ["gender", "Biological sex", "", "At admission", "Male / Female", ""],
        ["BMI", "Body mass index (kg/m2) at admission", "", "", "Continuous float", ""],
        ["systolic.blood.pressure", "Systolic blood pressure (mmHg) measured at admission", "", "", "Continuous integer", ""],
        ["heart.rate", "Heart rate (bpm) measured at admission", "", "", "Continuous integer", ""],
        ["temperature", "Body temperature (unit intentionally omitted in fixture)", "", "At admission", "Continuous float", ""],
        ["LVEF", "Left ventricular ejection fraction (%)", "%", "In-hospital echocardiography", "0-100%", ""],
        ["NYHA.cardiac.function.classification", "NYHA heart failure functional class", "", "At admission", "I / II / III / IV", ""],
        ["creatinine.enzymatic.method", "Serum creatinine measured in hospital", "", "", "Numeric", ""],
        ["BNP", "Brain natriuretic peptide", "pg/mL", "", "Numeric", ""],
        ["troponin", "Cardiac troponin", "ng/mL", "", "Numeric", ""],
        ["prothrombin.time", "Prothrombin time (seconds) coagulation test measured at admission", "", "", "Numeric", ""],
        ["white.blood.cell", "White blood cell count (10^9/L) measured at admission", "", "", "Numeric", ""],
        ["diabetes", "Comorbid diabetes mellitus", "", "At admission", "0=No, 1=Yes", ""],
        ["hypertension", "Comorbid hypertension", "", "At admission", "0=No, 1=Yes", ""],
        ["liver.disease", "Moderate to severe liver disease (Charlson comorbidity)", "", "", "0=No, 1=Yes", ""],
        ["congestive.heart.failure", "Congestive heart failure comorbidity indicator", "", "", "0=No, 1=Yes", ""],
        ["leukemia", "Comorbid blood malignancy / leukemia", "", "", "0=No, 1=Yes", ""],
        ["admission.date", "Hospital admission calendar date", "", "At admission", "YYYY-MM-DD", ""],
        ["admission.way", "Route of admission", "", "At admission", "Emergency / Non-emergency", ""],
        ["discharge.department", "Department at hospital discharge", "", "At discharge", "Text label", ""],
        ["dischargeDay", "Length of hospital stay in days", "days", "At discharge", "Continuous integer", ""],
        ["DestinationDischarge", "Destination discharge location after hospitalization", "", "At discharge", "Home / HealthcareFacility / Died", ""],
        ["outcome.during.hospitalization", "Vital status during index hospitalization", "", "During stay", "Alive / Dead / DischargeAgainstOrder", ""],
        ["re.admission.within.28.days", "Re-admission within 28 days", "", "Post-discharge", "0=No, 1=Yes", ""],
        ["re.admission.within.3.months", "Re-admission within 3 months", "", "Post-discharge", "0=No, 1=Yes", ""],
        ["re.admission.within.6.months", "Re-admission within 6 months", "", "Post-discharge", "0=No, 1=Yes", ""],
        ["death.within.28.days", "Mortality within 28 days after discharge", "", "Post-discharge", "0=No, 1=Yes", ""],
        ["death.within.3.months", "Mortality within 3 months after discharge", "", "Post-discharge", "0=No, 1=Yes", ""],
        ["death.within.6.months", "Mortality within 6 months after discharge", "", "Post-discharge", "0=No, 1=Yes", ""],
        ["re.admission.time..days.from.admission.", "Days from admission to readmission", "days", "Post-discharge", "Numeric days", ""],
        ["follow.up.status", "Post-discharge telephone follow-up completion status", "", "Post-discharge", "Completed / Lost", ""],
    ]
    _write_csv(target_dir / "dat_dictionary.csv", dict_headers, dict_rows)

    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "scores"
    ws1.append(["inpatient.number", "charlson_index", "gcs_score"])
    for idx, h_id in enumerate(hosp_ids[:40]):
        if h_id:
            ws1.append([h_id, (idx % 6) + 1, 15 - (idx % 3)])
    ws2 = wb.create_sheet("notes_meta")
    ws2.append(["variable_note", "source"])
    ws2.append(["Synthetic clinical frailty check", "Test fixture"])
    wb.save(target_dir / "supplementary_scores.xlsx")

    (target_dir / "README_SYNTHETIC.txt").write_text(
        "SYNTHETIC FIXTURE FOR PHASE 02 SOFTWARE VERIFICATION ONLY.\n"
        "Not derived from restricted PhysioNet patient records.\n",
        encoding="utf-8",
    )


def build_edge_cases(target_dir: Path) -> None:
    """Create edge-case fixtures covering headers, malformed files, identity modes, temporal origins, and privacy."""
    # 1. Duplicate & blank headers
    dup_dir = target_dir / "duplicate_blank_headers"
    _write_csv(
        dup_dir / "dup_headers.csv",
        ["inpatient.number", "age", "age", "", "Unnamed: 0"],
        [
            ["H1", "65", "66", "x", "0"],
            ["H2", "70", "71", "y", "1"],
        ],
    )

    # 2. Empty, header-only, binary malformed, unexpected extension, TSV
    mal_dir = target_dir / "empty_and_malformed"
    mal_dir.mkdir(parents=True, exist_ok=True)
    (mal_dir / "zero_bytes.csv").write_bytes(b"")
    _write_csv(mal_dir / "header_only.csv", ["col_a", "col_b"], [])
    (mal_dir / "binary_garbage.csv").write_bytes(b"\x00\xff\xfe\xfa\x01\x02corrupt")
    (mal_dir / "malformed_book.xlsx").write_bytes(b"not-a-valid-zip-excel-file")
    (mal_dir / "unexpected.foo").write_text("unexpected format", encoding="utf-8")
    _write_csv(
        mal_dir / "tab_delimited.tsv",
        ["inpatient.number", "age", "re.admission.within.28.days"],
        [["T1", "60", "0"], ["T2", "72", "1"]],
        delimiter="\t",
    )

    # 3. Clustered patient ID fixture (repeated patient_id -> Wilson CI must be omitted)
    clust_dir = target_dir / "clustered_patient_id"
    _write_csv(
        clust_dir / "patients_clustered.csv",
        ["patient_id", "inpatient.number", "re.admission.within.28.days"],
        [
            ["P1", "H1", "0"],
            ["P1", "H2", "1"],
            ["P2", "H3", "0"],
            ["P3", "H4", "1"],
            ["P4", "H5", "0"],
        ],
    )

    # 4. Independent patient ID fixture (unique 1:1 patient_id -> Wilson CI justified)
    ind_dir = target_dir / "independent_patient_id"
    _write_csv(
        ind_dir / "patients_independent.csv",
        ["patient_id", "re.admission.within.28.days"],
        [[f"P{i}", "1" if i in {2, 5, 9} else "0"] for i in range(1, 11)],
    )

    # 5. Unique dictionary-verified patient ID fixture (inpatient.number = "The patient unique ID")
    uniq_dict_dir = target_dir / "unique_dictionary_patient_id"
    _write_csv(
        uniq_dict_dir / "dat.csv",
        ["inpatient.number", "dischargeDay", "re.admission.within.28.days", "re.admission.time..days.from.admission."],
        [
            ["U1", "8", "1", "30"],
            ["U2", "12", "1", "34"],
            ["U3", "6", "0", "45"],
            ["U4", "5", "0", ""],
            ["U5", "7", "0", "90"],
            ["U6", "9", "1", "25"],
        ],
    )
    _write_csv(
        uniq_dict_dir / "dat_dictionary.csv",
        ["Variable", "Definition"],
        [
            ["inpatient.number", "The patient unique ID"],
            ["dischargeDay", "Length of hospital stay in days"],
            ["re.admission.within.28.days", "Re-admission within 28 days"],
            ["re.admission.time..days.from.admission.", "Days from admission to readmission"],
        ],
    )

    # 6. Episode-ID-only fixture (no dictionary, episode key -> MAJOR_LIMITATION_EPISODE_ID_ONLY)
    ep_dir = target_dir / "episode_id_only"
    _write_csv(
        ep_dir / "episodes.csv",
        ["hadm_id", "re.admission.within.28.days"],
        [["H1", "0"], ["H2", "1"], ["H3", "0"], ["H4", "0"]],
    )

    # 7. Canary privacy fixture (sensitive tokens must never echo in restricted outputs/logs)
    canary_dir = target_dir / "canary_privacy"
    _write_csv(
        canary_dir / "canary_data.csv",
        ["patient_id", "age", "clinical_note", "re.admission.within.28.days"],
        [
            ["CANARY_PATIENT_XYZ_998877", "64", "CANARY_SECRET_VAL_445566", "1"],
            ["CANARY_PATIENT_ABC_112233", "not_a_number_CANARY_ERR_778899", "ok", "0"],
        ],
    )


def main() -> int:
    """Create all synthetic and edge-case test fixtures deterministically."""
    build_synthetic_zigong(FIXTURES_ROOT / "synthetic_zigong", seed=42)
    build_edge_cases(FIXTURES_ROOT / "edge_cases")
    print(f"Synthetic fixtures created under {FIXTURES_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
