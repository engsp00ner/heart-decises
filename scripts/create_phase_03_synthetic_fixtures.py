"""Deterministic synthetic Zigong-like fixture generator for Phase 03 Corrective Audit verification."""

from __future__ import annotations

import csv
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHASE_03_SYNTHETIC_DIR = PROJECT_ROOT / "tests" / "fixtures" / "phase_03_synthetic"

HEADERS = [
    "Unnamed: 0",
    "inpatient.number",
    "source.population.flag",
    "age",
    "ageCat",
    "gender",
    "height",
    "weight",
    "BMI",
    "systolic.blood.pressure",
    "diastolic.blood.pressure",
    "mean.arterial.pressure",
    "heart.rate",
    "temperature",
    "NYHA.cardiac.function.classification",
    "Killip.grade",
    "LVEF",
    "left.ventricular.end.diastolic.diameter.LV",
    "LVEF.duplicate.copy",
    "myocardial.infarction",
    "congestive.heart.failure",
    "diabetes",
    "hypertension",
    "liver.disease",
    "acute.renal.failure",
    "CCI.score",
    "creatinine.enzymatic.method",
    "glomerular.filtration.rate",
    "white.blood.cell",
    "prothrombin.time",
    "sodium",
    "potassium",
    "alanine.aminotransferase",
    "BNP",
    "troponin",
    "high.sensitivity.C.reactive.protein",
    "total.cholesterol",
    "lactate",
    "Glasgow.coma.scale",
    "eye.opening",
    "verbal.response",
    "movement",
    "admission.way",
    "admission.ward",
    "visit.times",
    "admission.date",
    "respiratory.support",
    "oxygen.inhalation",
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
    "time.of.death..days.from.admission.",
    "re.admission.time..days.from.admission.",
    "return.to.emergency.department.within.6.months",
    "time.to.emergency.department.within.6.months",
    "follow.up.status",
    "undocumented.mystery.field",
]


def _write_csv(path: Path, headers: list[str], rows: list[list[object]]) -> None:
    """Write deterministic UTF-8 CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in rows:
            writer.writerow(row)


def build_phase_03_synthetic_dataset(
    target_dir: Path = PHASE_03_SYNTHETIC_DIR, seed: int = 2026
) -> Path:
    """Create deterministic synthetic dataset (N=150, 64 columns) covering all corrective audit cases."""
    rng = random.Random(seed)
    target_dir.mkdir(parents=True, exist_ok=True)

    n_rows = 150
    rows: list[list[object]] = []
    cohort_a_pids: list[str] = []

    for i in range(n_rows):
        if i == 0:
            rows.append([i] + [""] * (len(HEADERS) - 1))
            continue

        if i == 1:
            pid = ""
        elif i == 2:
            pid = "N/A"
        elif i in {12, 13}:
            pid = "SYNTH-CONF-001"
        else:
            pid = f"SYNTH-P3-{1000 + i}"

        pop_flag = "incompatible" if i == 14 else "eligible_hf"

        age = rng.randint(48, 90)
        if i == 13:
            age = age + 7
        age_cat = "(69,79]" if age < 80 else "(79,89]"
        gender = "Male" if i % 2 == 0 else "Female"
        height = round(rng.uniform(1.52, 1.82), 2)
        weight = round(rng.uniform(48.0, 92.0), 1)
        bmi = round(weight / (height * height), 1)
        sbp = rng.randint(95, 165)
        dbp = rng.randint(58, 98)
        map_val = round((sbp + 2 * dbp) / 3.0, 1)
        hr = rng.randint(60, 118)
        temp = round(rng.uniform(36.2, 37.7), 1)
        nyha = rng.choice(["II", "III", "IV"])
        killip = rng.choice(["I", "II", "III"])
        lvef: object = "" if i % 5 == 0 else rng.randint(25, 62)
        lvedd: object = "" if i % 5 == 0 else rng.randint(42, 68)
        lvef_copy = lvef
        mi = 1 if rng.random() < 0.2 else 0
        chf = 1
        diabetes = 1 if rng.random() < 0.35 else 0
        hypertension = 1
        liver_dis = 1 if i % 12 == 0 else 0
        arf = 1 if i % 18 == 0 else 0
        cci = 1 + mi + diabetes + liver_dis
        creat = round(rng.uniform(65.0, 180.0), 1)
        gfr = round(rng.uniform(35.0, 95.0), 1)
        wbc = round(rng.uniform(4.2, 13.5), 2)
        pt = round(rng.uniform(10.5, 17.5), 1)
        sodium = round(rng.uniform(133.0, 145.0), 1)
        potassium = round(rng.uniform(3.4, 5.1), 2)
        alt = round(rng.uniform(14.0, 68.0), 1)
        bnp: object = "" if i % 6 == 0 else round(rng.uniform(180.0, 2600.0), 1)
        trop: object = "" if i % 6 == 0 else round(rng.uniform(0.01, 0.75), 3)
        crp = round(rng.uniform(1.0, 45.0), 1)
        chol = round(rng.uniform(3.0, 6.2), 2)
        lactate = ""
        eye = rng.choice([3, 4])
        verbal = rng.choice([4, 5])
        motor = 6
        gcs = eye + verbal + motor
        adm_way = "Emergency" if i % 3 == 0 else "Non-emergency"
        adm_ward = rng.choice(["Cardiology", "General Medicine"])
        visit_times = rng.randint(1, 5)
        adm_date = f"2018-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}"
        resp_support = "Yes" if i % 7 == 0 else "No"
        oxy_inh = "Yes" if i % 4 == 0 else "No"
        disch_dept = adm_ward
        disch_day = rng.randint(4, 14)
        if i == 40:
            disch_day = 0
        elif i in {23, 41}:
            disch_day = 1

        # Reconciled disposition edge cases
        dest_disch = "Home"
        hosp_out = "Alive"
        if i in {17, 20, 21, 22}:
            dest_disch = "Died"
            hosp_out = "Dead"
        elif i == 23:
            # Discordant outcome=Dead, DestinationDischarge=Unknown
            dest_disch = "Unknown"
            hosp_out = "Dead"
        elif i == 19:
            # Discordant outcome=Alive, DestinationDischarge=Died
            dest_disch = "Died"
            hosp_out = "Alive"
        elif i in {24, 25, 26}:
            dest_disch = "Home"
            hosp_out = "DischargeAgainstOrder"
        elif i in {27, 28, 29}:
            dest_disch = "HealthcareFacility"
            hosp_out = "Alive"
        elif i == 30:
            dest_disch = "Home"
            hosp_out = "UnmappedStatusCode"
        elif i == 38:
            # Alive + Unknown DestinationDischarge (must NOT be labeled HealthcareFacility transfer!)
            dest_disch = "Unknown"
            hosp_out = "Alive"
        elif i == 39:
            # Alive + Other non-routine destination string
            dest_disch = "ConvalescentHomeOther"
            hosp_out = "Alive"

        # Primary 28-day readmission & competing outcomes
        r28: object = "1" if (i in {24, 28, 33, 34} or 37 <= i <= 60) else "0"
        if i in {38, 39}:
            r28 = "0"
        if i in {15, 17}:
            r28 = ""
        elif i == 16:
            r28 = "Unknown"
        elif i == 18:
            r28 = "9"

        r3m: object = "1" if (r28 == "1" or 61 <= i <= 75) else "0"
        r6m: object = "1" if (r3m == "1" or 76 <= i <= 92) else "0"
        if i == 37:
            r28 = "1"
            r3m = "0"
            r6m = "0"

        d28: object = "1" if i in {19, 20, 21, 22, 23, 31, 32, 33, 34} else "0"
        d3m: object = "1" if (d28 == "1" or i in {35, 36}) else "0"
        d6m: object = "1" if (d3m == "1" or i in {44, 45}) else "0"

        t_death: object = ""
        if i in {20, 21, 22}:
            t_death = 4
        elif i == 23:
            t_death = 1
        elif i == 19:
            t_death = 5
        elif i in {31, 32}:
            t_death = 14
        elif i == 33:
            t_death = 21
        elif i in {35, 36}:
            t_death = 65

        t_readm: object = ""
        if i == 33:
            t_readm = 10
        elif i == 42:
            t_readm = 1  # Early Day-1 readmission overlap case
        elif i == 43:
            t_readm = ""  # Event-positive missing readmission time (Criterion 6 check)
        elif r28 == "1" and i != 34:
            t_readm = rng.randint(4, 26)
        elif r6m == "1":
            t_readm = rng.randint(32, 160)

        ed_6m = "1" if r6m == "1" else "0"
        t_ed = t_readm if ed_6m == "1" else ""
        followup = "Completed" if i % 8 != 0 else "Lost"
        mystery = round(rng.uniform(0.1, 9.9), 2)

        row: list[object] = [
            i,
            pid,
            pop_flag,
            age,
            age_cat,
            gender,
            height,
            weight,
            bmi,
            sbp,
            dbp,
            map_val,
            hr,
            temp,
            nyha,
            killip,
            lvef,
            lvedd,
            lvef_copy,
            mi,
            chf,
            diabetes,
            hypertension,
            liver_dis,
            arf,
            cci,
            creat,
            gfr,
            wbc,
            pt,
            sodium,
            potassium,
            alt,
            bnp,
            trop,
            crp,
            chol,
            lactate,
            gcs,
            eye,
            verbal,
            motor,
            adm_way,
            adm_ward,
            visit_times,
            adm_date,
            resp_support,
            oxy_inh,
            disch_dept,
            disch_day,
            dest_disch,
            hosp_out,
            r28,
            r3m,
            r6m,
            d28,
            d3m,
            d6m,
            t_death,
            t_readm,
            ed_6m,
            t_ed,
            followup,
            mystery,
        ]
        rows.append(row)
        if i >= 19:
            cohort_a_pids.append(pid)

    dup_row = list(rows[10])
    dup_row[0] = 11
    rows[11] = dup_row

    _write_csv(target_dir / "dat.csv", HEADERS, rows)

    med_headers = ["inpatient.number", "Drug_name", "dose_mg", "frequency"]
    med_rows: list[list[object]] = []
    drugs = ["Furosemide", "Spironolactone", "Metoprolol", "Enalapril", "Digoxin"]
    for idx, pid in enumerate(cohort_a_pids[:70]):
        for d_i in range(2 + (idx % 2)):
            med_rows.append([pid, drugs[(idx + d_i) % len(drugs)], 20 + d_i * 10, "QD"])
    med_rows.append(["SYNTH-UNMATCHED-MD-1", "Furosemide", 40, "BID"])
    med_rows.append(["SYNTH-UNMATCHED-MD-2", "Metoprolol", 25, "QD"])
    _write_csv(target_dir / "dat_md.csv", med_headers, med_rows)

    # Note: age, ageCat, gender deliberately omit explicit dictionary Timing strings to test publication-based eligibility!
    dict_headers = ["Variable", "Definition", "Unit", "Timing", "Encoding"]
    dict_rows = [
        ["inpatient.number", "The patient unique ID", "", "", "Unique string identifier"],
        ["source.population.flag", "Administrative source cohort compatibility flag", "", "Administrative", "eligible_hf / incompatible"],
        ["age", "Patient age", "years", "", "Numeric"],
        ["ageCat", "Age category", "years", "", "Categorical"],
        ["gender", "Biological sex", "", "", "Male / Female"],
        ["height", "Patient height", "m", "", "Numeric"],
        ["weight", "Patient weight", "kg", "", "Numeric"],
        ["BMI", "Body mass index (kg/m2)", "kg/m2", "", "Numeric"],
        ["systolic.blood.pressure", "Systolic blood pressure (mmHg)", "mmHg", "", "Numeric"],
        ["diastolic.blood.pressure", "Diastolic blood pressure (mmHg)", "mmHg", "", "Numeric"],
        ["mean.arterial.pressure", "Mean arterial pressure (mmHg)", "mmHg", "", "Numeric"],
        ["heart.rate", "Heart rate (bpm)", "bpm", "", "Numeric"],
        ["temperature", "Body temperature", "", "", "Numeric"],
        ["NYHA.cardiac.function.classification", "NYHA heart failure functional class", "", "", "I / II / III / IV"],
        ["Killip.grade", "Killip heart failure severity grade", "", "", "I / II / III / IV"],
        ["LVEF", "Left ventricular ejection fraction (%)", "%", "In-hospital echocardiography", "0-100%"],
        ["left.ventricular.end.diastolic.diameter.LV", "Left ventricular end-diastolic diameter", "mm", "In-hospital echocardiography", "Numeric"],
        ["myocardial.infarction", "Prior myocardial infarction", "", "", "0=No, 1=Yes"],
        ["congestive.heart.failure", "Congestive heart failure comorbidity indicator", "", "", "0=No, 1=Yes"],
        ["diabetes", "Comorbid diabetes mellitus", "", "", "0=No, 1=Yes"],
        ["hypertension", "Comorbid hypertension", "", "", "0=No, 1=Yes"],
        ["liver.disease", "Moderate to severe liver disease (Charlson comorbidity)", "", "", "0=No, 1=Yes"],
        ["acute.renal.failure", "Acute renal failure indicator", "", "", "0=No, 1=Yes"],
        ["CCI.score", "Charlson comorbidity index score", "", "", "Numeric"],
        ["creatinine.enzymatic.method", "Serum creatinine measured by enzymatic assay", "umol/L", "", "Numeric"],
        ["glomerular.filtration.rate", "Estimated glomerular filtration rate", "mL/min", "", "Numeric"],
        ["white.blood.cell", "White blood cell count (10^9/L)", "10^9/L", "", "Numeric"],
        ["prothrombin.time", "Prothrombin time (seconds)", "seconds", "", "Numeric"],
        ["sodium", "Serum sodium", "mmol/L", "", "Numeric"],
        ["potassium", "Serum potassium", "mmol/L", "", "Numeric"],
        ["alanine.aminotransferase", "Serum alanine aminotransferase", "U/L", "", "Numeric"],
        ["BNP", "Brain natriuretic peptide", "pg/mL", "", "Numeric"],
        ["troponin", "Cardiac troponin", "ng/mL", "", "Numeric"],
        ["high.sensitivity.C.reactive.protein", "High-sensitivity C-reactive protein", "mg/L", "", "Numeric"],
        ["total.cholesterol", "Serum total cholesterol", "mmol/L", "", "Numeric"],
        ["lactate", "Arterial lactate", "mmol/L", "", "Numeric"],
        ["Glasgow.coma.scale", "Glasgow coma scale total score", "", "", "Numeric"],
        ["eye.opening", "GCS eye opening subscore", "", "", "Numeric"],
        ["verbal.response", "GCS verbal response subscore", "", "", "Numeric"],
        ["movement", "GCS motor movement subscore", "", "", "Numeric"],
        ["admission.way", "Route of admission", "", "", "Emergency / Non-emergency"],
        ["admission.ward", "Hospital admission ward", "", "", "Text"],
        ["visit.times", "Number of hospital visits", "", "", "Numeric"],
        ["admission.date", "Hospital admission calendar date", "", "", "YYYY-MM-DD"],
        ["respiratory.support", "In-hospital respiratory support therapy", "", "During hospitalization", "Yes / No"],
        ["oxygen.inhalation", "Supplemental oxygen therapy", "", "During hospitalization", "Yes / No"],
        ["discharge.department", "Department at hospital discharge", "", "At discharge", "Text"],
        ["dischargeDay", "Length of hospital stay in days", "days", "At discharge", "Numeric"],
        ["DestinationDischarge", "Destination discharge location after hospitalization", "", "At discharge", "Home / HealthcareFacility / Unknown / Died"],
        ["outcome.during.hospitalization", "Vital status during index hospitalization", "", "During stay", "Alive / Dead / DischargeAgainstOrder"],
        ["re.admission.within.28.days", "Re-admission within 28 days", "", "Post-discharge", "0=No, 1=Yes"],
        ["re.admission.within.3.months", "Re-admission within 3 months", "", "Post-discharge", "0=No, 1=Yes"],
        ["re.admission.within.6.months", "Re-admission within 6 months", "", "Post-discharge", "0=No, 1=Yes"],
        ["death.within.28.days", "Mortality within 28 days", "", "Post-discharge", "0=No, 1=Yes"],
        ["death.within.3.months", "Mortality within 3 months", "", "Post-discharge", "0=No, 1=Yes"],
        ["death.within.6.months", "Mortality within 6 months", "", "Post-discharge", "0=No, 1=Yes"],
        ["time.of.death..days.from.admission.", "Days from admission to death", "days", "Post-discharge", "Numeric"],
        ["re.admission.time..days.from.admission.", "Days from admission to readmission", "days", "Post-discharge", "Numeric"],
        ["return.to.emergency.department.within.6.months", "Return to emergency department within 6 months", "", "Post-discharge", "0=No, 1=Yes"],
        ["time.to.emergency.department.within.6.months", "Days to emergency department return within 6 months", "days", "Post-discharge", "Numeric"],
        ["follow.up.status", "Post-discharge telephone follow-up completion status", "", "Post-discharge", "Completed / Lost"],
    ]
    _write_csv(target_dir / "dataDictionary.csv", dict_headers, dict_rows)

    (target_dir / "README_SYNTHETIC_PHASE_03.txt").write_text(
        "SYNTHETIC FIXTURE FOR PHASE 03 CORRECTIVE AUDIT VERIFICATION ONLY.\n"
        "Not derived from restricted Zigong Heart Failure Dataset patient records.\n",
        encoding="utf-8",
    )
    return target_dir


def main() -> int:
    """Generate deterministic Phase 03 synthetic fixtures."""
    out = build_phase_03_synthetic_dataset()
    print(f"Phase 03 synthetic fixtures created under {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
