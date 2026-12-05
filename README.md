# Heart Failure Readmission Prediction — Phase 02: Dataset Inspection and Validation

**Research Project:** Heart Failure Readmission Prediction (Step 02 — Dataset Inspection and Validation)  
**Target Clinical Endpoint (Candidate):** 28-day hospital readmission after discharge *(explicitly distinct from 30-day readmission)*  
**Primary Dataset Reference:** Zigong Heart Failure Dataset v1.3 ([PhysioNet](https://physionet.org/content/heart-failure-zigong/1.3/) | Zhang et al., *Scientific Data* 2021, DOI: `10.1038/s41597-021-00835-9`)

---

## ⚠️ Non-Negotiable PhysioNet Data Governance Notice

1. **Restricted Clinical Data:** The Zigong Heart Failure Dataset v1.3 is governed by the PhysioNet Credentialed Health Data Use Agreement (DUA).
2. **External Isolation:** Store the raw dataset directory and archive in a protected local location **outside** all AI-indexed workspaces before executing offline inspection.
3. **Zero External AI Transmission:** Never read patient-level files into cloud AI sessions or upload local reports (`reports/phase_02/local/*`, `results/phase_02/*`) to third-party APIs, Notion, or public repositories without explicit human governance authorization.
4. **Offline Execution:** This pipeline makes zero network/API calls, collects zero telemetry, opens input files strictly read-only, verifies SHA-256 input immutability pre/post execution, and sanitizes errors/logs in `restricted_local` mode.

---

## 1. Environment Setup (Python 3.11)

Install Git and 64-bit Python 3.11. The Windows commands use `uv` to select Python 3.11 and create the environment. The full test suite also uses OpenSSH's `ssh-keygen` on the system PATH for synthetic WP04-B signing tests.

On Windows, run these commands in PowerShell. If you already have a checkout, start with the virtual environment command from its root.

```powershell
git clone https://github.com/engsp00ner/heart-decises.git
cd heart-decises

uv venv --python 3.11 --seed .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

On macOS or Linux, run these commands from the root of your clone.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

The pinned environment is verified on Windows x86-64. Restricted PhysioNet data, protected run artifacts, and manuscript results subject to release review are stored separately. Restricted Work Packages 02–04B use protected output roots under `F:/Protected_Research_Results` in the current source or configuration.

---

## 2. Automated Testing & Synthetic Verification

To run the full test suite from a fresh checkout, first prepare the integration test inputs for Work Packages 01–04A. This uses the bundled synthetic fixtures and writes under `results/`. The first run can take 30 minutes or more due to model fitting and bootstrap analysis.

```powershell
.\.venv\Scripts\python.exe scripts\prepare_synthetic_test_artifacts.py
.\.venv\Scripts\python.exe -m pytest -q
```

On macOS or Linux, use `.venv/bin/python` for these commands.

Use these commands to regenerate the Phase 02 fixtures and run its synthetic pipeline separately.

```powershell
# Generate deterministic synthetic Zigong-like and edge-case test fixtures
.\.venv\Scripts\python.exe scripts\create_synthetic_fixtures.py

# Execute full Phase 02 pipeline on synthetic fixtures ONLY
.\.venv\Scripts\python.exe scripts\run_phase_02.py --config configs\phase_02_synthetic.yaml
```

Synthetic outputs are written to `reports/phase_02/synthetic/` and `results/phase_02/synthetic/` and are clearly watermarked as synthetic verification data.

---

## 3. Offline Human-Controlled Execution (Actual Restricted Dataset)

Run the following command **offline on your secure local workstation** after relocating the raw Zigong v1.3 dataset outside AI-indexed workspaces:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase_02.py --config configs\phase_02.yaml --data-dir "<EXTERNAL_PROTECTED_ZIGONG_V1_3_DIR>"
```

Optional standalone artifact regeneration from an existing local `dataset_inspection.json`:

```powershell
.\.venv\Scripts\python.exe scripts\generate_phase_02_reports.py --inspection-json reports\phase_02\local\dataset_inspection.json --output-dir reports\phase_02\local --tables-dir results\phase_02\tables
.\.venv\Scripts\python.exe scripts\generate_phase_02_figures.py --inspection-json reports\phase_02\local\dataset_inspection.json --output-dir results\phase_02\figures
```

---

## 4. Repository Layout

```text
heart-failure-research/
├── configs/
│   ├── phase_02.yaml                 # Offline restricted-data configuration template (Phase 02)
│   ├── phase_02_synthetic.yaml       # Autonomous synthetic test configuration (Phase 02)
│   ├── phase_03.yaml                 # Offline fail-closed restricted configuration (Phase 03)
│   └── phase_03_synthetic.yaml       # Autonomous synthetic test configuration (Phase 03)
├── docs/
│   ├── phase_02/                     # Phase 02 plans, governance, risk register, protocols
│   └── phase_03/                     # Phase 03 plans, protocols, governance, decision/risk registers
├── reports/
│   ├── phase_02/                     # Phase 02 local (ignored), synthetic, and review reports
│   └── phase_03/review/              # Phase 03 software validation, scientific review, Step 04 handoff
├── results/
│   ├── phase_02/                     # Phase 02 local tables/figures (ignored) and synthetic outputs
│   └── phase_03/synthetic/           # Synthetic Phase 03 cohorts, feature sets, tables, and figures
├── scripts/                          # CLI entry points & fixture/artifact verification scripts
├── src/
│   ├── dataset_inspection/           # Modular Phase 02 inspection package
│   └── cohort_definition/            # Modular Phase 03 cohort definition & feature screening package
└── tests/                            # Automated pytest suite (Phase 02 + Phase 03) & fixtures
```

---

## 5. Phase 03 — Cohort Definition and Clinical Feature Screening (Post-Corrective Audit)

### Synthetic Verification (Autonomous)

```powershell
# Generate deterministic Phase 03 synthetic fixtures (N=150, 64 columns)
.\.venv\Scripts\python.exe scripts\create_phase_03_synthetic_fixtures.py

# Run complete revised Phase 03 pipeline on synthetic fixtures ONLY
.\.venv\Scripts\python.exe scripts\run_phase_03.py --config configs\phase_03_synthetic.yaml

# Verify generated synthetic artifacts (cohorts, FS-A/B/C/M approval gates, reports, tables, figures)
.\.venv\Scripts\python.exe scripts\verify_phase_03_artifacts.py --output-dir results\phase_03\synthetic

# Run complete automated pytest suite (Phase 02 + Phase 03 corrective regression tests)
.\.venv\Scripts\pytest.exe -v
```

### Offline Human-Controlled Re-Execution (Actual Restricted Dataset)

Phase 03 enforces **fail-closed isolation** (`restricted_local`): both `--data-dir` and `--output-dir` must reside outside AI-indexed workspaces, outside cloud-synchronized folders (e.g., OneDrive/Dropbox), and must not overlap. Candidate feature sets (`FS-A`, `FS-B`, `FS-C`, `FS-M`) are exported with `ready_for_actual_modeling: false` until formal researcher approval.

```powershell
.\.venv\Scripts\python.exe scripts\run_phase_03.py --config configs\phase_03.yaml --data-dir "<PROTECTED_DATA_DIR>" --output-dir "<PROTECTED_OUTPUT_DIR>"
.\.venv\Scripts\python.exe scripts\verify_phase_03_artifacts.py --output-dir "<PROTECTED_OUTPUT_DIR>"
```
