# Data Governance & PhysioNet DUA Compliance Protocol — Phase 02

**Dataset:** Zigong Heart Failure Dataset v1.3 (*Hospitalized patients with heart failure: integrating electronic healthcare records and external outcome data*)  
**Governance Authority:** PhysioNet Credentialed Health Data License / Data Use Agreement (DUA)  
**Project Policy:** Strict AI Isolation & Zero Unauthorized Third-Party Sharing

---

## 1. Applicable PhysioNet DUA Obligations

1. **Prohibition on Third-Party Sharing:** Under the PhysioNet Credentialed Health Data Use Agreement, credentialed users may NOT share access to restricted clinical data, patient identifiers, individual clinical records, or patient-level derivatives with unauthorized parties.
2. **External AI / Cloud LLM Restriction:** PhysioNet explicitly treats transmitting credentialed health data to external cloud AI services or third-party LLM APIs as unauthorized third-party data sharing unless explicit zero-data-retention, non-training, and no-human-review enterprise contractual terms are independently verified by the researcher's institution.
3. **Researcher Liability:** Compliance with the DUA rests strictly with the credentialed researcher. Local filesystem accessibility does NOT imply that an AI coding assistant operates offline.

---

## 2. Current Workspace Isolation Warning (Action Required)

During Phase 02 setup, non-intrusive top-level workspace inspection of `F:\EngBoushra\PHD\ML\research-v3\` observed that the following restricted dataset items currently reside inside the AI-accessible workspace root:
- `hospitalized-patients-with-heart-failure-integrating-electronic-healthcare-records-and-external-outcome-data-1.3/`
- `hospitalized-patients-with-heart-failure-integrating-electronic-healthcare-records-and-external-outcome-data-1.3.zip`

**Agent Action Taken:** Zero read, list, open, hash, copy, move, delete, or execution operations were performed on either path.  
**Required Human Researcher Action:** Move both the extracted dataset directory and `.zip` archive to an encrypted or access-controlled local directory **outside** all AI-indexed workspaces (e.g., `D:\Restricted_Clinical_Data\zigong_hf_v1.3\`) before running the offline Phase 02 command.

---

## 3. Technical Safeguards Implemented in This Codebase

1. **Git and AI Ignore Rules (`.gitignore`, `.aiignore`):**
   - Exclude `data/`, `raw/`, `*hospitalized-patients*`, `*.zip`, `reports/phase_02/local/*` (except `README_LOCAL_RESTRICTED.md`), `results/phase_02/tables/*`, `results/phase_02/figures/*`, `.venv/`, logs, and secrets.
2. **Read-Only Input Preservation (`governance.py`, `pipeline.py`):**
   - All input files are hashed (SHA-256) prior to reading and re-hashed after report/figure generation; `execution_manifest.json` verifies `inputs_unmodified == true`.
   - Raw data files are opened strictly read-only (`rb` / `r`) and never overwritten or mutated.
3. **Privacy-Preserving Logging & Error Sanitization (`governance.py`):**
   - `sanitize_exception()` strips quoted strings, numeric/token payloads, and long text segments before raising or logging errors so restricted record contents never appear in stack traces or logs.
   - In `restricted_local` mode (`quiet_console: true`), console output prints ONLY lifecycle stage indicators and local output paths—never row values, column samples, identifiers, or clinical summary numbers.
4. **Offline-Only Execution (`pipeline.py`, `figures.py`):**
   - Zero HTTP requests, external API calls, telemetry SDKs, Notion uploads, or cloud logging hooks exist anywhere in `src/dataset_inspection/`.
   - Matplotlib is forced to the headless offline `Agg` backend.
5. **No Patient-Level Reporting or Figures:**
   - All CSV reports, Markdown summaries, and figures contain aggregate metadata, schema audits, missingness summaries, or issue counts only—never individual patient rows, case profiles, or record-level dumps.

---

## 4. Human Release Gate Protocol

1. Do **NOT** assume that aggregation, table summary, or suppression automatically authorizes uploading local reports (`reports/phase_02/local/*`, `results/phase_02/*`) to any external AI service, Notion page, or public repository.
2. Any aggregate summary shared outside the local machine requires explicit human review against institutional and PhysioNet DUA rules.
