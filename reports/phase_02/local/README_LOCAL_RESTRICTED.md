# Local Restricted Outputs Directory (`reports/phase_02/local/`)

This directory is reserved exclusively for offline, human-controlled Phase 02 inspection outputs generated from the **actual Zigong Heart Failure Dataset v1.3**.

No actual Zigong dataset reports have been generated inside this AI-assisted session in compliance with the PhysioNet Credentialed Data Use Agreement and Phase 02 Data Governance requirements.

## Offline Human Execution Command

1. Move the raw Zigong v1.3 dataset folder and `.zip` archive to an access-controlled directory **outside** all AI-indexed workspaces (e.g., `D:\Restricted_Clinical_Data\zigong_hf_v1.3\`).
2. Run offline:

```powershell
cd F:\EngBoushra\PHD\ML\research-v3\heart-failure-research
.\.venv\Scripts\python.exe scripts\run_phase_02.py --config configs\phase_02.yaml --data-dir "D:\Restricted_Clinical_Data\zigong_hf_v1.3"
```

3. Verify that all 10 local report files (`dataset_inspection.json`, `dataset_validation_report.md`, `outcome_validation_report.md`, `data_dictionary_audit.csv`, `feature_inventory.csv`, `missingness_report.csv`, `identifier_audit.csv`, `leakage_candidates.csv`, `data_quality_issues.csv`, `execution_manifest.json`), Tables 1–8 (`results/phase_02/tables/`), and 6 figures (`results/phase_02/figures/`) are populated locally.
4. Perform explicit human governance & scientific review before releasing any aggregate findings.
