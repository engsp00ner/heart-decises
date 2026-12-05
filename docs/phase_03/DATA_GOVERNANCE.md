# Data Governance & Isolation Specification — Step 03

**Project:** Heart Failure Readmission Prediction  
**Governing Agreement:** PhysioNet Credentialed Health Data Use Agreement (DUA)

---

## 1. Fail-Closed Isolation Controls (`restricted_local` Mode)
Unlike Phase 02's warning-only check, Phase 03 enforces **fail-closed execution** (`validate_execution_isolation`) whenever `governance.data_mode == "restricted_local"` and `fail_closed_isolation == true`:
1. Rejects placeholder paths (`PATH_TO_EXTERNAL_PROTECTED...`).
2. Rejects any `data_dir` or `output_dir` residing inside or adjacent to the AI-indexed project/workspace parent.
3. Rejects overlapping `data_dir` and `output_dir`.
4. Rejects known cloud-synchronized paths (`OneDrive`, `Dropbox`, `Google Drive`, `iCloudDrive`, `SharePoint`, `Nextcloud`, `Box Sync`).
5. Immediately raises `RestrictedDataError` (exit code `2`) prior to opening files or creating output directories.

## 2. Host, Network, Permissions, Sync, and Telemetry Requirements
Path checks alone do not verify host security. Before executing Phase 03 offline on actual Zigong v1.3 data, the researcher must verify:
- **Network Isolation:** Run offline on an authorized local workstation with zero external API calls (`external_api_calls: false` enforced in code).
- **AI-Indexing Exclusions:** Both raw data and actual `phase_03/` output directories must sit outside IDE/AI agent workspaces and remain excluded via `.aiignore` and `.gitignore`.
- **Filesystem Permissions:** Restrict OS ACLs on `<PROTECTED_DATA_DIR>` and `<PROTECTED_OUTPUT_DIR>` strictly to authorized researchers.
- **Cloud Synchronization:** Disable OneDrive/cloud backup sync on both protected input and output directories.
- **Telemetry & Logging:** `MPLBACKEND=Agg`, `quiet_console=true`, `allow_raw_value_logging=false`, and `sanitize_exception` prevent raw identifiers, cell values, or patient observations from appearing in stdout, stderr, exceptions, or manifests.
- **Input Immutability:** SHA-256 checksums of every input file are verified before and after execution (`inputs_unmodified == true`).
