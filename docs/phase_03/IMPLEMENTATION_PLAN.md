# Step 03 Implementation Plan — Cohort Definition and Clinical Feature Screening

**Project:** Heart Failure Readmission Prediction *(approved title preserved unchanged)*  
**Phase:** Step 03 — Cohort Definition and Clinical Feature Screening  
**Primary Dataset:** Zigong Heart Failure Dataset v1.3 ([PhysioNet](https://physionet.org/content/heart-failure-zigong/1.3/) | Zhang et al., *Scientific Data* 2021, DOI: `10.1038/s41597-021-00835-9`)  
**Scope Note:** This document specifies software architecture, scientific methodology, and execution procedures. No restricted patient-level records or local actual-data findings are contained here.

---

## 1. Objectives & Scientific Constraints

1. Establish a clinically defensible prediction time ($T_0$).
2. Establish a transparent operational definition of the dataset-defined 28-day readmission target (`re.admission.within.28.days`) without relabeling to 30-day readmission or altering raw outcome values.
3. Define the target hospitalized heart failure population and deterministic inclusion/exclusion rules (`EX-01`..`EX-10`) preventing double-counting.
4. Define Candidate Cohort A (admission-time primary) alongside sensitivity Cohorts B (discharge-alive) and C (routine alive discharge).
5. Investigate competing mortality, multicategorical disposition (`outcome.during.hospitalization`, `DestinationDischarge`), event ordering, and cross-horizon inconsistencies.
6. Audit every column of `dat.csv` into a 23-category clinical inventory and 10-status eligibility register governed by a 6-level evidence hierarchy.
7. Enforce a strict allowlist-based data leakage firewall (`LeakageFirewallError`) barring identifiers, outcomes, outcome proxies, discharge variables, post-prediction timings, and unresolved/held variables from predictor matrices.
8. Audit `dat_md.csv` (`1:N` medication structure) and defer medication predictors unless pre-prediction timing is independently documented.
9. Define candidate feature sets `FS-A`, `FS-B`, and conditional `FS-C`, plus Stage K missingness and redundancy policies without data-dependent pruning, imputation, scaling, splitting, or modeling.
10. Produce reproducible cohorts, reports, Tables 1–11, and Figures 1–8 (PNG >= 300 DPI + SVG) via fail-closed offline execution on external protected paths.

## 2. Software Architecture (`src/cohort_definition/`)

- `config.py`: Configuration dataclasses (`Phase03Config`, `Phase03GovernanceConfig`, `EndpointConfig`, `CohortRuleConfig`, `FigureConfig`) and Phase 02 bridge (`to_inspection_config`).
- `governance.py`: Fail-closed path/workspace/cloud-sync/overlap isolation validator (`validate_execution_isolation`), SHA-256 immutability verification, and canary-safe logging.
- `endpoint_specification.py`: Stage B separation of Prediction Time, Follow-Up Origin, and Observation Horizon.
- `cohort_rules.py`: Sequential `EX-01`..`EX-10` deterministic rules and shared multicategorical disposition classifier.
- `competing_outcomes.py`: Stage E disposition overlap, 6-category 28-day mortality event ordering, and competing-risk feasibility audit.
- `clinical_taxonomy.py`: 23-category clinical domain mapping, 6-level evidence hierarchy, and Stage K derived-score redundancy groups.
- `feature_inventory.py` & `feature_eligibility.py`: 21-field complete variable inventory and 10-status eligibility screening with human-review sign-off fields.
- `leakage_firewall.py`: Mandatory prohibited column checks, missingness-vs-mortality proxy diagnostics, and strict `enforce_predictor_allowlist`.
- `medication_strategy.py`: `dat_md.csv` `1:N` cardinality and timing verification preventing patient duplication.
- `feature_sets.py`: `FS-A`, `FS-B`, `FS-C` JSON builders and Stage K missingness/redundancy policy.
- `cohort_builder.py` & `validation.py`: Unmodified candidate cohort CSV generation, `extract_modeling_views`, and exhaustive cohort/allowlist assertions.
- `tables.py`, `figures.py`, `reporting.py`, `pipeline.py`: End-to-end orchestrator exporting all deliverables deterministically.
