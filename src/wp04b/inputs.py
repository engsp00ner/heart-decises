"""Read only explicitly allowlisted development and aggregate inputs before authorization."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cohort_definition.config import Phase03GovernanceConfig
from cohort_definition.governance import validate_execution_isolation
from cohort_definition.leakage_firewall import is_hard_prohibited_column
from dataset_inspection.config import compute_file_sha256
from experiments.core import validate_folds
from preprocessing.feature_types import FeatureTypeRecord
from wp03.io_utils import data_source_label, load_oof_csv, read_json, safe_child
from wp04a.freeze_package import _software_versions, validate_reviewer_identity_and_date
from wp04a.io_utils import ApprovalError, AuditError, GovernanceError

PROJECT = Path(__file__).resolve().parents[2]
PROTECTED = Path("F:/Protected_Research_Results")
WP04B_ROOT = PROTECTED / "work_package_04b"
TRUST_FILE = WP04B_ROOT / "authority" / "allowed_signers"
ENDPOINT = "re.admission.within.28.days"
DEV = "splits/development/cohort_A_development.csv"
HOLDOUT = "splits/holdout_sealed/cohort_A_holdout.csv"
EXCLUSIONS = (
    "pH", "standard.residual.base", "standard.bicarbonate",
    "partial.pressure.of.carbon.dioxide", "total.carbon.dioxide", "methemoglobin", "lactate",
)
VERSION = "v1.1-timing-safe"
CANDIDATES = ("C03", "C01", "C02", "C04")
STATES = ("uncalibrated", "nested_sigmoid")
BASELINE = "development_prevalence"
MECHANISM = "TIED_ZERO_COEFFICIENTS_WITH_ALPHABETICAL_TIE_BREAKER_AND_FIXED_TOP_K_PADDING"
TIMING_PROPOSAL = "timing_proposal.json"
FREEZE = "proposed_freeze_manifest.json"

A_PROPOSAL = "timing_audit/proposed_FS_B_timing_safe_v1_1.json"
A_GATE = "decision_gate/e20_decision_gate_report.json"
A_SELECTOR = "freeze_package/c03_full_dev_selector_diagnostic.json"
A_STABILITY = "stability_diagnostics/e18_stability_diagnostics_report.json"
A_PROTOCOL = "freeze_package/wp04b_holdout_evaluation_protocol.json"


def require(condition, message, error=AuditError):
    if not condition:
        raise error(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return compute_file_sha256(path)


def clean_verification(doc):
    return doc.get("passed") is True and doc.get("errors") == []


def source_fingerprint():
    src = PROJECT / "src"
    files = sorted(path for package in (
        "wp04b", "wp04a", "wp03", "experiments", "preprocessing", "cohort_definition",
        "dataset_inspection",
    ) for path in (src / package).glob("*.py"))
    scripts = [PROJECT / "scripts" / f"{prefix}_work_package_04b.py" for prefix in ("run", "verify")]
    return {
        "software": _software_versions(),
        "code_sha256": {p.relative_to(PROJECT).as_posix(): sha_file(p) for p in [*files, *scripts]},
    }


@dataclass(frozen=True)
class Sources:
    wp01: Path
    wp02: Path
    wp03: Path
    wp04a: Path
    mode: str

    @property
    def phase04(self):
        return self.wp01 / "phase_04"

    def check_paths(self, output: Path):
        data_source_label(self.mode)
        output = output.resolve()
        if self.mode == "restricted_local":
            require(output.is_relative_to(WP04B_ROOT.resolve()) and output != WP04B_ROOT.resolve()
                    and not output.is_relative_to((WP04B_ROOT / "authority").resolve())
                    and not output.is_relative_to((WP04B_ROOT / "access_registry").resolve()),
                    "Use a dedicated protected WP04-B output subdirectory", GovernanceError)
        for root in (self.wp01, self.wp02, self.wp03, self.wp04a):
            root = root.resolve()
            require(not output.is_relative_to(root) and not root.is_relative_to(output),
                    "Input and output paths overlap", GovernanceError)
            if self.mode == "restricted_local":
                validate_execution_isolation(root, output, PROJECT, Phase03GovernanceConfig())

    def check_seal(self):
        audit = safe_child(self.phase04, "splits/holdout_sealed/holdout_access_audit.log")
        require(not audit.exists(), "The legacy holdout access audit already exists", GovernanceError)

    def receipt_path(self, holdout_sha: str):
        require(re.fullmatch("[a-f0-9]{64}", holdout_sha or ""),
                "Invalid frozen holdout digest")
        root = WP04B_ROOT if self.mode == "restricted_local" else self.wp01.resolve().parent / "wp04b_synthetic"
        return safe_child(root, f"access_registry/{holdout_sha}.json")


def _recorded_sha(mapping, rel):
    suffix = "/" + rel.lower()
    matches = {sha for path, sha in mapping.items()
               if path.replace("\\", "/").lower().endswith(suffix)}
    require(len(matches) == 1, "Missing or ambiguous upstream provenance for " + rel)
    return matches.pop()


def _read_verified(root: Path, rel: str, expected: str | None):
    data = safe_child(root, rel).read_bytes()
    require(expected is not None and sha256_bytes(data) == expected,
            "Upstream artifact hash mismatch for " + rel)
    return json.loads(data)


def load_protocol(sources: Sources):
    """Validate the authority chain using only manifests, metadata and WP04-A aggregates."""
    a = sources.wp04a
    a_manifest = read_json(safe_child(a, "manifest.json"))
    a_verification = read_json(safe_child(a, "verification/verification.json"))
    require(clean_verification(a_verification)
            and a_verification.get("verified_artifact_count") == a_manifest.get("artifact_count")
            and a_manifest.get("artifact_count") == len(a_manifest["artifacts"]),
            "WP04-A standalone verification is required")
    require(a_manifest["protocol_version"] == "v1.0" and a_manifest["data_mode"] == sources.mode
            and a_manifest["holdout_accessed"] is False and a_manifest["holdout_scored"] is False
            and a_manifest["inputs_unmodified"] is True, "WP04-A provenance or mode mismatch")
    artifacts = a_manifest["artifacts"]

    def aggregate(rel):
        return _read_verified(a, rel, artifacts.get(rel))

    provenance = aggregate("provenance.json")
    decision = aggregate(A_GATE)
    require(decision["overall_decision"] in {"GO", "REVISE"} and not decision["critical_blockers"]
            and set(decision["revise_items"]) <= {
                "01_predictor_timing_eligibility", "11_sparse_event_and_human_approvals",
            }, "WP04-A scientific gate has unresolved blockers outside this revision")
    original_protocol = aggregate(A_PROTOCOL)
    a_timing = aggregate(A_PROPOSAL)
    approval = _read_verified(
        sources.wp01, "frozen/feature_sets/FS_B_approved.json",
        _recorded_sha(provenance["wp01_inputs"], "frozen/feature_sets/FS_B_approved.json"),
    )
    require(approval["feature_set_version"] == "v1.0" and approval["scientific_approval_status"] == "APPROVED"
            and approval["ready_for_actual_modeling"] is True
            and approval["synthetic_test_approval"] is (sources.mode == "synthetic"),
            "WP01 FS-B approval mismatch")
    base = approval["allowlist_columns"]
    excluded = [f for f in EXCLUSIONS if f in base]
    revised = [f for f in base if f not in excluded]
    require(len(base) == len(set(base)) == approval["predictor_count"] == a_timing["original_fs_b_count"]
            and len(revised) >= 30 and excluded
            and all(not is_hard_prohibited_column(f) for f in base)
            and set(excluded) == set(a_timing["excluded_or_held_for_timing_uncertainty"])
            and revised == a_timing["proposed_allowlist_columns"]
            and len(revised) == a_timing["proposed_timing_safe_count"],
            "FS-B v1.1 does not match verified WP01/WP04-A feature lists")
    if sources.mode == "restricted_local":
        require((len(base), len(revised), len(excluded)) == (108, 101, 7),
                "Protected FS-B revision must be exactly 108 to 101")

    def wp01_metadata(rel):
        return _read_verified(sources.wp01, rel, _recorded_sha(provenance["wp01_inputs"], rel))

    split = wp01_metadata("phase_04/split_manifest.json")
    holdout_hash = split["artifact_hashes"][HOLDOUT]
    require(split["holdout_sealed"] is True and split["holdout_feature_statistics_exposed"] is False
            and split["target_column"] == ENDPOINT and split["data_mode"] == sources.mode
            and split["cohort_A"]["overlap_verification"]["passed"] is True
            and split["artifact_hashes"][DEV] == _recorded_sha(provenance["wp01_inputs"], f"phase_04/{DEV}"),
            "Split provenance or endpoint mismatch")
    config2 = _read_verified(sources.wp02, "provenance.json",
                             _recorded_sha(provenance["wp02_inputs"], "provenance.json"))["config"]
    manifest3 = _read_verified(sources.wp03, "manifest.json",
                               _recorded_sha(provenance["wp03_inputs"], "manifest.json"))
    registered = _read_verified(sources.wp03, "candidate_registry/candidate_registry.json",
                                manifest3["artifacts"]["candidate_registry/candidate_registry.json"])
    config4 = provenance["config"]
    specs = {}
    for entry, configured in zip(registered["candidates"], config4["preserved_candidates"], strict=True):
        keys = ("candidate_id", "wp02_experiment_id", "model_family", "method", "k", "optimize")
        spec = {k: entry[k] for k in keys}
        require(spec == {k: configured[k] for k in keys}, "Candidate identities disagree")
        specs[spec["candidate_id"]] = {**spec, "role": configured["proposed_wp04b_role"]}
    require(set(specs) == set(CANDIDATES) and specs["C03"]["method"] == "l1" and specs["C03"]["k"] == 30
            and config2["imbalance_strategy"] == "unweighted", "Candidate or fitting protocol mismatch")
    require(original_protocol["holdout_target"] == HOLDOUT
            and original_protocol["reporting_order"] == list(CANDIDATES)
            and original_protocol["primary_candidate"] == "C03"
            and original_protocol["primary_metric"] == "average_precision"
            and original_protocol["calibration_method"] == "sigmoid",
            "Prespecified holdout protocol mismatch")
    proposal = {
        "schema_version": "wp04b-timing-proposal-v1",
        "decision_requested": "APPROVE_DEVELOPMENT_ONLY",
        "data_mode": sources.mode,
        "endpoint": ENDPOINT,
        "prediction_setting": "retrospective admission-day baseline window",
        "version": VERSION,
        "wp04a_manifest_sha256": sha_file(a / "manifest.json"),
        "split_manifest_sha256": _recorded_sha(provenance["wp01_inputs"], "phase_04/split_manifest.json"),
        "excluded": excluded,
        "base_predictor_count": len(base),
        "predictor_count": len(revised),
        "allowlist": revised,
        "affected_candidates": list(CANDIDATES),
    }
    return {
        "proposal": proposal, "base": base, "split": split, "holdout_sha256": holdout_hash,
        "sources": sources, "provenance": provenance, "config2": config2,
        "config4": config4, "specs": specs, "protocol": original_protocol,
        "registered": {c["candidate_id"]: c for c in registered["candidates"]},
        "wp03_artifacts": manifest3["artifacts"], "base_c03": aggregate(A_SELECTOR),
        "base_stability": aggregate(A_STABILITY),
        "fold_sha256": _recorded_sha(provenance["wp01_inputs"], "phase_04/fold_registry.json"),
        "preprocessor_sha256": _recorded_sha(provenance["wp01_inputs"], "phase_04/preprocessing_specification.json"),
    }


def load_development(inputs):
    """Read only Cohort A development and validate the frozen patient-level folds."""
    sources = inputs["sources"]
    split = inputs["split"]
    data = safe_child(sources.phase04, DEV).read_bytes()
    require(sha256_bytes(data) == split["artifact_hashes"][DEV], "Development content changed")
    df, y = parse_partition(data, split, inputs["base"], "development_summary")
    registry = _read_verified(sources.phase04, "fold_registry.json", inputs["fold_sha256"])
    validate_folds(df, registry, split["grouping_identifier"])
    prep = _read_verified(sources.phase04, "preprocessing_specification.json", inputs["preprocessor_sha256"])
    records = [FeatureTypeRecord(**{
        **row, "ordinal_order": tuple(row["ordinal_order"].split("|")) if row["ordinal_order"] else (),
    }) for row in prep["features"]]
    require(len(records) == len(inputs["base"]) and {r.feature_name for r in records} == set(inputs["base"]),
            "Frozen preprocessing features differ from FS-B")
    return df, y, registry, records


def parse_partition(data, split, base, summary_key):
    from io import BytesIO

    pid = split["grouping_identifier"]
    df = pd.read_csv(BytesIO(data), dtype=str, keep_default_na=False)
    require(list(df.columns) == [pid, ENDPOINT, *base], "Frozen partition schema mismatch")
    df[pid] = df[pid].str.strip()
    require(df[pid].ne("").all() and df[pid].is_unique, "Frozen patient identities are invalid")
    raw = pd.to_numeric(df[ENDPOINT], errors="raise")
    require(raw.isin([0, 1]).all() and raw.nunique() == 2, "Frozen endpoint must be binary with both classes")
    y = raw.to_numpy(dtype=int)
    summary = split["cohort_A"][summary_key]
    require(len(y) == summary["n_records"] and y.sum() == summary["positive_count"],
            "Partition differs from frozen counts")
    return df, y


def load_base_oof(inputs, candidate, state, df, y, folds):
    rel = f"calibration/predictions/{candidate}_{state}_oof.csv"
    path = safe_child(inputs["sources"].wp03, rel)
    require(sha_file(path) == inputs["wp03_artifacts"][rel], "WP03 OOF artifact hash mismatch")
    oof = load_oof_csv(path)
    pid = inputs["split"]["grouping_identifier"]
    require(oof["patient_id"].tolist() == df[pid].tolist()
            and np.array_equal(oof["row_index"], np.arange(len(y)))
            and np.array_equal(oof["y"], y) and np.array_equal(oof["fold"], folds),
            "WP03 OOF predictions do not align to the frozen development patients")
    return oof["p"].to_numpy(dtype=float)


def load_base_recipes(inputs, candidate):
    entry = inputs["registered"][candidate]
    locations = entry["artifact_locations"]
    reconstructed = locations["reconstructed"]
    sources = inputs["sources"]
    root = sources.wp03 if reconstructed else sources.wp02
    marker = "reconstructed_candidates/" if reconstructed else "checkpoints/"
    rel = marker + locations["details_path"].replace("\\", "/").rsplit(marker, 1)[1]
    require(rel.endswith("/details.json"), "Invalid candidate details artifact")
    rows = _read_verified(root, rel, entry["model_and_config_hashes"]["details_json_sha256"])
    return {int(row["fold"]): row for row in rows}


def verify_signature(path, signature, signer, trust, namespace, mode):
    """Verify the exact bytes to be parsed against the locally administered trust store."""
    trust = trust.resolve()
    if mode == "restricted_local":
        require(trust == TRUST_FILE.resolve() and trust.is_relative_to(WP04B_ROOT.resolve()),
                "Use the locally administered restricted signers file", ApprovalError)
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._@-]{2,127}", signer or ""),
            "Signer must be a trusted OpenSSH principal", ApprovalError)
    data = path.read_bytes()
    completed = subprocess.run(
        ["ssh-keygen", "-Y", "verify", "-f", str(trust), "-I", signer, "-n", namespace,
         "-s", str(signature.resolve())], input=data, capture_output=True, timeout=20, check=False,
    )
    require(completed.returncode == 0, "Missing, invalid or untrusted " + namespace + " signature", ApprovalError)
    return json.loads(data), sha256_bytes(data)


def approve_timing(path, signature, signer, trust, proposal):
    approval, digest = verify_signature(path, signature, signer, trust, "wp04b-timing", proposal["data_mode"])
    mode = proposal["data_mode"]
    require(approval["signer"] == signer and approval["decision"] == proposal["decision_requested"]
            and approval["synthetic_test_approval"] is (mode == "synthetic")
            and approval["proposal"] == proposal, "Timing approval has the wrong scope or proposal", ApprovalError)
    validate_reviewer_identity_and_date(approval["reviewer_identity"], approval["approval_date"], data_mode=mode,
                                        synthetic_test_approval=approval["synthetic_test_approval"])
    return approval, digest
