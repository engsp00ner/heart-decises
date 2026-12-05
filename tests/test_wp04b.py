"""WP04-B regression and CLI end-to-end tests, exclusively on synthetic fixtures."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from wp03.io_utils import read_json, write_json
from wp04a.io_utils import ApprovalError, GovernanceError
from wp04b.inputs import FREEZE, HOLDOUT, TIMING_PROPOSAL, Sources, load_protocol, sha_file
from wp04b.pipeline import _consume_holdout, prepare_timing, run_holdout, run_revision

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _run(*cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8")


def _ok(result):
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("wp04b_fixture")
    wp01 = root / "wp01"
    # Use an isolated copy, leaving the existing sealed synthetic fixture and its v1.0 outputs intact.
    shutil.copytree(RESULTS / "work_package_01" / "synthetic", wp01)
    sources = Sources(wp01, RESULTS / "work_package_02" / "synthetic_final",
                      RESULTS / "work_package_03" / "synthetic_final",
                      RESULTS / "work_package_04a" / "synthetic_final", "synthetic")
    proposal_dir, revision, output = (root / folder for folder in ("timing", "development", "final"))
    timing = proposal_dir / "signed_timing.json"
    unsigned_freeze = revision / FREEZE
    cli = [
        "--wp01-dir", str(sources.wp01), "--wp02-dir", str(sources.wp02), "--wp03-dir", str(sources.wp03),
        "--wp04a-dir", str(sources.wp04a), "--data-mode", "synthetic",
    ]
    key = root / "fixture_key"
    trust = root / "allowed_signers"
    _ok(_run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)))
    pub = key.with_suffix(".pub").read_text().strip()
    trust.write_text(f'fixture-timing namespaces="wp04b-timing" {pub}\n'
                     f'fixture-freeze namespaces="wp04b-freeze" {pub}\n', encoding="utf-8")
    return {
        "root": root, "sources": sources, "proposal_dir": proposal_dir, "revision": revision, "output": output,
        "key": key, "trust": trust, "timing": timing, "timing_sig": timing.with_name(timing.name + ".sig"),
        "freeze": unsigned_freeze, "freeze_sig": unsigned_freeze.with_name(unsigned_freeze.name + ".sig"),
        "runner": [sys.executable, "scripts/run_work_package_04b.py", *cli],
        "verifier": [sys.executable, "scripts/verify_work_package_04b.py", *cli],
    }


def _timing_cli(env):
    return ["--timing-approval", str(env["timing"]), "--timing-signature", str(env["timing_sig"]),
            "--timing-signer", "fixture-timing", "--allowed-signers", str(env["trust"])]


def _freeze_cli(env):
    return ["--revision-dir", str(env["revision"]), "--freeze-signature", str(env["freeze_sig"]),
            "--freeze-signer", "fixture-freeze", *_timing_cli(env)]


def _sign(path, key, namespace):
    _ok(_run("ssh-keygen", "-Y", "sign", "-f", str(key), "-n", namespace, str(path)))


def test_preparation_only_reads_allowed_metadata(synthetic, monkeypatch):
    src = synthetic["sources"]
    original = Path.open
    prohibited = src.phase04 / "splits"

    def guard(path, *args, **kwargs):
        if path.resolve().is_relative_to(prohibited):
            pytest.fail("Metadata-only timing preparation opened a partition")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "open", guard)
        out = synthetic["root"] / "metadata_only"
        p = prepare_timing(src, out)
        assert p["base_predictor_count"] == 37 and p["predictor_count"] == 36
        assert p["excluded"] == ["lactate"]
        assert (out / "timing_review.md").is_file()


def test_unsigned_and_unauthorized_runs_refuse_partition_reads(synthetic, monkeypatch):
    src, out = synthetic["sources"], synthetic["root"] / "refused"
    original_read = Path.read_bytes

    def guard(path):
        if path.resolve().is_relative_to(src.phase04 / "splits"):
            pytest.fail("Unauthorized workflow opened a partition")
        return original_read(path)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_bytes", guard)
        with pytest.raises(FileNotFoundError):
            run_revision(src, out, synthetic["timing"], synthetic["timing_sig"], "fixture-timing", synthetic["trust"])
        with pytest.raises(ApprovalError, match="Explicit offline"):
            run_holdout(src, synthetic["revision"], out, synthetic["freeze_sig"], "fixture-freeze",
                        synthetic["timing"], synthetic["timing_sig"], "fixture-timing", synthetic["trust"],
                        authorized_final_evaluation=False)
    assert not out.exists()


def test_full_cli_synthetic_single_shot(synthetic):
    env = synthetic
    src = env["sources"]
    audit_inputs = [
        src.wp04a / "manifest.json", src.wp04a / "verification" / "verification.json",
        src.wp02 / "manifest.json", src.wp03 / "manifest.json", src.phase04 / "split_manifest.json",
    ]
    before = {path: sha_file(path) for path in audit_inputs}
    proposal = json.loads(_ok(_run(*env["runner"], "prepare-timing", "--output-dir", str(env["proposal_dir"]))))
    assert proposal["predictor_count"] == 36 and not proposal["holdout_accessed"]
    timing = read_json(env["proposal_dir"] / "timing_approval_template.json")
    timing.update(signer="fixture-timing", reviewer_identity="Synthetic fixture review",
                  approval_date="2026-11-26", decision="APPROVE_DEVELOPMENT_ONLY", synthetic_test_approval=True)
    write_json(env["timing"], timing)
    _sign(env["timing"], env["key"], "wp04b-timing")
    bad = env["root"] / "tampered_timing.json"
    write_json(bad, {**timing, "decision": "ALLOW_HOLDOUT"})
    rejected = env["root"] / "tampered"
    timing_args = _timing_cli(env)
    timing_args[1] = str(bad)
    assert _run(*env["runner"], "development", "--output-dir", str(rejected), *timing_args).returncode != 0
    assert not rejected.exists()
    _ok(_run(*env["runner"], "development", "--output-dir", str(env["revision"]), *_timing_cli(env)))
    assert env["freeze"].exists() and not env["freeze_sig"].exists()
    receipt = src.receipt_path(load_protocol(src)["holdout_sha256"])
    assert not receipt.exists()
    assert _run(*env["verifier"], *_freeze_cli(env)).returncode != 0

    _sign(env["freeze"], env["key"], "wp04b-freeze")
    ready = json.loads(_ok(_run(*env["verifier"], *_freeze_cli(env))))
    assert ready["passed"] and ready["signed_development_artifact_count"] == 6
    assert not ready["holdout_accessed_by_verifier"] and not receipt.exists()
    wrong_identity = _freeze_cli(env)
    wrong_identity[5] = "fixture-timing"
    assert _run(*env["verifier"], *wrong_identity).returncode != 0 and not receipt.exists()

    report = json.loads(_ok(_run(*env["runner"], "final-holdout", "--output-dir", str(env["output"]),
                                 *_freeze_cli(env), "--authorize-final-holdout-evaluation")))
    assert report["n"] == 28 and report["events"] == 6 and report["bootstrap"]["replicates"] == 2000
    assert receipt.exists()
    # The aggregate verifier has no dependency on the holdout file being present.
    holdout = src.phase04 / HOLDOUT
    relocated = env["root"] / "synthetic_holdout_unavailable.csv"
    holdout.rename(relocated)
    try:
        verifier = [*env["verifier"], *_freeze_cli(env), "--output-dir", str(env["output"])]
        verified = json.loads(_ok(_run(*verifier)))
        assert verified["verified_artifact_count"] == 8 and verified["paired_comparison_count"] == 64
        assert verified["operating_point_count"] == 79
        art = env["output"] / "holdout_metrics.csv"
        original = art.read_bytes()
        art.write_bytes(original + b"tampered")
        assert _run(*verifier).returncode != 0
        art.write_bytes(original)
        second = env["root"] / "duplicate_run"
        denied = _run(*env["runner"], "final-holdout", "--output-dir", str(second), *_freeze_cli(env),
                      "--authorize-final-holdout-evaluation")
        assert denied.returncode != 0 and "already consumed" in denied.stderr and not second.exists()
    finally:
        relocated.rename(holdout)
    assert before == {path: sha_file(path) for path in audit_inputs}
    dev = pd.read_csv(env["revision"] / "development_metrics.csv")
    assert len(dev) == 16 and set(dev["feature_set_version"]) == {"v1.0", "v1.1-timing-safe"}
    hold = pd.read_csv(env["output"] / "holdout_metrics.csv")
    assert set(hold["prediction_state"]) == {"uncalibrated", "development_oof_sigmoid", "constant"}
    sel = pd.read_csv(env["revision"] / "c03_full_development_selector.csv")
    assert len(sel) == 60 and set(sel["selection_source"]) == {"zero_score_padding"}


def test_legacy_access_receipt_blocks_revision(synthetic):
    src = synthetic["sources"]
    marker = src.phase04 / "splits" / "holdout_sealed" / "holdout_access_audit.log"
    marker.touch(exist_ok=False)
    try:
        with pytest.raises(GovernanceError, match="legacy holdout"):
            prepare_timing(src, synthetic["root"] / "blocked")
    finally:
        marker.unlink()


def test_failed_first_read_consumes_single_shot(tmp_path):
    wp01 = tmp_path / "synthetic_wp01"
    src = Sources(wp01, tmp_path / "wp02", tmp_path / "wp03", tmp_path / "wp04a", "synthetic")
    holdout_digest = "a" * 64
    inputs = {"sources": src, "holdout_sha256": holdout_digest}
    assert not src.receipt_path(holdout_digest).exists()
    with pytest.raises(FileNotFoundError):
        _consume_holdout(inputs, "b" * 64, "fixture-freeze")
    assert src.receipt_path(holdout_digest).exists()
    with pytest.raises(GovernanceError, match="already consumed"):
        _consume_holdout(inputs, "c" * 64, "different-synthetic-signer")
