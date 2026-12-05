"""Tests for Phase 03 fail-closed isolation, privacy logging, and raw input immutability."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from cohort_definition.config import (
    CohortRuleConfig,
    EndpointConfig,
    FigureConfig,
    Phase03Config,
    Phase03GovernanceConfig,
    load_phase_03_config,
)
from cohort_definition.governance import (
    RestrictedDataError,
    sanitize_exception,
    validate_execution_isolation,
)
from cohort_definition.pipeline import run_phase_03_pipeline
from dataset_inspection.config import compute_file_sha256


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def test_restricted_mode_fails_closed_when_paths_inside_workspace(tmp_path: Path) -> None:
    """Restricted local mode must abort immediately if data_dir or output_dir is inside AI workspace."""
    project_root = _project_root()
    gov = Phase03GovernanceConfig(
        data_mode="restricted_local",
        fail_closed_isolation=True,
        reject_cloud_sync_paths=True,
        allow_workspace_override=False,
    )

    # 1. data_dir inside project root
    with pytest.raises(RestrictedDataError):
        validate_execution_isolation(
            project_root / "tests" / "fixtures" / "phase_03_synthetic",
            tmp_path / "ext_out",
            project_root,
            gov,
        )

    # 2. output_dir inside workspace parent
    with pytest.raises(RestrictedDataError):
        validate_execution_isolation(
            tmp_path / "ext_in",
            project_root.parent / "leaked_out",
            project_root,
            gov,
        )

    # 3. Placeholder paths fail closed
    with pytest.raises(RestrictedDataError):
        validate_execution_isolation(
            Path("PATH_TO_EXTERNAL_PROTECTED_ZIGONG_V1_3_DIR"),
            tmp_path / "ext_out",
            project_root,
            gov,
        )

    # 4. Cloud-synced folder rejected
    with pytest.raises(RestrictedDataError):
        validate_execution_isolation(
            tmp_path / "OneDrive" / "zigong",
            tmp_path / "ext_out",
            project_root,
            gov,
        )

    # 5. Overlapping input and output directories rejected
    shared = tmp_path / "protected_root"
    with pytest.raises(RestrictedDataError):
        validate_execution_isolation(shared, shared / "phase_03", project_root, gov)


def test_restricted_mode_pipeline_passes_with_isolated_external_dirs(tmp_path: Path) -> None:
    """Restricted mode executes cleanly when data_dir and output_dir are external and isolated."""
    synth_src = _project_root() / "tests" / "fixtures" / "phase_03_synthetic"
    config_path = tmp_path / "workspace" / "checkout" / "configs" / "phase_03.yaml"
    config_path.parent.mkdir(parents=True)
    shutil.copyfile(_project_root() / "configs" / config_path.name, config_path)
    ext_data = tmp_path / "isolated_clinical_input"
    ext_out = tmp_path / "isolated_phase03_output"
    shutil.copytree(synth_src, ext_data)

    cfg = Phase03Config(
        project_title="Heart Failure Readmission Prediction",
        phase="Step 03 Test",
        data_dir=ext_data,
        output_dir=ext_out,
        config_path=config_path,
        config_sha256="test",
        governance=Phase03GovernanceConfig(
            data_mode="restricted_local",
            quiet_console=True,
            fail_closed_isolation=True,
            reject_cloud_sync_paths=True,
            allow_workspace_override=False,
        ),
        endpoint=EndpointConfig(),
        cohort_rules=CohortRuleConfig(),
        figures=FigureConfig(generate_figures=False),
    )
    res = run_phase_03_pipeline(cfg)
    assert res["immutability_check"]["inputs_unmodified"] is True
    assert (ext_out / "reports" / "pipeline_execution.log").is_file()


def test_privacy_preserving_console_and_exception_sanitization(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Canary patient tokens must never leak to stdout or sanitized exceptions."""
    data_dir = tmp_path / "canary_in"
    data_dir.mkdir(parents=True)
    (data_dir / "dat.csv").write_text(
        "inpatient.number,age,re.admission.within.28.days\n"
        "CANARY_PID_998877,70,1\n"
        "CANARY_PID_112233,65,0\n",
        encoding="utf-8",
    )
    (data_dir / "dataDictionary.csv").write_text(
        "Variable,Definition,Timing\n"
        "inpatient.number,The patient unique ID,\n"
        "age,Patient age at admission,At admission\n"
        "re.admission.within.28.days,Re-admission within 28 days,Post-discharge\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "canary_out"

    cfg = Phase03Config(
        project_title="Heart Failure Readmission Prediction",
        phase="Canary Privacy Test",
        data_dir=data_dir,
        output_dir=out_dir,
        governance=Phase03GovernanceConfig(
            data_mode="restricted_local",
            quiet_console=True,
            fail_closed_isolation=False,
        ),
        figures=FigureConfig(generate_figures=False),
    )
    run_phase_03_pipeline(cfg)
    captured = capsys.readouterr()
    assert "CANARY_PID_998877" not in captured.out
    assert "CANARY_PID_112233" not in captured.out
    assert "CANARY_PID_998877" not in (out_dir / "reports" / "pipeline_execution.log").read_text(encoding="utf-8")

    err = ValueError("Invalid record 'CANARY_SECRET_PATIENT_123456' at value=999999999999")
    sanitized = sanitize_exception(err, "Restricted parse failed")
    assert "CANARY_SECRET_PATIENT_123456" not in sanitized
    assert "999999999999" not in sanitized


def test_raw_input_immutability_and_config_loading(tmp_path: Path) -> None:
    """Pipeline execution must leave every input file byte-identical via SHA-256 verification."""
    cfg_path = _project_root() / "configs" / "phase_03_synthetic.yaml"
    cfg = load_phase_03_config(cfg_path, overrides={"output_dir": str(tmp_path / "out"), "generate_figures": False})

    before = {
        p.name: compute_file_sha256(p)
        for p in sorted(cfg.data_dir.glob("*"))
        if p.is_file()
    }
    res = run_phase_03_pipeline(cfg)
    after = {
        p.name: compute_file_sha256(p)
        for p in sorted(cfg.data_dir.glob("*"))
        if p.is_file()
    }
    assert before == after
    assert res["immutability_check"]["inputs_unmodified"] is True
