"""Build the synthetic work package outputs used by the integration tests."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PHASE03 = "results/phase_03/synthetic"
WP01 = "results/work_package_01/synthetic"
WP02 = "results/work_package_02/synthetic_final"
WP03 = "results/work_package_03/synthetic_final"
WP04A = "results/work_package_04a/synthetic_final"


def run(script: str, *args: str) -> None:
    subprocess.run([sys.executable, f"scripts/{script}.py", *args], cwd=ROOT, check=True)


def main() -> None:
    if not (ROOT / WP01 / "execution_manifest.json").is_file():
        wp01_args = [
            "--data-dir", "tests/fixtures/phase_03_synthetic",
            "--phase03-dir", PHASE03,
            "--output-dir", WP01,
        ]
        approval_args = []
        if not (ROOT / WP01 / "frozen/frozen_dataset_manifest.json").is_file():
            run("run_phase_03", "--config", "configs/phase_03_synthetic.yaml", "--no-figures")
            run("prepare_scientific_approval", *wp01_args, "--data-mode", "synthetic")
            approval_args = ["--synthetic-test-approval"]
        run(
            "run_work_package_01", *wp01_args,
            "--phase04-config", "configs/phase_04_synthetic.yaml",
            "--phase05-config", "configs/phase_05_synthetic.yaml",
            "--no-figures", *approval_args,
        )
    run(
        "run_work_package_02", "--wp01-dir", WP01, "--output-dir", WP02,
        "--data-mode", "synthetic", "--resume",
    )
    run("verify_work_package_02", "--output-dir", WP02)
    run(
        "run_work_package_03", "--wp01-dir", WP01, "--wp02-dir", WP02, "--output-dir", WP03,
        "--data-mode", "synthetic", "--resume",
    )
    run("verify_work_package_03", "--output-dir", WP03)
    run(
        "run_work_package_04a", "--wp01-dir", WP01, "--wp02-dir", WP02, "--wp03-dir", WP03,
        "--output-dir", WP04A, "--data-mode", "synthetic", "--resume",
    )
    run("verify_work_package_04a", "--output-dir", WP04A)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
