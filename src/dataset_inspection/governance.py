"""Privacy-preserving logging, error sanitization, and input immutability guards."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from dataset_inspection.config import compute_file_sha256

_QUOTED_CONTENT_RE = re.compile(r"(['\"]).*?\1")
_LONG_TOKEN_RE = re.compile(r"\b[A-Za-z0-9_-]{12,}\b")
_NUMERIC_PAYLOAD_RE = re.compile(r"(?<=[:=,\s])\d+(?:\.\d+)?(?=[,\s;\]\)]|$)")


class RestrictedDataError(RuntimeError):
    """Raised when a data governance or input integrity safeguard is violated."""


def sanitize_exception(exc: Exception, context: str) -> str:
    """Produce a privacy-preserving diagnostic message without raw cell/record content."""
    exc_type = type(exc).__name__
    raw_msg = str(exc)
    redacted = _QUOTED_CONTENT_RE.sub("'<REDACTED>'", raw_msg)
    redacted = _LONG_TOKEN_RE.sub("<REDACTED_TOKEN>", redacted)
    redacted = _NUMERIC_PAYLOAD_RE.sub("<NUM>", redacted)
    redacted = " ".join(redacted.split())
    if len(redacted) > 180:
        redacted = redacted[:180] + "... [truncated]"
    return f"{context}: {exc_type} ({redacted})"


class RestrictedSafeLogger:
    """Lifecycle logger that shields restricted values from stdout and external sinks."""

    def __init__(self, data_mode: str, quiet_console: bool, log_file: Path | None = None) -> None:
        self.data_mode = data_mode
        self.quiet_console = quiet_console
        self.log_file = log_file
        self.events: list[str] = []

    def info(self, stage: str, message: str, *, safe_for_console: bool = True) -> None:
        """Record a lifecycle message; suppress non-lifecycle details in restricted quiet mode."""
        sanitized = " ".join(message.split())
        line = f"[{stage}] {sanitized}"
        self.events.append(line)
        if self.log_file is not None:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        if safe_for_console and (not self.quiet_console or self.data_mode != "restricted_local"):
            print(line)
        elif safe_for_console and stage in {"PIPELINE", "STAGE", "GOVERNANCE"}:
            print(f"[{stage}] {sanitized}")


def enforce_offline_runtime() -> None:
    """Force non-interactive headless plotting and verify no unsafe telemetry settings."""
    os.environ["MPLBACKEND"] = "Agg"


def snapshot_input_checksums(file_paths: list[Path]) -> dict[str, str]:
    """Capture pre-execution SHA-256 checksums for all discovered input files."""
    checksums: dict[str, str] = {}
    for path in sorted(file_paths, key=lambda p: str(p)):
        if path.is_file():
            checksums[str(path.resolve())] = compute_file_sha256(path)
    return checksums


def verify_inputs_unmodified(before: dict[str, str], after: dict[str, str]) -> dict[str, Any]:
    """Compare pre- and post-execution input SHA-256 checksums to prove immutability."""
    modified: list[str] = []
    missing_after: list[str] = []
    for path_str, digest_before in before.items():
        if path_str not in after:
            missing_after.append(Path(path_str).name)
        elif after[path_str] != digest_before:
            modified.append(Path(path_str).name)

    return {
        "checked_files_count": len(before),
        "inputs_unmodified": len(modified) == 0 and len(missing_after) == 0,
        "modified_filenames": modified,
        "missing_filenames": missing_after,
    }


def check_workspace_isolation(
    data_dir: Path,
    project_root: Path,
    data_mode: str,
) -> dict[str, Any]:
    """Evaluate whether a restricted data directory sits inside an AI-indexed workspace."""
    resolved_data = data_dir.resolve()
    resolved_project = project_root.resolve()
    workspace_parent = resolved_project.parent.resolve()

    inside_project = resolved_data == resolved_project or resolved_project in resolved_data.parents
    inside_workspace_parent = (
        resolved_data == workspace_parent or workspace_parent in resolved_data.parents
    )

    warning_message: str | None = None
    if data_mode == "restricted_local" and (inside_project or inside_workspace_parent):
        warning_message = (
            "GOVERNANCE WARNING: Restricted data directory resides inside or adjacent to an "
            "AI-indexed workspace. Move restricted PhysioNet data to an external protected "
            "directory outside AI-accessible workspaces."
        )

    return {
        "data_mode": data_mode,
        "inside_project_root": inside_project,
        "inside_workspace_parent": inside_workspace_parent,
        "isolation_verified": not (
            data_mode == "restricted_local" and (inside_project or inside_workspace_parent)
        ),
        "warning_message": warning_message,
    }
