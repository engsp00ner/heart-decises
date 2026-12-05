"""Shared argument parsing and restricted-mode error handling for the WP04-B CLIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wp04b.inputs import PROJECT, TRUST_FILE, Sources


def parser_for(description):
    parser = argparse.ArgumentParser(description=description)
    for name in ("wp01", "wp02", "wp03", "wp04a"):
        parser.add_argument(f"--{name}-dir", type=Path, required=True)
    parser.add_argument("--data-mode", choices=("restricted_local", "synthetic"), required=True)
    parser.add_argument("--authorized-offline", action="store_true")
    return parser


def add_approvals(parser, *, freeze=False):
    parser.add_argument("--timing-approval", type=Path, required=True)
    parser.add_argument("--timing-signature", type=Path, required=True)
    parser.add_argument("--timing-signer", required=True)
    parser.add_argument("--allowed-signers", type=Path, default=TRUST_FILE)
    if freeze:
        parser.add_argument("--revision-dir", type=Path, required=True)
        parser.add_argument("--freeze-signature", type=Path, required=True)
        parser.add_argument("--freeze-signer", required=True)


def sources_for(args, parser):
    if args.data_mode == "restricted_local" and not args.authorized_offline:
        parser.error("restricted_local requires explicit --authorized-offline")
    return Sources(*(getattr(args, key).resolve() for key in ("wp01_dir", "wp02_dir", "wp03_dir", "wp04a_dir")),
                   args.data_mode)


def finish(action, mode):
    try:
        result = action()
    except Exception as exc:
        if mode == "synthetic":
            raise
        import sys
        from wp04a.io_utils import ApprovalError, GovernanceError, AuditError
        info = str(exc) if isinstance(exc, (ApprovalError, GovernanceError, AuditError)) else type(exc).__name__
        print(json.dumps({"passed": False, "error": info}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0
