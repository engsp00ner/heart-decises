"""Run the separately authorized WP04-B preparation or evaluation stage."""

import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wp04b.cli import add_approvals, finish, parser_for, sources_for
from wp04b.pipeline import prepare_timing, run_holdout, run_revision


def main():
    parser = parser_for(__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare-timing")
    revision = commands.add_parser("development")
    final = commands.add_parser("final-holdout")
    for command in (prepare, revision, final):
        command.add_argument("--output-dir", type=Path, required=True)
    add_approvals(revision)
    add_approvals(final, freeze=True)
    final.add_argument("--authorize-final-holdout-evaluation", action="store_true")
    args = parser.parse_args()
    src = sources_for(args, parser)
    out = args.output_dir.resolve()

    def action():
        if args.stage == "prepare-timing":
            proposal = prepare_timing(src, out)
            return {"timing_review_ready": True, "predictor_count": proposal["predictor_count"],
                    "holdout_accessed": False}
        timing = (args.timing_approval, args.timing_signature, args.timing_signer, args.allowed_signers)
        if args.stage == "development":
            run_revision(src, out, *timing)
            return {"development_revision_complete": True, "freeze_status": "UNSIGNED_PROPOSAL", "holdout_accessed": False}
        return run_holdout(src, args.revision_dir, out, args.freeze_signature, args.freeze_signer, *timing,
                           authorized_final_evaluation=args.authorize_final_holdout_evaluation)

    return finish(action, args.data_mode)


if __name__ == "__main__":
    raise SystemExit(main())
