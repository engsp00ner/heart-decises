"""Verify signed WP04-B readiness or aggregate final outputs without opening the holdout."""

import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wp04b.cli import add_approvals, finish, parser_for, sources_for
from wp04b.pipeline import verify_freeze
from wp04b.verifier import verify_results


def main():
    parser = parser_for(__doc__)
    add_approvals(parser, freeze=True)
    parser.add_argument("--output-dir", type=Path, help="Provide final results to verify their aggregate artifacts.")
    args = parser.parse_args()
    src = sources_for(args, parser)
    timing = (args.timing_approval, args.timing_signature, args.timing_signer, args.allowed_signers)
    freeze = (args.freeze_signature, args.freeze_signer)

    def action():
        if args.output_dir is not None:
            return verify_results(src, args.revision_dir, args.output_dir.resolve(), *freeze, *timing)
        _, manifest, digest = verify_freeze(src, args.revision_dir, *freeze, *timing)
        return {"passed": True, "errors": [], "freeze_manifest_sha256": digest, "verified_signatures": 2,
                "data_mode": src.mode, "holdout_accessed_by_verifier": False,
                "feature_set_version": manifest["feature_set_version"],
                "signed_development_artifact_count": len(manifest["development_artifacts"])}

    return finish(action, args.data_mode)


if __name__ == "__main__":
    raise SystemExit(main())
