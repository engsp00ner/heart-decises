"""Rebuild WP02 figures from versioned result files, then check manifest consistency."""
import argparse
import sys
import shutil
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from experiments.reporting import regenerate

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    # The plotting implementation also builds aggregate tables. Keep those
    # temporary so figure regeneration cannot rewrite versioned numeric results.
    with tempfile.TemporaryDirectory(prefix='.figure_regeneration_', dir=output) as name:
        staging = Path(name).resolve()
        if not staging.is_relative_to(output):
            raise ValueError('Figure staging must stay inside protected output')
        for pattern in ['*.csv', '*.npz', 'provenance.json', 'manifest.json']:
            for path in output.glob(pattern):
                shutil.copy2(path, staging / path.name)
        shutil.copytree(output / 'figures', staging / 'figures')
        for path in (output / 'checkpoints').glob('*/oof.csv'):
            dest = staging / path.relative_to(output)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
        regenerate(staging)
        for path in (staging / 'figures').iterdir():
            shutil.copy2(path, output / 'figures' / path.name)
