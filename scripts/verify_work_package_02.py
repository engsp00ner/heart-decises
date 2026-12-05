"""Standalone artifact integrity and numerical consistency verifier. No patient values printed."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss, log_loss,
    balanced_accuracy_score, confusion_matrix, precision_score, f1_score)
from dataset_inspection.config import compute_file_sha256
from experiments.pipeline import safe_child, write_json


def verify(output):
    errors = []
    try:
        manifest = json.loads((output / 'manifest.json').read_text())
        for rel, sha in manifest['artifacts'].items():
            if compute_file_sha256(safe_child(output, rel)) != sha:
                errors.append('artifact_hash_mismatch')
        if manifest['holdout_accessed'] or not manifest['inputs_unmodified']:
            errors.append('governance_failure')
        provenance = json.loads((output / 'provenance.json').read_text())
        for path, sha in provenance['inputs'].items():
            if compute_file_sha256(Path(path)) != sha:
                errors.append('input_hash_mismatch')
        registry_path = next(Path(p) for p in provenance['inputs'] if Path(p).name == 'fold_registry.json')
        registry = json.loads(registry_path.read_text())
        wp01 = registry_path.parents[1]
        frozen = json.loads((wp01 / 'frozen/frozen_dataset_manifest.json').read_text())
        for rel, sha in frozen['frozen_artifact_hashes'].items():
            if compute_file_sha256(safe_child(wp01 / 'frozen', rel)) != sha:
                errors.append('frozen_input_hash_mismatch')
        allowed = {fs: json.loads((wp01 / f'frozen/feature_sets/{fs}_approved.json').read_text())['allowlist_columns']
                   for fs in ['FS_A', 'FS_B']}
        table = pd.read_csv(output / 'aggregate_metrics.csv')
        if len(table) != manifest['experiment_count'] or table.experiment.duplicated().any():
            errors.append('registry_coverage')
        expected = {f'E01_{fs}_{model}' for fs in ['FS_A', 'FS_B'] for model in
            ['prevalence_baseline', 'naive_bayes', 'logistic_regression', 'random_forest', 'xgboost', 'lightgbm']}
        if not expected.issubset(set(table.experiment)):
            errors.append('baseline_coverage')
        reference = None
        for row in table.itertuples():
            folder = output / 'checkpoints' / row.experiment
            oof = pd.read_csv(folder / 'oof.csv', dtype={'patient_id': str})
            if oof.patient_id.duplicated().any() or oof.row_index.tolist() != list(range(len(oof))):
                errors.append('oof_alignment')
            alignment = oof[['row_index', 'patient_id', 'y', 'fold']]
            if reference is not None and not alignment.equals(reference):
                errors.append('unmatched_folds')
            reference = alignment
            actual = dict(average_precision=average_precision_score(oof.y, oof.p),
                auroc=roc_auc_score(oof.y, oof.p), brier=brier_score_loss(oof.y, oof.p),
                log_loss=log_loss(oof.y, np.column_stack([1-oof.p, oof.p]), labels=[0, 1]))
            pred = oof.p >= 0.5
            tn, fp, fn, tp = confusion_matrix(oof.y, pred, labels=[0, 1]).ravel()
            actual.update(balanced_accuracy=balanced_accuracy_score(oof.y, pred),
                sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                precision=precision_score(oof.y, pred, zero_division=0), f1=f1_score(oof.y, pred, zero_division=0))
            if row.n != len(oof) or row.events != int(oof.y.sum()) or row.threshold != 0.5:
                errors.append('event_count_or_threshold_mismatch')
            for metric, value in actual.items():
                if not np.isclose(getattr(row, metric), value, atol=1e-10):
                    errors.append('metric_mismatch')
            details = json.loads((folder / 'details.json').read_text())
            for fold in details:
                original = next(f for f in registry['primary_outer_cv'] if f['fold_id'] == fold['fold'])
                if set(oof[oof.fold == fold['fold']].patient_id) != set(original['val_patient_ids']):
                    errors.append('registry_oof_mismatch')
                if not set(fold['selected']).issubset(set(allowed[row.feature_set])):
                    errors.append('predictor_allowlist_violation')
                if len(set(fold['selected'])) != len(fold['selected']):
                    errors.append('duplicate_selected_predictor')
                if row.method != 'full' and len(fold['selected']) > row.predictor_count:
                    errors.append('reduced_feature_count')
                if row.stage == 'optimized' and not fold['tuning']:
                    errors.append('missing_inner_tuning')
                if fold.get('k', 0) and len(fold['selected']) != min(fold['k'], len(allowed[row.feature_set])):
                    errors.append('selected_count_mismatch')
        for n in range(1, 8):
            if not list(output.glob(f'T{n:02d}_*.csv')):
                errors.append('missing_required_table')
        if not list((output / 'figures').glob('*.png')) or not list((output / 'figures').glob('*.svg')):
            errors.append('missing_figures')
    except Exception as exc:
        errors.append(f'verifier_exception:{type(exc).__name__}')
    result = dict(passed=not errors, errors=sorted(set(errors)),
        scope='Integrity, matched OOF coverage, recomputed primary/probability metrics, required artifacts; not scientific approval.')
    write_json(output / 'verification.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--summary', action='store_true', help='Print aggregate metrics only after verification')
    args = p.parse_args()
    result = verify(args.output_dir.resolve())
    print(json.dumps(result))
    if result['passed'] and args.summary:
        table = pd.read_csv(args.output_dir / 'aggregate_metrics.csv')
        print(table[['experiment', 'n', 'events', 'average_precision', 'auroc', 'brier', 'fold_ap_sd']].to_string(index=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
