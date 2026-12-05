"""Resumable WP02 runner. No holdout loader or raw source dataset is used."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cohort_definition.config import Phase03GovernanceConfig
from cohort_definition.governance import enforce_offline_runtime, validate_execution_isolation
from dataset_inspection.config import compute_file_sha256
from preprocessing.approval_gate import verify_scientific_approval_and_freeze
from preprocessing.feature_types import FeatureTypeRecord
from preprocessing.splitting import load_development_dataset
from preprocessing.pipeline_factory import SUPPORTED_MODELS
from experiments.core import fit_model, metrics, rank_features, validate_folds


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def safe_child(root, rel):
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Artifact path escapes root')
    return path


def load_inputs(wp01, output, mode):
    enforce_offline_runtime()
    governance = Phase03GovernanceConfig(data_mode=mode,
        fail_closed_isolation=mode == 'restricted_local', allow_workspace_override=mode == 'synthetic')
    if mode == 'restricted_local':
        required = Path('F:/Protected_Research_Results/work_package_02').resolve()
        if not output.resolve().is_relative_to(required):
            raise ValueError('Actual outputs must remain under protected WP02 directory')
        validate_execution_isolation(wp01, output, Path(__file__).resolve().parents[2], governance)
    # Before reading any patient rows, require matching mode and explicit synthetic marker.
    p4 = wp01 / 'phase_04'
    manifest = read_json(p4 / 'phase_04_manifest.json')
    if manifest['data_mode'] != mode:
        raise ValueError('WP01 data mode mismatch')
    if mode == 'synthetic' and not read_json(wp01 / 'approval/scientific_approval_manifest.json').get('synthetic_test_approval'):
        raise ValueError('Synthetic execution requires synthetic WP01 approval')
    gate = verify_scientific_approval_and_freeze(wp01, governance)
    if gate['dataset_version'] != 'v1.0':
        raise ValueError('Frozen protocol version mismatch')
    if mode == 'restricted_local' and (len(gate['approved_fs_a']), len(gate['approved_fs_b'])) != (52, 108):
        raise ValueError('Approved predictor counts differ from frozen protocol')
    tracked = {}
    # Frozen hash verification above does not deserialize cohorts or expose holdout rows.
    for rel, sha in manifest['artifact_hashes'].items():
        path = safe_child(p4, rel)
        if compute_file_sha256(path) != sha:
            raise ValueError('WP01 preprocessing artifact hash mismatch')
        tracked[str(path)] = sha
    split = read_json(p4 / 'split_manifest.json')
    if split.get('holdout_sealed') is not True:
        raise ValueError('Holdout must remain sealed')
    rel = 'splits/development/cohort_A_development.csv'
    path = p4 / rel
    if compute_file_sha256(path) != split['artifact_hashes'][rel]:
        raise ValueError('Development artifact hash mismatch')
    tracked[str(path)] = compute_file_sha256(path)
    for path in [wp01 / 'frozen/frozen_dataset_manifest.json',
                 wp01 / 'approval/scientific_approval_manifest.json', p4 / 'phase_04_manifest.json']:
        tracked[str(path)] = compute_file_sha256(path)
    df = load_development_dataset(p4)
    pid, target = split['grouping_identifier'], split['target_column']
    if list(df.columns) != [pid, target] + gate['approved_fs_b']:
        raise ValueError('Development predictor allowlist mismatch')
    raw_y = pd.to_numeric(df[target], errors='raise')
    if not raw_y.isin([0, 1]).all():
        raise ValueError('Invalid binary target')
    registry = read_json(p4 / 'fold_registry.json')
    validate_folds(df, registry, pid)
    rows = read_json(p4 / 'preprocessing_specification.json')['features']
    records = []
    for row in rows:
        row = dict(row)
        row['ordinal_order'] = tuple(row['ordinal_order'].split('|')) if row['ordinal_order'] else ()
        records.append(FeatureTypeRecord(**row))
    if {r.feature_name for r in records} != set(gate['approved_fs_b']):
        raise ValueError('Feature type registry mismatch')
    return df, raw_y.to_numpy(int), records, registry, gate, pid, tracked


class Runner:
    def __init__(self, df, y, records, registry, pid, config, output, run_hash, resume):
        self.df, self.y, self.records, self.registry = df, y, records, registry
        self.pid, self.config, self.output = pid, config, output
        self.run_hash, self.resume = run_hash, resume
        self.seed = registry['random_seed']
        self.lookup = {p: i for i, p in enumerate(df[pid])}
        self.rank_cache = {}

    def indices(self, fold, part):
        return np.array([self.lookup[p] for p in fold[part + '_patient_ids']], int)

    def fit(self, model, names, tr, params=None):
        recs = [r for r in self.records if r.feature_name in names]
        return fit_model(model, recs, self.df.iloc[tr][names], self.y[tr], self.seed,
            params, self.config['imbalance_strategy'])

    def select(self, model, names, method, k, tr):
        if method == 'full':
            return names, {}
        cache_key = (model, method, tuple(names), tuple(tr))
        if cache_key in self.rank_cache:
            rank, scores = self.rank_cache[cache_key]
            return rank[:min(k, len(rank))], scores
        recs = [r for r in self.records if r.feature_name in names]
        rank, scores = rank_features(method, model, recs, self.df.iloc[tr][names],
            self.y[tr], self.seed, self.config['shap_sample_size'])
        self.rank_cache[cache_key] = (rank, scores)
        return rank[:min(k, len(rank))], scores

    def experiment(self, key, model, names, method='full', k=0, optimize=False):
        folder = self.output / 'checkpoints' / key
        done = folder / 'complete.json'
        if done.exists():
            if not self.resume:
                raise ValueError('Existing checkpoint requires --resume or new output directory')
            meta = read_json(done)
            if meta['run_hash'] != self.run_hash:
                raise ValueError('Checkpoint provenance mismatch')
            for rel, sha in meta['hashes'].items():
                if compute_file_sha256(safe_child(folder, rel)) != sha:
                    raise ValueError('Checkpoint corruption')
            return pd.read_csv(folder / 'oof.csv'), read_json(folder / 'details.json')
        folder.mkdir(parents=True, exist_ok=True)
        predictions, details = [], []
        for fold in self.registry['primary_outer_cv']:
            fid = fold['fold_id']
            tr, va = self.indices(fold, 'train'), self.indices(fold, 'val')
            adaptive = method == 'adaptive'
            families = ['random_forest', 'xgboost', 'lightgbm'] if model == 'nested_tree' else [model]
            choices = [(family, params) for family in families for params in self.config['search'][family]] if optimize else [(model, {})]
            tuning = []
            # Selection is re-fitted on each inner training partition for each trial.
            if optimize:
                for family, params in choices:
                    scores = []
                    for inner in self.registry['nested_inner_cv'][f'outer_fold_{fid}']:
                        it, iv = self.indices(inner, 'train'), self.indices(inner, 'val')
                        selected, _ = self.select(family, names, 'full' if adaptive else method, k, it)
                        pipe = self.fit(family, selected, it, params)
                        p = pipe.predict_proba(self.df.iloc[iv][selected])[:, 1]
                        scores.append(metrics(self.y[iv], p)['average_precision'])
                    tuning.append(dict(model=family, method='full', k=0, params=params, mean_inner_ap=float(np.mean(scores))))
                best = max(tuning, key=lambda t: t['mean_inner_ap'])
                family, params = best['model'], best['params']
            else:
                family, params = model, {}
            chosen_method, chosen_k = method, k
            if adaptive:
                # Staged inner search: choose family/parameters on full predictors,
                # then compare full versus prespecified reductions using that winner.
                selection_trials = [best]
                for strategy in ['mi', 'l1', 'shap']:
                    for count in self.config['counts']:
                        scores = []
                        for inner in self.registry['nested_inner_cv'][f'outer_fold_{fid}']:
                            it, iv = self.indices(inner, 'train'), self.indices(inner, 'val')
                            selected, _ = self.select(family, names, strategy, count, it)
                            pipe = self.fit(family, selected, it, params)
                            p = pipe.predict_proba(self.df.iloc[iv][selected])[:, 1]
                            scores.append(metrics(self.y[iv], p)['average_precision'])
                        selection_trials.append(dict(model=family, method=strategy, k=count,
                            params=params, mean_inner_ap=float(np.mean(scores))))
                winner = max(selection_trials, key=lambda t: t['mean_inner_ap'])
                chosen_method, chosen_k = winner['method'], winner['k']
                tuning.extend(selection_trials[1:])
            selected, importance = self.select(family, names, chosen_method, chosen_k, tr)
            pipe = self.fit(family, selected, tr, params)
            p = pipe.predict_proba(self.df.iloc[va][selected])[:, 1]
            model_path = folder / f'fold_{fid}.joblib'
            joblib.dump(pipe, model_path)
            reloaded = joblib.load(model_path)
            np.testing.assert_allclose(reloaded.predict_proba(self.df.iloc[va][selected])[:, 1], p)
            predictions.extend(dict(row_index=int(i), patient_id=self.df.iloc[i][self.pid],
                y=int(self.y[i]), p=float(prob), fold=fid) for i, prob in zip(va, p))
            details.append(dict(fold=fid, selected=selected, importance=importance,
                model=family, method=chosen_method, k=chosen_k,
                params=params, tuning=tuning, metrics=metrics(self.y[va], p, self.config['threshold'])))
        oof = pd.DataFrame(predictions).sort_values('row_index')
        if oof.row_index.tolist() != list(range(len(self.df))):
            raise ValueError('OOF alignment mismatch')
        oof.to_csv(folder / 'oof.csv', index=False)
        write_json(folder / 'details.json', details)
        write_json(done, dict(run_hash=self.run_hash, hashes={p.name: compute_file_sha256(p)
            for p in folder.iterdir() if p.is_file() and p.name != 'complete.json'}))
        return oof, details


def run(wp01, output, config_path, mode, resume=False):
    config = read_json(config_path)
    if config['protocol_version'] != 'v1.0' or config['threshold'] != 0.5:
        raise ValueError('Unexpected protocol or threshold')
    if output.resolve() == wp01.resolve() or output.resolve().is_relative_to(wp01.resolve()):
        raise ValueError('WP02 output must not modify WP01')
    df, y, records, registry, gate, pid, tracked = load_inputs(wp01, output, mode)
    versions = {m: importlib.metadata.version(m) for m in ['numpy', 'pandas', 'scikit-learn',
        'xgboost', 'lightgbm', 'shap', 'matplotlib', 'joblib']}
    versions['python'] = platform.python_version()
    source_root = Path(__file__).resolve().parents[1]
    code_hashes = {p.relative_to(source_root).as_posix(): compute_file_sha256(p)
        for package in ['experiments', 'preprocessing'] for p in (source_root / package).glob('*.py')}
    provenance = dict(config=config, inputs=tracked, versions=versions, code=code_hashes, data_mode=mode)
    run_hash = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'provenance.json').exists() and read_json(output / 'provenance.json') != provenance:
        raise ValueError('Output provenance mismatch; use a new output directory')
    write_json(output / 'provenance.json', provenance)
    runner = Runner(df, y, records, registry, pid, config, output, run_hash, resume)
    results, rows, fold_rows, all_details = {}, [], [], {}

    def execute(key, model, names, fs, method='full', k=0, optimize=False):
        oof, details = runner.experiment(key, model, names, method, k, optimize)
        results[key], all_details[key] = oof, details
        row = dict(experiment=key, model=model, feature_set=fs, method=method,
            predictor_count=k or len(names), stage='optimized' if optimize else ('baseline' if method == 'full' else 'selection'),
            estimate_status='exploratory_candidate_comparison', **metrics(oof.y, oof.p, config['threshold']))
        row['fold_ap_sd'] = float(np.std([d['metrics']['average_precision'] for d in details], ddof=1))
        if method == 'adaptive':
            row['estimate_status'] = 'nested_complete_prespecified_procedure'
        rows.append(row)
        fold_rows.extend(dict(experiment=key, fold=d['fold'], **d['metrics']) for d in details)
        write_json(output / 'experiment_registry.json', rows)
        print(f'Completed {key}', flush=True)
        return row

    for fs, names in [('FS_A', gate['approved_fs_a']), ('FS_B', gate['approved_fs_b'])]:
        for model in SUPPORTED_MODELS:
            execute(f'E01_{fs}_{model}', model, names, fs)
    # Staged shortlist: one tree selected by pooled development AP; retain LR.
    trees = {'random_forest', 'xgboost', 'lightgbm'}
    tree = max([r for r in rows if r['feature_set'] == 'FS_B' and r['model'] in trees],
               key=lambda r: (r['average_precision'], -r['brier'], r['model']))['model']
    candidates = ['logistic_regression', tree]
    write_json(output / 'selection_decisions.json', dict(candidates=candidates,
        rule='Highest pooled FS-B OOF AP tree; Brier tie break; always retain LR.',
        interpretation='Shortlist uses outer results. Subsequent comparisons and recommendations are exploratory, not unbiased estimates of the complete selection procedure.',
        weighting='Prespecified unweighted empirical prevalence; no resampling.',
        uncertainty='Fold SD is descriptive variability, not a confidence interval. No independent-repeat inference.'))
    for model in candidates:
        for method in ['mi', 'l1', 'shap']:
            for k in config['counts']:
                execute(f'E04_{model}_{method}_{k}', model, gate['approved_fs_b'], 'FS_B', method, k)
    # Limited tuning: full FS-B for each shortlisted model. No extra selection cross-product.
    for model in candidates:
        execute(f'E06_{model}_full', model, gate['approved_fs_b'], 'FS_B', optimize=True)
    for model in ['logistic_regression', 'nested_tree']:
        execute(f'E06_nested_{model}', model, gate['approved_fs_b'], 'FS_B', 'adaptive', optimize=True)
    from experiments.reporting import report, stability, explanations
    stability(runner, candidates, gate['approved_fs_b'], all_details, output)
    explanations(runner, candidates, gate['approved_fs_b'], output)
    report(pd.DataFrame(rows), pd.DataFrame(fold_rows), results, output, mode)
    for path, sha in tracked.items():
        if compute_file_sha256(Path(path)) != sha:
            raise ValueError('WP01 inputs modified during execution')
    write_json(output / 'wp03_handoff.json', dict(data_mode=mode, actual_results='PENDING' if mode == 'synthetic' else 'EXECUTED_REQUIRES_VERIFICATION',
        candidates=[dict(model=m, experiment=f'E06_nested_{m}', fold_models=f'checkpoints/E06_nested_{m}/fold_*.joblib',
            cross_fitted_predictions=f'checkpoints/E06_nested_{m}/oof.csv', fold_configurations=f'checkpoints/E06_nested_{m}/details.json') for m in ['logistic_regression', 'nested_tree']],
        holdout_accessed=False, calibration_performed=False,
        warning='Candidate nomination is exploratory. Freeze configurations before WP03; do not reuse these OOF rows for unbiased evaluation of choosing among candidates. Calibration evaluation requires an additional nested procedure.',
        repeat_warning=registry['statistical_independence_warning']))
    files = {p.relative_to(output).as_posix(): compute_file_sha256(p) for p in output.rglob('*')
             if p.is_file() and p.name not in {'manifest.json', 'verification.json'} and not p.name.endswith('.tmp')}
    write_json(output / 'manifest.json', dict(run_hash=run_hash, data_mode=mode, holdout_accessed=False,
        inputs_unmodified=True, artifacts=files, experiment_count=len(rows)))
    return rows
