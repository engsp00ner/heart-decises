"""Synthetic adversarial checks for WP02 governance, ranking and nested evaluation."""
import copy
import importlib.util
import json
import warnings
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from experiments.core import metrics, rank_features, validate_folds, fit_model
from experiments.pipeline import Runner, load_inputs, safe_child
from preprocessing.transformers import ClinicalSchemaGuardTransformer, _clean_cell_to_str, _to_finite_float
from preprocessing.feature_types import FeatureTypeRecord

ROOT = Path(__file__).resolve().parents[1]
WP01 = ROOT / 'results/work_package_01/synthetic'


def sample():
    rng = np.random.default_rng(11)
    X = pd.DataFrame({'age': rng.normal(60, 10, 100).astype(str),
        'ward': np.where(np.arange(100) % 3, 'A', 'B'),
        'lab': rng.normal(size=100).astype(str)})
    y = (np.arange(100) % 5 == 0).astype(int)
    recs = [FeatureTypeRecord(n, n, 'synthetic', True, True, kind, '', (), 'NONE', '', 'VERIFIED', 100, 30)
        for n, kind in [('age', 'continuous_numeric'), ('ward', 'nominal_categorical'), ('lab', 'continuous_numeric')]]
    return X, y, recs


def test_bulk_sanitizer_equivalence_and_no_fragmentation():
    X = pd.DataFrame({f'x{i}': ['1', '', 'inf', 'bad', None, '2.5'] for i in range(120)})
    X['ward'] = ['A', '', None, 'B', 'unknown', 'A']
    guard = ClinicalSchemaGuardTransformer(list(X), list(X)[:-1])
    before = X.copy(deep=True)
    with warnings.catch_warnings():
        warnings.simplefilter('error', pd.errors.PerformanceWarning)
        got = guard.fit_transform(X)
    prov = set(guard.provisional_tokens)
    expected = pd.DataFrame({c: pd.Series([(_clean_cell_to_str(v, prov) if c == 'ward' else _to_finite_float(v, prov))
        for v in X[c]], dtype=object if c == 'ward' else 'float64') for c in X})
    pd.testing.assert_frame_equal(got, expected)
    pd.testing.assert_frame_equal(X, before)


@pytest.mark.parametrize('method', ['mi', 'l1', 'shap'])
def test_original_rank_reproducible_and_input_immutable(method):
    X, y, recs = sample()
    before = X.copy(deep=True)
    a = rank_features(method, 'logistic_regression', recs, X, y, 42)
    b = rank_features(method, 'logistic_regression', recs, X, y, 42)
    assert a == b
    assert set(a[0]) == set(X) and len(a[0]) == len(X.columns)
    pd.testing.assert_frame_equal(X, before)


def test_metric_definitions_and_no_skill():
    y = [0, 0, 0, 1]
    result = metrics(y, [0.25]*4)
    assert result['average_precision'] == 0.25
    assert result['auroc'] == 0.5
    assert result['brier'] == 0.1875
    assert result['sensitivity'] == 0 and result['specificity'] == 1
    assert metrics(y, [.1, .2, .3, .4])['average_precision'] == average_precision_score(y, [.1, .2, .3, .4])
    with pytest.raises(ValueError):
        metrics(y, [float('nan')]*4)


def test_protected_output_path_gate_before_data_access(tmp_path):
    with pytest.raises(ValueError, match='protected WP02'):
        load_inputs(Path('F:/never-read'), tmp_path, 'restricted_local')
    with pytest.raises(ValueError, match='escapes'):
        safe_child(tmp_path, '../outside')


def test_nested_membership_adversary_and_holdout_not_loaded(tmp_path, monkeypatch):
    import preprocessing.splitting as splitting
    monkeypatch.setattr(splitting, 'load_sealed_holdout_dataset', lambda *a, **kw: pytest.fail('Holdout accessed'))
    df, y, recs, reg, gate, pid, tracked = load_inputs(WP01, tmp_path, 'synthetic')
    original = copy.deepcopy(reg)
    bad = copy.deepcopy(reg)
    bad['nested_inner_cv']['outer_fold_0'][0]['val_patient_ids'].append(reg['primary_outer_cv'][0]['val_patient_ids'][0])
    with pytest.raises(ValueError, match='isolation'):
        validate_folds(df, bad, pid)
    assert reg == original
    assert all('holdout_sealed' not in p for p in tracked)
    assert 'correlated' in reg['statistical_independence_warning']


def test_nested_selection_tuning_and_checkpoint_alignment(tmp_path, monkeypatch):
    df, y, records, registry, gate, pid, _ = load_inputs(WP01, tmp_path, 'synthetic')
    cfg = json.loads((ROOT / 'configs/work_package_02.json').read_text())
    cfg['search']['logistic_regression'] = [{'C': .1}, {'C': .5}]
    runner = Runner(df, y, records, registry, pid, cfg, tmp_path, 'testhash', False)
    calls = []
    original = runner.select
    def spy(model, names, method, k, tr):
        calls.append(set(tr))
        return original(model, names, method, k, tr)
    monkeypatch.setattr(runner, 'select', spy)
    names = gate['approved_fs_b']
    oof, details = runner.experiment('test', 'logistic_regression', names, 'mi', 5, True)
    expected = [set(runner.indices(f, 'train')) for f in registry['primary_outer_cv']]
    expected += [set(runner.indices(f, 'train')) for folds in registry['nested_inner_cv'].values() for f in folds]
    assert all(call in expected for call in calls)
    assert all(len(d['selected']) == 5 and len(d['tuning']) == 2 for d in details)
    assert oof.patient_id.tolist() == df[pid].tolist()
    runner.resume = True
    saved, _ = runner.experiment('test', 'logistic_regression', names, 'mi', 5, True)
    np.testing.assert_allclose(saved.p, oof.p)
    (tmp_path / 'test').mkdir(exist_ok=True)
    path = tmp_path / 'checkpoints/test/oof.csv'
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='corruption'):
        runner.experiment('test', 'logistic_regression', names, 'mi', 5, True)


def test_actual_cli_requires_authorization():
    spec = importlib.util.spec_from_file_location('wp02_cli', ROOT / 'scripts/run_work_package_02.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit, match='human-controlled'):
        module.main(['--wp01-dir', 'unread', '--output-dir', 'unwritten', '--data-mode', 'restricted_local'])


@pytest.mark.parametrize('model', ['random_forest', 'xgboost', 'lightgbm'])
def test_tree_shap_original_mapping_and_reproducibility(model):
    X, y, recs = sample()
    a = rank_features('shap', model, recs, X, y, 42, 30)
    b = rank_features('shap', model, recs, X, y, 42, 30)
    assert a == b and set(a[0]) == set(X)


@pytest.mark.parametrize('relative', ['frozen/feature_sets/FS_A_approved.json', 'phase_04/fold_registry.json',
                                      'phase_04/splits/development/cohort_A_development.csv'])
def test_frozen_and_development_tamper_fails_closed(tmp_path, relative):
    source = tmp_path / 'synthetic_wp01'
    shutil.copytree(WP01, source)
    path = source / relative
    path.write_text(path.read_text() + '\n')
    with pytest.raises(Exception, match='[Hh][Aa][Ss][Hh]'):
        load_inputs(source, tmp_path / 'out', 'synthetic')


def test_cost_sensitive_uses_training_ratio_only():
    X, y, recs = sample()
    fitted = fit_model('xgboost', recs, X, y, 42, {'n_estimators': 5}, 'cost_sensitive')
    assert fitted.named_steps['model'].get_params()['scale_pos_weight'] == 4.0
    assert np.isfinite(fitted.predict_proba(X)).all()


def test_adaptive_procedure_uses_only_registered_inner_training(tmp_path, monkeypatch):
    df, y, records, registry, gate, pid, _ = load_inputs(WP01, tmp_path, 'synthetic')
    cfg = json.loads((ROOT / 'configs/work_package_02.json').read_text())
    cfg['counts'] = [5]
    cfg['search']['logistic_regression'] = [{'C': .5}]
    runner = Runner(df, y, records, registry, pid, cfg, tmp_path, 'adaptivehash', False)
    calls = []
    original = runner.select
    def spy(model, names, method, k, tr):
        calls.append(set(tr))
        return original(model, names, method, k, tr)
    monkeypatch.setattr(runner, 'select', spy)
    oof, details = runner.experiment('adaptive', 'logistic_regression', gate['approved_fs_b'], 'adaptive', optimize=True)
    expected = [set(runner.indices(f, 'train')) for f in registry['primary_outer_cv']]
    expected += [set(runner.indices(f, 'train')) for folds in registry['nested_inner_cv'].values() for f in folds]
    assert all(call in expected for call in calls)
    assert all({t['method'] for t in d['tuning']} == {'full', 'mi', 'l1', 'shap'} for d in details)
    assert len(oof) == len(df)


def test_figures_deterministic_and_300dpi(tmp_path):
    from experiments.reporting import plt, save
    from dataset_inspection.config import compute_file_sha256
    from PIL import Image
    def plot():
        plt.figure()
        plt.plot([0, 1], [0, 1], label='Synthetic')
        plt.xlabel('False positive rate'); plt.ylabel('Sensitivity'); plt.legend()
        save(tmp_path, 'deterministic')
    plot()
    first = {suffix: compute_file_sha256(tmp_path / f'figures/deterministic.{suffix}') for suffix in ['png', 'svg']}
    plot()
    assert all(compute_file_sha256(tmp_path / f'figures/deterministic.{suffix}') == sha for suffix, sha in first.items())
    with Image.open(tmp_path / 'figures/deterministic.png') as picture:
        assert np.allclose(picture.info['dpi'], [300, 300], atol=.01)
