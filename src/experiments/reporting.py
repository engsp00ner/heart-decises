"""Reproducible protected plots and aggregate tables; patient explanations stay local."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve, precision_recall_curve
from experiments.core import rank_features, shap_values

plt.rcParams.update({'svg.hashsalt': 'WP02-v1', 'font.size': 10, 'figure.figsize': (9, 6)})


def save(output, name):
    folder = output / 'figures'
    folder.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(folder / f'{name}.png', dpi=300, metadata={'Software': 'WP02'})
    plt.savefig(folder / f'{name}.svg', metadata={'Date': None})
    plt.close()


def stability(runner, candidates, names, details, output):
    rows, pairs = [], []
    # Importance stability uses training partitions from the existing repeated registry.
    # Repeated patient appearances are never pooled as independent observations.
    for model in candidates:
        rankings = []
        for rep, folds in runner.registry['repeated_outer_cv'].items():
            for fold in folds:
                tr = runner.indices(fold, 'train')
                recs = [r for r in runner.records if r.feature_name in names]
                rank, scores = rank_features('shap', model, recs, runner.df.iloc[tr][names],
                    runner.y[tr], runner.seed, runner.config['shap_sample_size'])
                rankings.append((rank, scores))
                for n in names:
                    rows.append(dict(model=model, repeat=rep, fold=fold['fold_id'], feature=n,
                        rank=rank.index(n)+1, importance=scores[n]))
        for a, b in itertools.combinations(rankings, 2):
            for k in runner.config['counts']:
                effective = min(k, len(names))
                pairs.append(dict(model=model, k=k, top_k_overlap=len(set(a[0][:effective]) & set(b[0][:effective]))/effective,
                    spearman=float(spearmanr([a[0].index(n) for n in names], [b[0].index(n) for n in names]).statistic)))
    raw = pd.DataFrame(rows)
    raw.to_csv(output / 'stability_rankings.csv', index=False)
    summary = raw.groupby(['model', 'feature']).agg(mean_rank=('rank', 'mean'), rank_sd=('rank', 'std'),
        importance_mean=('importance', 'mean'), importance_sd=('importance', 'std')).reset_index()
    for k in runner.config['counts']:
        freq = raw.assign(selected=raw['rank'] <= k).groupby(['model', 'feature']).selected.mean()
        summary[f'selection_frequency_top_{k}'] = [freq.loc[(r.model, r.feature)] for r in summary.itertuples()]
    summary['unstable_top10'] = summary['selection_frequency_top_10'].between(0.2, 0.8)
    summary.to_csv(output / 'T05_feature_stability.csv', index=False)
    pd.DataFrame(pairs).to_csv(output / 'stability_pairwise_descriptive.csv', index=False)
    for model in candidates:
        sub = summary[summary.model == model].sort_values('mean_rank').head(20)
        plt.figure()
        plt.barh(sub.feature[::-1], sub.selection_frequency_top_10[::-1])
        plt.xlabel('Top-10 selection frequency (correlated training folds)')
        save(output, f'feature_stability_{model}')


def explanations(runner, candidates, names, output):
    # Descriptive development-training explanations; never used to estimate performance.
    tr = runner.indices(runner.registry['primary_outer_cv'][0], 'train')
    for model in candidates:
        pipe = runner.fit(model, names, tr)
        X = runner.df.iloc[tr][names]
        values, z = shap_values(pipe, X, model, runner.config['shap_sample_size'])
        pre = pipe.named_steps['preprocessor']
        encoded = list(pre.get_feature_names_out())
        mapping = pre.get_original_feature_mapping()
        # Preserve signed grouped contributions for beeswarm and directionality.
        grouped = np.column_stack([values[:, [i for i, c in enumerate(encoded) if mapping[c] == n]].sum(axis=1)
                                   for n in names])
        np.savez_compressed(output / f'shap_{model}.npz', values=values, transformed=z,
            grouped_signed=grouped, encoded=np.asarray(encoded), original=np.asarray(names))
        X.iloc[:len(grouped)].to_csv(output / f'shap_training_values_{model}.csv', index=False)
        pd.DataFrame({'encoded': encoded, 'original': [mapping[c] for c in encoded]}).to_csv(output / f'mapping_{model}.csv', index=False)
        importance = np.array([np.abs(values[:, [i for i, c in enumerate(encoded) if mapping[c] == n]]).sum(axis=1).mean()
                               for n in names])
        ranking = pd.DataFrame(dict(feature=names, mean_absolute_shap=importance)).sort_values(['mean_absolute_shap', 'feature'], ascending=[False, True])
        ranking.to_csv(output / f'shap_ranking_{model}.csv', index=False)
        sub = ranking.head(20).iloc[::-1]
        plt.figure()
        plt.barh(sub.feature, sub.mean_absolute_shap)
        plt.xlabel('Mean sum of absolute component SHAP contributions')
        save(output, f'shap_importance_{model}')
        plt.figure()
        rng = np.random.default_rng(runner.seed)
        for pos, name in enumerate(sub.feature):
            j = names.index(name)
            plt.scatter(grouped[:, j], pos+rng.uniform(-0.2, 0.2, len(grouped)), s=9, alpha=0.6)
        plt.yticks(range(len(sub)), sub.feature)
        plt.xlabel('Sum of signed component SHAP contributions')
        save(output, f'shap_beeswarm_{model}')
        # Numeric dependence only, with original training values and missing rows excluded.
        numeric = {r.feature_name for r in runner.records if r.clinical_data_type in
                   {'continuous_numeric', 'integer_count', 'derived_clinical_score'}}
        for name in [n for n in ranking.feature if n in numeric][:3]:
            raw = pd.to_numeric(X[name].iloc[:len(grouped)], errors='coerce')
            plt.figure()
            plt.scatter(raw, grouped[:, names.index(name)], s=12, alpha=0.6)
            plt.xlabel(name)
            plt.ylabel('Grouped signed SHAP contribution')
            save(output, f'shap_dependence_{model}_{names.index(name)}')


def report(table, folds, results, output, mode):
    table.to_csv(output / 'aggregate_metrics.csv', index=False)
    folds.to_csv(output / 'fold_metrics.csv', index=False)
    for fs, number in [('FS_A', 'T01'), ('FS_B', 'T02')]:
        table[(table.stage == 'baseline') & (table.feature_set == fs)].to_csv(output / f'{number}_{fs}_baseline.csv', index=False)
    table[table.stage.isin(['baseline', 'selection']) & (table.feature_set == 'FS_B')].to_csv(output / 'T03_full_reduced.csv', index=False)
    table[table.stage == 'selection'].to_csv(output / 'T04_selection_comparison.csv', index=False)
    table[table.stage == 'optimized'].to_csv(output / 'T06_optimized.csv', index=False)
    # AP nomination with transparent supporting diagnostics; no automatic scientific approval.
    table[table.estimate_status == 'nested_complete_prespecified_procedure'].sort_values(['average_precision', 'brier'], ascending=[False, True]).assign(
        recommendation='Provisional WP03 candidate; human scientific review required',
        complexity='Adaptive original-predictor count; inspect fold configurations',
        interpretation='Predictive association; no causal or external-validity claim').to_csv(output / 'T07_wp03_candidates.csv', index=False)
    baseline = table[table.stage == 'baseline']
    for fs in ['FS_A', 'FS_B']:
        for kind in ['roc', 'pr']:
            plt.figure()
            for row in baseline[baseline.feature_set == fs].itertuples():
                oof = results[row.experiment]
                if kind == 'roc':
                    x, v, _ = roc_curve(oof.y, oof.p)
                else:
                    v, x, _ = precision_recall_curve(oof.y, oof.p)
                plt.plot(x, v, label=row.model)
            if kind == 'roc':
                plt.plot([0, 1], [0, 1], '--', color='gray')
                plt.xlabel('False positive rate'); plt.ylabel('Sensitivity')
            else:
                plt.axhline(oof.y.mean(), ls='--', color='gray', label='Development prevalence')
                plt.xlabel('Recall'); plt.ylabel('Precision')
            plt.legend(fontsize=8)
            save(output, f'{kind}_{fs}')
    plt.figure()
    pivot = baseline.pivot(index='model', columns='feature_set', values='average_precision')
    pivot.plot.bar(ax=plt.gca())
    plt.ylabel('OOF Average Precision')
    save(output, 'baseline_FS_A_vs_FS_B')
    plt.figure(figsize=(12, 6))
    keys = baseline.experiment.tolist()
    plt.boxplot([folds[folds.experiment == key].average_precision for key in keys], tick_labels=[k.replace('E01_', '') for k in keys])
    plt.xticks(rotation=65, ha='right'); plt.ylabel('Fold Average Precision')
    save(output, 'fold_distributions')
    plt.figure()
    for (model, method), group in table[table.stage == 'selection'].groupby(['model', 'method']):
        group = group.sort_values('predictor_count')
        plt.plot(group.predictor_count, group.average_precision, 'o-', label=f'{model}/{method}')
    plt.xlabel('Original clinical predictors'); plt.ylabel('OOF Average Precision'); plt.legend(fontsize=7)
    save(output, 'selection_count')
    plt.figure()
    for model in table[table.stage == 'optimized'].model:
        subset = table[(table.model == model) & (table.feature_set == 'FS_B') & table.stage.isin(['baseline', 'optimized'])]
        plt.plot(subset.stage, subset.average_precision, 'o-', label=model)
    plt.ylabel('OOF Average Precision'); plt.legend()
    save(output, 'baseline_optimized')
    # Calibration diagnostics from cross-fitted probabilities, no fitted calibration.
    calibration = []
    for key, oof in results.items():
        bins = pd.cut(oof.p, bins=np.linspace(0, 1, 6), include_lowest=True)
        for interval, g in oof.groupby(bins, observed=True):
            calibration.append(dict(experiment=key, probability_bin=str(interval), n=len(g),
                mean_probability=g.p.mean(), observed_rate=g.y.mean()))
    pd.DataFrame(calibration).to_csv(output / 'calibration_diagnostics.csv', index=False)
    (output / 'execution_report.txt').write_text(
        f'WP02 {mode} execution. Actual results: {"PENDING" if mode == "synthetic" else "require standalone verification"}.\n'
        'Holdout sealed. Threshold fixed at 0.5. AP is sklearn average_precision_score, not trapezoidal PR-AUC.\n'
        'All comparisons used identical outer folds. Selection and tuning are training-local.\n'
        'Shortlist comparisons are exploratory. E06_nested_* evaluates each complete prespecified staged procedure with untouched outer folds.\n'
        'Choosing the better of those procedures remains exploratory; their AP difference is not a confirmatory claim.\n'
        'Fold SD and repeated rank agreement are descriptive, not confidence intervals or independent samples.\n'
        'SHAP importance sums absolute encoded contributions per original predictor; beeswarm sums signed contributions.\n'
        'SHAP explanations use first outer training partition only. No causal interpretation or external validity.\n'
        'Instability limits interpretation; inspect T05 frequencies, rank SD and unstable_top10 flag.\n', encoding='utf-8')


def regenerate(output):
    """Rebuild all figures from result CSV/NPZ files without fitting models."""
    table = pd.read_csv(output / 'aggregate_metrics.csv')
    folds = pd.read_csv(output / 'fold_metrics.csv')
    results = {key: pd.read_csv(output / 'checkpoints' / key / 'oof.csv') for key in table.experiment}
    report(table, folds, results, output, json.loads((output / 'manifest.json').read_text())['data_mode'])
    provenance = json.loads((output / 'provenance.json').read_text())
    seed = json.loads(next(Path(p) for p in provenance['inputs'] if Path(p).name == 'fold_registry.json').read_text())['random_seed']
    stability_table = pd.read_csv(output / 'T05_feature_stability.csv')
    for model in stability_table.model.unique():
        sub = stability_table[stability_table.model == model].sort_values('mean_rank').head(20)
        plt.figure()
        plt.barh(sub.feature[::-1], sub.selection_frequency_top_10[::-1])
        plt.xlabel('Top-10 selection frequency (correlated training folds)')
        save(output, f'feature_stability_{model}')
        ranking = pd.read_csv(output / f'shap_ranking_{model}.csv')
        sub = ranking.head(20).iloc[::-1]
        with np.load(output / f'shap_{model}.npz', allow_pickle=False) as data:
            names, grouped = data['original'].tolist(), data['grouped_signed']
        plt.figure()
        plt.barh(sub.feature, sub.mean_absolute_shap)
        plt.xlabel('Mean sum of absolute component SHAP contributions')
        save(output, f'shap_importance_{model}')
        plt.figure()
        rng = np.random.default_rng(seed)
        for pos, name in enumerate(sub.feature):
            plt.scatter(grouped[:, names.index(name)], pos+rng.uniform(-0.2, 0.2, len(grouped)), s=9, alpha=0.6)
        plt.yticks(range(len(sub)), sub.feature)
        plt.xlabel('Sum of signed component SHAP contributions')
        save(output, f'shap_beeswarm_{model}')
        raw = pd.read_csv(output / f'shap_training_values_{model}.csv')
        # Dependence filenames identify the numeric original predictors used at execution.
        for path in (output / 'figures').glob(f'shap_dependence_{model}_*.png'):
            j = int(path.stem.rsplit('_', 1)[1])
            plt.figure()
            plt.scatter(pd.to_numeric(raw[names[j]], errors='coerce'), grouped[:, j], s=12, alpha=0.6)
            plt.xlabel(names[j]); plt.ylabel('Grouped signed SHAP contribution')
            save(output, path.stem)
