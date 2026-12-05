"""Fold-local fitting, original-predictor ranking, and prespecified metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
    log_loss, balanced_accuracy_score, confusion_matrix, precision_score, f1_score)
from preprocessing.pipeline_factory import build_model_pipeline


def metrics(y, p, threshold=0.5):
    y, p = np.asarray(y, int), np.asarray(p, float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities")
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), events=int(y.sum()), average_precision=average_precision_score(y, p),
        auroc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
        log_loss=log_loss(y, np.column_stack([1-p, p]), labels=[0, 1]),
        balanced_accuracy=balanced_accuracy_score(y, pred), sensitivity=tp/(tp+fn),
        specificity=tn/(tn+fp), precision=precision_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0), threshold=threshold)


def fit_model(model, records, X, y, seed, params=None, imbalance="unweighted"):
    ratio = float((np.asarray(y) == 0).sum() / (np.asarray(y) == 1).sum())
    pipe = build_model_pipeline(model, records, random_state=seed, model_params=params,
        imbalance_strategy=imbalance, scale_pos_weight=ratio)
    pipe.fit(X, y)
    return pipe


def shap_values(pipe, X, model, limit=100):
    import shap
    pre = pipe.named_steps['preprocessor']
    # Deterministic subset; background and explanation rows are training-only.
    z = np.asarray(pre.transform(X.iloc[:limit]), dtype=float)
    est = pipe.named_steps['model']
    if model == 'logistic_regression':
        values = shap.LinearExplainer(est, z)(z).values
    else:
        values = shap.TreeExplainer(est)(z, check_additivity=False).values
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    if values.shape != z.shape or not np.isfinite(values).all():
        raise ValueError("Invalid SHAP shape or values")
    return values, z


def rank_features(method, model, records, X, y, seed, limit=100, *, diagnostics=None):
    names = [r.feature_name for r in records]
    ranking_model = model if method == 'shap' else 'logistic_regression'
    params = {'solver': 'saga', 'l1_ratio': 1.0, 'C': 0.1, 'max_iter': 5000} if method == 'l1' else None
    pipe = fit_model(ranking_model, records, X, y, seed, params)
    pre = pipe.named_steps['preprocessor']
    z = np.asarray(pre.transform(X), float)
    encoded = list(pre.get_feature_names_out())
    mapping = pre.get_original_feature_mapping()
    if method == 'mi':
        discrete = np.array([t in {'onehot', 'binary', 'indicator', 'categorical', 'ordinal'}
                             for t in pre.output_types_])
        # LR scaling can make ordinal/binary codes non-integer. MI discrete inputs
        # must be category codes, not scaled continuous labels.
        z = z.copy()
        for j in np.flatnonzero(discrete):
            z[:, j] = np.unique(z[:, j], return_inverse=True)[1]
        weights = mutual_info_classif(z, y, discrete_features=discrete, random_state=seed)
    elif method == 'l1':
        weights = np.abs(pipe.named_steps['model'].coef_[0])
        if diagnostics is not None:
            diagnostics['n_nonzero_encoded_coefficients'] = int(np.count_nonzero(weights))
    elif method == 'shap':
        values, _ = shap_values(pipe, X, model, limit)
        # Sum absolute contributions within a patient, then average over patients.
        weights = np.abs(values).mean(axis=0)
    else:
        raise ValueError(method)
    scores = dict.fromkeys(names, 0.0)
    for col, weight in zip(encoded, weights):
        scores[mapping[col]] += float(weight)
    return sorted(names, key=lambda n: (-scores[n], n)), scores


def validate_folds(df, registry, pid):
    ids = set(df[pid])
    if df[pid].duplicated().any():
        raise ValueError("Duplicate patient IDs")
    def check(folds, universe):
        seen = []
        for f in folds:
            tr, va = set(f['train_patient_ids']), set(f['val_patient_ids'])
            if tr & va or tr | va != universe or not tr or not va:
                raise ValueError("Invalid patient fold isolation/coverage")
            seen.extend(va)
        if len(seen) != len(set(seen)) or set(seen) != universe:
            raise ValueError("Invalid OOF partition")
    check(registry['primary_outer_cv'], ids)
    for outer in registry['primary_outer_cv']:
        check(registry['nested_inner_cv'][f"outer_fold_{outer['fold_id']}"], set(outer['train_patient_ids']))
    for folds in registry['repeated_outer_cv'].values():
        check(folds, ids)
