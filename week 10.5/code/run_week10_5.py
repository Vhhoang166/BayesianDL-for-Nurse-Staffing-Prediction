#!/usr/bin/env python3
"""Replay frozen selected settings on Jan-Jun; never search or overwrite Week 10."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/week105-matplotlib')
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

MODELS = ['Persistence', 'Seasonal naive (7-day)', 'AutoReg', 'SARIMA', 'Ridge', 'Lasso',
          'Decision Tree', 'Random Forest', 'Gradient Boosting', 'SVR', 'MLP']
LABEL = {m: ('AR(p)' if m == 'AutoReg' else 'Seasonal naive' if m.startswith('Seasonal') else m) for m in MODELS}

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''): h.update(chunk)
    return h.hexdigest()

def frozen_hashes(root):
    paths = []
    for folder in ['week 10/code', 'week 10/visualizations', 'week 10/documents']:
        paths.extend(p for p in (root / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name != '.DS_Store')
    return {str(p.relative_to(root)): sha(p) for p in sorted(paths)}

def fit_selected(record, values):
    from src.week10_features import supervised_arrays
    from src.week10_models import fit_scaled, ScaledRegressor
    from src.week10_forecasting import _fit_sarima
    name, setting = record.model, record.selected_setting
    seed = int(record.seed) if pd.notna(record.seed) else 0
    if name == 'SARIMA':
        order, seasonal = setting.split(';')
        return _fit_sarima(values, ast.literal_eval(order.split('=')[1]), ast.literal_eval(seasonal.split('=')[1]))
    x, y = supervised_arrays(values)
    if name == 'AutoReg':
        p = int(setting.split('=')[1])
        fitted = fit_scaled(Ridge(alpha=1e-8), x[:, :p], y)
        predict = fitted.predict
        fitted.predict = lambda rows: predict(rows[:, :p])
        return fitted
    if name == 'MLP':
        hidden = ast.literal_eval(re.search(r'hidden=(\([^)]*\))', setting)[1])
        alpha = float(re.search(r'alpha=([^,]+)', setting)[1])
        lr = float(re.search(r'lr=([^,]+)', setting)[1])
        scaler = StandardScaler().fit(x)
        mean, std = float(y.mean()), max(float(y.std(ddof=0)), 1e-8)
        fitted = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=lr,
                              batch_size=32, shuffle=False, max_iter=1, random_state=seed)
        for _ in range(int(record.selected_epochs)):
            fitted.partial_fit(scaler.transform(x), (y - mean) / std)
        return ScaledRegressor(scaler, fitted, mean, std)
    parts = dict(p.split('=') for p in setting.split(','))
    if name == 'Ridge': estimator = Ridge(alpha=float(parts['alpha']))
    elif name == 'Lasso': estimator = Lasso(alpha=float(parts['alpha']), max_iter=50000)
    elif name == 'Decision Tree': estimator = DecisionTreeRegressor(max_depth=ast.literal_eval(parts['depth']), min_samples_leaf=3, random_state=seed)
    elif name == 'Random Forest': estimator = RandomForestRegressor(n_estimators=int(parts['trees']), max_depth=ast.literal_eval(parts['depth']), min_samples_leaf=3, random_state=seed, n_jobs=-1)
    elif name == 'Gradient Boosting': estimator = HistGradientBoostingRegressor(max_iter=150, max_depth=int(parts['depth']), l2_regularization=1, random_state=seed)
    elif name == 'SVR': estimator = SVR(C=float(parts['C']), epsilon=.1, gamma='scale')
    else: raise ValueError(name)
    return fit_scaled(estimator, x, y, scale_y=name in ['Lasso', 'SVR'])

def run(root, output):
    sys.path.insert(0, str(root / 'week 10/code'))
    from src.week10_data import load_2024, complete_series
    from src.week10_features import feature_vector
    before = frozen_hashes(root)
    results = output / 'week 10.5/visualizations'
    for sub in ['diagnostics', 'metrics', 'audit', 'figures/appendix']:
        (results / sub).mkdir(parents=True, exist_ok=True)
    original = root / 'week 10/visualizations'
    settings = pd.read_csv(original / 'week10_selected_hyperparameters.csv', dtype={'facility': str})
    facilities = pd.read_csv(original / 'week10_selected_facilities.csv', dtype={'provider_id': str})
    order = pd.Categorical(facilities.size_group, ['small', 'medium', 'large'], ordered=True)
    facilities = facilities.assign(group_order=order).sort_values(['group_order', 'provider_id']).drop(columns='group_order')
    predictions = pd.read_csv(original / 'week10_predictions.csv', dtype={'facility': str}, parse_dates=['date', 'forecast_origin'])
    data = load_2024(root / 'dataset')
    rows, checks, patterns = [], [], []
    for facility in facilities.itertuples():
        fid = facility.provider_id
        series = complete_series(data, fid)
        values = series.to_numpy(float)
        dates = series.index
        fit_end = int((dates <= '2024-06-30').sum())
        dev_end = int((dates <= '2024-09-30').sum())
        for period, lo, hi in [('Training', 14, fit_end), ('Validation', fit_end, dev_end), ('Q4', dev_end+9, dev_end+83)]:
            v = values[lo:hi]
            patterns.append(dict(facility=fid, period=period, mean=float(v.mean()), std=float(v.std(ddof=0)), minimum=float(v.min()), maximum=float(v.max()), n=len(v)))
        for name in MODELS:
            record = None if name in MODELS[:2] else settings.loc[(settings.facility == fid) & (settings.model == name)].iloc[0]
            fitted = None if record is None else fit_selected(record, values[:fit_end])
            if name == 'SARIMA':
                train_pred = np.asarray(fitted.fittedvalues)
                current = fitted
            vals = []
            for idx in range(14, dev_end):
                period = 'Training' if idx < fit_end else 'Validation'
                if name == 'Persistence': raw = values[idx-1]
                elif name.startswith('Seasonal'): raw = values[idx-7]
                elif name == 'SARIMA':
                    if idx < fit_end: raw = float(train_pred[idx])
                    else:
                        raw = float(current.forecast(1)[0])
                        current = current.append([float(values[idx])], refit=False)
                else: raw = float(fitted.predict(feature_vector(values[:idx]).reshape(1, -1))[0])
                rows.append(dict(facility=fid, size_group=facility.size_group, model=name, period=period,
                                 date=dates[idx], forecast_origin=dates[idx-1], max_input_date=dates[idx-1],
                                 parameter_fit_end='2024-06-30', actual=values[idx], raw_prediction=raw,
                                 prediction=max(0., raw), provenance='selected_setting_reconstructed_initial_fit'))
                if period == 'Validation': vals.append(max(0., raw) if name == 'SARIMA' else raw)
            if record is not None:
                reproduced = float(np.mean(np.abs(values[fit_end:dev_end] - vals)))
                expected = float(record.validation_mae)
                checks.append(dict(facility=fid, model=name, check='validation_score_replay', expected=expected,
                                   reproduced=reproduced, absolute_difference=abs(expected-reproduced),
                                   passed=bool(np.isclose(reproduced, expected, atol=1e-6, rtol=1e-7))))
                # A read-only fidelity check, not a new Q4 evaluation.
                final = fit_selected(record, values[:dev_end])
                raw = float(final.forecast(1)[0]) if name == 'SARIMA' else float(final.predict(feature_vector(values[:dev_end]).reshape(1, -1))[0])
                expected_q4 = float(predictions.loc[(predictions.facility==fid)&(predictions.model==name)&(predictions.horizon==1)&(predictions.date=='2024-10-01'), 'prediction'].iloc[0])
                checks.append(dict(facility=fid, model=name, check='first_saved_q4_prediction_replay', expected=expected_q4,
                                   reproduced=max(0., raw), absolute_difference=abs(expected_q4-max(0.,raw)),
                                   passed=bool(np.isclose(max(0.,raw), expected_q4, atol=1e-6, rtol=1e-7))))
        print(f'Reconstructed {fid} ({facility.size_group})', flush=True)
    dev = pd.DataFrame(rows)
    saved = predictions.loc[predictions.horizon.eq(1)].copy()
    saved['period'], saved['max_input_date'], saved['parameter_fit_end'] = 'Q4', saved.forecast_origin, '2024-09-30'
    saved['raw_prediction'], saved['provenance'] = np.nan, 'unchanged_saved_week10_q4'
    daily = pd.concat([dev, saved[dev.columns]], ignore_index=True)
    daily.to_csv(results / 'diagnostics/daily_h1_predictions.csv', index=False)
    checks = pd.DataFrame(checks)
    checks.to_csv(results / 'audit/reconstruction_checks.csv', index=False)
    if not checks.passed.all(): raise RuntimeError('Frozen reconstruction failed. Inspect audit/reconstruction_checks.csv; do not publish.')
    if not (daily.max_input_date < daily.date).all(): raise RuntimeError('Input date leakage')
    scored = daily.loc[~daily.period.eq('Q4') | daily.date.between('2024-10-10', '2024-12-22')].copy()
    metric_rows = []
    for keys, frame in scored.groupby(['facility', 'size_group', 'model', 'period']):
        error = frame.actual-frame.prediction
        metric_rows.append(dict(zip(['facility', 'size_group', 'model', 'period'], keys),
                                n=len(frame), mae=float(error.abs().mean()), rmse=float(np.sqrt((error**2).mean())),
                                bias_actual_minus_prediction=float(error.mean()), actual_std=float(frame.actual.std(ddof=0)),
                                prediction_std=float(frame.prediction.std(ddof=0)), negative_raw_predictions=int((frame.raw_prediction<0).sum())))
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(results / 'metrics/h1_period_metrics.csv', index=False)
    pd.DataFrame(patterns).to_csv(results / 'diagnostics/facility_period_patterns.csv', index=False)
    facilities.to_csv(results / 'diagnostics/cohort.csv', index=False)
    settings.to_csv(results / 'diagnostics/frozen_selected_settings.csv', index=False)
    q4_metrics = pd.read_csv(original/'week10_metrics_by_facility.csv', dtype={'facility':str})
    q4_metrics.to_csv(results/'metrics/saved_q4_horizon_metrics.csv', index=False)
    # Check all H1 cells against saved metrics, not just the first prediction.
    a = metrics.loc[metrics.period.eq('Q4')].merge(q4_metrics.loc[q4_metrics.horizon.eq(1)], on=['facility','model'], suffixes=('_diagnostic','_saved'))
    if len(a)!=165 or not np.allclose(a.mae_diagnostic,a.mae_saved,atol=1e-10): raise RuntimeError('Saved H1 MAEs differ')
    from week10_5_plots import create_figures
    cases = create_figures(results, facilities, daily, metrics, q4_metrics, predictions)
    (results/'diagnostics/cases.json').write_text(json.dumps(cases, indent=2))
    after = frozen_hashes(root)
    if before != after: raise RuntimeError('Week 10 changed during diagnostic run')
    code_paths = [p for p in (output/'week 10.5/code').glob('*') if p.suffix in ['.py','.cjs']]
    git = subprocess.run(['git','rev-parse','HEAD'], cwd=root, text=True, capture_output=True)
    dirty = subprocess.run(['git','status','--porcelain'], cwd=root, text=True, capture_output=True)
    manifest = dict(scope='diagnostic_extension_no_search_no_q4_replacement',
                    source_root=str(root), git_commit=git.stdout.strip() or None, git_dirty=bool(dirty.stdout.strip()),
                    frozen_week10_hashes=before, frozen_week10_unchanged=True,
                    source_data_hashes={str(p.relative_to(root)):sha(p) for p in sorted((root/'dataset').glob('*2024.csv'))},
                    diagnostic_code_hashes={p.name:sha(p) for p in code_paths},
                    facilities=list(facilities.provider_id), models=MODELS, feature_count_supervised=17,
                    train_targets=['2024-01-15','2024-06-30'], validation_targets=['2024-07-01','2024-09-30'],
                    q4_scoring_targets=['2024-10-10','2024-12-22'], q4_plot_targets=['2024-10-01','2024-12-22'],
                    score_replay_checks=int(len(checks)), score_replay_all_passed=True, saved_h1_metric_cells_checked=165,
                    training_is_in_sample=True, validation_used_for_tuning=True, q4_parameters_refit_jan_sep=True,
                    negative_raw_prediction_count=int((dev.raw_prediction<0).sum()),
                    input_date_check_passed=True, versions={'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__})
    (results/'audit/run_manifest.json').write_text(json.dumps(manifest, indent=2))
    from build_week10_5_reports import build
    build(root, output)
    print(f'PASS: {len(checks)} replay checks; 165 saved H1 cells; Week 10 hashes unchanged.', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output-root', type=Path, default=None)
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        run(args.source_root, args.output_root or args.source_root)
