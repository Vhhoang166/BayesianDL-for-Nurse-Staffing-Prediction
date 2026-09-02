"""
Task 2: Staffing Hours Forecast Benchmark (SARIMA vs XGBoost vs LSTM)
- Train: All 2024 (merged q1–q4 2024). Test: Jan 2025, Feb 2025.
- 16 facilities (4 per group by star rating: 5,4,3,2).
- Targets: Hrs_CNA and Hrs_RN. Features: lags 1,2,7; DayOfWeek; IsWeekend; Month.
- No data leakage: XGBoost and LSTM use recursive/rolling multi-step forecast (only train
  and previous predictions as inputs for test period). SARIMA uses forecast(steps=...) natively.
- LSTM: scale -> train -> rolling predict -> inverse_transform -> RMSE (same units as targets).
- Output: benchmark_table_cna.csv/md, benchmark_table_rn.csv/md (reports and documents/), viz PNGs (visualizations/week3/), task2_conclusion.md (reports and documents/).
- Uses tuned defaults: SARIMA broader search, XGBoost grid (best wMAPE), LSTM early stopping + 64 units.
"""
import os
import warnings
warnings.filterwarnings("ignore")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
VIZ_DIR = os.path.join(ROOT, "visualizations")
REPORTS_DIR = os.path.join(ROOT, "reports and documents")

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler


def weighted_mape(actual, pred):
    """Weighted Mean Absolute Percentage Error (%). 100 * sum(|actual - pred|) / sum(actual). Lower = better efficiency."""
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    n = min(len(actual), len(pred))
    if n == 0:
        return np.nan
    actual = actual[:n]
    pred = pred[:n]
    mask = ~(np.isnan(actual) | np.isnan(pred))
    actual = actual[mask]
    pred = pred[mask]
    if len(actual) == 0 or np.sum(np.abs(actual)) < 1e-10:
        return np.nan
    return 100.0 * np.sum(np.abs(actual - pred)) / np.sum(actual)

# Optional: pmdarima for auto_arima
try:
    from pmdarima import auto_arima
    HAS_PMDARIMA = True
except ImportError:
    HAS_PMDARIMA = False

from statsmodels.tsa.statespace.sarimax import SARIMAX
import xgboost as xgb

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping
    HAS_KERAS = True
except ImportError:
    HAS_KERAS = False
    EarlyStopping = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- Config ---
TRAIN_QUARTERS = [
    "pbj_data_florida_with_rating_q1_2024.csv",
    "pbj_data_florida_with_rating_q2_2024.csv",
    "pbj_data_florida_with_rating_q3_2024.csv",
    "pbj_data_florida_with_rating_q4_2024.csv",
]
TEST_FILE = "pbj_data_florida_with_rating_q1_2025.csv"
DATE_COL = "WorkDate"
PROVNUM_COL = "PROVNUM"
RATING_ORDER = [5, 4, 3, 2]  # 4 facilities per rating = 16
SEQ_LEN = 14  # LSTM sequence length (7–14 days)
RANDOM_STATE = 42

# Model defaults (tuned for best accuracy)
SARIMA_MAX_ORDER = 7
SARIMA_MAX_P, SARIMA_MAX_Q = 4, 4
SARIMA_MAX_P_SEASONAL, SARIMA_MAX_Q_SEASONAL = 2, 2
XGB_N_ESTIMATORS_GRID = [100, 200]
XGB_MAX_DEPTH_GRID = [5, 6]
XGB_LEARNING_RATE = 0.05
XGB_VAL_FRAC = 0.2
LSTM_UNITS = 64
LSTM_EPOCHS = 50
LSTM_BATCH = 24
LSTM_PATIENCE = 8


def load_merged_2024():
    dfs = []
    for f in TRAIN_QUARTERS:
        if not os.path.exists(f):
            raise FileNotFoundError(f"Train file not found: {f}")
        dfs.append(pd.read_csv(f))
    df = pd.concat(dfs, ignore_index=True)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    df = df.sort_values([PROVNUM_COL, DATE_COL]).reset_index(drop=True)
    return df


def load_test_jan_feb():
    if not os.path.exists(TEST_FILE):
        raise FileNotFoundError(f"Test file not found: {TEST_FILE}")
    df = pd.read_csv(TEST_FILE)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y%m%d")
    jan = df[(df[DATE_COL].dt.year == 2025) & (df[DATE_COL].dt.month == 1)].copy()
    feb = df[(df[DATE_COL].dt.year == 2025) & (df[DATE_COL].dt.month == 2)].copy()
    return jan, feb


def select_16_facilities(train_df):
    """4 facilities per star rating (5,4,3,2), by most records in 2024."""
    if "overall_rating" not in train_df.columns:
        # Fallback: top 16 by record count
        cnt = train_df.groupby(PROVNUM_COL).size().sort_values(ascending=False)
        return cnt.head(16).index.tolist()
    train_df["overall_rating"] = pd.to_numeric(train_df["overall_rating"], errors="coerce")
    train_df = train_df.dropna(subset=["overall_rating"])
    train_df["overall_rating"] = train_df["overall_rating"].clip(1, 5)
    selected = []
    for r in RATING_ORDER:
        sub = train_df[train_df["overall_rating"] == r]
        prov_counts = sub.groupby(PROVNUM_COL).size().sort_values(ascending=False)
        facs = prov_counts.head(4).index.tolist()
        selected.extend(facs)
    return selected[:16]


def add_features(df):
    """Add lags 1,2,7; DayOfWeek; IsWeekend; Month. Operate per facility."""
    out = df.copy()
    out["DayOfWeek"] = out[DATE_COL].dt.dayofweek
    out["IsWeekend"] = (out["DayOfWeek"] >= 5).astype(int)
    out["Month"] = out[DATE_COL].dt.month
    return out


def build_supervised_per_facility(fac_df, target_col, lags=(1, 2, 7)):
    """Build tabular features with lags. fac_df must be sorted by date. Includes date for train/test split."""
    fac_df = fac_df.sort_values(DATE_COL).reset_index(drop=True)
    y = fac_df[target_col].values
    dates = fac_df[DATE_COL].values
    rows = []
    for i in range(max(lags), len(fac_df)):
        row = {
            "date": pd.Timestamp(dates[i]),
            "y": y[i],
            "lag1": y[i - 1],
            "lag2": y[i - 2],
            "lag7": y[i - 7],
            "DayOfWeek": fac_df["DayOfWeek"].iloc[i],
            "IsWeekend": fac_df["IsWeekend"].iloc[i],
            "Month": fac_df["Month"].iloc[i],
        }
        rows.append(row)
    return pd.DataFrame(rows)


def build_lstm_sequences(fac_df, target_col, seq_len=SEQ_LEN):
    """Return X (n_samples, seq_len, 1), y (n_samples,), dates (n_samples,) for LSTM."""
    fac_df = fac_df.sort_values(DATE_COL).reset_index(drop=True)
    y = fac_df[target_col].values.astype(np.float32)
    dates = fac_df[DATE_COL]
    X, Y, D = [], [], []
    for i in range(seq_len, len(fac_df)):
        X.append(y[i - seq_len : i].reshape(seq_len, 1))
        Y.append(y[i])
        D.append(dates.iloc[i])
    return np.array(X), np.array(Y), D


def train_predict_sarima(train_ts, test_dates_jan, test_dates_feb, test_jan_vals, test_feb_vals):
    """Fit SARIMA on train_ts; forecast Jan and Feb 2025. Return (rmse_jan, rmse_feb, mae_jan, mae_feb, pred_jan, pred_feb)."""
    y = train_ts.astype(float).values
    empty = np.array([])
    if len(y) < 30 or np.isnan(y).any():
        return np.nan, np.nan, np.nan, np.nan, empty.copy(), empty.copy()
    n_jan = len(test_jan_vals)
    n_feb = len(test_feb_vals)
    try:
        if HAS_PMDARIMA:
            model = auto_arima(
                y,
                seasonal=True,
                m=7,
                stepwise=True,
                suppress_warnings=True,
                error_action="ignore",
                max_order=SARIMA_MAX_ORDER,
                max_p=SARIMA_MAX_P,
                max_q=SARIMA_MAX_Q,
                max_P=SARIMA_MAX_P_SEASONAL,
                max_Q=SARIMA_MAX_Q_SEASONAL,
            )
            order = model.order
            seasonal_order = model.seasonal_order
        else:
            order = (1, 0, 1)
            seasonal_order = (1, 0, 1, 7)
        fit = SARIMAX(y, order=order, seasonal_order=seasonal_order).fit(disp=False)
        pred_jan = fit.forecast(steps=n_jan) if n_jan else empty.copy()
        pred_feb = fit.forecast(steps=n_feb) if n_feb else empty.copy()
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, empty.copy(), empty.copy()
    pred_jan = np.maximum(0, np.asarray(pred_jan, dtype=float))
    pred_feb = np.maximum(0, np.asarray(pred_feb, dtype=float))
    rmse_jan = np.sqrt(mean_squared_error(test_jan_vals, pred_jan)) if n_jan else np.nan
    rmse_feb = np.sqrt(mean_squared_error(test_feb_vals, pred_feb)) if n_feb else np.nan
    mae_jan = mean_absolute_error(test_jan_vals, pred_jan) if n_jan else np.nan
    mae_feb = mean_absolute_error(test_feb_vals, pred_feb) if n_feb else np.nan
    return rmse_jan, rmse_feb, mae_jan, mae_feb, pred_jan, pred_feb


def train_predict_xgboost(train_sup, test_jan_sup, test_feb_sup):
    """XGBoost with recursive (multi-step) forecast: no test actuals in features. Return (rmse_jan, rmse_feb, mae_jan, mae_feb, pred_jan, pred_feb)."""
    feat_cols = ["lag1", "lag2", "lag7", "DayOfWeek", "IsWeekend", "Month"]
    X_tr = train_sup[feat_cols].values
    y_tr = train_sup["y"].values
    empty = np.array([])
    if len(X_tr) < 10:
        return np.nan, np.nan, np.nan, np.nan, empty.copy(), empty.copy()

    n_est, depth = 100, 5
    if len(X_tr) >= 60:
        n_val = max(14, int(XGB_VAL_FRAC * len(X_tr)))
        X_val, y_val = X_tr[-n_val:], y_tr[-n_val:]
        X_fit, y_fit = X_tr[:-n_val], y_tr[:-n_val]
        best_wmape = np.inf
        for ne in XGB_N_ESTIMATORS_GRID:
            for md in XGB_MAX_DEPTH_GRID:
                m = xgb.XGBRegressor(
                    n_estimators=ne,
                    max_depth=md,
                    learning_rate=XGB_LEARNING_RATE,
                    random_state=RANDOM_STATE,
                )
                m.fit(X_fit, y_fit)
                w = weighted_mape(y_val, np.maximum(0, m.predict(X_val)))
                if not np.isnan(w) and w < best_wmape:
                    best_wmape = w
                    n_est, depth = ne, md
    model = xgb.XGBRegressor(
        n_estimators=n_est,
        max_depth=depth,
        learning_rate=XGB_LEARNING_RATE,
        random_state=RANDOM_STATE,
    )
    model.fit(X_tr, y_tr)

    # Recursive forecast: use only train history; for each test day use previous *predicted* values as lags.
    train_sup_sorted = train_sup.sort_values("date")
    history = list(train_sup_sorted["y"].values[-7:])  # need at least 7 for lag7
    if len(history) < 7:
        return np.nan, np.nan, np.nan, np.nan, empty.copy(), empty.copy()

    # Build ordered test rows (date, DayOfWeek, IsWeekend, Month, actual_y) for Jan then Feb
    test_rows = []
    for sup in (test_jan_sup, test_feb_sup):
        if len(sup) == 0:
            continue
        for _, row in sup.sort_values("date").iterrows():
            test_rows.append({
                "date": row["date"],
                "DayOfWeek": row["DayOfWeek"],
                "IsWeekend": row["IsWeekend"],
                "Month": row["Month"],
                "y": row["y"],
            })
    if not test_rows:
        return np.nan, np.nan, np.nan, np.nan, empty.copy(), empty.copy()

    preds_all = []
    actuals_all = []
    jan_len = len(test_jan_sup)

    for r in test_rows:
        lag1 = history[-1]
        lag2 = history[-2] if len(history) >= 2 else history[-1]
        lag7 = history[-7] if len(history) >= 7 else history[0]
        X = np.array([[lag1, lag2, lag7, r["DayOfWeek"], r["IsWeekend"], r["Month"]]], dtype=np.float64)
        p = float(model.predict(X)[0])
        p = max(0.0, p)
        preds_all.append(p)
        actuals_all.append(r["y"])
        history.append(p)

    pred_jan = np.array(preds_all[:jan_len]) if jan_len else empty.copy()
    pred_feb = np.array(preds_all[jan_len:]) if len(preds_all) > jan_len else empty.copy()
    actual_jan = np.array(actuals_all[:jan_len]) if jan_len else empty.copy()
    actual_feb = np.array(actuals_all[jan_len:]) if len(actuals_all) > jan_len else empty.copy()

    rmse_jan = np.sqrt(mean_squared_error(actual_jan, pred_jan)) if len(pred_jan) else np.nan
    rmse_feb = np.sqrt(mean_squared_error(actual_feb, pred_feb)) if len(pred_feb) else np.nan
    mae_jan = mean_absolute_error(actual_jan, pred_jan) if len(pred_jan) else np.nan
    mae_feb = mean_absolute_error(actual_feb, pred_feb) if len(pred_feb) else np.nan
    return rmse_jan, rmse_feb, mae_jan, mae_feb, pred_jan, pred_feb


def train_predict_lstm(train_X, train_Y, test_jan_Y, test_feb_Y):
    """
    LSTM with scale -> train -> rolling (multi-step) forecast: no test actuals in sequences.
    Uses last SEQ_LEN training values, then predicts Jan 1, Jan 2, ... Feb 28 recursively.
    Returns (rmse_jan, rmse_feb, mae_jan, mae_feb, pred_jan, pred_feb).
    """
    empty = np.array([])
    if not HAS_KERAS or len(train_X) < 20:
        return np.nan, np.nan, np.nan, np.nan, empty.copy(), empty.copy()
    seq_len = train_X.shape[1]
    # Fit scaler on training target only
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_Y.reshape(-1, 1))
    train_X_s = np.array([scaler.transform(train_X[i]) for i in range(len(train_X))])
    train_Y_s = scaler.transform(train_Y.reshape(-1, 1)).ravel()
    model = Sequential([
        keras.layers.Input(shape=(train_X.shape[1], train_X.shape[2])),
        LSTM(LSTM_UNITS, return_sequences=False),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    callbacks = [EarlyStopping(monitor="loss", patience=LSTM_PATIENCE, restore_best_weights=False)] if EarlyStopping else []
    model.fit(train_X_s, train_Y_s, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH, callbacks=callbacks, verbose=0)

    # Rolling forecast: buffer = last seq_len values (unscaled); each step predict next, then append to buffer.
    buffer = list(train_X[-1].ravel())  # last training sequence (unscaled)
    n_jan = len(test_jan_Y)
    n_feb = len(test_feb_Y)
    n_steps = n_jan + n_feb
    preds_all = []
    for _ in range(n_steps):
        X_batch = scaler.transform(np.array(buffer).reshape(-1, 1)).reshape(1, seq_len, 1).astype(np.float32)
        pred_s = model.predict(X_batch, verbose=0)
        pred = float(scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()[0])
        pred = max(0.0, pred)
        preds_all.append(pred)
        buffer.append(pred)
        buffer = buffer[-seq_len:]

    pred_jan = np.array(preds_all[:n_jan]) if n_jan else empty.copy()
    pred_feb = np.array(preds_all[n_jan : n_jan + n_feb]) if n_feb else empty.copy()
    rmse_jan = np.sqrt(mean_squared_error(test_jan_Y, pred_jan)) if n_jan else np.nan
    rmse_feb = np.sqrt(mean_squared_error(test_feb_Y, pred_feb)) if n_feb else np.nan
    mae_jan = mean_absolute_error(test_jan_Y, pred_jan) if n_jan else np.nan
    mae_feb = mean_absolute_error(test_feb_Y, pred_feb) if n_feb else np.nan
    return rmse_jan, rmse_feb, mae_jan, mae_feb, pred_jan, pred_feb


def run_benchmark(train_df, test_jan_df, test_feb_df, facilities, target_col, output_table, output_md, viz_fname, metric_label, target_label):
    """Run SARIMA/XGBoost/LSTM for one target; save CSV, MD, PNG, and actual-vs-predicted table."""
    results = []
    actual_pred_rows = []  # for actual vs predicted table (Facility, Model, Actual_avg_Jan, Pred_avg_Jan, MAE_Jan)
    for provnum in facilities:
        tr = train_df[train_df[PROVNUM_COL] == provnum].copy()
        tj = test_jan_df[test_jan_df[PROVNUM_COL] == provnum].copy()
        tf_ = test_feb_df[test_feb_df[PROVNUM_COL] == provnum].copy()
        if len(tr) < 50 or target_col not in tr.columns:
            continue
        name = tr["PROVNAME"].iloc[0] if "PROVNAME" in tr.columns else str(provnum)
        short_name = (name[:20] + "..") if len(str(name)) > 20 else name

        combined = pd.concat([tr, tj, tf_], ignore_index=True).sort_values(DATE_COL).reset_index(drop=True)
        combined = add_features(combined)

        train_ts = tr.sort_values(DATE_COL)[target_col]
        actual_jan = tj[target_col].values if len(tj) else np.array([])
        actual_feb = tf_[target_col].values if len(tf_) else np.array([])
        sarima_rmse_jan, sarima_rmse_feb, sarima_mae_jan, sarima_mae_feb, sarima_pred_jan, sarima_pred_feb = train_predict_sarima(
            train_ts, None, None, actual_jan, actual_feb
        )

        full_sup = build_supervised_per_facility(combined, target_col=target_col)
        full_sup["date"] = pd.to_datetime(full_sup["date"])
        train_sup = full_sup[full_sup["date"].dt.year == 2024]
        test_jan_sup = full_sup[(full_sup["date"].dt.year == 2025) & (full_sup["date"].dt.month == 1)]
        test_feb_sup = full_sup[(full_sup["date"].dt.year == 2025) & (full_sup["date"].dt.month == 2)]
        xgb_rmse_jan, xgb_rmse_feb, xgb_mae_jan, xgb_mae_feb, xgb_pred_jan, xgb_pred_feb = train_predict_xgboost(train_sup, test_jan_sup, test_feb_sup)

        lstm_rmse_jan = lstm_rmse_feb = lstm_mae_jan = lstm_mae_feb = np.nan
        lstm_pred_jan = lstm_pred_feb = np.array([])
        # Build LSTM sequences from combined so we have 2024 training sequences; forecast is recursive (no test actuals).
        lstm_X, lstm_Y, lstm_D = build_lstm_sequences(combined, target_col=target_col)
        if len(lstm_D) > 0:
            lstm_D = pd.to_datetime(lstm_D)
            train_mask = lstm_D.year == 2024
            train_X = lstm_X[train_mask]
            train_Y = lstm_Y[train_mask]
            lstm_rmse_jan, lstm_rmse_feb, lstm_mae_jan, lstm_mae_feb, lstm_pred_jan, lstm_pred_feb = train_predict_lstm(
                train_X, train_Y, actual_jan, actual_feb
            )

        def _r(x):
            return round(float(x), 2) if x is not None and not (isinstance(x, float) and np.isnan(x)) else None

        for model_name, rj, rf, mj, mf, pj, pf in [
            ("SARIMA", sarima_rmse_jan, sarima_rmse_feb, sarima_mae_jan, sarima_mae_feb, sarima_pred_jan, sarima_pred_feb),
            ("XGBoost", xgb_rmse_jan, xgb_rmse_feb, xgb_mae_jan, xgb_mae_feb, xgb_pred_jan, xgb_pred_feb),
            ("LSTM", lstm_rmse_jan, lstm_rmse_feb, lstm_mae_jan, lstm_mae_feb, lstm_pred_jan, lstm_pred_feb),
        ]:
            wmape_jan = weighted_mape(actual_jan, pj)
            wmape_feb = weighted_mape(actual_feb, pf)
            results.append({
                "PROVNUM": provnum,
                "Facility": short_name,
                "Model": model_name,
                "Test_Jan_2025_RMSE": _r(rj),
                "Test_Feb_2025_RMSE": _r(rf),
                "Test_Jan_2025_MAE": _r(mj),
                "Test_Feb_2025_MAE": _r(mf),
                "Test_Jan_2025_wMAPE": _r(wmape_jan),
                "Test_Feb_2025_wMAPE": _r(wmape_feb),
            })
            # Actual vs predicted: use Jan 2025 (avg actual, avg predicted, wMAPE for efficiency)
            a_jan = actual_jan if len(actual_jan) else np.array([np.nan])
            p_jan = pj if len(pj) else np.array([np.nan])
            actual_pred_rows.append({
                "Facility": short_name,
                "Model": model_name,
                "Actual_avg_Jan": round(float(np.nanmean(a_jan)), 1),
                "Pred_avg_Jan": round(float(np.nanmean(p_jan)), 1),
                "wMAPE_Jan_%": _r(wmape_jan),
            })

    res_df = pd.DataFrame(results)
    res_df.to_csv(output_table, index=False)
    print(f"Saved: {output_table}")

    md = [f"# {target_label} Forecast – Benchmark Table (Task 2)", ""]
    md.append(f"Train: All 2024. Test: Jan 2025, Feb 2025. Target: **{target_col}**. Features: lags 1, 2, 7; DayOfWeek; IsWeekend; Month.")
    md.append("")
    md.append("## Pivot view (one row per facility)")
    md.append("")
    md.append("| PROVNUM | Facility | SARIMA Jan (wMAPE%) | SARIMA Feb (wMAPE%) | XGBoost Jan (wMAPE%) | XGBoost Feb (wMAPE%) | LSTM Jan (wMAPE%) | LSTM Feb (wMAPE%) |")
    md.append("|---------|----------|---------------------|---------------------|----------------------|----------------------|-------------------|-------------------|")
    for prov in res_df["PROVNUM"].unique():
        sub = res_df[res_df["PROVNUM"] == prov]
        row = sub.iloc[0]
        sarima = sub[sub["Model"] == "SARIMA"].iloc[0]
        xgb = sub[sub["Model"] == "XGBoost"].iloc[0]
        lstm = sub[sub["Model"] == "LSTM"].iloc[0]
        md.append(f"| {prov} | {row['Facility']} | {sarima['Test_Jan_2025_wMAPE']} | {sarima['Test_Feb_2025_wMAPE']} | {xgb['Test_Jan_2025_wMAPE']} | {xgb['Test_Feb_2025_wMAPE']} | {lstm['Test_Jan_2025_wMAPE']} | {lstm['Test_Feb_2025_wMAPE']} |")
    md.append("")
    md.append("## Full table (all metrics)")
    md.append("")
    md.append("| PROVNUM | Facility | Model | Test Jan 2025 (wMAPE%) | Test Feb 2025 (wMAPE%) | Test Jan 2025 (RMSE) | Test Feb 2025 (RMSE) | Test Jan 2025 (MAE) | Test Feb 2025 (MAE) |")
    md.append("|---------|----------|-------|------------------------|------------------------|---------------------|----------------------|---------------------|----------------------|")
    for _, r in res_df.iterrows():
        md.append(f"| {r['PROVNUM']} | {r['Facility']} | {r['Model']} | {r['Test_Jan_2025_wMAPE']} | {r['Test_Feb_2025_wMAPE']} | {r['Test_Jan_2025_RMSE']} | {r['Test_Feb_2025_RMSE']} | {r['Test_Jan_2025_MAE']} | {r['Test_Feb_2025_MAE']} |")
    with open(output_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Saved: {output_md}")

    viz_dir = os.path.join(VIZ_DIR, "week3")
    os.makedirs(viz_dir, exist_ok=True)
    agg = res_df.groupby("Model").agg({
        "Test_Jan_2025_wMAPE": "mean", "Test_Feb_2025_wMAPE": "mean",
    }).reindex(["SARIMA", "XGBoost", "LSTM"])
    x = np.arange(3)
    w = 0.35
    fig, ax1 = plt.subplots(1, 1, figsize=(8, 5))
    ax1.bar(x - w/2, agg["Test_Jan_2025_wMAPE"], w, label="Jan 2025", color="steelblue")
    ax1.bar(x + w/2, agg["Test_Feb_2025_wMAPE"], w, label="Feb 2025", color="coral")
    ax1.set_xticks(x)
    ax1.set_xticklabels(agg.index)
    ax1.set_ylabel("Mean wMAPE (%)")
    ax1.set_title("Prediction efficiency (wMAPE %)\nlower = better efficiency")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)
    fig.suptitle(f"{target_label} benchmark — efficiency by model (16 facilities, test: Jan–Feb 2025)", fontsize=12, y=1.02)
    plt.tight_layout()
    viz_path = os.path.join(viz_dir, viz_fname)
    plt.savefig(viz_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {viz_path}")

    # Actual vs predicted table (first 24 rows) as image + CSV
    ap_df = pd.DataFrame(actual_pred_rows)
    max_rows = 24
    ap_show = ap_df.head(max_rows)
    table_csv = viz_fname.replace("_visualization.png", "_actual_vs_predicted.csv")
    ap_df.to_csv(os.path.join(viz_dir, table_csv), index=False)
    print(f"Saved: {os.path.join(viz_dir, table_csv)} (full); showing first {len(ap_show)} rows in figure")
    fig2, ax = plt.subplots(figsize=(10, min(10, 0.35 * len(ap_show) + 1)))
    ax.axis("off")
    cols = ["Facility", "Model", "Actual_avg_Jan", "Pred_avg_Jan", "wMAPE_Jan_%"]
    cell_text = ap_show[cols].astype(str).values.tolist()
    table = ax.table(
        cellText=cell_text,
        colLabels=cols,
        loc="center",
        cellLoc="center",
        colColours=["#4472C4"] * len(cols),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)
    ax.set_title(
        f"{target_label}: Actual vs predicted (Jan 2025 avg) — first {len(ap_show)} of {len(ap_df)} rows\n"
        "Lower wMAPE % = better efficiency (relative error).",
        fontsize=10,
    )
    plt.tight_layout()
    table_fname = viz_fname.replace("_visualization.png", "_actual_vs_predicted.png")
    plt.savefig(os.path.join(viz_dir, table_fname), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {os.path.join(viz_dir, table_fname)}")
    return res_df


def main():
    print("Loading 2024 train data (merged q1–q4)...")
    train_df = load_merged_2024()
    train_df = train_df[(train_df[DATE_COL].dt.year == 2024)]
    print("Loading Jan & Feb 2025 test data...")
    test_jan_df, test_feb_df = load_test_jan_feb()

    facilities = select_16_facilities(train_df)
    print(f"Selected 16 facilities: {facilities}")

    train_df = add_features(train_df)
    test_jan_df = add_features(test_jan_df)
    test_feb_df = add_features(test_feb_df)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(VIZ_DIR, "week3"), exist_ok=True)
    # CNA benchmark
    print("\n--- Target: Hrs_CNA ---")
    cna_df = run_benchmark(
        train_df, test_jan_df, test_feb_df, facilities,
        target_col="Hrs_CNA",
        output_table=os.path.join(REPORTS_DIR, "benchmark_table_cna.csv"),
        output_md=os.path.join(REPORTS_DIR, "benchmark_table_cna.md"),
        viz_fname="benchmark_cna_visualization.png",
        metric_label="CNA hours",
        target_label="CNA Staffing Hours",
    )

    # RN benchmark (same setup, target = Hrs_RN)
    if "Hrs_RN" in train_df.columns:
        print("\n--- Target: Hrs_RN ---")
        rn_df = run_benchmark(
            train_df, test_jan_df, test_feb_df, facilities,
            target_col="Hrs_RN",
            output_table=os.path.join(REPORTS_DIR, "benchmark_table_rn.csv"),
            output_md=os.path.join(REPORTS_DIR, "benchmark_table_rn.md"),
            viz_fname="benchmark_rn_visualization.png",
            metric_label="RN hours",
            target_label="RN Staffing Hours",
        )
    else:
        rn_df = None
        print("\nHrs_RN not in data; skipping RN benchmark.")

    # Task 2 Conclusion (3 bullets)
    def mean_wmape(df):
        if df is None or len(df) == 0:
            return None, None
        g = df.groupby("Model")[["Test_Jan_2025_wMAPE", "Test_Feb_2025_wMAPE"]].mean().mean(axis=1)
        xgb = g.get("XGBoost", np.nan)
        lstm = g.get("LSTM", np.nan)
        return (float(xgb) if pd.notna(xgb) else None), (float(lstm) if pd.notna(lstm) else None)

    cna_xgb, cna_lstm = mean_wmape(cna_df)
    rn_xgb, rn_lstm = mean_wmape(rn_df) if rn_df is not None else (None, None)
    cna_str = f" (e.g. XGBoost/LSTM mean wMAPE ~ {cna_xgb:.1f}–{cna_lstm:.1f}%)" if cna_xgb is not None and cna_lstm is not None else ""
    rn_str = f" (e.g. mean wMAPE ~ {rn_xgb:.0f}–{rn_lstm:.0f}%)" if rn_xgb is not None and rn_lstm is not None else ""
    conclusion = [
        "# Task 2 Conclusion (Benchmark)",
        "",
        "- **Baseline single-facility:** We ran baseline models (SARIMA, XGBoost, LSTM) for one facility at a time, using only that facility’s 2024 history; test period Jan–Feb 2025. Accuracy is reported as wMAPE % (efficiency).",
        f"- **CNA (stable data):** For CNA hours, models achieve reasonable efficiency{cna_str}. Single-facility baselines are adequate for this target. Lower wMAPE % = better relative accuracy.",
        f"- **RN (stochastic / “nasty” data):** For RN hours, all three models show higher wMAPE{rn_str}. Relying only on one facility’s history is insufficient for RN.",
        "- **Next step (Task 3):** We should use data from facilities in the same ownership (or similar group) to borrow signal and improve RN forecasts (Smart Borrowing / Data Augmentation).",
        "",
    ]
    with open(os.path.join(REPORTS_DIR, "task2_conclusion.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(conclusion))
    print("\nSaved: task2_conclusion.md")

    print("\nDone.")


if __name__ == "__main__":
    main()
