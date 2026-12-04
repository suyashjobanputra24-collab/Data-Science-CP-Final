"""
Demand Forecasting Module for FoodOps AI
Provides hourly, daily, and outlet-level order volume forecasting using
strictly chronological train/validation splits (zero temporal leakage).

NOTE ON DATA PROVENANCE:
The canonical prototype dataset contains `hour` (0-23) without calendar timestamps.
Chronological timestamps across a 30-day operational window are deterministically
synthesized preserving the empirical hourly distribution and clearly labeled as a
simulated temporal overlay for forecasting demonstration.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import RANDOM_SEED


def attach_simulated_operational_dates(
    df: pd.DataFrame,
    n_days: int = 30,
    outlets: Optional[List[str]] = None,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Deterministically map orders onto a 30-day chronological horizon preserving each
    order's actual `hour` and realistic day-of-week demand curves.
    """
    rng = np.random.default_rng(seed)
    work = df.copy()
    n = len(work)

    # Higher order weight on Fri-Sun
    day_indices = np.arange(n_days)
    dow = day_indices % 7  # 0=Mon .. 6=Sun
    day_weights = np.where(dow >= 4, 1.32, 0.90)
    day_probs = day_weights / day_weights.sum()

    assigned_days = rng.choice(day_indices, size=n, p=day_probs)
    base_date = pd.Timestamp("2026-11-01")
    minutes = rng.integers(0, 60, size=n)

    work["sim_day_index"] = assigned_days
    work["sim_timestamp"] = [
        base_date + pd.Timedelta(days=int(d), hours=int(h), minutes=int(m))
        for d, h, m in zip(assigned_days, work["hour"].astype(int), minutes)
    ]
    work["sim_date"] = work["sim_timestamp"].dt.strftime("%Y-%m-%d")
    work["sim_dow"] = work["sim_timestamp"].dt.dayofweek

    if outlets:
        if "outlet_code" not in work.columns:
            work["outlet_code"] = rng.choice(outlets, size=n)

    return work


def run_demand_forecasting(
    df: pd.DataFrame,
    outlets: Optional[List[str]] = None,
    n_days: int = 30,
) -> Dict[str, Any]:
    """
    Train and evaluate hourly and daily demand forecasting models using strict
    chronological validation (first 24 days train, last 6 days held-out validation).
    """
    outlet_list = outlets or ["OUT-BLR-KOR", "OUT-BLR-IND", "OUT-BLR-HSR", "OUT-MUM-BAN"]
    enriched = attach_simulated_operational_dates(df, n_days=n_days, outlets=outlet_list)

    # Aggregate to hourly grid (all days x 24 hours) so zero-order hours are preserved
    all_hours = pd.MultiIndex.from_product(
        [range(n_days), range(24)], names=["sim_day_index", "hour"]
    ).to_frame(index=False)
    hourly_counts = (
        enriched.groupby(["sim_day_index", "hour"])
        .size()
        .reset_index(name="order_count")
    )
    hourly_df = all_hours.merge(hourly_counts, on=["sim_day_index", "hour"], how="left")
    hourly_df["order_count"] = hourly_df["order_count"].fillna(0).astype(float)
    hourly_df["dow"] = hourly_df["sim_day_index"] % 7
    hourly_df["is_weekend"] = (hourly_df["dow"] >= 5).astype(int)
    hourly_df["hour_sin"] = np.sin(2 * np.pi * hourly_df["hour"] / 24.0)
    hourly_df["hour_cos"] = np.cos(2 * np.pi * hourly_df["hour"] / 24.0)
    hourly_df["is_lunch_peak"] = hourly_df["hour"].between(12, 14).astype(int)
    hourly_df["is_dinner_peak"] = hourly_df["hour"].between(19, 22).astype(int)

    # Lag features (strictly causal: prior 24h and prior 1h)
    hourly_df = hourly_df.sort_values(["sim_day_index", "hour"]).reset_index(drop=True)
    hourly_df["lag_1h"] = hourly_df["order_count"].shift(1).fillna(hourly_df["order_count"].mean())
    hourly_df["lag_24h"] = hourly_df["order_count"].shift(24).fillna(hourly_df["order_count"].mean())

    feature_cols = [
        "hour", "dow", "is_weekend", "hour_sin", "hour_cos",
        "is_lunch_peak", "is_dinner_peak", "lag_1h", "lag_24h"
    ]

    # Chronological Split: First 80% of days for training, last 20% for validation
    split_day = int(n_days * 0.80)
    train_df = hourly_df[hourly_df["sim_day_index"] < split_day]
    val_df = hourly_df[hourly_df["sim_day_index"] >= split_day]

    X_train, y_train = train_df[feature_cols], train_df["order_count"]
    X_val, y_val = val_df[feature_cols], val_df["order_count"]

    models = {
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=120, max_depth=5, random_state=RANDOM_SEED),
        "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=RANDOM_SEED, n_jobs=-1),
        "RidgeRegression": Ridge(alpha=1.0, random_state=RANDOM_SEED),
    }

    benchmarks = []
    fitted = {}
    for name, est in models.items():
        est.fit(X_train, y_train)
        preds = np.maximum(0.0, est.predict(X_val))
        fitted[name] = est
        mae = float(mean_absolute_error(y_val, preds))
        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
        # Symmetric MAPE safe for near-zero overnight hours
        smape = float(np.mean(200.0 * np.abs(y_val - preds) / (np.abs(y_val) + np.abs(preds) + 1e-6)))
        benchmarks.append({
            "Model": name,
            "Hourly MAE (orders)": round(mae, 2),
            "Hourly RMSE (orders)": round(rmse, 2),
            "sMAPE (%)": round(smape, 1),
        })

    # Seasonal Naive baseline (training mean by hour & weekend)
    naive_map = train_df.groupby(["hour", "is_weekend"])["order_count"].mean().to_dict()
    naive_preds = np.array([
        naive_map.get((int(r.hour), int(r.is_weekend)), float(y_train.mean()))
        for r in val_df.itertuples()
    ])
    benchmarks.append({
        "Model": "Seasonal Naive (Hour+Weekend Mean)",
        "Hourly MAE (orders)": round(float(mean_absolute_error(y_val, naive_preds)), 2),
        "Hourly RMSE (orders)": round(float(np.sqrt(mean_squared_error(y_val, naive_preds))), 2),
        "sMAPE (%)": round(float(np.mean(200.0 * np.abs(y_val - naive_preds) / (np.abs(y_val) + np.abs(naive_preds) + 1e-6))), 1),
    })

    benchmarks.sort(key=lambda r: r["Hourly RMSE (orders)"])
    best_name = benchmarks[0]["Model"]
    best_model = fitted.get(best_name, fitted["HistGradientBoosting"])

    # Forecast next 24 hours (Day n_days) iteratively
    last_day_df = hourly_df[hourly_df["sim_day_index"] == n_days - 1].sort_values("hour")
    next_dow = n_days % 7
    next_is_weekend = int(next_dow >= 5)
    next_24h_forecast = []
    prev_1h = float(last_day_df.iloc[-1]["order_count"])

    for h in range(24):
        lag_24 = float(last_day_df[last_day_df["hour"] == h]["order_count"].iloc[0])
        row_x = pd.DataFrame([{
            "hour": h,
            "dow": next_dow,
            "is_weekend": next_is_weekend,
            "hour_sin": np.sin(2 * np.pi * h / 24.0),
            "hour_cos": np.cos(2 * np.pi * h / 24.0),
            "is_lunch_peak": int(12 <= h <= 14),
            "is_dinner_peak": int(19 <= h <= 22),
            "lag_1h": prev_1h,
            "lag_24h": lag_24,
        }])
        pred_val = max(0.0, float(best_model.predict(row_x)[0]))
        prev_1h = pred_val
        hist_avg = float(hourly_df[hourly_df["hour"] == h]["order_count"].mean())
        next_24h_forecast.append({
            "hour": h,
            "hour_label": f"{h:02d}:00",
            "historical_avg_orders": round(hist_avg, 1),
            "predicted_orders": round(pred_val, 1),
            "is_peak_hour": bool((12 <= h <= 14) or (19 <= h <= 22)),
        })

    # Daily volume series (historical + 7-day projection)
    daily_hist = (
        hourly_df.groupby("sim_day_index")
        .agg(actual_orders=("order_count", "sum"), dow=("dow", "first"))
        .reset_index()
    )
    base_date = pd.Timestamp("2026-11-01")
    daily_series = []
    for r in daily_hist.itertuples():
        dt_str = (base_date + pd.Timedelta(days=int(r.sim_day_index))).strftime("%b %d")
        daily_series.append({
            "date_label": dt_str,
            "actual_orders": int(round(r.actual_orders)),
            "predicted_orders": None,
            "type": "historical",
        })

    dow_means = daily_hist.groupby("dow")["actual_orders"].mean().to_dict()
    for ahead in range(7):
        future_day = n_days + ahead
        f_dow = future_day % 7
        dt_str = (base_date + pd.Timedelta(days=future_day)).strftime("%b %d")
        daily_series.append({
            "date_label": dt_str,
            "actual_orders": None,
            "predicted_orders": int(round(dow_means.get(f_dow, float(daily_hist["actual_orders"].mean())))),
            "type": "forecast",
        })

    # Peak hours identification
    peak_hours = sorted(next_24h_forecast, key=lambda x: x["predicted_orders"], reverse=True)[:5]

    # Outlet-level demand breakdown
    outlet_shares = enriched["outlet_code"].value_counts(normalize=True).to_dict()
    total_next_day = sum(x["predicted_orders"] for x in next_24h_forecast)
    outlet_forecasts = []
    for oc, share in outlet_shares.items():
        hist_daily = float(len(enriched[enriched["outlet_code"] == oc]) / n_days)
        outlet_forecasts.append({
            "outlet_code": oc,
            "historical_daily_avg": round(hist_daily, 1),
            "tomorrow_forecast_orders": round(total_next_day * share, 1),
            "share_pct": round(float(share * 100.0), 1),
        })

    return {
        "data_disclosure": (
            "Chronological validation (first 24 days train, last 6 days test) over a deterministic "
            "30-day temporal overlay preserving canonical hourly order distributions."
        ),
        "best_model": best_name,
        "benchmarks": benchmarks,
        "hourly_forecast_24h": next_24h_forecast,
        "daily_series": daily_series,
        "peak_hours": peak_hours,
        "outlet_forecasts": outlet_forecasts,
        "tomorrow_total_predicted_orders": round(total_next_day, 0),
    }
