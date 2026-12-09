"""SWYNEX/OfEd Maharashtra Brief 1: Next-day PM2.5 forecast vs persistence baseline.

Cities: Delhi and Chennai (Tamil Nadu)
Dataset: AkshayKarthick/india-weather-air-quality (Open-Meteo CAMS + ERA5)
"""

from __future__ import annotations

import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load & join air_quality_daily.csv and weather_daily.csv on (date, city)
aq_cols = ["date", "city", "pm2_5_mean", "india_aqi_pm", "india_aqi_pm_category"]
wx_cols = ["date", "city", "wind_speed_10m_max", "temperature_2m_mean", "relative_humidity_2m_mean"]

aq = pd.read_csv(DATA_DIR / "air_quality_daily.csv", usecols=aq_cols)
wx = pd.read_csv(DATA_DIR / "weather_daily.csv", usecols=wx_cols)

df = pd.merge(aq, wx, on=["date", "city"], how="inner")
df["date"] = pd.to_datetime(df["date"])
df = df[df["city"].isin(["Delhi", "Chennai"])].sort_values(["city", "date"]).reset_index(drop=True)

# 2. Chart daily PM2.5 next to wind speed for October & November 2026
oct_nov = df[(df["date"] >= "2026-10-01") & (df["date"] <= "2026-11-30")].copy()

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)

for ax, city in zip(axes, ["Delhi", "Chennai"]):
    sub = oct_nov[oct_nov["city"] == city]
    ax2 = ax.twinx()

    l1 = ax.plot(sub["date"], sub["pm2_5_mean"], color="#dc2626", linewidth=2.2, label="PM2.5 Mean (µg/m³)")
    l2 = ax2.plot(sub["date"], sub["wind_speed_10m_max"], color="#2563eb", linewidth=1.8, linestyle="--", label="Max Wind Speed 10m (km/h)")

    ax.set_title(f"{city}: Daily PM2.5 vs. Max Wind Speed (Oct–Nov 2026, Open-Meteo)", fontsize=12, fontweight="bold", pad=8)
    ax.set_ylabel("PM2.5 (µg/m³)", color="#dc2626", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Wind Speed (km/h)", color="#2563eb", fontsize=10, fontweight="bold")
    ax.tick_params(axis="y", labelcolor="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#2563eb")
    ax2.grid(False)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper left", frameon=True, fontsize=9)

axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=7))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
fig.suptitle("India Air Quality & Weather (Oct–Nov 2026): PM2.5 Rises When Wind Drops", fontsize=14, fontweight="bold", y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.96])
chart_path = OUT_DIR / "pm25_vs_wind_oct_nov_2026.png"
fig.savefig(chart_path, dpi=180)
plt.close(fig)

# 3. Build next-day target & evaluate Persistence Baseline vs ML models on latest 60 days
features = ["pm2_5_mean", "wind_speed_10m_max", "temperature_2m_mean", "relative_humidity_2m_mean"]
results = {}

fig2, axes2 = plt.subplots(1, 2, figsize=(13, 4.8))

for ax, city in zip(axes2, ["Delhi", "Chennai"]):
    sub = df[df["city"] == city].sort_values("date").copy()
    sub["target_pm25_tomorrow"] = sub["pm2_5_mean"].shift(-1)

    # Save latest row (2026-12-07) for tomorrow's live forecast before dropping NaN target
    latest_row = sub.iloc[-1].copy()
    model_df = sub.dropna(subset=features + ["target_pm25_tomorrow"]).reset_index(drop=True)

    test_df = model_df.iloc[-60:].copy()
    train_df = model_df.iloc[:-60].copy()

    X_train, y_train = train_df[features], train_df["target_pm25_tomorrow"]
    X_test, y_test = test_df[features], test_df["target_pm25_tomorrow"]

    # Baseline: tomorrow = today
    y_pred_base = test_df["pm2_5_mean"].values
    mae_base = mean_absolute_error(y_test, y_pred_base)
    rmse_base = root_mean_squared_error(y_test, y_pred_base)

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    mae_lr = mean_absolute_error(y_test, y_pred_lr)
    rmse_lr = root_mean_squared_error(y_test, y_pred_lr)

    # Gradient Boosting Regressor
    gbr = GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=42)
    gbr.fit(X_train, y_train)
    y_pred_gbr = gbr.predict(X_test)
    mae_gbr = mean_absolute_error(y_test, y_pred_gbr)
    rmse_gbr = root_mean_squared_error(y_test, y_pred_gbr)

    # Forecast for tomorrow (from latest_row 2026-12-07)
    X_latest = pd.DataFrame([latest_row[features].to_dict()])
    next_day_lr = float(lr.predict(X_latest)[0])
    next_day_gbr = float(gbr.predict(X_latest)[0])

    # Plot actual vs baseline vs LinearRegression over last 60 days
    ax.plot(test_df["date"], y_test, color="#0f172a", linewidth=2.0, label="Actual Next-Day PM2.5")
    ax.plot(test_df["date"], y_pred_base, color="#94a3b8", linewidth=1.4, linestyle=":", label=f"Baseline (MAE {mae_base:.2f})")
    ax.plot(test_df["date"], y_pred_lr, color="#10b981", linewidth=1.8, label=f"Linear Reg (MAE {mae_lr:.2f})")
    ax.set_title(f"{city}: Latest 60 Days Test", fontsize=11, fontweight="bold")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=15))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(fontsize=8.5, loc="upper left")

    results[city] = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_start": str(test_df["date"].min().date()),
        "test_end": str(test_df["date"].max().date()),
        "baseline_mae": round(float(mae_base), 2),
        "baseline_rmse": round(float(rmse_base), 2),
        "linear_reg_mae": round(float(mae_lr), 2),
        "linear_reg_rmse": round(float(rmse_lr), 2),
        "gbr_mae": round(float(mae_gbr), 2),
        "gbr_rmse": round(float(rmse_gbr), 2),
        "latest_date": str(latest_row["date"].date()),
        "latest_pm25": round(float(latest_row["pm2_5_mean"]), 2),
        "latest_wind": round(float(latest_row["wind_speed_10m_max"]), 2),
        "latest_temp": round(float(latest_row["temperature_2m_mean"]), 2),
        "latest_rh": round(float(latest_row["relative_humidity_2m_mean"]), 2),
        "latest_india_aqi_pm": int(latest_row["india_aqi_pm"]),
        "latest_india_aqi_pm_cat": str(latest_row["india_aqi_pm_category"]),
        "forecast_tomorrow_lr": round(next_day_lr, 2),
        "forecast_tomorrow_gbr": round(next_day_gbr, 2),
    }

fig2.suptitle("Next-Day PM2.5 Forecast vs. Persistence Baseline (Latest 60 Days)", fontsize=13, fontweight="bold")
fig2.tight_layout()
chart2_path = OUT_DIR / "baseline_vs_model_60d.png"
fig2.savefig(chart2_path, dpi=180)
plt.close(fig2)

(OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))
