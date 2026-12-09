# OfEd Campus Program (Maharashtra) — Brief 1

**Brief:** *Warn a city a day ahead about bad air, and beat a simple guess*  
**Dataset:** [`AkshayKarthick/india-weather-air-quality`](https://huggingface.co/datasets/AkshayKarthick/india-weather-air-quality) (Open-Meteo CAMS + ERA5 modelled daily values, `2022-08-05` to `2026-12-07`)

## Summary of Results (Latest 60 Days: `2026-10-08` to `2026-12-06`)

| City | Persistence Baseline MAE | Linear Regression MAE | Improvement | Next-Day Forecast (`2026-12-08`) |
|---|---|---|---|---|
| **Delhi** | `20.95 µg/m³` | `19.54 µg/m³` | `-1.41 µg/m³` (6.7% lower error) | `75.43 µg/m³` |
| **Chennai** | `8.95 µg/m³` | `8.63 µg/m³` | `-0.32 µg/m³` (3.6% lower error) | `44.32 µg/m³` |

## Files
- `brief1_air_quality_forecast.ipynb` — Full runnable notebook with embedded charts and outputs
- `OfEd_Brief1_Air_Quality_Notebook.pdf` — Exported PDF for OfEd submission
- `run_analysis.py` — Standalone reproducible Python script
- `outputs/pm25_vs_wind_oct_nov_2026.png` — Oct–Nov 2026 PM2.5 vs. max wind speed chart (Delhi & Chennai)
- `outputs/baseline_vs_model_60d.png` — 60-day test comparison chart
- `outputs/metrics.json` — Exact metrics and latest-day inputs
