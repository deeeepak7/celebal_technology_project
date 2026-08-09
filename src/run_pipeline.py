"""
Runs the entire platform end-to-end:
  1. ETL:                merge halfhourly + households + weather + holidays
  2. Feature engineering: lags, rolling stats, calendar, weather
  3. Forecasting:         train LightGBM, evaluate on held-out recent period
  4. Anomaly detection:   residual z-scores + Isolation Forest on daily stats
  5. Recommendations:     rule engine -> action log (auto-executed or pending)

Usage:
    python run_pipeline.py                  # uses whatever is in data/
    python run_pipeline.py --sample_blocks 5 # limit to first 5 block_*.csv
                                              # (useful for the full ~3.5GB
                                              # real dataset with 112 blocks)
"""
import argparse
import json
import pandas as pd

import config as cfg
from etl import build_merged_dataset
from features import build_feature_table
from forecast_model import train_forecaster
from anomaly_detection import build_anomaly_report
from recommendation_engine import run_recommendation_pipeline

import joblib


def main(sample_blocks=None, household_ids=None):
    cfg.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== STEP 1/5: ETL — merging halfhourly + households + weather + holidays ===")
    merged = build_merged_dataset(sample_blocks=sample_blocks, household_ids=household_ids)
    merged.to_parquet(cfg.OUTPUTS_DIR / "merged_halfhourly.parquet", index=False)
    print(f"Merged rows: {len(merged)}, households: {merged[cfg.HH_ID_COL].nunique()}")

    print("\n=== STEP 2/5: Feature engineering ===")
    feat = build_feature_table(merged)
    feat.to_parquet(cfg.OUTPUTS_DIR / "features.parquet", index=False)

    print("\n=== STEP 3/5: Forecasting model (LightGBM) ===")
    model, cols, test_preds, metrics = train_forecaster(feat)
    joblib.dump({"model": model, "feature_cols": cols}, cfg.MODELS_DIR / "forecaster.joblib")
    test_preds.to_parquet(cfg.OUTPUTS_DIR / "test_predictions.parquet", index=False)

    print("\n=== STEP 4/5: Anomaly detection ===")
    report = build_anomaly_report(test_preds, merged)
    report["point_anomalies"].to_parquet(cfg.OUTPUTS_DIR / "point_anomalies.parquet", index=False)
    report["daily_anomalies"].to_parquet(cfg.OUTPUTS_DIR / "daily_anomalies.parquet", index=False)

    print("\n=== STEP 5/5: Recommendation & action engine ===")
    action_log = run_recommendation_pipeline(
        report["point_anomalies"], report["daily_anomalies"], test_preds
    )
    with open(cfg.OUTPUTS_DIR / "recommendations.json", "w") as f:
        json.dump(action_log, f, indent=2, default=str)

    print("\n=== PIPELINE COMPLETE ===")
    print(f"Forecast MAE: {metrics['mae']:.4f} kWh | RMSE: {metrics['rmse']:.4f} kWh")
    print(f"Point anomalies: {int(report['point_anomalies']['is_point_anomaly'].sum())}")
    print(f"Daily anomalies: {int(report['daily_anomalies']['is_day_anomaly'].sum())}")
    print(f"Recommendations generated: {len(action_log)}")
    print(f"All outputs saved under: {cfg.OUTPUTS_DIR}")
    print("Run `python dashboard_export.py` to build the visual report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_blocks", type=int, default=None,
                         help="Limit to first N block_*.csv files (real dataset has 112 blocks)")
    parser.add_argument("--households", type=str, default=None,
                         help="Comma-separated list of LCLid values to restrict to")
    args = parser.parse_args()

    hh_ids = args.households.split(",") if args.households else None
    main(sample_blocks=args.sample_blocks, household_ids=hh_ids)
