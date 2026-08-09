"""
Anomaly detection: flags readings where actual consumption deviates
strongly from what the forecaster expected.

Two complementary signals, combined:
  1. Residual z-score (per household, rolling window) — catches
     sudden spikes/drops relative to the model's own expectations.
  2. Isolation Forest on daily-aggregated features — catches whole-day
     abnormal patterns (e.g. a fridge left open, a meter fault) even
     when no single half-hour residual is extreme.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import config as cfg


def residual_zscore_anomalies(test_df: pd.DataFrame, window: int = 48) -> pd.DataFrame:
    df = test_df.sort_values([cfg.HH_ID_COL, "timestamp"]).copy()

    def _z(group):
        r = group["residual"]
        mu = r.rolling(window, min_periods=10).mean()
        sd = r.rolling(window, min_periods=10).std().replace(0, np.nan)
        return (r - mu) / sd

    df["residual_z"] = df.groupby(cfg.HH_ID_COL, group_keys=False).apply(_z)
    df["is_point_anomaly"] = (df["residual_z"].abs() > cfg.ANOMALY_ZSCORE_THRESHOLD).astype(int)
    return df


def daily_isolation_forest_anomalies(halfhourly_df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        halfhourly_df.assign(date=halfhourly_df["timestamp"].dt.normalize())
        .groupby([cfg.HH_ID_COL, "date"])["energy_kwh"]
        .agg(["sum", "mean", "max", "std", "min"])
        .reset_index()
        .fillna(0)
    )
    feats = ["sum", "mean", "max", "std", "min"]
    results = []
    for hh, g in daily.groupby(cfg.HH_ID_COL):
        if len(g) < 10:
            g["is_day_anomaly"] = 0
            g["day_anomaly_score"] = 0.0
        else:
            iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=cfg.RANDOM_STATE)
            iso.fit(g[feats])
            g = g.copy()
            g["is_day_anomaly"] = (iso.predict(g[feats]) == -1).astype(int)
            g["day_anomaly_score"] = -iso.score_samples(g[feats])
        results.append(g)
    return pd.concat(results, ignore_index=True)


def build_anomaly_report(test_with_preds: pd.DataFrame, halfhourly_df: pd.DataFrame) -> dict:
    point = residual_zscore_anomalies(test_with_preds)
    daily = daily_isolation_forest_anomalies(halfhourly_df)

    n_point = int(point["is_point_anomaly"].sum())
    n_day = int(daily["is_day_anomaly"].sum())
    print(f"Point anomalies (half-hourly spikes/dropouts): {n_point} / {len(point)}")
    print(f"Day-level anomalies (Isolation Forest): {n_day} / {len(daily)}")

    return {"point_anomalies": point, "daily_anomalies": daily}


if __name__ == "__main__":
    test_preds = pd.read_parquet(cfg.OUTPUTS_DIR / "test_predictions.parquet")
    merged = pd.read_parquet(cfg.OUTPUTS_DIR / "merged_halfhourly.parquet")

    report = build_anomaly_report(test_preds, merged)

    report["point_anomalies"].to_parquet(cfg.OUTPUTS_DIR / "point_anomalies.parquet", index=False)
    report["daily_anomalies"].to_parquet(cfg.OUTPUTS_DIR / "daily_anomalies.parquet", index=False)

    top_point = report["point_anomalies"].sort_values("residual_z", key=abs, ascending=False).head(5)
    print("\nTop 5 point anomalies:")
    print(top_point[[cfg.HH_ID_COL, "timestamp", "energy_kwh", "predicted_kwh", "residual_z"]])
