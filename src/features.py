"""
Feature engineering for the half-hourly merged dataset.
Produces the matrix used both for forecasting AND anomaly detection
(anomaly detection reuses the forecaster's residuals).
"""
import numpy as np
import pandas as pd
import config as cfg


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["dayofweek"] = ts.dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["month"] = ts.dt.month
    # cyclical encoding so the model understands 23:30 is close to 00:00
    df["hour_sin"] = np.sin(2 * np.pi * (ts.dt.hour + ts.dt.minute / 60) / 24)
    df["hour_cos"] = np.cos(2 * np.pi * (ts.dt.hour + ts.dt.minute / 60) / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    return df


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values([cfg.HH_ID_COL, "timestamp"])
    grp = df.groupby(cfg.HH_ID_COL)["energy_kwh"]

    for lag in cfg.LAG_STEPS:
        df[f"lag_{lag}"] = grp.shift(lag)

    for win in cfg.ROLLING_WINDOWS:
        shifted = grp.shift(1)  # avoid leakage: rolling stats up to t-1 only
        df[f"roll_mean_{win}"] = (
            shifted.groupby(df[cfg.HH_ID_COL]).transform(lambda s: s.rolling(win, min_periods=max(3, win // 4)).mean())
        )
        df[f"roll_std_{win}"] = (
            shifted.groupby(df[cfg.HH_ID_COL]).transform(lambda s: s.rolling(win, min_periods=max(3, win // 4)).std())
        )
    return df


def add_categorical_encoding(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["stdorToU", "Acorn", "Acorn_grouped"]:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    df = add_calendar_features(df)
    df = add_lag_and_rolling_features(df)
    df = add_categorical_encoding(df)
    return df


FEATURE_COLUMNS = (
    [f"lag_{l}" for l in cfg.LAG_STEPS]
    + [f"roll_mean_{w}" for w in cfg.ROLLING_WINDOWS]
    + [f"roll_std_{w}" for w in cfg.ROLLING_WINDOWS]
    + ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday", "month"]
    + cfg.WEATHER_FEATURES
    + ["stdorToU", "Acorn", "Acorn_grouped"]
)


if __name__ == "__main__":
    merged = pd.read_parquet(cfg.OUTPUTS_DIR / "merged_halfhourly.parquet")
    feat = build_feature_table(merged)
    out_path = cfg.OUTPUTS_DIR / "features.parquet"
    feat.to_parquet(out_path, index=False)
    print("Feature columns:", [c for c in FEATURE_COLUMNS if c in feat.columns])
    print("Saved:", out_path, "shape:", feat.shape)
