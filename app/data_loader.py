"""Load pipeline outputs and compute usage-pattern summaries for the dashboard."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as cfg

OUTPUT_FILES = {
    "predictions": cfg.OUTPUTS_DIR / "test_predictions.parquet",
    "point_anomalies": cfg.OUTPUTS_DIR / "point_anomalies.parquet",
    "daily_anomalies": cfg.OUTPUTS_DIR / "daily_anomalies.parquet",
    "recommendations": cfg.OUTPUTS_DIR / "recommendations.json",
    "merged": cfg.OUTPUTS_DIR / "merged_halfhourly.parquet",
}


def outputs_ready() -> bool:
    return all(p.exists() for p in OUTPUT_FILES.values())


def clear_cache():
    load_core_outputs.cache_clear()
    load_household_merged.cache_clear()
    load_recommendations.cache_clear()


@lru_cache(maxsize=1)
def load_recommendations() -> list:
    with open(OUTPUT_FILES["recommendations"]) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_core_outputs() -> dict:
    if not outputs_ready():
        raise FileNotFoundError(
            "Pipeline outputs not found. Run the pipeline from the sidebar first."
        )
    return {
        "predictions": pd.read_parquet(OUTPUT_FILES["predictions"]),
        "point_anomalies": pd.read_parquet(OUTPUT_FILES["point_anomalies"]),
        "daily_anomalies": pd.read_parquet(OUTPUT_FILES["daily_anomalies"]),
    }


@lru_cache(maxsize=32)
def load_household_merged(household_id: str) -> pd.DataFrame:
    """Load merged readings for one household only (keeps memory low)."""
    return pd.read_parquet(
        OUTPUT_FILES["merged"],
        filters=[(cfg.HH_ID_COL, "==", household_id)],
    )


def load_all_outputs() -> dict:
    core = load_core_outputs()
    merged_sample = pd.read_parquet(OUTPUT_FILES["merged"], columns=[cfg.HH_ID_COL])
    return {
        **core,
        "recommendations": load_recommendations(),
        "merged_hh_index": merged_sample,
    }


def household_list(data: dict) -> list[str]:
    preds = data["predictions"]
    return sorted(preds[cfg.HH_ID_COL].unique().tolist())


def compute_metrics(predictions: pd.DataFrame, point_anom: pd.DataFrame,
                    daily_anom: pd.DataFrame, recs: list) -> dict:
    mae = (predictions["energy_kwh"] - predictions["predicted_kwh"]).abs().mean()
    rmse = ((predictions["energy_kwh"] - predictions["predicted_kwh"]) ** 2).mean() ** 0.5
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "n_households": int(predictions[cfg.HH_ID_COL].nunique()),
        "n_readings": len(predictions),
        "n_point_anomalies": int(point_anom["is_point_anomaly"].sum()),
        "n_daily_anomalies": int(daily_anom["is_day_anomaly"].sum()),
        "n_recommendations": len(recs),
        "n_auto_executed": sum(1 for r in recs if r.get("auto_executed")),
    }


def hourly_profile(merged: pd.DataFrame) -> pd.DataFrame:
    df = merged.copy()
    df["hour"] = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60
    profile = df.groupby("hour")["energy_kwh"].agg(["mean", "std", "max"]).reset_index()
    profile.columns = ["hour", "mean_kwh", "std_kwh", "max_kwh"]
    return profile


def weekday_weekend_profile(merged: pd.DataFrame) -> pd.DataFrame:
    df = merged.copy()
    df["day_type"] = df["timestamp"].dt.dayofweek.map(
        lambda d: "Weekend" if d >= 5 else "Weekday"
    )
    df["hour"] = df["timestamp"].dt.hour
    return df.groupby(["day_type", "hour"])["energy_kwh"].mean().reset_index()


def daily_totals(merged: pd.DataFrame) -> pd.DataFrame:
    df = merged.copy()
    df["date"] = df["timestamp"].dt.normalize()
    return df.groupby("date")["energy_kwh"].sum().reset_index(name="daily_kwh")


def household_metadata(household_id: str) -> pd.Series:
    df = load_household_merged(household_id)
    return df.iloc[0]


def build_llm_context(data: dict, household_id: str | None = None) -> str:
    preds = data["predictions"]
    point = data["point_anomalies"]
    daily = data["daily_anomalies"]
    recs = data["recommendations"]

    if household_id:
        preds = preds[preds[cfg.HH_ID_COL] == household_id]
        point = point[point[cfg.HH_ID_COL] == household_id]
        daily = daily[daily[cfg.HH_ID_COL] == household_id]
        recs = [r for r in recs if r.get("household_id") == household_id]
        merged = load_household_merged(household_id)
        meta_row = merged.iloc[0]
        meta = (
            f"Tariff: {meta_row.get('stdorToU', 'unknown')}, "
            f"Acorn group: {meta_row.get('Acorn_grouped', 'unknown')}. "
        )
    else:
        merged = None
        meta = ""

    metrics = compute_metrics(preds, point, daily, recs)

    if merged is not None and not merged.empty:
        profile = hourly_profile(merged)
        peak_hour = profile.loc[profile["mean_kwh"].idxmax()]
        low_hour = profile.loc[profile["mean_kwh"].idxmin()]
        pattern = (
            f"- Peak half-hour window: ~{peak_hour['hour']:.1f}h "
            f"averaging {peak_hour['mean_kwh']:.3f} kWh\n"
            f"- Lowest half-hour window: ~{low_hour['hour']:.1f}h "
            f"averaging {low_hour['mean_kwh']:.3f} kWh"
        )
    else:
        pattern = "- Select a household for detailed usage pattern stats."

    scope = household_id or "all households"
    recent_recs = recs[:8]
    rec_lines = "\n".join(
        f"- [{r['severity']}] {r['message'][:180]}" for r in recent_recs
    ) or "- None"

    return f"""Energy analytics snapshot for {scope}:
{meta}
Forecast accuracy: MAE={metrics['mae']:.3f} kWh, RMSE={metrics['rmse']:.3f} kWh
Readings analyzed: {metrics['n_readings']}, households: {metrics['n_households']}
Point anomalies (spikes/dropouts): {metrics['n_point_anomalies']}
Daily pattern anomalies: {metrics['n_daily_anomalies']}
Recommendations: {metrics['n_recommendations']} ({metrics['n_auto_executed']} auto-executed)

Usage pattern:
{pattern}

Recent alerts/recommendations:
{rec_lines}
"""
