"""
Recommendation / action engine.

Turns forecaster output + anomaly flags into concrete, human-readable
recommendations, and (in AUTO_EXECUTE mode) simulates dispatching an
action to a smart-home/HVAC controller. In this dataset we don't have
an actual device API, so "execution" is logged as a structured action
record — in a real deployment, `execute_action()` is where you'd call
your smart-plug / thermostat / DR-aggregator API.
"""
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

import pandas as pd
import config as cfg

AUTO_EXECUTE = True   # flip off to require human approval on every action


@dataclass
class Recommendation:
    household_id: str
    timestamp: str
    trigger: str
    severity: str          # info | warning | critical
    message: str
    action: str
    auto_executed: bool


def classify_severity(residual_z: float) -> str:
    az = abs(residual_z)
    if az >= 6:
        return "critical"
    if az >= 4:
        return "warning"
    return "info"


def recommend_for_point_anomaly(row) -> Recommendation:
    hh = row[cfg.HH_ID_COL]
    ts = str(row["timestamp"])
    z = row["residual_z"]
    actual, predicted = row["energy_kwh"], row["predicted_kwh"]
    severity = classify_severity(z)

    if actual > predicted and z > 0:
        message = (f"Household {hh}: usage {actual:.2f} kWh at {ts} is far above the "
                    f"expected {predicted:.2f} kWh (z={z:.1f}). Likely cause: appliance "
                    f"left running, faulty device, or unscheduled load.")
        action = "notify_user_and_suggest_load_shift"
    else:
        message = (f"Household {hh}: usage dropped to {actual:.2f} kWh at {ts} vs expected "
                    f"{predicted:.2f} kWh (z={z:.1f}). Possible meter fault or unintended outage.")
        action = "flag_for_meter_fault_check"

    auto = AUTO_EXECUTE and severity != "critical"  # critical events go to human review
    return Recommendation(hh, ts, "point_anomaly", severity, message, action, auto)


def recommend_for_daily_anomaly(row) -> Recommendation:
    hh = row[cfg.HH_ID_COL]
    ts = str(row["date"])
    message = (f"Household {hh}: {ts} consumption pattern is unusual overall "
               f"(daily sum={row['sum']:.2f} kWh, anomaly score={row['day_anomaly_score']:.2f}). "
               f"Recommend reviewing appliance schedule for that day.")
    return Recommendation(hh, ts, "daily_pattern_anomaly", "warning", message,
                           "suggest_appliance_schedule_review", auto_executed=False)


def recommend_peak_shift(forecast_df: pd.DataFrame, tariff_col: str = "stdorToU") -> list[Recommendation]:
    """
    For time-of-use (ToU) households, flag when the model forecasts a peak
    in the next few steps and suggest shifting flexible load (e.g. EV
    charging, dishwasher, washing machine) to a cheaper window.
    """
    recs = []
    if tariff_col not in forecast_df.columns:
        return recs
    tou = forecast_df[forecast_df[tariff_col] == "ToU"]
    if tou.empty:
        return recs

    threshold = tou["predicted_kwh"].quantile(0.90)
    peaks = tou[tou["predicted_kwh"] >= threshold]
    for _, row in peaks.iterrows():
        recs.append(Recommendation(
            household_id=row[cfg.HH_ID_COL],
            timestamp=str(row["timestamp"]),
            trigger="forecasted_peak_on_tou_tariff",
            severity="info",
            message=(f"Household {row[cfg.HH_ID_COL]} forecast to hit a peak "
                     f"({row['predicted_kwh']:.2f} kWh) at {row['timestamp']} on a "
                     f"time-of-use tariff. Shifting flexible loads (EV charging, "
                     f"washing machine, dishwasher) to off-peak hours could reduce cost."),
            action="suggest_load_shift_to_offpeak",
            auto_executed=False,
        ))
    return recs


def execute_action(rec: Recommendation) -> dict:
    """
    Placeholder for a real smart-home / DR-aggregator API call.
    Replace this body with e.g. a request to your HVAC/plug controller.
    """
    log_entry = {**asdict(rec), "executed_at": datetime.now(timezone.utc).isoformat()}
    return log_entry


def run_recommendation_pipeline(point_anomalies: pd.DataFrame,
                                 daily_anomalies: pd.DataFrame,
                                 forecast_df: pd.DataFrame) -> list[dict]:
    recs: list[Recommendation] = []

    flagged_points = point_anomalies[point_anomalies["is_point_anomaly"] == 1]
    recs += [recommend_for_point_anomaly(r) for _, r in flagged_points.iterrows()]

    flagged_days = daily_anomalies[daily_anomalies["is_day_anomaly"] == 1]
    recs += [recommend_for_daily_anomaly(r) for _, r in flagged_days.iterrows()]

    recs += recommend_peak_shift(forecast_df)

    action_log = []
    for r in recs:
        if r.auto_executed:
            action_log.append(execute_action(r))
        else:
            action_log.append({**asdict(r), "executed_at": None})
    return action_log


if __name__ == "__main__":
    point = pd.read_parquet(cfg.OUTPUTS_DIR / "point_anomalies.parquet")
    daily = pd.read_parquet(cfg.OUTPUTS_DIR / "daily_anomalies.parquet")
    forecast = pd.read_parquet(cfg.OUTPUTS_DIR / "test_predictions.parquet")

    action_log = run_recommendation_pipeline(point, daily, forecast)

    out_path = cfg.OUTPUTS_DIR / "recommendations.json"
    with open(out_path, "w") as f:
        json.dump(action_log, f, indent=2, default=str)

    n_auto = sum(1 for a in action_log if a["auto_executed"])
    print(f"Generated {len(action_log)} recommendations ({n_auto} auto-executed, "
          f"{len(action_log) - n_auto} pending human review).")
    print("Saved to:", out_path)
    for a in action_log[:5]:
        print("-", a["severity"].upper(), "|", a["message"])
