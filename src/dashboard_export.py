"""
Builds a single self-contained HTML dashboard from the pipeline outputs:
  - Actual vs predicted consumption for a sample household
  - Anomaly markers overlaid on the time series
  - Daily anomaly score distribution
  - Recommendation/action feed

Run after run_pipeline.py:
    python dashboard_export.py
Then open outputs/dashboard.html in any browser.
"""
import json
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config as cfg


def load_outputs():
    merged = pd.read_parquet(cfg.OUTPUTS_DIR / "merged_halfhourly.parquet")
    test_preds = pd.read_parquet(cfg.OUTPUTS_DIR / "test_predictions.parquet")
    point_anom = pd.read_parquet(cfg.OUTPUTS_DIR / "point_anomalies.parquet")
    daily_anom = pd.read_parquet(cfg.OUTPUTS_DIR / "daily_anomalies.parquet")
    with open(cfg.OUTPUTS_DIR / "recommendations.json") as f:
        recs = json.load(f)
    return merged, test_preds, point_anom, daily_anom, recs


def forecast_chart(point_anom: pd.DataFrame, household_id: str):
    hh = point_anom[point_anom[cfg.HH_ID_COL] == household_id].sort_values("timestamp")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hh["timestamp"], y=hh["energy_kwh"], name="Actual",
                              line=dict(color="#2563eb", width=1.5)))
    fig.add_trace(go.Scatter(x=hh["timestamp"], y=hh["predicted_kwh"], name="Predicted",
                              line=dict(color="#94a3b8", width=1.5, dash="dot")))
    anoms = hh[hh["is_point_anomaly"] == 1]
    fig.add_trace(go.Scatter(x=anoms["timestamp"], y=anoms["energy_kwh"], name="Anomaly",
                              mode="markers", marker=dict(color="#dc2626", size=10, symbol="x")))
    fig.update_layout(title=f"Actual vs Predicted Consumption — {household_id}",
                       xaxis_title="Time", yaxis_title="kWh / 30min",
                       template="plotly_white", height=420, legend=dict(orientation="h", y=1.1))
    return fig


def daily_anomaly_chart(daily_anom: pd.DataFrame):
    fig = go.Figure()
    for hh, g in daily_anom.groupby(cfg.HH_ID_COL):
        colors = ["#dc2626" if a else "#10b981" for a in g["is_day_anomaly"]]
        fig.add_trace(go.Scatter(x=g["date"], y=g["sum"], mode="markers+lines",
                                  name=hh, marker=dict(color=colors, size=7),
                                  line=dict(width=1, color="#cbd5e1")))
    fig.update_layout(title="Daily Total Consumption — red markers = flagged anomalies",
                       xaxis_title="Date", yaxis_title="kWh / day",
                       template="plotly_white", height=420, legend=dict(orientation="h", y=1.1))
    return fig


def metrics_row(test_preds, point_anom, daily_anom, recs):
    mae = (test_preds["energy_kwh"] - test_preds["predicted_kwh"]).abs().mean()
    n_point = int(point_anom["is_point_anomaly"].sum())
    n_day = int(daily_anom["is_day_anomaly"].sum())
    n_auto = sum(1 for r in recs if r["auto_executed"])
    cards = [
        ("Forecast MAE", f"{mae:.3f} kWh"),
        ("Point Anomalies", f"{n_point}"),
        ("Daily Anomalies", f"{n_day}"),
        ("Actions Auto-Executed", f"{n_auto} / {len(recs)}"),
    ]
    html = '<div class="metrics">'
    for label, val in cards:
        html += f'<div class="metric-card"><div class="metric-val">{val}</div><div class="metric-label">{label}</div></div>'
    html += "</div>"
    return html


def recommendation_feed(recs, limit=20):
    sev_color = {"critical": "#dc2626", "warning": "#f59e0b", "info": "#2563eb"}
    rows = ""
    for r in recs[:limit]:
        color = sev_color.get(r["severity"], "#64748b")
        status = "✅ Auto-executed" if r["auto_executed"] else "⏳ Pending review"
        rows += f"""
        <div class="rec-row">
          <span class="badge" style="background:{color}">{r['severity'].upper()}</span>
          <span class="rec-msg">{r['message']}</span>
          <span class="rec-status">{status}</span>
        </div>"""
    return rows


def build_dashboard():
    merged, test_preds, point_anom, daily_anom, recs = load_outputs()
    sample_hh = point_anom[cfg.HH_ID_COL].iloc[0]

    fc_fig = forecast_chart(point_anom, sample_hh)
    da_fig = daily_anomaly_chart(daily_anom)

    fc_html = fc_fig.to_html(full_html=False, include_plotlyjs="cdn")
    da_html = da_fig.to_html(full_html=False, include_plotlyjs=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Smart Meter AI Platform — Dashboard</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; background:#f8fafc; margin:0; color:#0f172a;}}
  header {{ background:#0f172a; color:white; padding:24px 40px; }}
  header h1 {{ margin:0; font-size:22px; }}
  header p {{ margin:4px 0 0; color:#94a3b8; font-size:14px; }}
  .container {{ max-width:1100px; margin:0 auto; padding:24px 40px 60px; }}
  .metrics {{ display:flex; gap:16px; margin:24px 0; flex-wrap:wrap; }}
  .metric-card {{ background:white; border-radius:10px; padding:18px 22px; box-shadow:0 1px 3px rgba(0,0,0,.08); flex:1; min-width:160px; }}
  .metric-val {{ font-size:26px; font-weight:700; color:#0f172a; }}
  .metric-label {{ font-size:13px; color:#64748b; margin-top:4px; }}
  .panel {{ background:white; border-radius:10px; padding:16px; margin:20px 0; box-shadow:0 1px 3px rgba(0,0,0,.08); }}
  h2 {{ font-size:16px; color:#334155; margin:0 0 12px; }}
  .rec-row {{ display:flex; align-items:center; gap:12px; padding:10px 4px; border-bottom:1px solid #f1f5f9; font-size:13.5px; }}
  .badge {{ color:white; padding:3px 9px; border-radius:6px; font-size:11px; font-weight:600; white-space:nowrap; }}
  .rec-msg {{ flex:1; color:#334155; }}
  .rec-status {{ color:#64748b; font-size:12px; white-space:nowrap; }}
</style>
</head>
<body>
<header>
  <h1>⚡ Smart Meter AI Platform</h1>
  <p>Monitoring · Forecasting · Anomaly Detection · Automated Recommendations — London Smart Meters Dataset</p>
</header>
<div class="container">
  {metrics_row(test_preds, point_anom, daily_anom, recs)}
  <div class="panel"><h2>Forecast vs Actual — {sample_hh}</h2>{fc_html}</div>
  <div class="panel"><h2>Daily Consumption Anomalies (all households)</h2>{da_html}</div>
  <div class="panel"><h2>Recommendation / Action Feed</h2>{recommendation_feed(recs)}</div>
</div>
</body>
</html>"""

    out_path = cfg.OUTPUTS_DIR / "dashboard.html"
    with open(out_path, "w") as f:
        f.write(html)
    print("Dashboard saved to:", out_path)
    return out_path


if __name__ == "__main__":
    build_dashboard()
