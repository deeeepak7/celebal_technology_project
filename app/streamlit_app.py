"""
Smart Meter AI Platform — Streamlit Dashboard

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import config as cfg
from data_loader import (
    build_llm_context,
    clear_cache,
    compute_metrics,
    daily_totals,
    hourly_profile,
    household_list,
    household_metadata,
    load_all_outputs,
    load_household_merged,
    outputs_ready,
    weekday_weekend_profile,
)
from llm_advisor import (
    chat_stream,
    generate_executive_summary,
    get_model_name,
    llm_available,
)

st.set_page_config(
    page_title="Smart Meter AI Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .block-container { padding-top: 1.5rem; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 1px 2px rgba(0,0,0,.04);
    }
    .rec-card {
        border-left: 4px solid #2563eb;
        padding: 10px 14px;
        margin: 8px 0;
        background: #f8fafc;
        border-radius: 0 8px 8px 0;
        font-size: 0.92rem;
    }
    .rec-critical { border-left-color: #dc2626; }
    .rec-warning { border-left-color: #f59e0b; }
    .rec-info { border-left-color: #2563eb; }
</style>
""",
    unsafe_allow_html=True,
)


def run_pipeline(sample_blocks: int, household_filter: str | None):
    cmd = [sys.executable, str(ROOT / "src" / "run_pipeline.py")]
    if sample_blocks:
        cmd.extend(["--sample_blocks", str(sample_blocks)])
    if household_filter:
        cmd.extend(["--households", household_filter])

    with st.spinner(f"Running pipeline (blocks={sample_blocks or 'all'})…"):
        result = subprocess.run(
            cmd,
            cwd=str(ROOT / "src"),
            capture_output=True,
            text=True,
        )
    clear_cache()
    return result


def severity_class(sev: str) -> str:
    return {"critical": "rec-critical", "warning": "rec-warning"}.get(sev, "rec-info")


def render_recommendation_card(rec: dict):
    sev = rec.get("severity", "info")
    status = "✅ Auto-executed" if rec.get("auto_executed") else "⏳ Pending review"
    st.markdown(
        f'<div class="rec-card {severity_class(sev)}">'
        f'<strong>{sev.upper()}</strong> · {rec.get("message", "")}<br>'
        f'<small style="color:#64748b">{status} · {rec.get("timestamp", "")}</small>'
        f"</div>",
        unsafe_allow_html=True,
    )


def forecast_chart(point_anom: pd.DataFrame, household_id: str):
    hh = point_anom[point_anom[cfg.HH_ID_COL] == household_id].sort_values("timestamp")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hh["timestamp"], y=hh["energy_kwh"], name="Actual",
        line=dict(color="#2563eb", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=hh["timestamp"], y=hh["predicted_kwh"], name="Predicted",
        line=dict(color="#94a3b8", width=1.5, dash="dot"),
    ))
    anoms = hh[hh["is_point_anomaly"] == 1]
    if not anoms.empty:
        fig.add_trace(go.Scatter(
            x=anoms["timestamp"], y=anoms["energy_kwh"], name="Anomaly",
            mode="markers", marker=dict(color="#dc2626", size=9, symbol="x"),
        ))
    fig.update_layout(
        title=f"Actual vs Predicted — {household_id}",
        xaxis_title="Time", yaxis_title="kWh / 30 min",
        template="plotly_white", height=420,
        legend=dict(orientation="h", y=1.08),
        margin=dict(t=60, b=40),
    )
    return fig


def daily_anomaly_chart(daily_anom: pd.DataFrame, household_id: str | None = None):
    df = daily_anom.copy()
    if household_id:
        df = df[df[cfg.HH_ID_COL] == household_id]
    fig = go.Figure()
    for hh, g in df.groupby(cfg.HH_ID_COL):
        colors = ["#dc2626" if a else "#10b981" for a in g["is_day_anomaly"]]
        fig.add_trace(go.Scatter(
            x=g["date"], y=g["sum"], mode="markers+lines", name=hh,
            marker=dict(color=colors, size=7),
            line=dict(width=1, color="#cbd5e1"),
        ))
    fig.update_layout(
        title="Daily Total Consumption (red = flagged anomaly days)",
        xaxis_title="Date", yaxis_title="kWh / day",
        template="plotly_white", height=400,
        legend=dict(orientation="h", y=1.08),
    )
    return fig


# ---- Sidebar ----------------------------------------------------------------
with st.sidebar:
    st.title("⚡ Smart Meter AI")
    st.caption("Energy analytics · Forecasting · Anomaly detection · LLM advisor")

    st.divider()
    st.subheader("Pipeline")
    sample_blocks = st.number_input(
        "Block files to load",
        min_value=1, max_value=112, value=5,
        help="Real dataset has 112 block CSVs (~3.5 GB). Start with 5 for faster runs.",
    )
    # hh_filter = st.text_input(
    #     "Filter households (optional)",
    #     placeholder="MAC000002,MAC000003",
    # )
    if st.button("▶ Run full pipeline", type="primary", use_container_width=True):
        res = run_pipeline(int(sample_blocks), None)
        if res.returncode == 0:
            st.success("Pipeline complete!")
            with st.expander("Pipeline log"):
                st.code(res.stdout)
        else:
            st.error("Pipeline failed")
            st.code(res.stderr or res.stdout)

    st.divider()
    llm_status = "🟢 LLM connected" if llm_available() else "🟡 Local advisor (set OPENAI_API_KEY)"
    st.caption(llm_status)
    if llm_available():
        st.caption(f"Model: `{get_model_name()}`")

    page = st.radio(
        "Navigate",
        ["Dashboard", "Usage Patterns", "Anomalies & Actions", "AI Energy Advisor"],
        label_visibility="collapsed",
    )


# ---- Main content -----------------------------------------------------------
st.header("Smart Meter AI Platform")
st.markdown(
    "AI-powered energy analytics using London smart meter data — "
    "forecast consumption, detect anomalies, and optimize usage."
)

if not outputs_ready():
    st.warning(
        "No pipeline outputs found. Use **Run full pipeline** in the sidebar "
        f"(loads data from `{cfg.DATA_DIR}`)."
    )
    st.info(
        "Quick start: set block files to **5**, click **Run full pipeline**, "
        "then explore the dashboard tabs."
    )
    st.stop()

try:
    data = load_all_outputs()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

merged = data["merged_hh_index"]
predictions = data["predictions"]
point_anom = data["point_anomalies"]
daily_anom = data["daily_anomalies"]
recs = data["recommendations"]
households = household_list(data)
metrics = compute_metrics(predictions, point_anom, daily_anom, recs)

selected_hh = st.selectbox("Household", households, index=0)
hh_merged = load_household_merged(selected_hh)

# ---- Dashboard page ---------------------------------------------------------
if page == "Dashboard":
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Forecast MAE", f"{metrics['mae']:.3f} kWh")
    c2.metric("RMSE", f"{metrics['rmse']:.3f} kWh")
    c3.metric("Point Anomalies", metrics["n_point_anomalies"])
    c4.metric("Daily Anomalies", metrics["n_daily_anomalies"])
    c5.metric("Actions", f"{metrics['n_auto_executed']}/{metrics['n_recommendations']}")

    st.subheader("AI Executive Summary")
    ctx = build_llm_context(data, selected_hh)
    summary_key = f"summary_{selected_hh}"
    if summary_key not in st.session_state:
        with st.spinner("Generating AI summary…"):
            st.session_state[summary_key] = generate_executive_summary(ctx)
    st.info(st.session_state[summary_key])
    if st.button("Regenerate summary"):
        with st.spinner("Regenerating…"):
            st.session_state[summary_key] = generate_executive_summary(ctx)
        st.rerun()

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(forecast_chart(point_anom, selected_hh), use_container_width=True)
    with col_b:
        st.plotly_chart(daily_anomaly_chart(daily_anom, selected_hh), use_container_width=True)

    hh_meta = household_metadata(selected_hh)
    # st.subheader("Household profile")
    # m1, m2, m3, m4 = st.columns(4)
    # m1.metric("Tariff", hh_meta.get("stdorToU", "—"))
    # m2.metric("Acorn", hh_meta.get("Acorn", "—"))
    # m3.metric("Acorn Group", hh_meta.get("Acorn_grouped", "—"))
    # daily = daily_totals(hh_merged)
    # m4.metric("Avg daily use", f"{daily['daily_kwh'].mean():.2f} kWh")

# ---- Usage Patterns page ----------------------------------------------------
elif page == "Usage Patterns":
    st.subheader(f"Consumption patterns — {selected_hh}")

    hourly = hourly_profile(hh_merged)
    fig_hour = px.area(
        hourly, x="hour", y="mean_kwh",
        title="Average consumption by time of day",
        labels={"hour": "Hour of day", "mean_kwh": "Mean kWh (30 min)"},
        color_discrete_sequence=["#2563eb"],
    )
    fig_hour.add_scatter(
        x=hourly["hour"], y=hourly["mean_kwh"] + hourly["std_kwh"],
        mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
    )
    fig_hour.add_scatter(
        x=hourly["hour"], y=hourly["mean_kwh"] - hourly["std_kwh"],
        mode="lines", fill="tonexty", fillcolor="rgba(37,99,235,0.15)",
        line=dict(width=0), name="±1 std", showlegend=True,
    )
    fig_hour.update_layout(template="plotly_white", height=380)
    st.plotly_chart(fig_hour, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        ww = weekday_weekend_profile(hh_merged)
        fig_ww = px.line(
            ww, x="hour", y="energy_kwh", color="day_type",
            title="Weekday vs weekend profile",
            labels={"hour": "Hour", "energy_kwh": "Mean kWh"},
            color_discrete_map={"Weekday": "#2563eb", "Weekend": "#f59e0b"},
        )
        fig_ww.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_ww, use_container_width=True)

    with col2:
        daily = daily_totals(hh_merged)
        fig_daily = px.line(
            daily, x="date", y="daily_kwh",
            title="Daily total consumption trend",
            labels={"date": "Date", "daily_kwh": "kWh / day"},
            color_discrete_sequence=["#10b981"],
        )
        fig_daily.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_daily, use_container_width=True)

    peak = hourly.loc[hourly["mean_kwh"].idxmax()]
    low = hourly.loc[hourly["mean_kwh"].idxmin()]
    st.markdown(
        f"**Peak window:** ~{peak['hour']:.0f}:00 ({peak['mean_kwh']:.3f} kWh avg) · "
        f"**Lowest window:** ~{low['hour']:.0f}:00 ({low['mean_kwh']:.3f} kWh avg)"
    )

    if "temperature" in merged.columns:
        st.subheader("Weather correlation")
        weather_df = hh_merged[["timestamp", "energy_kwh", "temperature"]].dropna()
        fig_temp = px.scatter(
            weather_df, x="temperature", y="energy_kwh",
            title="Consumption vs temperature",
            trendline="ols",
            labels={"temperature": "°C", "energy_kwh": "kWh"},
            opacity=0.4,
        )
        fig_temp.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_temp, use_container_width=True)

# ---- Anomalies page ---------------------------------------------------------
elif page == "Anomalies & Actions":
    st.subheader("Detected anomalies & recommendations")

    tab1, tab2, tab3 = st.tabs(["Point anomalies", "Daily anomalies", "Action feed"])

    with tab1:
        hh_points = point_anom[
            (point_anom[cfg.HH_ID_COL] == selected_hh) &
            (point_anom["is_point_anomaly"] == 1)
        ].sort_values("residual_z", key=abs, ascending=False)
        if hh_points.empty:
            st.success("No point anomalies for this household.")
        else:
            st.dataframe(
                hh_points[[
                    "timestamp", "energy_kwh", "predicted_kwh", "residual", "residual_z"
                ]].head(50),
                use_container_width=True,
            )

    with tab2:
        hh_daily = daily_anom[
            (daily_anom[cfg.HH_ID_COL] == selected_hh) &
            (daily_anom["is_day_anomaly"] == 1)
        ].sort_values("day_anomaly_score", ascending=False)
        if hh_daily.empty:
            st.success("No daily pattern anomalies for this household.")
        else:
            st.dataframe(
                hh_daily[["date", "sum", "mean", "max", "day_anomaly_score"]],
                use_container_width=True,
            )

    with tab3:
        hh_recs = [r for r in recs if r.get("household_id") == selected_hh]
        if not hh_recs:
            st.info("No recommendations for this household.")
        else:
            for rec in hh_recs[:30]:
                render_recommendation_card(rec)

        st.download_button(
            "Download all recommendations (JSON)",
            data=json.dumps(recs, indent=2, default=str),
            file_name="recommendations.json",
            mime="application/json",
        )

# ---- AI Advisor page --------------------------------------------------------
elif page == "AI Energy Advisor":
    st.subheader("Chat with your AI energy analyst")
    st.caption(
        "Ask about anomalies, savings, forecasts, or usage patterns. "
        "Context is loaded from your pipeline outputs."
    )

    ctx = build_llm_context(data, selected_hh)

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    suggestions = [
        "What are my biggest energy saving opportunities?",
        "Explain the anomalies detected for my household.",
        "When should I run high-power appliances to save money?",
        "Summarize my usage patterns this period.",
    ]
    cols = st.columns(len(suggestions))
    for i, s in enumerate(suggestions):
        if cols[i].button(s, key=f"suggest_{i}"):
            st.session_state.chat_messages.append({"role": "user", "content": s})
            st.rerun()

    if prompt := st.chat_input("Ask about your energy data…"):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            reply = st.write_stream(
                chat_stream(st.session_state.chat_messages, ctx)
            )
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})

    if st.session_state.chat_messages and st.button("Clear chat"):
        st.session_state.chat_messages = []
        st.rerun()
