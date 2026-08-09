"""
AI Energy Advisor — LLM-powered insights on top of pipeline analytics.

Supports OpenAI-compatible APIs (OpenAI, Azure, Groq, Ollama, etc.).
Falls back to a structured local advisor when no API key is configured.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

SYSTEM_PROMPT = """You are an expert energy analyst and smart-home optimization advisor.
You help households understand smart meter data, forecast consumption, interpret
anomalies, and suggest practical energy-saving actions.

Guidelines:
- Be concise, actionable, and specific to the data provided.
- Quantify savings where possible (kWh, cost estimates, peak-shift opportunities).
- Distinguish between critical issues (meter faults, safety) and optimization tips.
- For time-of-use (ToU) tariffs, emphasize shifting flexible loads to off-peak hours.
- Use bullet points for recommendations when listing multiple items.
- If data is limited, say so — do not invent numbers not in the context."""


def _get_client():
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL")
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def llm_available() -> bool:
    return _get_client() is not None


def get_model_name() -> str:
    return os.getenv("LLM_MODEL", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


def chat(messages: list[dict], context: str) -> str:
    """Send a chat turn; returns assistant reply text."""
    client = _get_client()
    if client is None:
        return _local_advisor_reply(messages, context)

    full_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": f"Current analytics context:\n{context}"},
        *messages,
    ]
    response = client.chat.completions.create(
        model=get_model_name(),
        messages=full_messages,
        temperature=0.4,
        max_tokens=1200,
    )
    return response.choices[0].message.content or ""


def chat_stream(messages: list[dict], context: str) -> Iterator[str]:
    client = _get_client()
    if client is None:
        yield _local_advisor_reply(messages, context)
        return

    full_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": f"Current analytics context:\n{context}"},
        *messages,
    ]
    stream = client.chat.completions.create(
        model=get_model_name(),
        messages=full_messages,
        temperature=0.4,
        max_tokens=1200,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def generate_executive_summary(context: str) -> str:
    """One-shot AI summary for the dashboard header."""
    messages = [{
        "role": "user",
        "content": (
            "Write a 3-4 sentence executive summary of this household's energy "
            "situation. Highlight the biggest anomaly or savings opportunity and "
            "one concrete action the user should take today."
        ),
    }]
    return chat(messages, context)


def _local_advisor_reply(messages: list[dict], context: str) -> str:
    """Rule-based fallback when no LLM API key is configured."""
    user_msg = messages[-1]["content"].lower() if messages else ""

    lines = context.strip().split("\n")
    summary_lines = lines[:12]

    if any(w in user_msg for w in ("anomal", "spike", "drop", "fault", "alert")):
        topic = (
            "**Anomaly analysis (local advisor):**\n\n"
            "Your pipeline flagged point anomalies (sudden spikes/dropouts vs the "
            "forecast model) and daily-pattern anomalies (whole-day unusual behavior).\n\n"
            "• **Critical** events need human review — possible meter fault or outage.\n"
            "• **Warning/info** spikes often mean an appliance left running or a new load.\n"
            "• Check the Anomalies tab for timestamps and compare against your schedule.\n\n"
        )
    elif any(w in user_msg for w in ("save", "optim", "reduce", "cost", "peak", "tou")):
        topic = (
            "**Optimization tips (local advisor):**\n\n"
            "• Shift flexible loads (EV, dishwasher, washing machine) away from peak hours.\n"
            "• ToU households: target off-peak windows shown in the hourly profile chart.\n"
            "• Review days flagged as daily anomalies — often a schedule change or faulty device.\n"
            "• Small standby loads add up; audit always-on devices during low-usage periods.\n\n"
        )
    elif any(w in user_msg for w in ("forecast", "predict", "future", "tomorrow")):
        topic = (
            "**Forecast insight (local advisor):**\n\n"
            "The LightGBM model predicts next half-hour consumption using lags, weather, "
            "calendar features, and household metadata. Check Forecast MAE on the dashboard "
            "for accuracy. Peaks in the forecast for ToU meters trigger load-shift recommendations.\n\n"
        )
    elif any(w in user_msg for w in ("pattern", "usage", "when", "hour")):
        topic = (
            "**Usage patterns (local advisor):**\n\n"
            "See the Usage Patterns tab for hourly and weekday/weekend profiles. "
            "Peak windows indicate when heating, cooking, or EV charging drive demand. "
            "Align high-flexibility tasks with lower-demand hours.\n\n"
        )
    else:
        topic = (
            "**AI Energy Advisor (local mode):**\n\n"
            "No LLM API key detected — running structured local analysis. "
            "Set `OPENAI_API_KEY` (or `LLM_API_KEY`) in a `.env` file for full AI chat.\n\n"
            "Ask me about: anomalies, savings tips, forecasts, or usage patterns.\n\n"
        )

    return topic + "**Current data snapshot:**\n" + "\n".join(summary_lines)
