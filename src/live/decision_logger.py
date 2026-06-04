"""
Live decision logger for v3.

Records one row per M5 decision so we can later analyse:
- decisions taken
- decisions skipped
- model probabilities
- Candidate B context filter
- good-hour status
- market context
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd


DECISION_LOG_PATH = Path("logs/live_m5_decisions.csv")


FIELDNAMES = [
    "logged_at_utc",
    "decision_time_utc",
    "symbol",
    "final_signal",
    "ml_bias",
    "quality",
    "threshold",
    "distance_to_threshold",
    "prob_buy",
    "prob_sell",
    "prob_unclear",
    "candidate_b_enabled",
    "candidate_b_passed",
    "candidate_b_reason",
    "buy_context_quality_score",
    "sell_context_quality_score",
    "direction_context",
    "opposite_context",
    "context_edge",
    "good_hour",
    "hour_utc",
    "spread_points",
    "bid",
    "ask",
    "entry_status",
    "entry_reason",
]


def _clean(value: Any) -> Any:
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass

    if isinstance(value, float):
        return round(value, 6)

    return value


def _append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)

        if not exists:
            writer.writeheader()

        writer.writerow({key: _clean(row.get(key, "")) for key in FIELDNAMES})


def log_m5_decision(
    *,
    decision_time,
    symbol: str,
    signal: dict,
    live_config: dict,
    bid: float | None = None,
    ask: float | None = None,
    spread_points: float | None = None,
    entry_status: str = "OBSERVED",
    entry_reason: str = "",
) -> None:
    decision_timestamp = pd.Timestamp(decision_time)

    prob_buy = float(signal.get("prob_buy", 0.0))
    prob_sell = float(signal.get("prob_sell", 0.0))
    prob_unclear = float(signal.get("prob_unclear", 0.0))

    ml_bias = "BUY" if prob_buy > prob_sell else "SELL"
    quality = prob_buy if ml_bias == "BUY" else prob_sell

    buy_threshold = float(live_config["signal"]["buy_probability_threshold"])
    sell_threshold = float(live_config["signal"]["sell_probability_threshold"])
    threshold = buy_threshold if ml_bias == "BUY" else sell_threshold

    good_hours = set(int(hour) for hour in live_config["signal"].get("good_hours_utc", []))
    hour_utc = int(decision_timestamp.hour)

    row = {
        "logged_at_utc": pd.Timestamp.utcnow().isoformat(),
        "decision_time_utc": decision_timestamp.isoformat(),
        "symbol": symbol,
        "final_signal": str(signal.get("direction", "SKIP")),
        "ml_bias": ml_bias,
        "quality": quality,
        "threshold": threshold,
        "distance_to_threshold": quality - threshold,
        "prob_buy": prob_buy,
        "prob_sell": prob_sell,
        "prob_unclear": prob_unclear,
        "candidate_b_enabled": bool(signal.get("weak_context_filter_enabled", False)),
        "candidate_b_passed": bool(signal.get("candidate_b_filter_passed", True)),
        "candidate_b_reason": str(signal.get("candidate_b_filter_reason", "")),
        "buy_context_quality_score": float(signal.get("buy_context_quality_score", 0.0)),
        "sell_context_quality_score": float(signal.get("sell_context_quality_score", 0.0)),
        "direction_context": float(signal.get("direction_context", 0.0)),
        "opposite_context": float(signal.get("opposite_context", 0.0)),
        "context_edge": float(signal.get("context_edge", 0.0)),
        "good_hour": hour_utc in good_hours,
        "hour_utc": hour_utc,
        "spread_points": spread_points,
        "bid": bid,
        "ask": ask,
        "entry_status": entry_status,
        "entry_reason": entry_reason,
    }

    _append_row(DECISION_LOG_PATH, row)
