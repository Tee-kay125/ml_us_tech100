"""
Closed-deal logger.

Purpose:
- Pull recent MT5 deal history.
- Store closed deals for this bot's magic number.
- Allows daily/weekly loss limits to work from real closed results.
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd


DEAL_COLUMNS = [
    "ticket",
    "order",
    "position_id",
    "time_utc",
    "symbol",
    "type",
    "entry",
    "magic",
    "volume",
    "price",
    "profit",
    "commission",
    "swap",
    "comment",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def empty_deals_dataframe() -> pd.DataFrame:
    return pd.DataFrame(columns=DEAL_COLUMNS)


def deals_to_dataframe(deals) -> pd.DataFrame:
    if deals is None or len(deals) == 0:
        return empty_deals_dataframe()

    rows = []

    for deal in deals:
        rows.append(
            {
                "ticket": int(deal.ticket),
                "order": int(deal.order),
                "position_id": int(deal.position_id),
                "time_utc": datetime.fromtimestamp(deal.time, tz=timezone.utc).isoformat(),
                "symbol": str(deal.symbol),
                "type": int(deal.type),
                "entry": int(deal.entry),
                "magic": int(deal.magic),
                "volume": float(deal.volume),
                "price": float(deal.price),
                "profit": float(deal.profit),
                "commission": float(deal.commission),
                "swap": float(deal.swap),
                "comment": str(deal.comment),
            }
        )

    return pd.DataFrame(rows, columns=DEAL_COLUMNS)


def read_existing_log(output_path: Path) -> pd.DataFrame:
    if not output_path.exists():
        return empty_deals_dataframe()

    try:
        df = pd.read_csv(output_path)
    except Exception:
        return empty_deals_dataframe()

    for column in DEAL_COLUMNS:
        if column not in df.columns:
            df[column] = None

    return df[DEAL_COLUMNS].copy()


def sync_closed_deals(
    magic_number: int,
    output_path: str | Path = "logs/live_trades.csv",
    lookback_days: int = 14,
) -> pd.DataFrame:
    end_time = utc_now()
    start_time = end_time - timedelta(days=lookback_days)

    deals = mt5.history_deals_get(start_time, end_time)
    new_df = deals_to_dataframe(deals)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if not new_df.empty:
        new_df = new_df[new_df["magic"] == int(magic_number)].copy()

    existing = read_existing_log(output)
    combined = pd.concat([existing, new_df], ignore_index=True)

    if not combined.empty and "ticket" in combined.columns:
        combined = combined.drop_duplicates(subset=["ticket"], keep="last")

    if not combined.empty and "time_utc" in combined.columns:
        combined = combined.sort_values("time_utc")

    combined = combined[DEAL_COLUMNS].copy()
    combined.to_csv(output, index=False)

    return combined


if __name__ == "__main__":
    print("This module should be called after MT5 is initialized.")
