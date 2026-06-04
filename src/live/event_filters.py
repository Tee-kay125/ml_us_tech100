"""
Economic calendar and news blocking filters.

This uses simple CSV files for now.
Later we can replace the CSV source with an API.
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def load_events(path: str | Path) -> pd.DataFrame:
    event_path = Path(path)

    if not event_path.exists():
        return pd.DataFrame()

    df = pd.read_csv(event_path)

    if df.empty or "event_time_utc" not in df.columns:
        return pd.DataFrame()

    df["event_time_utc"] = pd.to_datetime(df["event_time_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["event_time_utc"])

    return df


def is_blocked_by_events(
    path: str | Path,
    now: datetime | None = None,
) -> tuple[bool, str]:
    current_time = now or utc_now()
    events = load_events(path)

    if events.empty:
        return False, "no events"

    for _, row in events.iterrows():
        event_time = row["event_time_utc"].to_pydatetime()
        before = int(row.get("block_before_minutes", 30) or 30)
        after = int(row.get("block_after_minutes", 30) or 30)

        start = event_time - timedelta(minutes=before)
        end = event_time + timedelta(minutes=after)

        if start <= current_time <= end:
            title = str(row.get("title", "event"))
            return True, f"blocked by event: {title}"

    return False, "no active block"
