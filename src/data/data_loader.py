"""
Data loading and alignment utilities.

Purpose:
- Read MT5 CSV files from data/raw/mt5/
- Standardize column names
- Convert MT5 candle-open timestamps into candle-close timestamps
- Align supporting symbols/timeframes to the main M15 decision timeline
- Produce one combined research DataFrame for feature engineering

Important:
MT5 candle time is the candle OPEN time.
A model decision after a closed M15 candle must only use data that was closed
at or before that M15 close time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


TIMEFRAME_MINUTES = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def read_mt5_csv(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing MT5 CSV file: {csv_path}")

    df = pd.read_csv(csv_path)

    if "time" not in df.columns:
        raise ValueError(f"CSV file has no 'time' column: {csv_path}")

    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates(subset=["time"])
    df = df.set_index("time")

    expected_columns = [
        "open",
        "high",
        "low",
        "close",
        "tick_volume",
        "spread",
        "real_volume",
    ]

    missing_columns = [column for column in expected_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{csv_path} is missing columns: {missing_columns}")

    return df[expected_columns].copy()


def use_candle_close_time(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """
    Convert MT5 candle-open index to candle-close index.

    Example:
    M15 candle opened at 10:00 closes at 10:15.
    The features from that candle are only available at 10:15.
    """
    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported timeframe for close-time conversion: {timeframe}")

    output = df.copy()
    output.index = output.index + pd.to_timedelta(TIMEFRAME_MINUTES[timeframe], unit="m")
    output.index.name = "time"
    return output


def add_prefix(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    renamed = df.copy()
    renamed.columns = [f"{prefix}_{column}" for column in renamed.columns]
    return renamed


def load_symbol_timeframe(
    raw_mt5_dir: str | Path,
    safe_name: str,
    timeframe: str,
) -> pd.DataFrame:
    path = Path(raw_mt5_dir) / f"{safe_name}_{timeframe}.csv"
    return read_mt5_csv(path)


def try_load_symbol_timeframe(
    raw_mt5_dir: str | Path,
    safe_name: str,
    timeframe: str,
    required: bool,
) -> pd.DataFrame | None:
    path = Path(raw_mt5_dir) / f"{safe_name}_{timeframe}.csv"

    if not path.exists():
        message = f"Missing data file: {path}"

        if required:
            raise FileNotFoundError(message)

        print(f"WARNING: optional driver skipped. {message}")
        return None

    return read_mt5_csv(path)


def align_to_base_timeline(
    base_df: pd.DataFrame,
    other_df: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    """
    Align supporting data to the base M15 closed-candle timeline.

    Both base_df and other_df must already be indexed by candle-close time.
    Backward as-of alignment means:
    for each M15 decision time, use the latest supporting candle that had
    already closed at or before that time.
    """
    base_index = pd.DataFrame(index=base_df.index).sort_index()
    other_prefixed = add_prefix(other_df, prefix).sort_index()

    aligned = pd.merge_asof(
        base_index.reset_index().rename(columns={"time": "base_time"}),
        other_prefixed.reset_index(),
        left_on="base_time",
        right_on="time",
        direction="backward",
    )

    aligned = aligned.drop(columns=["time"], errors="ignore")
    aligned = aligned.rename(columns={"base_time": "time"})
    aligned = aligned.set_index("time")

    return aligned


def load_core_research_frame(
    symbols_config_path: str | Path = "config/symbols.yaml",
    settings_path: str | Path = "config/settings.yaml",
) -> pd.DataFrame:
    symbols_config = load_yaml(symbols_config_path)
    settings = load_yaml(settings_path)

    raw_mt5_dir = Path(settings["data"]["raw_mt5_dir"])
    main_symbol = symbols_config["main_symbol"]

    base_safe_name = main_symbol["safe_name"]

    base_open_df = load_symbol_timeframe(raw_mt5_dir, base_safe_name, "M15")
    base_df = use_candle_close_time(base_open_df, "M15")

    research_df = add_prefix(base_df, "main_m15")

    # Main symbol support timeframes are required because they are core.
    for timeframe in ["M1", "M5", "H1", "H4"]:
        support_open_df = load_symbol_timeframe(raw_mt5_dir, base_safe_name, timeframe)
        support_df = use_candle_close_time(support_open_df, timeframe)

        aligned = align_to_base_timeline(
            base_df=base_df,
            other_df=support_df,
            prefix=f"main_{timeframe.lower()}",
        )
        research_df = research_df.join(aligned, how="left")

    # Confirmation symbols.
    for driver_name, symbol_config in symbols_config["confirmation_symbols"].items():
        safe_name = symbol_config["safe_name"]
        required = bool(symbol_config.get("required", False))

        for timeframe in symbol_config["timeframes"]:
            support_open_df = try_load_symbol_timeframe(
                raw_mt5_dir=raw_mt5_dir,
                safe_name=safe_name,
                timeframe=timeframe,
                required=required,
            )

            if support_open_df is None:
                continue

            support_df = use_candle_close_time(support_open_df, timeframe)

            aligned = align_to_base_timeline(
                base_df=base_df,
                other_df=support_df,
                prefix=f"{driver_name}_{timeframe.lower()}",
            )
            research_df = research_df.join(aligned, how="left")

    research_df = research_df.sort_index()
    return research_df


def save_core_research_frame(output_path: str | Path = "data/processed/core_research_frame.parquet") -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    df = load_core_research_frame()
    df.to_parquet(output)

    print(f"Saved research frame: {output}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Start decision time: {df.index.min()}")
    print(f"End decision time:   {df.index.max()}")


if __name__ == "__main__":
    save_core_research_frame()
