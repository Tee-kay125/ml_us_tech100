"""
Live MT5 data fetcher for M5 SAFE LOCKED BASELINE v1.

Important:
- The M5 research model was trained with SAFE candle availability.
- The completed M5 decision candle is promoted into main_m15_* feature names.
- The same completed M5 candle is also available as main_m5_*.
- Slower candles are shifted to candle-close time before alignment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import MetaTrader5 as mt5
import pandas as pd
import yaml

from src.data.data_loader import align_to_base_timeline, add_prefix, use_candle_close_time
from src.features.build_features import build_features_from_research_frame


TIMEFRAME_MAP = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
}


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def fetch_recent_rates(symbol: str, timeframe: str, count: int = 600) -> pd.DataFrame:
    """
    Fetch recent CLOSED candles.

    MT5 position 0 is usually the current still-forming candle.
    Position 1 is the most recent closed candle.
    """
    if timeframe not in TIMEFRAME_MAP:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    rates = mt5.copy_rates_from_pos(symbol, TIMEFRAME_MAP[timeframe], 1, count)

    if rates is None:
        raise RuntimeError(f"No rates returned for {symbol} {timeframe}: {mt5.last_error()}")

    df = pd.DataFrame(rates)

    if df.empty:
        raise RuntimeError(f"Empty rates for {symbol} {timeframe}")

    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.sort_values("time").drop_duplicates(subset=["time"]).set_index("time")

    return df[["open", "high", "low", "close", "tick_volume", "spread", "real_volume"]].copy()


def build_live_research_frame_m5_locked(
    symbols_config_path: str | Path = "config/symbols.yaml",
    candle_count: int = 600,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    symbols = load_yaml(symbols_config_path)
    main = symbols["main_symbol"]
    main_name = main["name"]

    # Base decision candles: completed M5 candles shifted to close/availability time.
    main_m5_open_df = fetch_recent_rates(main_name, "M5", candle_count)
    main_m5_close_df = use_candle_close_time(main_m5_open_df, "M5")

    # Research trick from SAFE M5 dataset:
    # promote completed M5 decision candle into main_m15_* columns so existing feature builder/model match.
    research_df = add_prefix(main_m5_close_df, "main_m15")
    research_df = research_df.join(add_prefix(main_m5_close_df, "main_m5"), how="left")

    raw_frames: dict[str, pd.DataFrame] = {
        "main_m5": main_m5_open_df,
    }

    # Higher-timeframe main context, safely aligned by close/availability time.
    for timeframe in ["H1", "H4"]:
        support_open_df = fetch_recent_rates(main_name, timeframe, candle_count)
        raw_frames[f"main_{timeframe.lower()}"] = support_open_df

        support_close_df = use_candle_close_time(support_open_df, timeframe)

        aligned = align_to_base_timeline(
            base_df=main_m5_close_df,
            other_df=support_close_df,
            prefix=f"main_{timeframe.lower()}",
        )
        research_df = research_df.join(aligned, how="left")

    # Cross-market drivers from config/symbols.yaml.
    # These are safely shifted to their own close/availability times before alignment.
    for driver_name, symbol_config in symbols["confirmation_symbols"].items():
        symbol_name = symbol_config["name"]
        required = bool(symbol_config.get("required", False))

        for timeframe in symbol_config["timeframes"]:
            try:
                support_open_df = fetch_recent_rates(symbol_name, timeframe, candle_count)
                raw_frames[f"{driver_name}_{timeframe.lower()}"] = support_open_df

                support_close_df = use_candle_close_time(support_open_df, timeframe)

                aligned = align_to_base_timeline(
                    base_df=main_m5_close_df,
                    other_df=support_close_df,
                    prefix=f"{driver_name}_{timeframe.lower()}",
                )
                research_df = research_df.join(aligned, how="left")

            except Exception as exc:
                if required:
                    raise

                print(f"WARNING: optional live driver skipped: {symbol_name} {timeframe}: {exc}")

    return research_df.sort_index(), raw_frames


def build_latest_feature_row_m5_locked(
    required_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    research_df, raw_frames = build_live_research_frame_m5_locked()
    features_df = build_features_from_research_frame(research_df)

    if required_columns is not None:
        missing = [column for column in required_columns if column not in features_df.columns]

        if missing:
            raise RuntimeError(f"Live M5 features missing required model columns: {missing[:20]}")

        ratio_columns_to_fill = [
            column
            for column in required_columns
            if (
                column.endswith("_body_ratio")
                or column.endswith("_upper_wick_ratio")
                or column.endswith("_lower_wick_ratio")
            )
            and column in features_df.columns
        ]

        if ratio_columns_to_fill:
            features_df[ratio_columns_to_fill] = features_df[ratio_columns_to_fill].fillna(0.0)

        features_df = features_df.dropna(subset=required_columns)
    else:
        features_df = features_df.dropna()

    if features_df.empty:
        raise RuntimeError("No valid live M5 feature rows after feature engineering.")

    latest = features_df.tail(1).copy()
    return latest, raw_frames
