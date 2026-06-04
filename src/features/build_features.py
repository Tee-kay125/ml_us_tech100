"""
Feature engineering module.

Purpose:
- Convert aligned raw OHLCV driver data into ML-ready alpha features.
- Main decision timeframe is M15.
- Features are created only from current/past data.
- No future-derived columns are created here.

Feature groups:
1. Returns / range / ATR / MA / momentum.
2. Cross-market confirmation.
3. Session and spread features.
4. Regime and structure features:
   - trend alignment
   - MA regime
   - pullback/reclaim context
   - failed high / failed low
   - breakout/breakdown context
   - risk-on / risk-off confirmation
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def bool_to_int(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(int)


def add_return_features(
    df: pd.DataFrame,
    close_column: str,
    prefix: str,
    periods: list[int],
) -> pd.DataFrame:
    for period in periods:
        df[f"{prefix}_return_{period}"] = df[close_column].pct_change(period)

    return df


def add_range_features(
    df: pd.DataFrame,
    open_column: str,
    high_column: str,
    low_column: str,
    close_column: str,
    prefix: str,
) -> pd.DataFrame:
    candle_range = df[high_column] - df[low_column]
    candle_body = (df[close_column] - df[open_column]).abs()
    upper_wick = df[high_column] - df[[open_column, close_column]].max(axis=1)
    lower_wick = df[[open_column, close_column]].min(axis=1) - df[low_column]

    df[f"{prefix}_range"] = candle_range
    df[f"{prefix}_body"] = candle_body
    df[f"{prefix}_body_ratio"] = safe_divide(candle_body, candle_range)
    df[f"{prefix}_upper_wick_ratio"] = safe_divide(upper_wick, candle_range)
    df[f"{prefix}_lower_wick_ratio"] = safe_divide(lower_wick, candle_range)
    df[f"{prefix}_bullish_candle"] = bool_to_int(df[close_column] > df[open_column])
    df[f"{prefix}_bearish_candle"] = bool_to_int(df[close_column] < df[open_column])

    return df


def add_atr_features(
    df: pd.DataFrame,
    high_column: str,
    low_column: str,
    close_column: str,
    prefix: str,
    window: int = 14,
) -> pd.DataFrame:
    previous_close = df[close_column].shift(1)

    true_range = pd.concat(
        [
            df[high_column] - df[low_column],
            (df[high_column] - previous_close).abs(),
            (df[low_column] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    df[f"{prefix}_atr_{window}"] = true_range.rolling(window).mean()
    df[f"{prefix}_atr_pct_{window}"] = safe_divide(df[f"{prefix}_atr_{window}"], df[close_column])
    df[f"{prefix}_range_vs_atr_{window}"] = safe_divide(
        df[high_column] - df[low_column],
        df[f"{prefix}_atr_{window}"],
    )

    return df


def add_moving_average_features(
    df: pd.DataFrame,
    close_column: str,
    prefix: str,
    windows: list[int],
) -> pd.DataFrame:
    for window in windows:
        ma_column = f"{prefix}_ma_{window}"
        df[ma_column] = df[close_column].rolling(window).mean()
        df[f"{prefix}_distance_from_ma_{window}"] = safe_divide(
            df[close_column] - df[ma_column],
            df[ma_column],
        )
        df[f"{prefix}_ma_slope_{window}"] = df[ma_column].diff()

    return df


def add_momentum_features(
    df: pd.DataFrame,
    close_column: str,
    prefix: str,
    window: int = 14,
) -> pd.DataFrame:
    price_change = df[close_column].diff()
    gains = price_change.clip(lower=0)
    losses = -price_change.clip(upper=0)

    average_gain = gains.rolling(window).mean()
    average_loss = losses.rolling(window).mean()

    rs = safe_divide(average_gain, average_loss)

    df[f"{prefix}_rsi_{window}"] = 100 - (100 / (1 + rs))
    df[f"{prefix}_momentum_{window}"] = df[close_column] - df[close_column].shift(window)

    return df


def add_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Uses UTC time.
    """
    index = df.index

    df["time_hour"] = index.hour
    df["time_day_of_week"] = index.dayofweek

    df["session_london"] = ((index.hour >= 7) & (index.hour < 16)).astype(int)
    df["session_new_york"] = ((index.hour >= 13) & (index.hour < 22)).astype(int)
    df["session_us_open_window"] = ((index.hour >= 13) & (index.hour < 16)).astype(int)
    df["session_late_us"] = ((index.hour >= 19) & (index.hour < 22)).astype(int)

    return df


def add_cross_market_features(df: pd.DataFrame) -> pd.DataFrame:
    main_return = df["main_m15_close"].pct_change(4)

    cross_markets = [
        ("us500_m15", "US500"),
        ("wall_street_30_m15", "WALL30"),
        ("vix_m15", "VIX"),
        ("usd_basket_m15", "USD"),
    ]

    for prefix, label in cross_markets:
        close_column = f"{prefix}_close"

        if close_column not in df.columns:
            continue

        driver_return = df[close_column].pct_change(4)
        df[f"{prefix}_return_4"] = driver_return

        if label in ["US500", "WALL30"]:
            df[f"{prefix}_agrees_with_main_4"] = bool_to_int(
                np.sign(driver_return) == np.sign(main_return)
            )

        if label == "VIX":
            df["vix_pressure_up_4"] = bool_to_int(driver_return > 0)
            df["vix_pressure_down_4"] = bool_to_int(driver_return < 0)

        if label == "USD":
            df["usd_pressure_up_4"] = bool_to_int(driver_return > 0)
            df["usd_pressure_down_4"] = bool_to_int(driver_return < 0)

    return df


def add_basic_ohlcv_features_for_prefix(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    close_column = f"{prefix}_close"
    open_column = f"{prefix}_open"
    high_column = f"{prefix}_high"
    low_column = f"{prefix}_low"

    if close_column not in df.columns:
        return df

    df = add_return_features(df, close_column, prefix, periods=[1, 2, 4])

    if open_column in df.columns and high_column in df.columns and low_column in df.columns:
        df = add_range_features(df, open_column, high_column, low_column, close_column, prefix)

    return df


def add_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add non-leaking market-regime and structure features.

    These are designed to help the model learn:
    - when BUY/SELL is aligned with bigger trend
    - when price is stretched
    - when breakdown/breakout is real or weak
    - when cross-market drivers support risk-on/risk-off
    """

    # Trend states from moving averages.
    for prefix in ["main_m15", "main_h1", "main_h4"]:
        close = f"{prefix}_close"
        ma20 = f"{prefix}_ma_20"
        ma50 = f"{prefix}_ma_50"

        if close in df.columns and ma20 in df.columns:
            df[f"{prefix}_above_ma20"] = bool_to_int(df[close] > df[ma20])
            df[f"{prefix}_below_ma20"] = bool_to_int(df[close] < df[ma20])

        if close in df.columns and ma50 in df.columns:
            df[f"{prefix}_above_ma50"] = bool_to_int(df[close] > df[ma50])
            df[f"{prefix}_below_ma50"] = bool_to_int(df[close] < df[ma50])

        if ma20 in df.columns and ma50 in df.columns:
            df[f"{prefix}_ma20_above_ma50"] = bool_to_int(df[ma20] > df[ma50])
            df[f"{prefix}_ma20_below_ma50"] = bool_to_int(df[ma20] < df[ma50])

        slope20 = f"{prefix}_ma_slope_20"
        slope50 = f"{prefix}_ma_slope_50"

        if slope20 in df.columns:
            df[f"{prefix}_ma20_slope_up"] = bool_to_int(df[slope20] > 0)
            df[f"{prefix}_ma20_slope_down"] = bool_to_int(df[slope20] < 0)

        if slope50 in df.columns:
            df[f"{prefix}_ma50_slope_up"] = bool_to_int(df[slope50] > 0)
            df[f"{prefix}_ma50_slope_down"] = bool_to_int(df[slope50] < 0)

    # Multi-timeframe trend alignment.
    bullish_parts = []
    bearish_parts = []

    for column in [
        "main_m15_above_ma20",
        "main_m15_ma20_slope_up",
        "main_h1_above_ma20",
        "main_h1_ma20_slope_up",
        "main_h4_above_ma20",
        "main_h4_ma20_slope_up",
    ]:
        if column in df.columns:
            bullish_parts.append(df[column])

    for column in [
        "main_m15_below_ma20",
        "main_m15_ma20_slope_down",
        "main_h1_below_ma20",
        "main_h1_ma20_slope_down",
        "main_h4_below_ma20",
        "main_h4_ma20_slope_down",
    ]:
        if column in df.columns:
            bearish_parts.append(df[column])

    if bullish_parts:
        df["regime_bullish_score"] = pd.concat(bullish_parts, axis=1).sum(axis=1)

    if bearish_parts:
        df["regime_bearish_score"] = pd.concat(bearish_parts, axis=1).sum(axis=1)

    if "regime_bullish_score" in df.columns and "regime_bearish_score" in df.columns:
        df["regime_net_trend_score"] = df["regime_bullish_score"] - df["regime_bearish_score"]
        df["regime_strong_bullish"] = bool_to_int(df["regime_net_trend_score"] >= 3)
        df["regime_strong_bearish"] = bool_to_int(df["regime_net_trend_score"] <= -3)
        df["regime_mixed"] = bool_to_int(df["regime_net_trend_score"].abs() <= 1)

    # Stretched price context using ATR and MA distance.
    if "main_m15_close" in df.columns and "main_m15_ma_20" in df.columns and "main_m15_atr_14" in df.columns:
        df["main_m15_distance_from_ma20_atr"] = safe_divide(
            df["main_m15_close"] - df["main_m15_ma_20"],
            df["main_m15_atr_14"],
        )
        df["main_m15_stretched_above_ma20"] = bool_to_int(df["main_m15_distance_from_ma20_atr"] > 1.5)
        df["main_m15_stretched_below_ma20"] = bool_to_int(df["main_m15_distance_from_ma20_atr"] < -1.5)

    if "main_h1_close" in df.columns and "main_h1_ma_20" in df.columns and "main_m15_atr_14" in df.columns:
        df["main_h1_distance_from_ma20_m15atr"] = safe_divide(
            df["main_h1_close"] - df["main_h1_ma_20"],
            df["main_m15_atr_14"],
        )

    # Pullback/reclaim context.
    if "main_m15_close" in df.columns and "main_m15_ma_20" in df.columns and "main_m15_low" in df.columns:
        df["main_m15_pullback_to_ma20_from_above"] = bool_to_int(
            (df["main_m15_low"] <= df["main_m15_ma_20"])
            & (df["main_m15_close"] > df["main_m15_ma_20"])
            & (df.get("main_h1_ma20_slope_up", 0) == 1)
        )

    if "main_m15_close" in df.columns and "main_m15_ma_20" in df.columns and "main_m15_high" in df.columns:
        df["main_m15_pullback_to_ma20_from_below"] = bool_to_int(
            (df["main_m15_high"] >= df["main_m15_ma_20"])
            & (df["main_m15_close"] < df["main_m15_ma_20"])
            & (df.get("main_h1_ma20_slope_down", 0) == 1)
        )

    # Previous range structure: breakout, breakdown, failed high, failed low.
    if "main_m15_high" in df.columns and "main_m15_low" in df.columns and "main_m15_close" in df.columns:
        prior_high_20 = df["main_m15_high"].shift(1).rolling(20).max()
        prior_low_20 = df["main_m15_low"].shift(1).rolling(20).min()

        df["main_m15_breakout_above_prior_high_20"] = bool_to_int(df["main_m15_close"] > prior_high_20)
        df["main_m15_breakdown_below_prior_low_20"] = bool_to_int(df["main_m15_close"] < prior_low_20)

        df["main_m15_failed_high_20"] = bool_to_int(
            (df["main_m15_high"] > prior_high_20)
            & (df["main_m15_close"] < prior_high_20)
        )

        df["main_m15_failed_low_20"] = bool_to_int(
            (df["main_m15_low"] < prior_low_20)
            & (df["main_m15_close"] > prior_low_20)
        )

        df["main_m15_position_in_prior_range_20"] = safe_divide(
            df["main_m15_close"] - prior_low_20,
            prior_high_20 - prior_low_20,
        )

    # Wick rejection + trend context.
    if "main_m15_lower_wick_ratio" in df.columns and "main_m15_upper_wick_ratio" in df.columns:
        df["main_m15_strong_lower_rejection"] = bool_to_int(df["main_m15_lower_wick_ratio"] > 0.45)
        df["main_m15_strong_upper_rejection"] = bool_to_int(df["main_m15_upper_wick_ratio"] > 0.45)

        if "regime_strong_bullish" in df.columns:
            df["bullish_rejection_in_bull_regime"] = bool_to_int(
                (df["main_m15_strong_lower_rejection"] == 1)
                & (df["regime_strong_bullish"] == 1)
            )

        if "regime_strong_bearish" in df.columns:
            df["bearish_rejection_in_bear_regime"] = bool_to_int(
                (df["main_m15_strong_upper_rejection"] == 1)
                & (df["regime_strong_bearish"] == 1)
            )

    # Cross-market risk-on / risk-off confirmation.
    risk_on_parts = []
    risk_off_parts = []

    for column in ["us500_m15_return_4", "wall_street_30_m15_return_4"]:
        if column in df.columns:
            risk_on_parts.append(bool_to_int(df[column] > 0))
            risk_off_parts.append(bool_to_int(df[column] < 0))

    if "vix_pressure_down_4" in df.columns:
        risk_on_parts.append(df["vix_pressure_down_4"])

    if "vix_pressure_up_4" in df.columns:
        risk_off_parts.append(df["vix_pressure_up_4"])

    if "usd_pressure_down_4" in df.columns:
        risk_on_parts.append(df["usd_pressure_down_4"])

    if "usd_pressure_up_4" in df.columns:
        risk_off_parts.append(df["usd_pressure_up_4"])

    if risk_on_parts:
        df["cross_market_risk_on_score"] = pd.concat(risk_on_parts, axis=1).sum(axis=1)

    if risk_off_parts:
        df["cross_market_risk_off_score"] = pd.concat(risk_off_parts, axis=1).sum(axis=1)

    if "cross_market_risk_on_score" in df.columns and "cross_market_risk_off_score" in df.columns:
        df["cross_market_net_risk_score"] = df["cross_market_risk_on_score"] - df["cross_market_risk_off_score"]
        df["cross_market_risk_on_confirmed"] = bool_to_int(df["cross_market_net_risk_score"] >= 2)
        df["cross_market_risk_off_confirmed"] = bool_to_int(df["cross_market_net_risk_score"] <= -2)

    # Regime + cross-market agreement.
    if "regime_strong_bullish" in df.columns and "cross_market_risk_on_confirmed" in df.columns:
        df["bullish_regime_with_risk_on"] = bool_to_int(
            (df["regime_strong_bullish"] == 1)
            & (df["cross_market_risk_on_confirmed"] == 1)
        )

    if "regime_strong_bearish" in df.columns and "cross_market_risk_off_confirmed" in df.columns:
        df["bearish_regime_with_risk_off"] = bool_to_int(
            (df["regime_strong_bearish"] == 1)
            & (df["cross_market_risk_off_confirmed"] == 1)
        )

    return df



def add_setup_score_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add explicit BUY/SELL setup-score features.

    These are NOT trading rules.
    They are structured model inputs that help ML understand context.

    Purpose:
    - bullish_setup_score: how many conditions support BUY
    - bearish_setup_score: how many conditions support SELL
    - setup_score_difference: BUY context minus SELL context
    - setup_conflict_score: when both sides have evidence
    - setup_no_trade_pressure: when conditions are mixed/choppy

    All features use only current/past data.
    """

    bullish_parts = []
    bearish_parts = []

    def add_if_exists(column_name: str, target_list: list[pd.Series]) -> None:
        if column_name in df.columns:
            target_list.append(df[column_name].fillna(0))

    # Main market trend/regime support.
    for column in [
        "regime_strong_bullish",
        "main_m15_above_ma20",
        "main_m15_ma20_slope_up",
        "main_h1_above_ma20",
        "main_h1_ma20_slope_up",
        "main_h4_above_ma20",
        "main_h4_ma20_slope_up",
        "bullish_regime_with_risk_on",
        "main_m15_pullback_to_ma20_from_above",
        "main_m15_failed_low_20",
        "bullish_rejection_in_bull_regime",
    ]:
        add_if_exists(column, bullish_parts)

    for column in [
        "regime_strong_bearish",
        "main_m15_below_ma20",
        "main_m15_ma20_slope_down",
        "main_h1_below_ma20",
        "main_h1_ma20_slope_down",
        "main_h4_below_ma20",
        "main_h4_ma20_slope_down",
        "bearish_regime_with_risk_off",
        "main_m15_pullback_to_ma20_from_below",
        "main_m15_failed_high_20",
        "bearish_rejection_in_bear_regime",
    ]:
        add_if_exists(column, bearish_parts)

    # Cross-market risk confirmation.
    for column in [
        "cross_market_risk_on_confirmed",
        "us500_m15_agrees_with_main_4",
        "wall_street_30_m15_agrees_with_main_4",
        "vix_pressure_down_4",
        "usd_pressure_down_4",
    ]:
        add_if_exists(column, bullish_parts)

    for column in [
        "cross_market_risk_off_confirmed",
        "vix_pressure_up_4",
        "usd_pressure_up_4",
    ]:
        add_if_exists(column, bearish_parts)

    # Raw directional momentum support.
    for column in [
        "main_m15_return_4",
        "main_m15_return_8",
        "main_m15_return_16",
        "main_h1_return_1",
        "main_h1_return_2",
        "main_h4_return_1",
    ]:
        if column in df.columns:
            bullish_parts.append(bool_to_int(df[column] > 0))
            bearish_parts.append(bool_to_int(df[column] < 0))

    # RSI context.
    if "main_m15_rsi_14" in df.columns:
        df["setup_rsi_bullish_zone"] = bool_to_int(
            (df["main_m15_rsi_14"] >= 45)
            & (df["main_m15_rsi_14"] <= 70)
        )
        df["setup_rsi_bearish_zone"] = bool_to_int(
            (df["main_m15_rsi_14"] >= 30)
            & (df["main_m15_rsi_14"] <= 55)
        )
        df["setup_rsi_overbought"] = bool_to_int(df["main_m15_rsi_14"] > 70)
        df["setup_rsi_oversold"] = bool_to_int(df["main_m15_rsi_14"] < 30)

        bullish_parts.append(df["setup_rsi_bullish_zone"])
        bearish_parts.append(df["setup_rsi_bearish_zone"])

    # Stretched price context.
    # If price is stretched too far above, BUY continuation may be late.
    # If price is stretched too far below, SELL continuation may be late.
    if "main_m15_stretched_above_ma20" in df.columns:
        df["setup_buy_late_risk"] = df["main_m15_stretched_above_ma20"]
    else:
        df["setup_buy_late_risk"] = 0

    if "main_m15_stretched_below_ma20" in df.columns:
        df["setup_sell_late_risk"] = df["main_m15_stretched_below_ma20"]
    else:
        df["setup_sell_late_risk"] = 0

    # Build scores.
    if bullish_parts:
        df["bullish_setup_score"] = pd.concat(bullish_parts, axis=1).sum(axis=1)
    else:
        df["bullish_setup_score"] = 0

    if bearish_parts:
        df["bearish_setup_score"] = pd.concat(bearish_parts, axis=1).sum(axis=1)
    else:
        df["bearish_setup_score"] = 0

    df["setup_score_difference"] = df["bullish_setup_score"] - df["bearish_setup_score"]
    df["setup_score_abs_difference"] = df["setup_score_difference"].abs()

    df["setup_bullish_dominant"] = bool_to_int(df["setup_score_difference"] >= 3)
    df["setup_bearish_dominant"] = bool_to_int(df["setup_score_difference"] <= -3)
    df["setup_balanced_or_mixed"] = bool_to_int(df["setup_score_abs_difference"] <= 1)

    # Conflict means both sides have evidence at the same time.
    df["setup_conflict_score"] = df[["bullish_setup_score", "bearish_setup_score"]].min(axis=1)

    df["setup_high_conflict"] = bool_to_int(
        (df["setup_conflict_score"] >= 5)
        & (df["setup_score_abs_difference"] <= 2)
    )

    # No-trade pressure tries to describe choppy/unclear conditions.
    no_trade_parts = []

    for column in [
        "regime_mixed",
        "setup_balanced_or_mixed",
        "setup_high_conflict",
        "spread_high_flag",
    ]:
        if column in df.columns:
            no_trade_parts.append(df[column].fillna(0))

    if "main_m15_range_vs_atr_14" in df.columns:
        df["setup_low_range_pressure"] = bool_to_int(df["main_m15_range_vs_atr_14"] < 0.50)
        df["setup_high_range_pressure"] = bool_to_int(df["main_m15_range_vs_atr_14"] > 2.00)
        no_trade_parts.append(df["setup_low_range_pressure"])
        no_trade_parts.append(df["setup_high_range_pressure"])

    if no_trade_parts:
        df["setup_no_trade_pressure"] = pd.concat(no_trade_parts, axis=1).sum(axis=1)
    else:
        df["setup_no_trade_pressure"] = 0

    # Direction-specific conflict features.
    df["buy_signal_conflict_score"] = df["bearish_setup_score"] + df["setup_no_trade_pressure"] + df["setup_buy_late_risk"]
    df["sell_signal_conflict_score"] = df["bullish_setup_score"] + df["setup_no_trade_pressure"] + df["setup_sell_late_risk"]

    # Quality-style context features, still symmetric.
    df["buy_context_quality_score"] = df["bullish_setup_score"] - df["buy_signal_conflict_score"]
    df["sell_context_quality_score"] = df["bearish_setup_score"] - df["sell_signal_conflict_score"]

    return df

def build_features_from_research_frame(research_df: pd.DataFrame) -> pd.DataFrame:
    df = research_df.copy()

    # Main M15 features.
    df = add_return_features(
        df,
        close_column="main_m15_close",
        prefix="main_m15",
        periods=[1, 2, 4, 8, 16],
    )

    df = add_range_features(
        df,
        open_column="main_m15_open",
        high_column="main_m15_high",
        low_column="main_m15_low",
        close_column="main_m15_close",
        prefix="main_m15",
    )

    df = add_atr_features(
        df,
        high_column="main_m15_high",
        low_column="main_m15_low",
        close_column="main_m15_close",
        prefix="main_m15",
        window=14,
    )

    df = add_moving_average_features(
        df,
        close_column="main_m15_close",
        prefix="main_m15",
        windows=[20, 50, 100],
    )

    df = add_momentum_features(
        df,
        close_column="main_m15_close",
        prefix="main_m15",
        window=14,
    )

    # Higher timeframe support.
    for prefix in ["main_h1", "main_h4"]:
        close_column = f"{prefix}_close"
        high_column = f"{prefix}_high"
        low_column = f"{prefix}_low"
        open_column = f"{prefix}_open"

        if close_column in df.columns:
            df = add_return_features(df, close_column, prefix, periods=[1, 2, 4])
            df = add_moving_average_features(df, close_column, prefix, windows=[20, 50])
            df = add_range_features(df, open_column, high_column, low_column, close_column, prefix)

    # Entry support features from M1 and M5.
    for prefix in ["main_m1", "main_m5"]:
        close_column = f"{prefix}_close"
        high_column = f"{prefix}_high"
        low_column = f"{prefix}_low"

        if close_column in df.columns:
            df = add_return_features(df, close_column, prefix, periods=[1, 3, 5])
            df[f"{prefix}_short_spike_flag"] = bool_to_int(
                df[close_column].pct_change(1).abs()
                > df[close_column].pct_change(1).abs().rolling(100).quantile(0.95)
            )

            if high_column in df.columns and low_column in df.columns:
                df[f"{prefix}_range_pct"] = safe_divide(
                    df[high_column] - df[low_column],
                    df[close_column],
                )

    # Basic features for cross-market higher timeframes if present.
    for prefix in [
        "us500_m15",
        "wall_street_30_m15",
        "vix_m15",
        "usd_basket_m15",
        "us500_h1",
        "wall_street_30_h1",
        "vix_h1",
        "usd_basket_h1",
    ]:
        df = add_basic_ohlcv_features_for_prefix(df, prefix)

    # Confirmation and pressure features.
    df = add_cross_market_features(df)

    # Spread features.
    if "main_m15_spread" in df.columns:
        df["spread_rolling_median_100"] = df["main_m15_spread"].rolling(100).median()
        df["spread_vs_median_100"] = safe_divide(
            df["main_m15_spread"],
            df["spread_rolling_median_100"],
        )
        df["spread_high_flag"] = bool_to_int(df["spread_vs_median_100"] > 1.5)

    # Session/time features.
    df = add_session_features(df)

    # Regime and structure features.
    df = add_regime_features(df)

    # Explicit setup-score features for cleaner ML context.
    df = add_setup_score_features(df)

    # Keep only numeric features for ML.
    numeric_df = df.select_dtypes(include=["number"]).copy()

    # Replace infinite values.
    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)

    return numeric_df


def build_and_save_features(
    input_path: str | Path = "data/processed/core_research_frame.parquet",
    output_path: str | Path = "data/processed/features.parquet",
) -> None:
    input_file = Path(input_path)
    output_file = Path(output_path)

    if not input_file.exists():
        raise FileNotFoundError(f"Missing research frame: {input_file}")

    research_df = pd.read_parquet(input_file)
    features_df = build_features_from_research_frame(research_df)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(output_file)

    print(f"Saved features: {output_file}")
    print(f"Rows: {len(features_df)}")
    print(f"Columns: {len(features_df.columns)}")


if __name__ == "__main__":
    build_and_save_features()
