"""
Run M5 SAFE LOCKED BASELINE v2 | Candidate B on Deriv MT5 demo/live-demo.

Locked baseline:
- M5 safe candle availability
- threshold 0.65
- good hours UTC: 08, 09, 13, 15, 16, 18, 19, 20
- fixed risk $15
- SL 3.0 ATR
- TP 4.5 ATR
- near-TP ON at 0.90
- trailing trigger 0.55
- trailing distance 0.20
- break-even trigger 0.55
- max hold 60 minutes
- cooldown 30 minutes
- one trade open at a time
"""

import _bootstrap  # noqa: F401

import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd
from pandas.errors import PerformanceWarning
import yaml

from src.common.mt5_connector import initialize_mt5, shutdown_mt5, print_mt5_error
from src.live.deal_logger import sync_closed_deals
from src.live.event_filters import is_blocked_by_events
from src.live.event_templates import ensure_event_templates
from src.live.live_data import build_latest_feature_row_m5_locked
from src.live.live_signal import LiveSignalEngine
from src.live.decision_logger import log_m5_decision
from src.live.trade_executor import build_order_plan, send_market_order, normalize_volume


warnings.simplefilter("ignore", PerformanceWarning)

CONFIG_PATH = Path("config/live.yaml")
LIVE_LOG_PATH = Path("logs/live_trades.csv")


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def get_main_symbol_name() -> str:
    symbols = load_yaml("config/symbols.yaml")
    return symbols["main_symbol"]["name"]


def clear_terminal() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def read_live_deals() -> pd.DataFrame:
    if not LIVE_LOG_PATH.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(LIVE_LOG_PATH)
    except Exception:
        return pd.DataFrame()

    if df.empty:
        return df

    if "time_utc" in df.columns:
        df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")

    if "profit" in df.columns:
        df["profit"] = pd.to_numeric(df["profit"], errors="coerce").fillna(0.0)

    return df


def daily_weekly_pnl() -> tuple[float, float]:
    df = read_live_deals()

    if df.empty or "time_utc" not in df.columns or "profit" not in df.columns:
        return 0.0, 0.0

    now = datetime.now(timezone.utc)
    today = now.date()
    current_iso = now.isocalendar()

    daily = float(df[df["time_utc"].dt.date == today]["profit"].sum())

    weekly_mask = df["time_utc"].apply(
        lambda value: (
            value.isocalendar().year == current_iso.year
            and value.isocalendar().week == current_iso.week
        )
        if pd.notna(value)
        else False
    )

    weekly = float(df[weekly_mask]["profit"].sum())
    return daily, weekly


def own_positions(magic_number: int) -> list:
    positions = mt5.positions_get()

    if positions is None:
        return []

    return [position for position in positions if int(position.magic) == int(magic_number)]


def spread_allowed(symbol: str, max_spread_points: float) -> tuple[bool, str]:
    tick = mt5.symbol_info_tick(symbol)
    info = mt5.symbol_info(symbol)

    if tick is None or info is None:
        return False, "blocked: no tick/symbol info"

    point = float(info.point)
    spread_points = abs(float(tick.ask) - float(tick.bid)) / point if point > 0 else 0.0

    if spread_points > max_spread_points:
        return False, f"blocked: spread too high {spread_points:.1f}"

    return True, f"spread ok {spread_points:.1f}"


def should_block_new_trade_for_calendar(now: datetime, live_config: dict) -> tuple[bool, str]:
    calendar = live_config.get("calendar_protection", {})

    monday_block_before = int(calendar.get("monday_block_new_trades_before_utc_hour", 1))
    friday_block_after = int(calendar.get("friday_block_new_trades_after_utc_hour", 20))

    if now.weekday() == 0 and now.hour < monday_block_before:
        return True, f"blocked: Monday open protection until {monday_block_before}:00 UTC"

    if now.weekday() == 4 and now.hour >= friday_block_after:
        return True, f"blocked: Friday new-trade cutoff after {friday_block_after}:00 UTC"

    return False, "calendar trading window ok"


def should_force_close_for_friday(now: datetime, live_config: dict) -> bool:
    calendar = live_config.get("calendar_protection", {})
    friday_close_hour = int(calendar.get("friday_close_all_trades_utc_hour", 21))

    return now.weekday() == 4 and now.hour >= friday_close_hour


def is_latest_candle_stale(latest_candle_time, now: datetime, max_stale_minutes: int) -> tuple[bool, str]:
    latest_time = pd.to_datetime(latest_candle_time, utc=True).to_pydatetime()
    age_minutes = (now - latest_time).total_seconds() / 60.0

    if age_minutes > max_stale_minutes:
        return True, (
            f"blocked: stale M5 data | latest={latest_time.isoformat()} "
            f"age={age_minutes:.1f} minutes max={max_stale_minutes}"
        )

    return False, (
        f"data fresh | latest={latest_time.isoformat()} "
        f"age={age_minutes:.1f} minutes max={max_stale_minutes}"
    )


def get_next_m5_time(last_m5_time) -> datetime | None:
    if last_m5_time is None:
        return None

    last_time = pd.to_datetime(last_m5_time, utc=True).to_pydatetime()
    return last_time + pd.Timedelta(minutes=5).to_pytimedelta()


def minutes_until(target_time: datetime | None, now: datetime) -> float | None:
    if target_time is None:
        return None

    return max(0.0, (target_time - now).total_seconds() / 60.0)


def is_good_hour_allowed(candle_time, live_config: dict) -> tuple[bool, str]:
    signal_config = live_config.get("signal", {})

    if not bool(signal_config.get("good_hours_only", True)):
        return True, "good-hours filter OFF"

    good_hours = set(int(hour) for hour in signal_config.get("good_hours_utc", []))
    candle_hour = int(pd.to_datetime(candle_time, utc=True).hour)

    if candle_hour not in good_hours:
        return False, f"blocked: hour {candle_hour:02d} UTC not in good hours {sorted(good_hours)}"

    return True, f"good-hours ok: {candle_hour:02d} UTC"


def risk_allowed(live_config: dict, start_equity: float, peak_equity: float) -> tuple[bool, str, float]:
    risk = live_config["risk"]
    magic_number = int(live_config["magic_number"])

    account = mt5.account_info()
    if account is None:
        return False, "blocked: no account info", peak_equity

    equity = float(account.equity)
    peak_equity = max(peak_equity, equity)

    if len(own_positions(magic_number)) >= int(risk["max_open_trades"]):
        return False, "blocked: max open trades reached", peak_equity

    daily_pnl, weekly_pnl = daily_weekly_pnl()

    daily_limit = float(risk["daily_loss_limit_usd"])
    weekly_limit = float(risk["weekly_loss_limit_usd"])

    if daily_pnl <= -daily_limit:
        return False, f"blocked: daily loss limit reached ${daily_pnl:.2f}", peak_equity

    if weekly_pnl <= -weekly_limit:
        return False, f"blocked: weekly loss limit reached ${weekly_pnl:.2f}", peak_equity

    drawdown_percent = ((equity - peak_equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0

    if drawdown_percent <= -float(risk["max_drawdown_stop_percent"]):
        return False, f"blocked: max drawdown stop reached {drawdown_percent:.2f}%", peak_equity

    return True, f"risk allowed | daily=${daily_pnl:.2f} weekly=${weekly_pnl:.2f} dd={drawdown_percent:.2f}%", peak_equity


def calculate_fixed_risk_volume(symbol: str, fixed_risk_usd: float, stop_distance_price: float, fallback_volume: float) -> float:
    info = mt5.symbol_info(symbol)

    if info is None:
        print("WARNING: no symbol info; using fallback volume.")
        return fallback_volume

    tick_size = float(getattr(info, "trade_tick_size", 0.0) or 0.0)
    tick_value = float(getattr(info, "trade_tick_value", 0.0) or 0.0)

    if tick_size <= 0:
        tick_size = float(getattr(info, "point", 0.0) or 0.0)

    if tick_size <= 0 or tick_value <= 0 or stop_distance_price <= 0:
        print("WARNING: invalid tick value/size; using fallback volume.")
        return normalize_volume(symbol, fallback_volume)

    loss_per_lot_at_sl = (stop_distance_price / tick_size) * tick_value

    if loss_per_lot_at_sl <= 0:
        print("WARNING: invalid loss per lot; using fallback volume.")
        return normalize_volume(symbol, fallback_volume)

    raw_volume = fixed_risk_usd / loss_per_lot_at_sl
    volume = normalize_volume(symbol, raw_volume)

    print(
        f"Fixed-risk volume: risk=${fixed_risk_usd:.2f}, "
        f"stop_distance={stop_distance_price:.2f}, "
        f"loss_per_1lot=${loss_per_lot_at_sl:.2f}, "
        f"raw_volume={raw_volume:.4f}, volume={volume}"
    )

    return volume


def modify_position_sl_tp(position, new_sl: float, new_tp: float):
    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": position.ticket,
        "symbol": position.symbol,
        "sl": float(new_sl),
        "tp": float(new_tp),
        "magic": int(position.magic),
        "comment": "M5 locked v1 management",
    }

    result = mt5.order_send(request)

    if result is None:
        print(f"SLTP modify failed: {position.ticket} | MT5 error: {mt5.last_error()}")
        return None

    print(f"SLTP modify result for {position.ticket}: {result.retcode}")
    return result


def close_position(position, dry_run: bool, reason: str, deviation_points: int = 50) -> None:
    symbol = position.symbol
    tick = mt5.symbol_info_tick(symbol)

    if tick is None:
        print(f"Cannot close {position.ticket}: no tick.")
        return

    is_buy = int(position.type) == mt5.POSITION_TYPE_BUY

    order_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
    price = float(tick.bid) if is_buy else float(tick.ask)

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "position": position.ticket,
        "symbol": symbol,
        "volume": float(position.volume),
        "type": order_type,
        "price": price,
        "deviation": int(deviation_points),
        "magic": int(position.magic),
        "comment": reason,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }

    if dry_run:
        print(f"DRY RUN close {reason}: {request}")
        return

    result = mt5.order_send(request)
    print(f"Close result ticket={position.ticket} reason={reason}: {result}")


def close_own_positions_for_friday(live_config: dict) -> None:
    magic_number = int(live_config["magic_number"])
    dry_run = bool(live_config["dry_run"])
    deviation_points = int(live_config["execution"]["deviation_points"])

    positions = own_positions(magic_number)

    if not positions:
        print("Friday close check: no open M5 locked v1 positions.")
        return

    print(f"Friday close: closing {len(positions)} M5 locked v1 position(s).")

    for position in positions:
        close_position(position, dry_run=dry_run, reason="Friday forced close", deviation_points=deviation_points)


def get_position_age_minutes(position, now: datetime) -> float:
    position_time = datetime.fromtimestamp(int(position.time), tz=timezone.utc)
    return (now - position_time).total_seconds() / 60.0


def manage_positions_m5_locked(live_config: dict, atr_by_symbol: dict[str, float], now: datetime) -> None:
    pm = live_config.get("position_management", {})
    if not bool(pm.get("enabled", True)):
        return

    magic_number = int(live_config["magic_number"])
    dry_run = bool(live_config["dry_run"])
    deviation_points = int(live_config["execution"]["deviation_points"])

    positions = own_positions(magic_number)

    if not positions:
        return

    sl_atr = float(live_config["stops"]["stop_loss_atr_multiplier"])
    tp_atr = float(live_config["stops"]["take_profit_atr_multiplier"])

    near_tp_enabled = bool(pm.get("near_tp_enabled", True))
    near_tp_ratio = float(pm.get("near_tp_ratio", 0.90))

    max_hold_enabled = bool(pm.get("max_holding_minutes_enabled", True))
    max_hold_minutes = float(pm.get("max_holding_minutes", 60.0))

    break_even_enabled = bool(pm.get("break_even_enabled", True))
    break_even_trigger_tp_ratio = float(pm.get("break_even_trigger_tp_ratio", 0.55))
    break_even_plus_r_ratio = float(pm.get("break_even_plus_r_ratio", 0.10))

    trailing_enabled = bool(pm.get("trailing_enabled", True))
    trailing_trigger_tp_ratio = float(pm.get("trailing_trigger_tp_ratio", 0.55))
    trailing_distance_tp_ratio = float(pm.get("trailing_distance_tp_ratio", 0.20))

    for position in positions:
        symbol = position.symbol
        atr = float(atr_by_symbol.get(symbol, 0.0))

        if atr <= 0:
            continue

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            continue

        is_buy = int(position.type) == mt5.POSITION_TYPE_BUY
        is_sell = int(position.type) == mt5.POSITION_TYPE_SELL

        if not is_buy and not is_sell:
            continue

        open_price = float(position.price_open)
        current_sl = float(position.sl or 0.0)
        current_tp = float(position.tp or 0.0)

        current_price = float(tick.bid) if is_buy else float(tick.ask)

        risk_distance = atr * sl_atr
        tp_distance = atr * tp_atr

        profit_distance = current_price - open_price if is_buy else open_price - current_price
        profit_to_tp_ratio = profit_distance / tp_distance if tp_distance > 0 else 0.0

        age_minutes = get_position_age_minutes(position, now)

        if near_tp_enabled and profit_to_tp_ratio >= near_tp_ratio:
            print(
                f"Near-TP close triggered ticket={position.ticket} "
                f"profit_to_tp={profit_to_tp_ratio:.2f} ratio={near_tp_ratio:.2f}"
            )
            close_position(position, dry_run=dry_run, reason="M5 near TP exit", deviation_points=deviation_points)
            continue

        if max_hold_enabled and age_minutes >= max_hold_minutes:
            print(
                f"Time exit triggered ticket={position.ticket} "
                f"age={age_minutes:.1f} minutes max={max_hold_minutes:.1f}"
            )
            close_position(position, dry_run=dry_run, reason="M5 time exit", deviation_points=deviation_points)
            continue

        new_sl = current_sl

        if break_even_enabled and profit_distance >= tp_distance * break_even_trigger_tp_ratio:
            if is_buy:
                candidate_sl = open_price + (risk_distance * break_even_plus_r_ratio)
                if current_sl <= 0 or candidate_sl > new_sl:
                    new_sl = candidate_sl
            else:
                candidate_sl = open_price - (risk_distance * break_even_plus_r_ratio)
                if current_sl <= 0 or candidate_sl < new_sl:
                    new_sl = candidate_sl

        if trailing_enabled and profit_distance >= tp_distance * trailing_trigger_tp_ratio:
            if is_buy:
                candidate_sl = current_price - (tp_distance * trailing_distance_tp_ratio)
                if current_sl <= 0 or candidate_sl > new_sl:
                    new_sl = candidate_sl
            else:
                candidate_sl = current_price + (tp_distance * trailing_distance_tp_ratio)
                if current_sl <= 0 or candidate_sl < new_sl:
                    new_sl = candidate_sl

        should_modify = False

        if is_buy and new_sl > 0 and (current_sl <= 0 or new_sl > current_sl):
            should_modify = True

        if is_sell and new_sl > 0 and (current_sl <= 0 or new_sl < current_sl):
            should_modify = True

        if should_modify:
            print(f"Moving SL for {symbol} ticket={position.ticket}: {current_sl} -> {new_sl}")
            modify_position_sl_tp(position, new_sl, current_tp)



def colour_text(text: str, colour: str) -> str:
    colours = {
        "red": "\033[91m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "blue": "\033[94m",
        "cyan": "\033[96m",
        "reset": "\033[0m",
    }
    return f"{colours.get(colour, '')}{text}{colours['reset']}"


def colour_direction(direction: str) -> str:
    direction = str(direction).upper()

    if direction == "BUY":
        return colour_text(direction, "green")

    if direction == "SELL":
        return colour_text(direction, "red")

    if direction == "SKIP":
        return colour_text(direction, "yellow")

    return direction


def colour_money(value: float) -> str:
    text = f"${value:.2f}"

    if value > 0:
        return colour_text(text, "green")

    if value < 0:
        return colour_text(text, "red")

    return text


def colour_yes_no(value: bool) -> str:
    return colour_text("YES", "blue") if value else colour_text("NO", "yellow")


def signal_grade(quality: float) -> str:
    if quality >= 0.80:
        return "A"
    if quality >= 0.72:
        return "B"
    if quality >= 0.65:
        return "C"
    if quality >= 0.60:
        return "D"
    return "E"


def get_market_snapshot(symbol: str) -> dict:
    tick = mt5.symbol_info_tick(symbol)
    info = mt5.symbol_info(symbol)

    if tick is None or info is None:
        return {
            "bid": None,
            "ask": None,
            "spread_points": None,
            "point": None,
        }

    point = float(info.point or 0.0)
    bid = float(tick.bid)
    ask = float(tick.ask)
    spread_points = abs(ask - bid) / point if point > 0 else 0.0

    return {
        "bid": bid,
        "ask": ask,
        "spread_points": spread_points,
        "point": point,
    }


def get_open_position_summary(magic_number: int) -> list[str]:
    positions = own_positions(magic_number)

    if not positions:
        return ["No open bot positions."]

    rows = []

    for position in positions:
        direction = "BUY" if int(position.type) == mt5.POSITION_TYPE_BUY else "SELL"
        profit = float(position.profit)
        rows.append(
            f"{colour_direction(direction)} ticket={position.ticket} "
            f"vol={float(position.volume):.2f} "
            f"open={float(position.price_open):.2f} "
            f"sl={float(position.sl or 0.0):.2f} "
            f"tp={float(position.tp or 0.0):.2f} "
            f"profit={colour_money(profit)}"
        )

    return rows


def print_signal_quality_panel(signal: dict | None, live_config: dict) -> None:
    buy_threshold = float(live_config["signal"]["buy_probability_threshold"])
    sell_threshold = float(live_config["signal"]["sell_probability_threshold"])
    max_unclear = float(live_config["signal"]["max_unclear_probability"])

    print("-" * 104)
    print("Signal Quality:")

    if signal is None:
        print("  Signal:                waiting for first prediction")
        print(f"  Thresholds:            BUY>={buy_threshold:.2f} SELL>={sell_threshold:.2f} UNCLEAR<={max_unclear:.2f}")
        return

    if bool(signal.get("weak_context_filter_enabled", False)):
        print(
            "  Candidate B filter:    "
            f"quality<{float(signal.get('weak_quality_ceiling', 0.67)):.2f} "
            f"requires context_edge>={float(signal.get('min_context_edge', -10.0)):.1f}"
        )
        print(
            "  Context BUY/SELL:      "
            f"{float(signal.get('buy_context_quality_score', 0.0)):.1f} / "
            f"{float(signal.get('sell_context_quality_score', 0.0)):.1f}"
        )
        print(
            "  Direction context:     "
            f"{float(signal.get('direction_context', 0.0)):.1f} | "
            f"edge={float(signal.get('context_edge', 0.0)):.1f}"
        )
        print(f"  Filter reason:         {signal.get('candidate_b_filter_reason', '')}")
        return

    prob_buy = float(signal.get("prob_buy", 0.0))
    prob_sell = float(signal.get("prob_sell", 0.0))
    prob_unclear = float(signal.get("prob_unclear", 0.0))
    direction = str(signal.get("direction", "SKIP"))

    if direction == "BUY":
        quality = prob_buy
    elif direction == "SELL":
        quality = prob_sell
    else:
        quality = max(prob_buy, prob_sell)

    edge = float(signal.get("probability_edge", abs(prob_buy - prob_sell)))
    grade = signal_grade(quality)

    print(f"  Signal:                {colour_direction(direction)}")
    print(f"  Grade:                 {grade}")
    print(f"  Quality:               {quality:.3f}")
    print(f"  Probability edge:      {edge:.3f}")
    print(
        "  BUY / SELL / UNCLEAR:  "
        f"{colour_text(f'{prob_buy:.3f}', 'green')} / "
        f"{colour_text(f'{prob_sell:.3f}', 'red')} / "
        f"{colour_text(f'{prob_unclear:.3f}', 'yellow')}"
    )
    print(f"  Thresholds:            BUY>={buy_threshold:.2f} SELL>={sell_threshold:.2f} UNCLEAR<={max_unclear:.2f}")

    if signal is not None and bool(signal.get("weak_context_filter_enabled", False)):
        print(
            "  Candidate B filter:    "
            f"quality<{float(signal.get('weak_quality_ceiling', 0.67)):.2f} "
            f"requires context_edge>={float(signal.get('min_context_edge', -10.0)):.1f}"
        )
        print(
            "  Context BUY/SELL:      "
            f"{float(signal.get('buy_context_quality_score', 0.0)):.1f} / "
            f"{float(signal.get('sell_context_quality_score', 0.0)):.1f}"
        )
        print(
            "  Direction context:     "
            f"{float(signal.get('direction_context', 0.0)):.1f} | "
            f"edge={float(signal.get('context_edge', 0.0)):.1f}"
        )
        print(f"  Filter reason:         {signal.get('candidate_b_filter_reason', '')}")


def print_dashboard_header(
    now: datetime,
    live_config: dict,
    main_symbol: str,
    start_equity: float,
    peak_equity: float,
    last_processed_m5_candle_time,
    last_order_time: datetime | None,
    loop_number: int,
    latest_signal: dict | None,
) -> None:
    account = mt5.account_info()
    equity = float(account.equity) if account is not None else 0.0

    drawdown_percent = 0.0
    if peak_equity > 0:
        drawdown_percent = ((equity - peak_equity) / peak_equity) * 100.0

    daily_pnl, weekly_pnl = daily_weekly_pnl()

    next_m5 = get_next_m5_time(last_processed_m5_candle_time)
    wait_minutes = minutes_until(next_m5, now)

    dry_run_text = colour_yes_no(bool(live_config["dry_run"]))
    good_hours = live_config["signal"].get("good_hours_utc", [])

    cooldown_minutes = int(live_config["execution"]["cooldown_after_trade_minutes"])
    cooldown_status = "ready"

    if last_order_time is not None:
        elapsed = (now - last_order_time).total_seconds() / 60.0
        remaining = max(0.0, cooldown_minutes - elapsed)
        if remaining > 0:
            cooldown_status = f"cooldown {remaining:.1f} min remaining"

    market = get_market_snapshot(main_symbol)
    positions = get_open_position_summary(int(live_config["magic_number"]))

    print("=" * 104)
    print("ML US TECH 100 | M5 SAFE LOCKED BASELINE v2 | Candidate B")
    print("=" * 104)
    print(f"Loop #:                {loop_number}")
    print(f"UTC Time:              {now.isoformat()}")
    print(f"Symbol:                {main_symbol}")
    print(f"Dry Run:               {dry_run_text}")
    print(f"Fixed Risk:            ${float(live_config['execution']['fixed_risk_usd']):.2f}")
    print(f"SL / TP:               {float(live_config['stops']['stop_loss_atr_multiplier']):.1f} ATR / {float(live_config['stops']['take_profit_atr_multiplier']):.1f} ATR")
    print(f"Good Hours UTC:        {good_hours}")

    if market["bid"] is None:
        print("Market:                no tick/symbol info")
    else:
        print(f"Current Bid / Ask:     {market['bid']:.2f} / {market['ask']:.2f}")
        print(f"Current Spread:        {market['spread_points']:.1f} points")

    print(f"Start Equity:          ${start_equity:.2f}")
    print(f"Current Equity:        ${equity:.2f}")
    print(f"Peak Equity:           ${peak_equity:.2f}")
    drawdown_text = colour_text(f"{drawdown_percent:.2f}%", "red") if drawdown_percent < 0 else colour_text(f"{drawdown_percent:.2f}%", "green")
    print(f"Drawdown:              {drawdown_text}")
    print(f"Daily P/L:             {colour_money(daily_pnl)} / limit -${float(live_config['risk']['daily_loss_limit_usd']):.2f}")
    print(f"Weekly P/L:            {colour_money(weekly_pnl)} / limit -${float(live_config['risk']['weekly_loss_limit_usd']):.2f}")
    print("-" * 104)
    print("Engine Status:")
    print("  Position management: ACTIVE every loop")
    print(f"  Loop refresh:        every {int(live_config['loop']['seconds'])} seconds")
    print("  Entry decisions:     only on a NEW M5 candle")
    print(f"  Last M5 decision:    {last_processed_m5_candle_time}")

    if next_m5 is None:
        print("  Next M5 decision:    waiting for first valid candle")
    else:
        print(f"  Next M5 decision:    {next_m5.isoformat()} | approx {wait_minutes:.1f} minutes")

    print(f"  Entry cooldown:      {cooldown_status}")
    print("-" * 104)
    print("Open Bot Positions:")
    for row in positions:
        print(f"  {row}")

    print_signal_quality_panel(latest_signal, live_config)
    print("-" * 104)


def is_cooldown_active(last_order_time: datetime | None, now: datetime, cooldown_minutes: int) -> tuple[bool, str]:
    if last_order_time is None:
        return False, "cooldown ready"

    elapsed_minutes = (now - last_order_time).total_seconds() / 60.0
    remaining = cooldown_minutes - elapsed_minutes

    if remaining > 0:
        return True, f"blocked: cooldown active {remaining:.1f} minutes remaining"

    return False, "cooldown ready"


def main() -> None:
    ensure_event_templates()

    live_config = load_yaml(CONFIG_PATH)["live"]
    main_symbol = get_main_symbol_name()

    if not initialize_mt5():
        print("FAILED: Could not initialize MT5.")
        print_mt5_error()
        return

    account = mt5.account_info()
    if account is None:
        print("FAILED: Could not read account info.")
        shutdown_mt5()
        return

    start_equity = float(account.equity)
    peak_equity = start_equity

    print("MT5 initialized.")
    print(f"Main symbol: {main_symbol}")
    print(f"M5 locked config: {CONFIG_PATH}")
    print(f"Dry run: {live_config['dry_run']}")
    print(f"Start equity: ${start_equity:.2f}")
    print(f"Fixed risk: ${float(live_config['execution']['fixed_risk_usd']):.2f}")

    signal_engine = LiveSignalEngine(CONFIG_PATH)

    loop_seconds = int(live_config["loop"]["seconds"])
    last_processed_m5_candle_time = None
    last_order_time = None
    loop_number = 0
    latest_signal = None
    last_logged_decision_time = None

    try:
        while True:
            loop_number += 1
            clear_terminal()
            now = datetime.now(timezone.utc)

            print_dashboard_header(
                now=now,
                live_config=live_config,
                main_symbol=main_symbol,
                start_equity=start_equity,
                peak_equity=peak_equity,
                last_processed_m5_candle_time=last_processed_m5_candle_time,
                last_order_time=last_order_time,
                loop_number=loop_number,
                latest_signal=latest_signal,
            )

            sync_closed_deals(int(live_config["magic_number"]))

            try:
                latest_features, raw_frames = build_latest_feature_row_m5_locked(
                    required_columns=signal_engine.feature_columns,
                )

                latest_m5_time = latest_features.index[-1]
                latest_atr = float(latest_features["main_m15_atr_14"].iloc[-1])
                latest_signal = signal_engine.predict(latest_features)

                if last_logged_decision_time != latest_m5_time:
                    log_m5_decision(
                        decision_time=latest_m5_time,
                        symbol=main_symbol,
                        signal=latest_signal,
                        live_config=live_config,
                        bid=market.get("bid"),
                        ask=market.get("ask"),
                        spread_points=market.get("spread_points"),
                        entry_status="OBSERVED",
                        entry_reason="new M5 decision logged",
                    )
                    last_logged_decision_time = latest_m5_time

                if should_force_close_for_friday(now, live_config):
                    close_own_positions_for_friday(live_config)

                manage_positions_m5_locked(live_config, {main_symbol: latest_atr}, now=now)

            except Exception as exc:
                print(f"Live M5 data/position management error: {exc}")
                time.sleep(loop_seconds)
                continue

            if last_processed_m5_candle_time == latest_m5_time:
                next_m5 = get_next_m5_time(last_processed_m5_candle_time)
                wait_minutes = minutes_until(next_m5, now)

                if next_m5 is None:
                    print("Entry engine: waiting for first valid M5 decision candle.")
                else:
                    print(
                        "Entry engine: waiting for next M5 candle | "
                        f"next={next_m5.isoformat()} "
                        f"approx_wait={wait_minutes:.1f} minutes"
                    )

                print("Position management: still active every loop.")
                time.sleep(loop_seconds)
                continue

            print(f"Entry engine: NEW M5 decision candle detected: {latest_m5_time}")

            stale_max_minutes = int(live_config["loop"].get("stale_data_max_minutes", 20))
            is_stale, stale_reason = is_latest_candle_stale(
                latest_candle_time=latest_m5_time,
                now=now,
                max_stale_minutes=stale_max_minutes,
            )
            print(f"Data freshness: {stale_reason}")

            if is_stale:
                time.sleep(loop_seconds)
                continue

            last_processed_m5_candle_time = latest_m5_time

            hour_ok, hour_reason = is_good_hour_allowed(latest_m5_time, live_config)
            print(f"Good-hours filter: {hour_reason}")

            if not hour_ok:
                time.sleep(loop_seconds)
                continue

            risk_ok, risk_reason, peak_equity = risk_allowed(live_config, start_equity, peak_equity)
            print(f"Risk: {risk_reason}")

            if not risk_ok:
                time.sleep(loop_seconds)
                continue

            cooldown_minutes = int(live_config["execution"]["cooldown_after_trade_minutes"])
            cooldown_active, cooldown_reason = is_cooldown_active(last_order_time, now, cooldown_minutes)
            print(f"Cooldown: {cooldown_reason}")

            if cooldown_active:
                time.sleep(loop_seconds)
                continue

            calendar_blocked, calendar_reason = should_block_new_trade_for_calendar(now, live_config)
            print(f"Calendar protection: {calendar_reason}")

            if calendar_blocked:
                time.sleep(loop_seconds)
                continue

            events_config = live_config["events"]

            if events_config.get("use_manual_economic_calendar", True):
                blocked, reason = is_blocked_by_events(events_config["economic_calendar_path"], now)
                print(f"Calendar events: {reason}")
                if blocked:
                    time.sleep(loop_seconds)
                    continue

            if events_config.get("use_manual_news_filter", True):
                blocked, reason = is_blocked_by_events(events_config["news_events_path"], now)
                print(f"News events: {reason}")
                if blocked:
                    time.sleep(loop_seconds)
                    continue

            execution = live_config["execution"]

            spread_ok, spread_reason = spread_allowed(
                main_symbol,
                float(execution["max_spread_points"]),
            )
            print(f"Spread: {spread_reason}")

            if not spread_ok:
                time.sleep(loop_seconds)
                continue

            signal = latest_signal

            print(
                f"Signal: {signal['direction']} | "
                f"BUY={signal['prob_buy']:.3f} "
                f"SELL={signal['prob_sell']:.3f} "
                f"UNCLEAR={signal['prob_unclear']:.3f}"
            )

            direction = signal["direction"]

            if direction == "SKIP":
                time.sleep(loop_seconds)
                continue

            if direction == "BUY" and not bool(execution["allow_buy"]):
                print("BUY blocked by config.")
                time.sleep(loop_seconds)
                continue

            if direction == "SELL" and not bool(execution["allow_sell"]):
                print("SELL blocked by config.")
                time.sleep(loop_seconds)
                continue

            fixed_risk_usd = float(execution["fixed_risk_usd"])
            fallback_volume = float(execution["fallback_volume"])

            stop_distance = latest_atr * float(live_config["stops"]["stop_loss_atr_multiplier"])

            volume = calculate_fixed_risk_volume(
                symbol=main_symbol,
                fixed_risk_usd=fixed_risk_usd,
                stop_distance_price=stop_distance,
                fallback_volume=fallback_volume,
            )

            order_plan = build_order_plan(
                symbol=main_symbol,
                direction=direction,
                volume=volume,
                atr=latest_atr,
                stop_loss_atr_multiplier=float(live_config["stops"]["stop_loss_atr_multiplier"]),
                take_profit_atr_multiplier=float(live_config["stops"]["take_profit_atr_multiplier"]),
                deviation_points=int(execution["deviation_points"]),
                magic_number=int(live_config["magic_number"]),
                comment=str(live_config["comment"]),
            )

            print(
                f"Order plan: {colour_direction(direction)} volume={order_plan.volume} "
                f"entry={order_plan.entry_price:.2f} "
                f"SL={order_plan.stop_loss:.2f} "
                f"TP={order_plan.take_profit:.2f}"
            )

            send_market_order(order_plan, dry_run=bool(live_config["dry_run"]))
            last_order_time = now

            print("Order attempt complete. Returning to 5-second management loop.")
            time.sleep(loop_seconds)

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        shutdown_mt5()
        print("MT5 shutdown complete.")


if __name__ == "__main__":
    main()
