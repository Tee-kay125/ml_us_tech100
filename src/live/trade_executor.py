"""
MT5 trade execution helper.

Supports dry-run and real demo/live execution.

Important:
- Use dry_run=true until research and demo validation are complete.
- Includes filling-mode fallback because brokers/symbols may reject one mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import MetaTrader5 as mt5


@dataclass
class OrderPlan:
    symbol: str
    direction: str
    volume: float
    entry_price: float
    stop_loss: float
    take_profit: float
    deviation_points: int
    magic_number: int
    comment: str


def get_symbol_tick(symbol: str):
    tick = mt5.symbol_info_tick(symbol)

    if tick is None:
        raise RuntimeError(f"No tick available for symbol: {symbol}")

    return tick


def get_order_price(symbol: str, direction: str) -> float:
    tick = get_symbol_tick(symbol)

    if direction == "BUY":
        return float(tick.ask)

    if direction == "SELL":
        return float(tick.bid)

    raise ValueError(f"Unsupported direction: {direction}")


def normalize_volume(symbol: str, requested_volume: float) -> float:
    info = mt5.symbol_info(symbol)

    if info is None:
        return requested_volume

    min_volume = float(info.volume_min)
    max_volume = float(info.volume_max)
    step = float(info.volume_step)

    volume = max(min_volume, min(max_volume, float(requested_volume)))

    if step > 0:
        volume = round(volume / step) * step

    return float(volume)


def build_order_plan(
    symbol: str,
    direction: str,
    volume: float,
    atr: float,
    stop_loss_atr_multiplier: float,
    take_profit_atr_multiplier: float,
    deviation_points: int,
    magic_number: int,
    comment: str,
) -> OrderPlan:
    entry_price = get_order_price(symbol, direction)
    volume = normalize_volume(symbol, volume)

    stop_distance = atr * stop_loss_atr_multiplier
    tp_distance = atr * take_profit_atr_multiplier

    if direction == "BUY":
        stop_loss = entry_price - stop_distance
        take_profit = entry_price + tp_distance
    else:
        stop_loss = entry_price + stop_distance
        take_profit = entry_price - tp_distance

    return OrderPlan(
        symbol=symbol,
        direction=direction,
        volume=volume,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        deviation_points=int(deviation_points),
        magic_number=int(magic_number),
        comment=comment,
    )


def filling_modes_to_try() -> list[int]:
    modes = []

    for mode_name in ["ORDER_FILLING_FOK", "ORDER_FILLING_IOC", "ORDER_FILLING_RETURN"]:
        if hasattr(mt5, mode_name):
            modes.append(getattr(mt5, mode_name))

    # remove duplicates while preserving order
    unique_modes = []
    for mode in modes:
        if mode not in unique_modes:
            unique_modes.append(mode)

    return unique_modes


def send_market_order(plan: OrderPlan, dry_run: bool = True):
    if dry_run:
        print("DRY RUN ORDER:")
        print(plan)
        return None

    order_type = mt5.ORDER_TYPE_BUY if plan.direction == "BUY" else mt5.ORDER_TYPE_SELL

    base_request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": plan.symbol,
        "volume": plan.volume,
        "type": order_type,
        "price": plan.entry_price,
        "sl": plan.stop_loss,
        "tp": plan.take_profit,
        "deviation": plan.deviation_points,
        "magic": plan.magic_number,
        "comment": plan.comment,
        "type_time": mt5.ORDER_TIME_GTC,
    }

    last_result = None

    for filling_mode in filling_modes_to_try():
        request = dict(base_request)
        request["type_filling"] = filling_mode

        result = mt5.order_send(request)
        last_result = result

        if result is None:
            print(f"ORDER FAILED with filling={filling_mode}: result None | {mt5.last_error()}")
            continue

        print(f"ORDER RESULT with filling={filling_mode}: {result}")

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            return result

    print("ORDER NOT COMPLETED after filling-mode fallback attempts.")
    return last_result
