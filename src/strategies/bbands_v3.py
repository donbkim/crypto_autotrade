from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


@dataclass
class BBandsV3Params:
    bb_period: int = 20
    bb_std: float = 2.0
    ma_period: int = 50
    allow_short: bool = False
    exit_at_mid: bool = True  # retained for mean reversion
    breakout_buffer: float = 0.001
    breakout_threshold: float = 0.001
    atr_stop_mult: float = 2.0
    atr_take_mult: float = 4.0


StrategyName = Literal["mean_reversion", "breakout"]


def generate_signals(df: pd.DataFrame, params: BBandsV3Params, strategy: StrategyName) -> pd.DataFrame:
    """Stateful signal generation with ATR-based exits.
    Requires columns: close, bb_upper, bb_mid, bb_lower, atr
    """
    close = df["close"]
    upper = df["bb_upper"]
    mid = df["bb_mid"]
    lower = df["bb_lower"]
    atr = df["atr"]

    long_entry = pd.Series(False, index=df.index)
    long_exit = pd.Series(False, index=df.index)
    short_entry = pd.Series(False, index=df.index)
    short_exit = pd.Series(False, index=df.index)

    if strategy == "mean_reversion":
        was_below = close.shift(1) < lower.shift(1)
        crossed_up = (close >= lower) & was_below
        long_entry = crossed_up
        if params.exit_at_mid:
            long_exit = close >= mid
        else:
            long_exit = close.shift(1) < mid.shift(1)
        if params.allow_short:
            was_above = close.shift(1) > upper.shift(1)
            crossed_down = (close <= upper) & was_above
            short_entry = crossed_down
            short_exit = close <= mid
    elif strategy == "breakout":
        band_width = upper - lower
        width_expanding = band_width > band_width.shift(1)
        breakout_long = close >= upper * (1 + params.breakout_threshold)
        crossed_upper = close.shift(1) <= upper.shift(1)
        long_trigger = breakout_long & crossed_upper & width_expanding

        breakout_short = close <= lower * (1 - params.breakout_threshold)
        crossed_lower = close.shift(1) >= lower.shift(1)
        short_trigger = breakout_short & crossed_lower & width_expanding

        in_long = False
        in_short = False
        entry_price = None
        entry_atr = None

        for idx, ts in enumerate(df.index):
            price = float(close.iat[idx])
            atr_value = float(atr.iat[idx]) if not pd.isna(atr.iat[idx]) else None

            if not in_long and not in_short:
                if long_trigger.iat[idx] and atr_value and atr_value > 0:
                    long_entry.iat[idx] = True
                    in_long = True
                    entry_price = price
                    entry_atr = atr_value
                    continue
                if params.allow_short and short_trigger.iat[idx] and atr_value and atr_value > 0:
                    short_entry.iat[idx] = True
                    in_short = True
                    entry_price = price
                    entry_atr = atr_value
                    continue

            if in_long and entry_price is not None and entry_atr is not None:
                stop_price = entry_price - params.atr_stop_mult * entry_atr
                take_price = entry_price + params.atr_take_mult * entry_atr
                if price <= stop_price or price >= take_price:
                    long_exit.iat[idx] = True
                    in_long = False
                    entry_price = None
                    entry_atr = None
                    continue

            if in_short and entry_price is not None and entry_atr is not None:
                stop_price = entry_price + params.atr_stop_mult * entry_atr
                take_price = entry_price - params.atr_take_mult * entry_atr
                if price >= stop_price or price <= take_price:
                    short_exit.iat[idx] = True
                    in_short = False
                    entry_price = None
                    entry_atr = None
                    continue
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    signals = pd.DataFrame(
        {
            "long_entry": long_entry,
            "long_exit": long_exit,
            "short_entry": short_entry,
            "short_exit": short_exit,
        },
        index=df.index,
    )
    return signals
