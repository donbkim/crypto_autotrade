from __future__ import annotations

import pandas as pd
from dataclasses import dataclass
from typing import Literal


@dataclass
class BBandsV2Params:
    bb_period: int = 20
    bb_std: float = 2.0
    ma_period: int = 50
    allow_short: bool = False
    exit_at_mid: bool = True  # for mean reversion
    breakout_buffer: float = 0.001  # 0.1% over upper band


StrategyName = Literal["mean_reversion", "breakout"]


def generate_signals(df: pd.DataFrame, params: BBandsV2Params, strategy: StrategyName) -> pd.DataFrame:
    """Return signal DataFrame with columns: long_entry, long_exit, short_entry, short_exit.
    Signals are True at the *close* of the bar. Backtester will execute on next bar open.
    Requires columns: close, bb_upper, bb_mid, bb_lower, ma
    """
    close = df["close"]
    upper = df["bb_upper"]
    mid = df["bb_mid"]
    lower = df["bb_lower"]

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
        breakout = close >= upper * (1 + params.breakout_buffer)
        crossed_upper = close.shift(1) <= upper.shift(1)
        long_entry = breakout & crossed_upper & width_expanding
        long_exit = close < mid
        if params.allow_short:
            short_breakout = close <= lower * (1 - params.breakout_buffer)
            crossed_lower = close.shift(1) >= lower.shift(1)
            short_entry = short_breakout & crossed_lower & width_expanding
            short_exit = close > mid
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
