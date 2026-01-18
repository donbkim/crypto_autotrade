from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


@dataclass
class BBandsV4Params:
    bb_period: int = 20
    bb_std: float = 2.0
    ma_period: int = 50
    allow_short: bool = False
    exit_at_mid: bool = True  # retained for mean reversion
    breakout_threshold: float = 0.001
    atr_stop_mult: float = 2.0
    atr_take_mult: float = 4.0
    adx_threshold: float = 20.0
    volatility_threshold: float = 2.0
    force_entry_on_start: bool = False
    ignore_exit_signals: bool = False


StrategyName = Literal["mean_reversion", "breakout"]


def generate_signals(df: pd.DataFrame, params: BBandsV4Params, strategy: StrategyName) -> pd.DataFrame:
    """Stateful signal generation with ADX/volatility filter and ATR exits.
    Requires columns: close, bb_upper, bb_mid, bb_lower, atr, adx
    """
    close = df["close"]
    upper = df["bb_upper"]
    mid = df["bb_mid"]
    lower = df["bb_lower"]
    atr = df["atr"]
    high = df["high"] if "high" in df.columns else close
    low = df["low"] if "low" in df.columns else close
    adx = df["adx"] if "adx" in df.columns else pd.Series(0.0, index=df.index)

    long_entry = pd.Series(False, index=df.index)
    long_exit = pd.Series(False, index=df.index)
    short_entry = pd.Series(False, index=df.index)
    short_exit = pd.Series(False, index=df.index)

    if strategy == "mean_reversion":
        was_below = close.shift(1) < lower.shift(1)
        crossed_up = (close >= lower) & was_below
        long_entry = crossed_up
        if not params.ignore_exit_signals:
            if params.exit_at_mid:
                long_exit = close >= mid
            else:
                long_exit = close.shift(1) < mid.shift(1)
        if params.allow_short:
            was_above = close.shift(1) > upper.shift(1)
            crossed_down = (close <= upper) & was_above
            short_entry = crossed_down
            if not params.ignore_exit_signals:
                short_exit = close <= mid
    elif strategy == "breakout":
        band_width = (upper - lower) / mid.replace(0, pd.NA)
        width_expanding = band_width > band_width.shift(1)
        breakout_long = close >= upper * (1 + params.breakout_threshold)
        crossed_upper = close.shift(1) <= upper.shift(1)
        base_long = breakout_long & crossed_upper & width_expanding

        breakout_short = close <= lower * (1 - params.breakout_threshold)
        crossed_lower = close.shift(1) >= lower.shift(1)
        base_short = breakout_short & crossed_lower & width_expanding

        adx_ok = adx > params.adx_threshold
        vol_ok = band_width > params.volatility_threshold
        allow_entry = adx_ok | vol_ok

        long_trigger = base_long & allow_entry
        short_trigger = base_short & allow_entry

        in_long = False
        in_short = False
        entry_price = None
        fixed_stop_price = None
        fixed_take_price = None
        entry_atr = None

        for idx in range(len(df.index)):
            price = float(close.iat[idx])
            atr_value = float(atr.iat[idx]) if not pd.isna(atr.iat[idx]) else None
            low_now = float(low.iat[idx])
            high_now = float(high.iat[idx])

            if idx == 0 and params.force_entry_on_start:
                long_entry.iat[idx] = True
                in_long = True
                entry_price = price
                entry_atr = atr_value
                if entry_atr and entry_atr > 0:
                    fixed_stop_price = entry_price - params.atr_stop_mult * entry_atr
                    fixed_take_price = entry_price + params.atr_take_mult * entry_atr
                continue

            if not in_long and not in_short:
                if long_trigger.iat[idx] and atr_value and atr_value > 0:
                    long_entry.iat[idx] = True
                    in_long = True
                    entry_price = price
                    entry_atr = atr_value
                    fixed_stop_price = entry_price - params.atr_stop_mult * entry_atr
                    fixed_take_price = entry_price + params.atr_take_mult * entry_atr
                    continue
                if params.allow_short and short_trigger.iat[idx] and atr_value and atr_value > 0:
                    short_entry.iat[idx] = True
                    in_short = True
                    entry_price = price
                    entry_atr = atr_value
                    fixed_stop_price = entry_price + params.atr_stop_mult * entry_atr
                    fixed_take_price = entry_price - params.atr_take_mult * entry_atr
                    continue

            if in_long and entry_price is not None and fixed_stop_price is not None and fixed_take_price is not None:
                if low_now <= fixed_stop_price or high_now >= fixed_take_price:
                    long_exit.iat[idx] = True
                    in_long = False
                    entry_price = None
                    entry_atr = None
                    fixed_stop_price = None
                    fixed_take_price = None
                    continue

            if in_short and entry_price is not None and fixed_stop_price is not None and fixed_take_price is not None:
                if high_now >= fixed_stop_price or low_now <= fixed_take_price:
                    short_exit.iat[idx] = True
                    in_short = False
                    entry_price = None
                    entry_atr = None
                    fixed_stop_price = None
                    fixed_take_price = None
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
