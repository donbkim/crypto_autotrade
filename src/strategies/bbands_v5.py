from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

strategy_ver = "V74_DepDip_Bandwidth_Loose"


@dataclass
class BBandsV5Params:
    bb_period: int = 20
    bb_std: float = 2.0
    ma_period: int = 50
    allow_short: bool = False
    exit_at_mid: bool = True
    breakout_threshold: float = 0.0
    atr_stop_mult: float = 2.0
    atr_take_mult: float = 4.0
    adx_threshold: float = 25.0
    volatility_threshold: float = 0.002
    max_stop_pct: float = 0.001
    use_trailing_stop: bool = True
    trailing_stop_pct: float = 0.005



StrategyName = Literal["mean_reversion", "breakout"]


def generate_signals(
    df: pd.DataFrame,
    params: BBandsV5Params,
    strategy: StrategyName,
    symbol: str | None = None,
) -> pd.DataFrame:
    """Signal generation with symbol-specific mean-reversion gates."""
    close = df["close"]
    upper = df["bb_upper"]
    mid = df["bb_mid"]
    lower = df["bb_lower"]
    atr = df["atr"]
    adx = df["adx"] if "adx" in df.columns else pd.Series(0.0, index=df.index)
    high = df["high"] if "high" in df.columns else close
    low = df["low"] if "low" in df.columns else close

    long_entry = pd.Series(False, index=df.index)
    long_exit = pd.Series(False, index=df.index)
    short_entry = pd.Series(False, index=df.index)
    short_exit = pd.Series(False, index=df.index)
    long_exit_reason = pd.Series("", index=df.index, dtype="object")
    short_exit_reason = pd.Series("", index=df.index, dtype="object")
    long_exit_price = pd.Series(np.nan, index=df.index, dtype="float64")
    short_exit_price = pd.Series(np.nan, index=df.index, dtype="float64")
    long_stop_loss_price = pd.Series(np.nan, index=df.index, dtype="float64")
    short_stop_loss_price = pd.Series(np.nan, index=df.index, dtype="float64")

    if strategy == "mean_reversion":
        band_width = (upper - lower) / mid.replace(0, pd.NA)
        prev_lower = lower.shift(1).replace(0, pd.NA)
        lower_slope = (lower - prev_lower) / prev_lower
        slope_gate = lower_slope > -0.0002
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, pd.NA)
        rsi = 100 - (100 / (1 + rs))

        symbol_key = (symbol or "").upper()
        if symbol_key == "KRW-BTC":
            condition_a = band_width > 0.007
            condition_b = band_width > 0.0063
            condition_c = rsi < 40
            long_entry = (close < lower) & (lower_slope > -0.0002) & condition_b & (
                condition_c | (~condition_a)
            )
        elif symbol_key in {"KRW-ETH", "KRW-XRP"}:
            deep_line = lower * 0.995
            long_entry = (
                (band_width > 0.006)
                & (low < deep_line)
                & (close > deep_line)
                & (close < lower)
                & (close > df["open"])
            )
        else:
            long_entry = pd.Series(False, index=df.index)
        long_exit = close > mid
        if symbol_key == "KRW-BTC":
            long_stop_loss_price = np.where(long_entry, close * 0.97, np.nan)
        elif symbol_key in {"KRW-ETH", "KRW-XRP"}:
            long_stop_loss_price = np.where(long_entry, close * 0.988, np.nan)
        else:
            long_stop_loss_price = np.where(long_entry, close * (1 - params.max_stop_pct), np.nan)
        if params.allow_short:
            short_entry = pd.Series(False, index=df.index)
            short_exit = close < mid
    elif strategy == "breakout":
        band_width = (upper - lower) / mid.replace(0, pd.NA)
        width_expanding = band_width > band_width.shift(1)
        crossed_upper = close.shift(1) <= upper.shift(1)
        crossed_lower = close.shift(1) >= lower.shift(1)
        base_long = (close >= upper * (1 + params.breakout_threshold)) & crossed_upper & width_expanding
        base_short = (close <= lower * (1 - params.breakout_threshold)) & crossed_lower & width_expanding
        adx_ok = adx > params.adx_threshold
        vol_ok = band_width > params.volatility_threshold
        allow_entry = adx_ok | vol_ok

        long_trigger = base_long & allow_entry
        short_trigger = base_short & allow_entry

        in_long = False
        in_short = False
        entry_price = None
        entry_atr = None
        highest_price = None
        lowest_price = None
        fixed_stop_price = None
        fixed_take_price = None

        for idx in range(len(df.index)):
            current_close = float(close.iat[idx])
            current_low = float(low.iat[idx])
            current_high = float(high.iat[idx])
            current_mid = float(mid.iat[idx])
            atr_value = float(atr.iat[idx]) if not pd.isna(atr.iat[idx]) else None
            if not in_long and not in_short:
                if long_trigger.iat[idx] and atr_value and atr_value > 0:
                    long_entry.iat[idx] = True
                    in_long = True
                    entry_price = current_close
                    entry_atr = atr_value
                    highest_price = current_close
                    atr_stop = entry_price - params.atr_stop_mult * entry_atr
                    hard_stop = entry_price * (1 - params.max_stop_pct)
                    fixed_stop_price = max(atr_stop, hard_stop)
                    fixed_take_price = entry_price + params.atr_take_mult * entry_atr
                    long_stop_loss_price.iat[idx] = fixed_stop_price
                    continue
                if params.allow_short and short_trigger.iat[idx] and atr_value and atr_value > 0:
                    short_entry.iat[idx] = True
                    in_short = True
                    entry_price = current_close
                    entry_atr = atr_value
                    lowest_price = current_close
                    atr_stop = entry_price + params.atr_stop_mult * entry_atr
                    hard_stop = entry_price * (1 + params.max_stop_pct)
                    fixed_stop_price = min(atr_stop, hard_stop)
                    fixed_take_price = entry_price - params.atr_take_mult * entry_atr
                    short_stop_loss_price.iat[idx] = fixed_stop_price
                    continue

            if in_long and entry_price is not None and fixed_stop_price is not None and fixed_take_price is not None:
                if params.use_trailing_stop and highest_price is not None:
                    highest_price = max(highest_price, current_high)
                    trailing_price = highest_price * (1 - params.trailing_stop_pct)
                else:
                    trailing_price = None

                stop_price = fixed_stop_price
                if trailing_price is not None:
                    stop_price = max(stop_price, trailing_price)

                if current_close < current_mid:
                    long_exit.iat[idx] = True
                    long_exit_reason.iat[idx] = "MID_TOUCH"
                    long_exit_price.iat[idx] = current_close
                elif current_low <= stop_price:
                    long_exit.iat[idx] = True
                    long_exit_reason.iat[idx] = "STOP"
                    long_exit_price.iat[idx] = stop_price
                elif current_high >= fixed_take_price:
                    long_exit.iat[idx] = True
                    long_exit_reason.iat[idx] = "TAKE"
                    long_exit_price.iat[idx] = fixed_take_price

                if long_exit.iat[idx]:
                    in_long = False
                    entry_price = None
                    entry_atr = None
                    highest_price = None
                    fixed_stop_price = None
                    fixed_take_price = None
                    continue

            if in_short and entry_price is not None and fixed_stop_price is not None and fixed_take_price is not None:
                if params.use_trailing_stop and lowest_price is not None:
                    lowest_price = min(lowest_price, current_low)
                    trailing_price = lowest_price * (1 + params.trailing_stop_pct)
                else:
                    trailing_price = None

                stop_price = fixed_stop_price
                if trailing_price is not None:
                    stop_price = min(stop_price, trailing_price)

                if current_high >= stop_price:
                    short_exit.iat[idx] = True
                    short_exit_reason.iat[idx] = "STOP"
                    short_exit_price.iat[idx] = stop_price
                elif current_low <= fixed_take_price:
                    short_exit.iat[idx] = True
                    short_exit_reason.iat[idx] = "TAKE"
                    short_exit_price.iat[idx] = fixed_take_price

                if short_exit.iat[idx]:
                    in_short = False
                    entry_price = None
                    entry_atr = None
                    lowest_price = None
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
            "long_exit_reason": long_exit_reason,
            "short_exit_reason": short_exit_reason,
            "long_exit_price": long_exit_price,
            "short_exit_price": short_exit_price,
            "long_stop_loss_price": long_stop_loss_price,
            "short_stop_loss_price": short_stop_loss_price,
        },
        index=df.index,
    )
    return signals
