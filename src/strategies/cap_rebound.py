from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


@dataclass
class CapReboundParams:
    window: int = 30                # lookback for recent high
    dd: float = 0.08               # 8% drop
    atr_mult: float = 3.0          # single-bar drop multiple
    atr_z_window: int = 100        # window for ATR z-score
    atr_z_threshold: float = 2.0   # z-score threshold
    volume_window: int = 40        # rolling window for volume median
    volume_ratio: float = 3.0      # volume spike ratio
    min_green: int = 0             # optional consecutive green candles
    cooldown: int = 5              # bars to cool down after entry
    require_bb_reentry: bool = True
    use_trend_exit: bool = True


def _atr_zscore(df: pd.DataFrame, window: int) -> pd.Series:
    mean = df['atr'].rolling(window, min_periods=window // 2).mean()
    std = df['atr'].rolling(window, min_periods=window // 2).std()
    z = (df['atr'] - mean) / std
    return z.fillna(0.0)


def _capitulation_signal(df: pd.DataFrame, params: CapReboundParams) -> pd.Series:
    rolling_high = df['close'].rolling(window=params.window, min_periods=1).max()
    drop_vs_high = df['close'] <= rolling_high * (1 - params.dd)

    prev_close = df['close'].shift(1)
    single_bar_drop = (prev_close - df['close']).abs() >= params.atr_mult * df['atr']

    atr_z = _atr_zscore(df, params.atr_z_window)
    atr_spike = atr_z >= params.atr_z_threshold

    median_volume = df['volume'].rolling(params.volume_window, min_periods=1).median()
    volume_spike = df['volume'] >= median_volume * params.volume_ratio

    cap = drop_vs_high & single_bar_drop & (atr_spike | volume_spike)

    if params.require_bb_reentry:
        cap &= df['close'] < df['bb_lower']

    return cap.fillna(False)


def generate_capitulation_rebound_signals(df: pd.DataFrame, params: CapReboundParams, allow_short: bool = False) -> pd.DataFrame:
    cap = _capitulation_signal(df, params)

    rebound_base = cap.shift(1).fillna(False)
    price_break = df['close'] > df['high'].shift(1)
    bb_reentry = df['close'] >= df['bb_lower'] if params.require_bb_reentry else pd.Series(True, index=df.index)
    trend_up = df['ema_fast'] > df['ema_slow']

    entry_mask = rebound_base & price_break & bb_reentry & trend_up

    if params.min_green > 0:
        green = (df['close'] > df['open']).astype(int)
        rolling_green = green.rolling(params.min_green).sum()
        entry_mask &= rolling_green >= params.min_green

    long_entry = pd.Series(False, index=df.index)
    last_entry_idx = -int(1e9)
    cooldown = max(params.cooldown, 0)
    for i, ok in enumerate(entry_mask.values):
        if not ok:
            continue
        if i - last_entry_idx < cooldown:
            continue
        long_entry.iloc[i] = True
        last_entry_idx = i

    if params.use_trend_exit:
        long_exit = (df['ema_fast'] < df['ema_slow']) | (df['close'] <= df['bb_lower'])
    else:
        long_exit = pd.Series(False, index=df.index)

    signals = pd.DataFrame({
        'long_entry': long_entry,
        'long_exit': long_exit,
        'short_entry': pd.Series(False, index=df.index),
        'short_exit': pd.Series(False, index=df.index),
    }, index=df.index)

    return signals
