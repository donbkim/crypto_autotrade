from __future__ import annotations
import pandas as pd

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()

def bollinger_bands(close: pd.Series, period: int = 20, std_mult: float = 2.0):
    mid = sma(close, period)
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return upper, mid, lower

def bb_width(upper: pd.Series, lower: pd.Series, base: pd.Series) -> pd.Series:
    return (upper - lower) / base

def percent_b(close: pd.Series, upper: pd.Series, lower: pd.Series) -> pd.Series:
    rng = (upper - lower).replace(0, pd.NA)
    pct = (close - lower) / rng
    return pct.clip(0, 1)

def rolling_zscore(s: pd.Series, window: int) -> pd.Series:
    m = s.rolling(window, min_periods=window).mean()
    sd = s.rolling(window, min_periods=window).std(ddof=0)
    return (s - m) / sd

def mid_cross_frequency(close: pd.Series, mid: pd.Series, window: int) -> pd.Series:
    """Fraction of sign flips (close-mid) per window → '변동 주파수' 근사"""
    diff = close - mid
    sign = diff.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    flips = (sign != sign.shift(1)).astype(int)
    freq = flips.rolling(window, min_periods=window).sum() / window
    return freq.fillna(0.0)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    high = high.astype(float)
    low = low.astype(float)
    close = close.astype(float)
    prev_close = close.shift(1)

    tr_components = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1)
    true_range = tr_components.max(axis=1, skipna=False)
    return true_range.rolling(window=period, min_periods=period).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    high = high.astype(float)
    low = low.astype(float)
    close = close.astype(float)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    tr_components = pd.concat(
        [
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    )
    tr = tr_components.max(axis=1, skipna=False)
    atr_rma = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    plus_di = 100 * (plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_rma)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_rma)

    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).replace([pd.NA, pd.NaT], pd.NA)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def add_indicators(
    df: pd.DataFrame,
    *,
    bb_period: int = 20,
    bb_std: float = 2.0,
    ma_period: int = 50,
    ma_type: str = "sma",
    atr_period: int = 14,
) -> pd.DataFrame:
    out = df.copy()
    upper, mid, lower = bollinger_bands(out["close"], period=bb_period, std_mult=bb_std)
    ma = ema(out["close"], ma_period) if ma_type == "ema" else sma(out["close"], ma_period)
    out["bb_upper"] = upper
    out["bb_mid"] = mid
    out["bb_lower"] = lower
    out["ma"] = ma
    out["atr"] = atr(out["high"], out["low"], out["close"], period=atr_period)
    out["adx"] = adx(out["high"], out["low"], out["close"], period=atr_period)
    return out
