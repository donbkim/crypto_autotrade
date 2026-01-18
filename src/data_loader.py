from __future__ import annotations
import pandas as pd
from pathlib import Path
from typing import Union


def _parse_timestamp(ts: Union[int, float, str, pd.Timestamp]):
    """Flexible timestamp parser.
    Accepts unix ms/s or ISO8601.
    Returns pandas.Timestamp (UTC).
    """
    if isinstance(ts, pd.Timestamp):
        return ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
    s = str(ts)
    if s.isdigit():
        # unix seconds or ms
        iv = int(s)
        if iv > 10_000_000_000:  # ms
            return pd.to_datetime(iv, unit="ms", utc=True)
        return pd.to_datetime(iv, unit="s", utc=True)
    # try ISO8601
    return pd.to_datetime(s, utc=True)


def load_ohlcv_csv(path: Union[str, Path]) -> pd.DataFrame:
    """Load OHLCV CSV with columns: timestamp, open, high, low, close, volume.
    Ensures datetime index in UTC, sorted, and numeric dtype.
    """
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in {k.lower() for k in df.columns}]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Standardize names
    df = df.rename(columns={cols["timestamp"]: "timestamp",
                            cols["open"]: "open",
                            cols["high"]: "high",
                            cols["low"]: "low",
                            cols["close"]: "close",
                            cols["volume"]: "volume"})

    # Parse timestamp
    df["timestamp"] = df["timestamp"].apply(_parse_timestamp)
    df = df.sort_values("timestamp").set_index("timestamp")

    # Ensure numeric
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    return df