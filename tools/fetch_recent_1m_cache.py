from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.build_cache import TIMEFRAME_INFO, fetch_ohlcv_upbit, floor_to_timeframe


@dataclass(frozen=True)
class Estimate:
    calls: int
    seconds: float


def parse_markets(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def estimate_calls(timeframe: str, days: int, markets: Iterable[str], sleep_seconds: float) -> Estimate:
    info = TIMEFRAME_INFO[timeframe]
    candles = int(math.ceil(pd.Timedelta(days=days) / info.delta))
    calls_per_market = int(math.ceil(candles / 200))
    total_calls = calls_per_market * len(list(markets))
    return Estimate(calls=total_calls, seconds=total_calls * sleep_seconds)


def build_recent_range(timeframe: str, days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    info = TIMEFRAME_INFO[timeframe]
    end = floor_to_timeframe(pd.Timestamp.now(tz="UTC"), info)
    start = end - pd.Timedelta(days=days)
    start = floor_to_timeframe(start, info)
    return start, end


def save_recent_cache(
    markets: Iterable[str],
    timeframe: str,
    days: int,
    out_dir: Path,
    sleep_seconds: float,
) -> None:
    start, end = build_recent_range(timeframe, days)
    for market in markets:
        label = f"last{days}d"
        fname = f"{market.replace('-', '')}_{timeframe}_{label}.csv"
        out_path = out_dir / fname
        t0 = time.monotonic()
        df = fetch_ohlcv_upbit(market, timeframe, start, end, sleep_seconds=sleep_seconds)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path)
        elapsed = time.monotonic() - t0
        print(f"Saved {len(df)} rows -> {out_path} ({elapsed:.1f}s)")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--markets",
        default="KRW-BTC,KRW-ETH,KRW-XRP",
        help="Comma-separated markets (default: KRW-BTC,KRW-ETH,KRW-XRP)",
    )
    ap.add_argument("--timeframe", default="1m", choices=list(TIMEFRAME_INFO.keys()))
    ap.add_argument("--recent_days", type=int, default=7)
    ap.add_argument("--out_dir", default="./cache")
    ap.add_argument("--sleep", dest="sleep_seconds", type=float, default=0.2)
    ap.add_argument("--estimate_only", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    markets = parse_markets(args.markets)
    if not markets:
        raise SystemExit("markets is empty")

    estimate = estimate_calls(args.timeframe, args.recent_days, markets, args.sleep_seconds)
    print(
        "Estimated API calls:",
        estimate.calls,
        f"(sleep-based ~{estimate.seconds:.1f}s, plus network latency)",
    )
    if args.estimate_only:
        return

    save_recent_cache(
        markets=markets,
        timeframe=args.timeframe,
        days=args.recent_days,
        out_dir=Path(args.out_dir),
        sleep_seconds=args.sleep_seconds,
    )


if __name__ == "__main__":
    main()
