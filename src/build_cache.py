from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests


BASE_URL = "https://api.upbit.com/v1/candles"


@dataclass(frozen=True)
class TimeframeInfo:
    endpoint: str
    delta: pd.Timedelta
    floor_freq: str


TIMEFRAME_INFO: Dict[str, TimeframeInfo] = {
    "1m": TimeframeInfo("minutes/1", pd.Timedelta(minutes=1), "1T"),
    "3m": TimeframeInfo("minutes/3", pd.Timedelta(minutes=3), "3T"),
    "5m": TimeframeInfo("minutes/5", pd.Timedelta(minutes=5), "5T"),
    "15m": TimeframeInfo("minutes/15", pd.Timedelta(minutes=15), "15T"),
    "30m": TimeframeInfo("minutes/30", pd.Timedelta(minutes=30), "30T"),
    "1h": TimeframeInfo("minutes/60", pd.Timedelta(hours=1), "1H"),
    "4h": TimeframeInfo("minutes/240", pd.Timedelta(hours=4), "4H"),
    "1d": TimeframeInfo("days", pd.Timedelta(days=1), "1D"),
    "1w": TimeframeInfo("weeks", pd.Timedelta(weeks=1), "1W"),
    "1M": TimeframeInfo("months", pd.Timedelta(days=30), "1MS"),
}


def _ensure_timezone(ts: pd.Timestamp) -> pd.Timestamp:
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def parse_iso(value: str) -> pd.Timestamp:
    return _ensure_timezone(pd.Timestamp(value))


def floor_to_timeframe(ts: pd.Timestamp, info: TimeframeInfo) -> pd.Timestamp:
    try:
        return ts.floor(info.floor_freq)
    except ValueError:
        return ts


def fetch_ohlcv_upbit(
    market: str,
    timeframe: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    sleep_seconds: float = 0.12,
) -> pd.DataFrame:
    if timeframe not in TIMEFRAME_INFO:
        raise SystemExit(f"지원하지 않는 timeframe: {timeframe}")

    info = TIMEFRAME_INFO[timeframe]
    start = floor_to_timeframe(_ensure_timezone(start), info)
    end = floor_to_timeframe(_ensure_timezone(end), info)
    if end <= start:
        raise SystemExit("end 시각은 start 이후여야 합니다.")

    url = f"{BASE_URL}/{info.endpoint}"
    to_dt = end
    rows = []
    max_per_call = 200

    while True:
        params = {"market": market, "count": max_per_call}
        if to_dt is not None:
            params["to"] = to_dt.tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S")

        try:
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise SystemExit(f"Upbit API 요청 실패: {exc}") from exc

        batch = resp.json()
        if not batch:
            break

        rows.extend(batch)
        last = batch[-1]
        last_ts = pd.Timestamp(last["candle_date_time_utc"], tz="UTC")
        if last_ts <= start:
            break
        to_dt = last_ts - info.delta
        time.sleep(sleep_seconds)

    records = []
    for item in rows:
        ts = pd.Timestamp(item["candle_date_time_utc"], tz="UTC")
        if ts < start or ts > end:
            continue
        records.append(
            {
                "timestamp": ts,
                "open": float(item["opening_price"]),
                "high": float(item["high_price"]),
                "low": float(item["low_price"]),
                "close": float(item["trade_price"]),
                "volume": float(item["candle_acc_trade_volume"]),
            }
        )

    if not records:
        columns = ["timestamp", "open", "high", "low", "close", "volume"]
        return pd.DataFrame(columns=columns).set_index("timestamp")

    df = pd.DataFrame(records)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    df = df.set_index("timestamp")
    return df


def save_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


def build_single(market: str, timeframe: str, start_iso: str, end_iso: Optional[str], out_path: Path):
    start = parse_iso(start_iso)
    end = parse_iso(end_iso) if end_iso else _ensure_timezone(pd.Timestamp.utcnow())

    df = fetch_ohlcv_upbit(market, timeframe, start, end)
    save_csv(df, out_path)
    print(f"Saved {len(df)} rows -> {out_path}")


def build_preset_three(market: str, timeframe: str, out_dir: Path):
    ranges = [
        ("2024-07-01T00:00:00Z", "2025-01-01T00:00:00Z", "2024H2"),
        ("2025-01-01T00:00:00Z", "2025-07-01T00:00:00Z", "2025H1"),
        ("2025-07-01T00:00:00Z", None, "2025H2_now"),
    ]

    for start_iso, end_iso, tag in ranges:
        fname = f"{market.replace('-', '')}_{timeframe}_{tag}.csv"
        build_single(market, timeframe, start_iso, end_iso, out_dir / fname)

    try:
        parts = []
        for _, _, tag in ranges:
            csv_path = out_dir / f"{market.replace('-', '')}_{timeframe}_{tag}.csv"
            if csv_path.exists():
                parts.append(pd.read_csv(csv_path, parse_dates=["timestamp"]))
        if parts:
            merged = pd.concat(parts, ignore_index=True)
            merged["timestamp"] = pd.to_datetime(merged["timestamp"], utc=True)
            merged = merged.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
            out_all = out_dir / f"{market.replace('-', '')}_{timeframe}.csv"
            merged.to_csv(out_all, index=False)
            print("Merged ->", out_all)
    except Exception as exc:
        print("merge skipped:", exc)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--market', default='KRW-BTC', help='Upbit 마켓 심볼 (예: KRW-BTC, USDT-BTC)')
    ap.add_argument('--timeframe', default='1h', choices=list(TIMEFRAME_INFO.keys()))
    ap.add_argument('--out_dir', default='./cache')
    ap.add_argument('--start', dest='start_iso', default=None, help='예: 2024-07-01T00:00:00Z')
    ap.add_argument('--end', dest='end_iso', default=None, help='없으면 now')
    ap.add_argument('--out', dest='out_path', default=None, help='단일 범위 저장 경로')
    ap.add_argument('--preset_three', action='store_true', help='2024H2, 2025H1, 2025H2~now 자동 구축')
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)

    if args.preset_three:
        build_preset_three(args.market, args.timeframe, out_dir)
        return

    if not args.start_iso:
        raise SystemExit('--start is required without --preset_three')

    default_name = f"{args.market.replace('-', '')}_{args.timeframe}_{args.start_iso[:10]}_{(args.end_iso or 'now')[:10]}.csv"
    out_path = Path(args.out_path) if args.out_path else out_dir / default_name
    build_single(args.market, args.timeframe, args.start_iso, args.end_iso, out_path)


if __name__ == '__main__':
    main()
