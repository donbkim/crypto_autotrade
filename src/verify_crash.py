from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .backtester import BrokerConfig, run_backtest
from .data_loader import load_ohlcv_csv
from .indicators import adx, atr, bollinger_bands, sma
from .strategies.bbands_v4 import BBandsV4Params, generate_signals


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cache/KRWBTC_1m_2025-06-11_2026-01-11.csv")
    ap.add_argument("--atr_stop_mult", type=float, default=1.5)
    ap.add_argument("--atr_take_mult", type=float, default=10.0)
    ap.add_argument("--bb_period", type=int, default=20)
    ap.add_argument("--bb_std", type=float, default=2.0)
    ap.add_argument("--out_dir", default="outputs/verify_crash")
    return ap.parse_args()


def find_worst_hour(df: pd.DataFrame) -> pd.Timestamp:
    hourly = df.resample("1h").agg({"open": "first", "close": "last"}).dropna()
    drops = (hourly["open"] - hourly["close"]).astype(float)
    return drops.idxmax()


def main() -> None:
    args = parse_args()
    df = load_ohlcv_csv(args.data)
    if df.empty:
        raise SystemExit("No data loaded.")

    crash_hour = find_worst_hour(df)
    window_start = crash_hour - pd.Timedelta(minutes=5)
    window_end = crash_hour + pd.Timedelta(hours=1)
    df_window = df.loc[(df.index >= window_start) & (df.index <= window_end)].copy()
    if df_window.empty:
        raise SystemExit("No data in crash window.")

    upper, mid, lower = bollinger_bands(df_window["close"], period=args.bb_period, std_mult=args.bb_std)
    df_ind = df_window.copy()
    df_ind["bb_upper"] = upper
    df_ind["bb_mid"] = mid
    df_ind["bb_lower"] = lower
    df_ind["ma"] = sma(df_ind["close"], args.bb_period)
    df_ind["atr"] = atr(df_ind["high"], df_ind["low"], df_ind["close"], period=14)
    df_ind["adx"] = adx(df_ind["high"], df_ind["low"], df_ind["close"], period=14)
    df_ind = df_ind.dropna().copy()
    if df_ind.empty:
        raise SystemExit("Indicators insufficient for crash window.")

    params = BBandsV4Params(
        bb_period=args.bb_period,
        bb_std=args.bb_std,
        allow_short=False,
        force_entry_on_start=True,
        ignore_exit_signals=True,
        atr_stop_mult=args.atr_stop_mult,
        atr_take_mult=args.atr_take_mult,
    )
    signals = generate_signals(df_ind, params, "breakout")

    broker = BrokerConfig(
        initial_cash=10000.0,
        fee_bps=0.0,
        slippage_bps=0.0,
        risk_per_trade_pct=100.0,
        allow_short=False,
        enable_decline_exit=False,
        ignore_exit_signals=True,
        fast_stop_pct=0.0,
    )
    result = run_backtest(df_ind, signals, broker)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.trades.to_csv(out_dir / "trades.csv", index=False)
    result.equity.rename("equity").to_frame().to_csv(out_dir / "equity_curve.csv")

    entry_price = float(df_ind.iloc[0]["close"])
    entry_atr = float(df_ind.iloc[0]["atr"])
    stop_price = entry_price - entry_atr * args.atr_stop_mult

    print(f"폭락 발생 시각: {crash_hour.isoformat()}")
    print(f"진입가: {entry_price:,.2f} / 손절가: {stop_price:,.2f}")

    if result.trades.empty:
        print("최종 손익률: 거래 없음")
        return

    row = result.trades.iloc[0]
    side = str(row["side"]).lower()
    exit_price = float(row["exit_price"])
    if side == "long":
        pnl_pct = (exit_price - entry_price) / entry_price * 100
    else:
        pnl_pct = (entry_price - exit_price) / entry_price * 100
    print(f"최종 손익률(PnL): {pnl_pct:.2f}%")
    print(f"Exit Reason: {row.get('exit_reason')}")


if __name__ == "__main__":
    main()
