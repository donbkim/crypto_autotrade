from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from ..telegram_bot import send_photo
from ..run_live import _attach_daily_bands, _compute_daily_bands, _load_minute_cache


def _parse_time(value: str) -> pd.Timestamp:
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"시간 파싱 실패: {value}")
    return ts


def _resolve_trade_log(symbol: str) -> Path:
    symbol = symbol.upper()
    if symbol == "BTC":
        return Path("outputs/live/trades_BTC.csv")
    return Path(f"outputs/live/trades_{symbol}.csv")


def _resolve_cache(symbol: str) -> Optional[Path]:
    symbol = symbol.upper()
    live_cache = Path(f"outputs/live/cache/KRW{symbol}_1m_2025-06-11_2026-01-11.csv")
    backup_cache = Path(f"cache/KRW{symbol}_1m_2025-06-11_2026-01-11.csv")
    if live_cache.exists() and live_cache.stat().st_size > 0:
        return live_cache
    if backup_cache.exists() and backup_cache.stat().st_size > 0:
        return backup_cache
    return None


def _build_snapshot(
    symbol: str,
    trade: dict,
    event: str,
    cash_override: Optional[float],
    equity_override: Optional[float],
) -> tuple[Path, str]:
    market = f"KRW-{symbol.upper()}"
    cache_path = _resolve_cache(symbol)
    if cache_path is None:
        raise FileNotFoundError(f"캐시를 찾을 수 없습니다: {symbol}")
    minute_df = _load_minute_cache(cache_path)
    if minute_df.empty:
        raise ValueError("분봉 캐시가 비어있습니다.")

    minute_df = _attach_daily_bands(minute_df, _compute_daily_bands(minute_df))
    ts = pd.to_datetime(trade.get("exit_time") or trade.get("entry_time"), utc=True)
    if pd.isna(ts):
        raise ValueError("trade에 시간 정보가 없습니다.")
    ts_utc = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")

    window_minutes = 7 * 24 * 60
    start_ts = ts_utc - pd.Timedelta(minutes=window_minutes)
    df = minute_df.loc[start_ts:ts_utc].copy()
    if df.empty:
        df = minute_df.copy().tail(window_minutes)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert("Asia/Seoul")

    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from ..indicators import bollinger_bands

    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if Path(font_path).exists():
        font_manager.fontManager.addfont(font_path)
        font_name = font_manager.FontProperties(fname=font_path).get_name()
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [font_name]
        plt.rcParams["axes.unicode_minus"] = False

    close = df["close"]
    daily_upper = df.get("daily_bb_upper")
    daily_mid = df.get("daily_bb_mid")
    daily_lower = df.get("daily_bb_lower")
    if daily_upper is None or daily_mid is None or daily_lower is None or daily_upper.isna().all():
        daily_src = minute_df.copy()
        daily = daily_src.resample("1D").agg(close=("close", "last"))
        daily = daily.dropna(subset=["close"])
        if not daily.empty:
            d_upper, d_mid, d_lower = bollinger_bands(daily["close"], period=20, std_mult=2)
            daily["daily_upper"] = d_upper.shift(1)
            daily["daily_mid"] = d_mid.shift(1)
            daily["daily_lower"] = d_lower.shift(1)
            day_index = df.index.normalize()
            daily_upper = daily["daily_upper"].reindex(day_index, method="ffill")
            daily_mid = daily["daily_mid"].reindex(day_index, method="ffill")
            daily_lower = daily["daily_lower"].reindex(day_index, method="ffill")

    zone_colors = {
        "S": "#2ecc71",
        "N": "#808080",
        "W": "#e74c3c",
    }
    zone_series = []
    for close_val, upper_val, mid_val in zip(close.values, daily_upper, daily_mid):
        if pd.isna(upper_val) or pd.isna(mid_val):
            zone_series.append("N")
        elif close_val > float(upper_val):
            zone_series.append("S")
        elif close_val > float(mid_val):
            zone_series.append("N")
        else:
            zone_series.append("W")
    segments = []
    current_zone = None
    segment_start = None
    for ts_idx, label in zip(close.index, zone_series):
        if current_zone is None:
            current_zone = label
            segment_start = ts_idx
            continue
        if label != current_zone:
            if segment_start is not None:
                segments.append((current_zone, segment_start, ts_idx))
            current_zone = label
            segment_start = ts_idx
    if current_zone is not None and segment_start is not None:
        segments.append((current_zone, segment_start, close.index[-1]))

    plt.figure(figsize=(8, 4))
    for zone, start_ts, end_ts in segments:
        color = zone_colors.get(zone)
        if color:
            plt.axvspan(start_ts, end_ts, color=color, alpha=0.35)
    plt.plot(close.index, close.values, label="Close", color="#222")
    if daily_upper is not None and daily_mid is not None and daily_lower is not None:
        plt.plot(df.index, daily_upper, label="Daily BB Upper", linestyle="-", color="#de2d26", linewidth=2.5)
        plt.plot(df.index, daily_mid, label="Daily BB Mid", linestyle="-", color="#ffa500", linewidth=2.5)
        plt.plot(df.index, daily_lower, label="Daily BB Lower", linestyle="-", color="#1e90ff", linewidth=2.5)

    entry_price = float(trade.get("entry_price") or 0.0)
    exit_price = float(trade.get("exit_price") or 0.0)
    ts_plot = ts_utc.tz_convert("Asia/Seoul")
    if event == "청산":
        plt.scatter([ts_plot], [exit_price], color="#d62728", marker="v", s=120, label="Exit")
        if entry_price > 0:
            plt.scatter([ts_plot], [entry_price], color="#2ca02c", marker="^", s=120, label="Entry")
            diff = exit_price - entry_price
            diff_sign = "+" if diff >= 0 else "-"
            plt.text(ts_plot, exit_price, f"{diff_sign}{abs(diff):,.0f}", color="#333", fontsize=9)
        plt.title("ZONE Snapshot | Trade Exit")
    else:
        plt.scatter([ts_plot], [entry_price], color="#2ca02c", marker="^", s=120, label="Entry")
        plt.title("ZONE Snapshot | Trade Entry")

    plt.legend(loc="best")
    plt.tight_layout()
    snapshot_dir = Path("outputs/live/snapshots")
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{market.replace('-', '')}_{ts.strftime('%Y%m%d_%H%M%S')}_{event}_replay.png"
    path = snapshot_dir / filename
    plt.savefig(path)
    plt.close()

    zone_label = trade.get("zone") or "-"
    ts_label = ts_plot.strftime("%Y-%m-%d %H:%M")
    pos_value = exit_price * float(trade.get("qty") or 0.0)
    total_equity = equity_override if equity_override is not None else max(pos_value, 0.0)
    cash_value = cash_override if cash_override is not None else 0.0
    ratio = (pos_value / total_equity * 100.0) if total_equity > 0 else 0.0
    cash_ratio = (cash_value / total_equity * 100.0) if total_equity > 0 else 0.0
    pnl_val = trade.get("pnl")
    pnl_line = ""
    if pnl_val is not None:
        pnl_sign = "+" if float(pnl_val) >= 0 else "-"
        pnl_line = f"\nPNL(실현손익): {pnl_sign}{abs(float(pnl_val)):,.0f}"
    diff_line = ""
    if entry_price > 0 and exit_price > 0:
        diff_val = exit_price - entry_price
        diff_sign = "+" if diff_val >= 0 else "-"
        diff_line = f"\nPNL(가격차이): {diff_sign}{abs(diff_val):,.0f}"

    caption = (
        f"{market} {event} | {ts_label} | 가격 {exit_price:,.0f}\n"
        f"ZONE: {zone_label}\n"
        f"사유: {trade.get('exit_reason', '-')}{diff_line}{pnl_line}\n"
        f"포지션 밸류: {pos_value:,.0f} ({ratio:.1f}%) / "
        f"현금 {cash_value:,.0f} ({cash_ratio:.1f}%) / "
        f"전체 자산 {total_equity:,.0f}"
    )
    return path, caption


def main() -> None:
    parser = argparse.ArgumentParser(description="라이브 거래 스냅샷 재전송")
    parser.add_argument("--market", required=True, help="KRW-BTC/ETH/XRP")
    parser.add_argument("--trade-id", help="trade_id로 지정")
    parser.add_argument("--exit-time", help="UTC 기준 exit_time (예: 2026-01-19 00:07)")
    parser.add_argument("--event", default="청산", help="매수/청산/ZONE 변경")
    parser.add_argument("--cash", type=float, default=None, help="현금 값(선택)")
    parser.add_argument("--equity", type=float, default=None, help="전체 자산 값(선택)")
    args = parser.parse_args()

    symbol = args.market.replace("KRW-", "").upper()
    log_path = _resolve_trade_log(symbol)
    if not log_path.exists():
        raise FileNotFoundError(f"거래 로그 없음: {log_path}")
    df = pd.read_csv(log_path)
    if df.empty:
        raise ValueError("거래 로그가 비어있습니다.")

    if args.trade_id:
        target = df[df["trade_id"] == args.trade_id]
    elif args.exit_time:
        ts = _parse_time(args.exit_time)
        df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True, errors="coerce")
        target = df[df["exit_time"].dt.floor("min") == ts.floor("min")]
    else:
        df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True, errors="coerce")
        target = df.sort_values("exit_time").tail(1)

    if target.empty:
        raise ValueError("대상 거래를 찾지 못했습니다.")
    trade = target.iloc[-1].to_dict()
    path, caption = _build_snapshot(symbol, trade, args.event, args.cash, args.equity)
    send_photo(str(path), caption=caption, timeout_sec=10)
    print(f"✅ 스냅샷 재전송 완료: {path}")


if __name__ == "__main__":
    main()
