from __future__ import annotations

from pathlib import Path
import os
from datetime import datetime
import json

import pandas as pd

from .backtester import BacktestEngine
from .processor import DataProcessor
from .telegram_bot import TelegramBot
from .visualizer import TradeVisualizer


def setup_korean_font() -> None:
    preferred_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    for path in preferred_paths:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return

    preferred_fonts = ["Noto Sans CJK KR", "NanumGothic", "AppleGothic", "Malgun Gothic"]
    available = set()
    for path in font_manager.findSystemFonts():
        try:
            name = font_manager.FontProperties(fname=path).get_name()
            available.add(name)
        except (RuntimeError, ValueError):
            continue
    for font_name in preferred_fonts:
        if font_name in available:
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [font_name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_best_params(base_dir: Path) -> dict:
    return {
        "rsi_threshold": 26.0,
        "volume_multiplier": 3.0,
        "zone_b_profit_target": 0.015,
        "zone_c_stop_loss": -0.008,
    }


def apply_symbol_overrides(symbol: str, params: dict) -> dict:
    adjusted = params.copy()
    if symbol.upper() == "ETH":
        adjusted["zone_b_profit_target"] = 0.025
        adjusted["zone_c_stop_loss"] = -0.013
    elif symbol.upper() == "XRP":
        adjusted["zone_b_profit_target"] = 0.02
        adjusted["zone_c_stop_loss"] = -0.013
    return adjusted


def build_daily_regime_kst(minute_df: pd.DataFrame) -> pd.DataFrame:
    df = minute_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df = df.tz_convert("Asia/Seoul")
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    bb = DataProcessor._bollinger_bands(daily["close"], window=20, num_std=2)
    daily["bb_mid"] = bb["bb_mid"]
    daily["bb_upper"] = bb["bb_upper"]
    daily["bb_lower"] = bb["bb_lower"]
    daily["sma_5"] = daily["close"].rolling(window=5, min_periods=5).mean()
    daily["sma_20"] = daily["close"].rolling(window=20, min_periods=20).mean()

    zones = []
    for _, row in daily.iterrows():
        if pd.isna(row["bb_mid"]) or pd.isna(row["bb_upper"]):
            zones.append(pd.NA)
        elif row["close"] > row["bb_upper"]:
            zones.append("S")
        elif row["close"] > row["bb_mid"]:
            zones.append("N")
        else:
            zones.append("W")
    daily["zone"] = zones
    daily = daily.shift(1)
    daily.index = daily.index.tz_convert("UTC")
    return daily


def build_full_df(
    symbol: str,
    data_path: str,
    *,
    minute_df: pd.DataFrame | None = None,
    daily_mode: str = "UTC",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    processor = DataProcessor(csv_path=data_path, symbol=symbol)
    minute_df = minute_df if minute_df is not None else processor.load_minute_data()
    if daily_mode.upper() == "KST":
        daily_df = build_daily_regime_kst(minute_df)
    else:
        daily_df = processor.build_daily_regime(minute_df)
    full_df = merge_daily(minute_df, daily_df)
    return full_df, daily_df, minute_df


def evaluate_return(full_df: pd.DataFrame, params: dict) -> float:
    engine = BacktestEngine(
        TelegramBot(backtest_mode=True),
        notify_trades=False,
        notify_risk=False,
        rsi_threshold=params["rsi_threshold"],
        volume_multiplier=params["volume_multiplier"],
        zone_b_profit_target=params["zone_b_profit_target"],
        zone_c_stop_loss=params["zone_c_stop_loss"],
        enable_circuit_breaker=True,
        enable_regime_eject=True,
        drawdown_halt_pct=0.03,
        zone_w_trading_enabled=False,
        collect_trades=False,
        collect_equity=False,
    )
    metrics = engine.run(full_df)
    return float(metrics["total_return_pct"])


def merge_daily(minute_df: pd.DataFrame, daily_df: pd.DataFrame) -> pd.DataFrame:
    daily_indicators = (
        daily_df[["zone", "sma_5", "sma_20", "bb_mid"]]
        .rename(
            columns={
                "zone": "daily_zone",
                "sma_5": "daily_sma_5",
                "sma_20": "daily_sma_20",
                "bb_mid": "daily_mid",
            }
        )
        .reset_index()
    )
    df = minute_df.reset_index()
    df = pd.merge_asof(df, daily_indicators, on="timestamp", direction="backward")
    df = df.set_index("timestamp")
    bb = DataProcessor._bollinger_bands(df["close"], window=20, num_std=2)
    df["bb_lower"] = bb["bb_lower"]
    df["bb_upper"] = bb["bb_upper"]
    df["rsi_14"] = DataProcessor._rsi(df["close"], window=14)
    df["vol_sma_20"] = df["volume"].rolling(window=20, min_periods=20).mean()
    return df


def zone_breakdown(trades_df: pd.DataFrame, zone_series: pd.Series) -> dict:
    if trades_df.empty or "action" not in trades_df.columns:
        return {"S": 0, "N": 0, "W": 0}, {"S": 0.0, "N": 0.0, "W": 0.0}
    sells = trades_df[trades_df["action"] == "SELL_PARTIAL"].copy()
    if sells.empty:
        return {"S": 0, "N": 0, "W": 0}, {"S": 0.0, "N": 0.0, "W": 0.0}
    sells["timestamp"] = pd.to_datetime(sells["timestamp"], utc=True)
    zone_map = zone_series.rename("daily_zone").reset_index()
    sells = pd.merge_asof(sells.sort_values("timestamp"), zone_map, left_on="timestamp", right_on="timestamp")
    counts = sells["daily_zone"].value_counts().reindex(["S", "N", "W"], fill_value=0).to_dict()
    pnl = sells.groupby("daily_zone")["pnl"].sum().reindex(["S", "N", "W"], fill_value=0.0).to_dict()
    return counts, pnl


def compute_avg_holding_minutes(trades_df: pd.DataFrame) -> float:
    if trades_df.empty:
        return 0.0
    df = trades_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    buys = df[df["action"] == "BUY"].sort_values("timestamp")
    sells = df[df["action"] == "SELL_PARTIAL"].sort_values("timestamp")
    if buys.empty or sells.empty:
        return 0.0
    buy_times = list(buys["timestamp"])
    sell_times = list(sells["timestamp"])
    pair_count = min(len(buy_times), len(sell_times))
    if pair_count == 0:
        return 0.0
    durations = []
    for idx in range(pair_count):
        durations.append((sell_times[idx] - buy_times[idx]).total_seconds() / 60.0)
    return float(sum(durations) / len(durations))


def run_for_symbol(symbol: str, data_path: str, params: dict, *, compare_kst: bool = True) -> None:
    setup_korean_font()
    print(f"✅ {symbol} 풀피리어드 백테스트 시작")
    tp_pct = params["zone_b_profit_target"] * 100.0
    sl_pct = params["zone_c_stop_loss"] * 100.0
    print(
        f"적용 파라미터: RSI {params['rsi_threshold']:.0f} / Vol {params['volume_multiplier']:.1f} / "
        f"TP {tp_pct:.1f}% / SL {sl_pct:.1f}%"
    )
    print(f"데이터 경로: {data_path}")
    base_dir = Path("outputs") / "dbband_V1" / symbol
    chart_dir = base_dir / "chart_gallery"
    html_dir = base_dir / "html_reports"
    trade_log_dir = base_dir / "trade_logs"
    chart_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)
    trade_log_dir.mkdir(parents=True, exist_ok=True)

    full_df_utc, daily_df_utc, minute_df = build_full_df(symbol, data_path, daily_mode="UTC")
    full_df_kst, daily_df_kst, _ = build_full_df(
        symbol, data_path, minute_df=minute_df, daily_mode="KST"
    )

    base_engine = BacktestEngine(
        TelegramBot(backtest_mode=True),
        notify_trades=False,
        notify_risk=False,
        rsi_threshold=params["rsi_threshold"],
        volume_multiplier=params["volume_multiplier"],
        zone_b_profit_target=params["zone_b_profit_target"],
        zone_c_stop_loss=params["zone_c_stop_loss"],
        enable_circuit_breaker=False,
        enable_regime_eject=False,
        drawdown_halt_pct=0.04,
        zone_w_trading_enabled=False,
    )
    base_metrics = base_engine.run(full_df_kst)

    engine = BacktestEngine(
        TelegramBot(backtest_mode=True),
        notify_trades=False,
        notify_risk=False,
        rsi_threshold=params["rsi_threshold"],
        volume_multiplier=params["volume_multiplier"],
        zone_b_profit_target=params["zone_b_profit_target"],
        zone_c_stop_loss=params["zone_c_stop_loss"],
        enable_circuit_breaker=True,
        enable_regime_eject=True,
        drawdown_halt_pct=0.03,
        zone_w_trading_enabled=False,
    )
    metrics = engine.run(full_df_kst)
    metrics_utc = engine.run(full_df_utc) if compare_kst else None

    trades_df = pd.DataFrame(metrics["trade_log"])
    trades_df.to_csv(trade_log_dir / "full_period_trades.csv", index=False)
    equity_df = pd.DataFrame(metrics["equity_curve"]).set_index("timestamp")
    equity_df.to_csv(trade_log_dir / "full_period_equity.csv")
    base_trades_df = pd.DataFrame(base_metrics["trade_log"])

    avg_hold_v12 = compute_avg_holding_minutes(base_trades_df)
    avg_hold_v13 = compute_avg_holding_minutes(trades_df)

    pause_periods = metrics.get("pause_periods", [])
    paused_days = 0.0
    for start, end in pause_periods:
        paused_days += (end - start).total_seconds() / (24 * 60 * 60)

    counts, pnl_by_zone = zone_breakdown(trades_df, full_df_kst["daily_zone"])

    print("🛡️ 서킷 브레이커 적용 완료")
    print("V1.2 (기존) vs V1.3 (방어형)")
    print(
        f"수익률 {base_metrics['total_return_pct']:.2f}% -> {metrics['total_return_pct']:.2f}% | "
        f"MDD {base_metrics['mdd_pct']:.2f}% -> {metrics['mdd_pct']:.2f}% | "
        f"승률 {base_metrics['win_rate_pct']:.2f}% -> {metrics['win_rate_pct']:.2f}% | "
        f"평균 보유시간 {avg_hold_v12:.1f}분 -> {avg_hold_v13:.1f}분"
    )
    print("Zone W 강제 청산 기능으로 폭락장 보유 기간이 얼마나 단축되었는지 확인하세요.")
    if pause_periods:
        print("거래 중지 구간:")
        for start, end in pause_periods:
            print(f"- {start} ~ {end}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    visualizer = TradeVisualizer(output_dir=str(chart_dir))
    equity_path = visualizer.plot_full_period(
        equity_df,
        pause_periods,
        f"full_period_equity_{timestamp}.png",
        "DBB V1 전체 기간 자산곡선",
    )

    overview_path = visualizer.plot_dual_timeframe(
        full_df_kst,
        daily_df_kst,
        trades_df.to_dict("records"),
        pause_periods,
        f"full_period_overview_{timestamp}.png",
        "전체 기간 듀얼 타임프레임 차트",
    )
    zone_equity_paths = visualizer.plot_zone_equities(trades_df.to_dict("records"), daily_df_kst)
    zoom_paths = visualizer.plot_zoomed_trades(
        daily_df_kst,
        full_df_kst,
        trades_df.to_dict("records"),
        scenario_label=None,
        pause_periods=pause_periods,
        select_best_worst=True,
    )
    kst_compare = ""
    if metrics_utc:
        delta_ret = metrics["total_return_pct"] - metrics_utc["total_return_pct"]
        delta_mdd = metrics["mdd_pct"] - metrics_utc["mdd_pct"]
        kst_compare = (
            f"KST 기준 수익률 {metrics['total_return_pct']:.2f}% "
            f"(UTC 대비 {delta_ret:+.2f}%p) | "
            f"MDD {metrics['mdd_pct']:.2f}% (UTC 대비 {delta_mdd:+.2f}%p)"
        )

    summary_lines = [
        f"{symbol} 더블 볼린저밴드 전략_V1 전체 기간 요약",
        (
            f"적용 파라미터: RSI {params['rsi_threshold']:.0f} / Vol {params['volume_multiplier']:.1f} / "
            f"TP {tp_pct:.1f}% / SL {sl_pct:.1f}%"
        ),
        "일봉 기준: KST(한국시간) 00:00",
        kst_compare,
        f"익절 목표: {tp_pct:.1f}% | 손절 목표: {sl_pct:.1f}%",
        "코인별 TP/SL: BTC 1.5%/-0.8% | ETH 2.5%/-1.3% | XRP 2.0%/-1.3%",
        f"총 수익률: {metrics['total_return_pct']:.2f}%",
        f"승률: {metrics['win_rate_pct']:.2f}%",
        f"MDD: {metrics['mdd_pct']:.2f}%",
        f"거래 수: {metrics['num_trades']}건",
        f"거래 중지 누적일수: {paused_days:.2f}일",
        f"평균 보유시간: {avg_hold_v13:.1f}분",
        "",
        "Zone S/N/W 분해:",
        f"Zone S | 거래 {counts['S']}건 | 손익 {pnl_by_zone['S']:.0f} KRW",
        f"Zone N | 거래 {counts['N']}건 | 손익 {pnl_by_zone['N']:.0f} KRW",
        f"Zone W | 거래 {counts['W']}건 | 손익 {pnl_by_zone['W']:.0f} KRW",
    ]
    summary_text = "\n".join(summary_lines)

    html_path = html_dir / f"full_period_summary_{timestamp}.html"
    zone_equity_html = "\n".join(
        f'    <img src="../chart_gallery/{path.name}" alt="{path.name}" />'
        for path in zone_equity_paths.values()
    )
    snapshot_html = "\n".join(
        f'    <img src="../chart_gallery/{path.name}" alt="{path.name}" />'
        for path in zoom_paths
    )
    html_content = f"""<!doctype html>
<html lang=\"ko\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>{symbol} DBB V1 전체 기간 요약</title>
  <style>
    body {{ font-family: 'Noto Sans CJK KR', sans-serif; margin: 24px; color: #111; }}
    .container {{ max-width: 980px; margin: 0 auto; }}
    h1 {{ font-size: 20px; margin-bottom: 12px; }}
    h2 {{ font-size: 16px; margin-top: 24px; }}
    pre {{ background: #f7f7f7; padding: 12px; border-radius: 8px; white-space: pre-wrap; }}
    img {{ width: 100%; height: auto; border: 1px solid #ddd; border-radius: 8px; margin-bottom: 12px; }}
  </style>
</head>
<body>
  <div class=\"container\">
    <h1>{symbol} DBB V1 전체 기간 요약</h1>
    <pre>{summary_text}</pre>
    <img src=\"../chart_gallery/{overview_path.name}\" alt=\"전체 기간 듀얼 타임프레임\" />
    <img src=\"../chart_gallery/{equity_path.name}\" alt=\"전체 기간 자산곡선\" />
    <h2>Zone별 누적 수익</h2>
{zone_equity_html}
    <h2>Best/Worst 스냅샷 (Zone S/N/W 각 2장)</h2>
{snapshot_html}
  </div>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")

    bot = TelegramBot(backtest_mode=False)
    bot.send_summary_report(summary_text)
    bot.send_photo(str(overview_path), caption="전체 기간 듀얼 타임프레임")
    bot.send_photo(str(equity_path), caption="전체 기간 자산곡선")
    for path in zone_equity_paths.values():
        bot.send_photo(str(path), caption="Zone 누적 수익")
    for path in zoom_paths:
        bot.send_photo(str(path), caption="Best/Worst 스냅샷")


def main() -> None:
    targets = {
        "BTC": "cache/KRWBTC_1m_2025-06-11_2026-01-11.csv",
        "ETH": "cache/KRWETH_1m_2025-06-11_2026-01-11.csv",
        "XRP": "cache/KRWXRP_1m_2025-06-11_2026-01-11.csv",
    }
    target_env = os.environ.get("TARGET_SYMBOLS")
    if target_env:
        keep = {sym.strip().upper() for sym in target_env.split(",") if sym.strip()}
        targets = {sym: path for sym, path in targets.items() if sym in keep}
    base_params = load_best_params(Path("outputs") / "dbband_V1")
    for symbol, path in targets.items():
        final_params = apply_symbol_overrides(symbol, base_params)
        run_for_symbol(symbol, path, final_params)


if __name__ == "__main__":
    main()
