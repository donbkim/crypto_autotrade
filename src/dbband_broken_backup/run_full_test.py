from __future__ import annotations

from pathlib import Path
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
    best_files = sorted(base_dir.glob("optimization/opt_phase3_*/best_params.json"))
    if not best_files:
        return {
            "rsi_threshold": 28.0,
            "volume_multiplier": 1.8,
            "zone_b_profit_target": 0.008,
            "zone_c_stop_loss": -0.025,
        }
    payload = json.loads(best_files[-1].read_text(encoding="utf-8"))
    return {
        "rsi_threshold": float(payload.get("rsi_threshold", 28.0)),
        "volume_multiplier": float(payload.get("volume_multiplier", 1.8)),
        "zone_b_profit_target": float(payload.get("zone_n_profit_target", payload.get("zone_b_profit_target", 0.008))),
        "zone_c_stop_loss": float(payload.get("zone_w_stop_loss", payload.get("zone_c_stop_loss", -0.025))),
    }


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


def main() -> None:
    setup_korean_font()
    base_dir = Path("outputs") / "dbband_V1"
    chart_dir = base_dir / "chart_gallery"
    html_dir = base_dir / "html_reports"
    trade_log_dir = base_dir / "trade_logs"
    chart_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)
    trade_log_dir.mkdir(parents=True, exist_ok=True)

    processor = DataProcessor("cache/KRWBTC_1m_2025-06-11_2026-01-11.csv")
    minute_df = processor.load_minute_data()
    params = load_best_params(base_dir)
    daily_df = processor.build_daily_regime(minute_df)

    full_df = merge_daily(minute_df, daily_df)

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
    )
    base_metrics = base_engine.run(full_df)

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
    )
    metrics = engine.run(full_df)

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

    counts, pnl_by_zone = zone_breakdown(trades_df, full_df["daily_zone"])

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

    zoom_paths = []
    for zone in ["S", "N", "W"]:
        zone_trades = trades_df.merge(
            full_df[["daily_zone"]],
            left_on="timestamp",
            right_index=True,
            how="left",
        )
        zone_trades = zone_trades[zone_trades["daily_zone"] == zone].drop(columns=["daily_zone"])
        zoom_paths.extend(
            visualizer.plot_zoomed_trades(
                daily_df,
                full_df,
                zone_trades.to_dict("records"),
                scenario_label=zone,
                pause_periods=pause_periods,
            )
        )

    summary_lines = [
        "더블 볼린저밴드 전략_V1 전체 기간 요약",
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
    html_content = f"""<!doctype html>
<html lang=\"ko\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>DBB V1 전체 기간 요약</title>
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
    <h1>DBB V1 전체 기간 요약</h1>
    <pre>{summary_text}</pre>
    <img src=\"../chart_gallery/{equity_path.name}\" alt=\"전체 기간 자산곡선\" />
    <h2>확대 스냅샷</h2>
    <div>
      {"".join([f'<img src="../chart_gallery/{p.name}" alt="{p.name}" />' for p in zoom_paths])}
    </div>
  </div>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")

    bot = TelegramBot(backtest_mode=False)
    bot.send_summary_report(summary_text)
    bot.send_photo(str(equity_path), caption="🛡️ 방어 로직 강화됨 (Zone W 즉시 청산 + MDD -3%)")
    for path in zoom_paths:
        bot.send_photo(str(path), caption="줌 스냅샷")


if __name__ == "__main__":
    main()
