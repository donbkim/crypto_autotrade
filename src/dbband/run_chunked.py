from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd

from .backtester import BacktestEngine
from .processor import DataProcessor
from .telegram_bot import TelegramBot


@dataclass
class ChunkResult:
    label: str
    start: pd.Timestamp
    end: pd.Timestamp
    metrics: dict


def setup_korean_font() -> None:
    preferred_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]
    from matplotlib import font_manager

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


def build_chunks() -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    return [
        ("2025-06_2025-07", pd.Timestamp("2025-06-11", tz="UTC"), pd.Timestamp("2025-07-31 23:59", tz="UTC")),
        ("2025-08_2025-09", pd.Timestamp("2025-08-01", tz="UTC"), pd.Timestamp("2025-09-30 23:59", tz="UTC")),
        ("2025-10_2025-11", pd.Timestamp("2025-10-01", tz="UTC"), pd.Timestamp("2025-11-30 23:59", tz="UTC")),
        ("2025-12_2026-01", pd.Timestamp("2025-12-01", tz="UTC"), pd.Timestamp("2026-01-11 23:59", tz="UTC")),
    ]


def prepare_chunk(
    minute_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    chunk_df = minute_df.loc[start:end].copy()
    if chunk_df.empty:
        return chunk_df
    daily_indicators = (
        daily_df[["zone", "sma_5", "sma_20"]]
        .rename(
            columns={
                "zone": "daily_zone",
                "sma_5": "daily_sma_5",
                "sma_20": "daily_sma_20",
            }
        )
        .reset_index()
    )
    chunk_df = chunk_df.reset_index()
    chunk_df = pd.merge_asof(chunk_df, daily_indicators, on="timestamp", direction="backward")
    chunk_df = chunk_df.set_index("timestamp")

    bb = DataProcessor._bollinger_bands(chunk_df["close"], window=20, num_std=2)
    chunk_df["bb_lower"] = bb["bb_lower"]
    chunk_df["bb_upper"] = bb["bb_upper"]
    chunk_df["rsi_14"] = DataProcessor._rsi(chunk_df["close"], window=14)
    chunk_df["vol_sma_20"] = chunk_df["volume"].rolling(window=20, min_periods=20).mean()
    return chunk_df


def summarize_overall(trades: pd.DataFrame, equity: pd.DataFrame) -> dict:
    if equity.empty:
        return {
            "total_return_pct": 0.0,
            "mdd_pct": 0.0,
            "win_rate_pct": 0.0,
            "num_trades": 0,
        }
    equity_series = equity["equity"]
    total_return_pct = (equity_series.iloc[-1] / equity_series.iloc[0] - 1.0) * 100.0
    mdd_pct = BacktestEngine._max_drawdown(equity_series) * 100.0
    sell_trades = trades[trades["action"] == "SELL_PARTIAL"]
    num_trades = int(len(sell_trades))
    win_rate_pct = 0.0
    if num_trades > 0:
        win_rate_pct = float((sell_trades["pnl"] > 0).sum() / num_trades * 100.0)
    return {
        "total_return_pct": total_return_pct,
        "mdd_pct": mdd_pct,
        "win_rate_pct": win_rate_pct,
        "num_trades": num_trades,
    }


def run_chunks(
    minute_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    chunks: list[tuple[str, pd.Timestamp, pd.Timestamp]],
    enable_circuit_breaker: bool,
    save_outputs: bool,
    base_dir: Path,
) -> tuple[dict, list[ChunkResult], pd.DataFrame, pd.DataFrame, list[dict]]:
    trade_log_dir = base_dir / "trade_logs"
    all_trades = []
    all_equity = []
    chunk_results: list[ChunkResult] = []
    pause_logs: list[dict] = []
    current_capital = 10_000_000

    for label, start, end in chunks:
        chunk_df = prepare_chunk(minute_df, daily_df, start, end)
        if chunk_df.empty:
            print(f"{label}: 데이터 없음")
            continue
        engine = BacktestEngine(
            TelegramBot(backtest_mode=True),
            initial_capital=current_capital,
            notify_trades=False,
            collect_trades=True,
            collect_equity=True,
            enable_circuit_breaker=enable_circuit_breaker,
        )
        metrics = engine.run(chunk_df)
        current_capital = metrics["end_equity"]

        trades_df = pd.DataFrame(metrics["trade_log"])
        trades_df["chunk"] = label
        equity_df = pd.DataFrame(metrics["equity_curve"]).set_index("timestamp")

        if save_outputs:
            chunk_dir = trade_log_dir / f"chunk_{label}"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            trades_df.to_csv(chunk_dir / "trades.csv", index=False)
            equity_df.to_csv(chunk_dir / "equity_curve.csv")

        all_trades.append(trades_df)
        all_equity.append(equity_df)
        chunk_results.append(ChunkResult(label=label, start=start, end=end, metrics=metrics))
        pause_logs.extend(metrics.get("pause_events", []))

        print(
            f"{label} | 수익 {metrics['total_return_pct']:.2f}% | "
            f"승률 {metrics['win_rate_pct']:.2f}% | 거래 {metrics['num_trades']}건"
        )

    if not all_trades or not all_equity:
        return (
            {
                "total_return_pct": 0.0,
                "mdd_pct": 0.0,
                "win_rate_pct": 0.0,
                "num_trades": 0,
            },
            chunk_results,
            pd.DataFrame(),
            pd.DataFrame(),
            pause_logs,
        )

    combined_trades = pd.concat(all_trades, ignore_index=True)
    combined_equity = pd.concat(all_equity).sort_index()
    if save_outputs:
        combined_trades.to_csv(trade_log_dir / "aggregate_trades.csv", index=False)
        combined_equity.to_csv(trade_log_dir / "aggregate_equity.csv")

    summary = summarize_overall(combined_trades, combined_equity)
    return summary, chunk_results, combined_trades, combined_equity, pause_logs


def main() -> None:
    setup_korean_font()
    base_dir = Path("outputs") / "dbband_V1"
    trade_log_dir = base_dir / "trade_logs"
    chart_dir = base_dir / "chart_gallery"
    html_dir = base_dir / "html_reports"
    trade_log_dir.mkdir(parents=True, exist_ok=True)
    chart_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    processor = DataProcessor("cache/KRWBTC_1m_2025-06-11_2026-01-11.csv")
    minute_df = processor.load_minute_data()
    daily_df = processor.build_daily_regime(minute_df)

    chunks = build_chunks()

    print("🛡️ 서킷 브레이커 적용 완료")
    base_summary, _, _, _, _ = run_chunks(
        minute_df, daily_df, chunks, enable_circuit_breaker=False, save_outputs=False, base_dir=base_dir
    )
    cb_summary, chunk_results, _, combined_equity, pause_logs = run_chunks(
        minute_df, daily_df, chunks, enable_circuit_breaker=True, save_outputs=True, base_dir=base_dir
    )

    print(
        f"적용 전 MDD {base_summary['mdd_pct']:.2f}% -> 적용 후 MDD {cb_summary['mdd_pct']:.2f}%"
    )
    if pause_logs:
        print("거래 중지/재개 로그:")
        for event in pause_logs:
            print(f"- {event['timestamp']} | {event['action']} | {event['reason']}")

    if combined_equity.empty:
        print("집계할 데이터가 없습니다.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_path = chart_dir / f"full_period_equity_{timestamp}.png"
    plt.figure(figsize=(12, 5))
    plt.plot(combined_equity.index, combined_equity["equity"], color="tab:orange")
    plt.title("DBB V1 전체 기간 자산곡선")
    plt.ylabel("KRW")
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    report_lines = [
        "DBB V1 전체 기간(2개월 청크) 백테스트 요약",
        f"총 수익률: {cb_summary['total_return_pct']:.2f}%",
        f"승률: {cb_summary['win_rate_pct']:.2f}%",
        f"MDD: {cb_summary['mdd_pct']:.2f}%",
        f"거래 수: {cb_summary['num_trades']}건",
        "",
        "청크별 요약:",
    ]
    for chunk in chunk_results:
        report_lines.append(
            f"- {chunk.label} | 수익 {chunk.metrics['total_return_pct']:.2f}% | "
            f"승률 {chunk.metrics['win_rate_pct']:.2f}% | 거래 {chunk.metrics['num_trades']}건"
        )
    report_text = "\n".join(report_lines)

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
    pre {{ background: #f7f7f7; padding: 12px; border-radius: 8px; white-space: pre-wrap; }}
    img {{ width: 100%; height: auto; border: 1px solid #ddd; border-radius: 8px; margin-bottom: 12px; }}
  </style>
</head>
<body>
  <div class=\"container\">
    <h1>DBB V1 전체 기간 요약</h1>
    <pre>{report_text}</pre>
    <img src=\"../chart_gallery/{plot_path.name}\" alt=\"전체 기간 자산곡선\" />
  </div>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")

    print(f"차트 저장: {plot_path}")
    print(f"HTML 리포트: {html_path}")


if __name__ == "__main__":
    main()
