from __future__ import annotations

from datetime import datetime
import argparse
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd

from .backtester import BacktestEngine
from .optimizer import GridSearchOptimizer
from .processor import DataProcessor
from .telegram_bot import TelegramBot
from .visualizer import TradeVisualizer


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


def run_symbol(symbol: str) -> dict:
    processor = DataProcessor(symbol=symbol)
    optimizer = GridSearchOptimizer(symbol=symbol)
    results = optimizer.run()

    base_dir = Path("outputs") / "dbband_V1" / symbol
    optimization_dir = base_dir / "optimization"
    chart_dir = base_dir / "chart_gallery"
    html_dir = base_dir / "html_reports"
    optimization_dir.mkdir(parents=True, exist_ok=True)
    chart_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"opt_phase2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = optimization_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df = optimizer.to_dataframe(results)
    results_path = output_dir / "optimization_results.csv"
    results_df.to_csv(results_path, index=False)

    best = results[0]
    best_path = output_dir / "best_params.json"
    best_path.write_text(
        json.dumps(
            {
                "symbol": symbol,
                "rsi_threshold": best.rsi_threshold,
                "volume_multiplier": best.volume_multiplier,
                "zone_n_profit_target": best.zone_b_profit_target,
                "zone_w_stop_loss": best.zone_c_stop_loss,
                "score": best.score,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    scenarios = processor.build_scenarios()
    daily_df = processor.build_daily_regime(processor.load_minute_data())
    visualizer = TradeVisualizer(output_dir=str(chart_dir))

    metrics_by_zone: dict[str, dict] = {}
    chart_paths: list[Path] = []
    zoom_paths: list[Path] = []

    for zone, scenario in scenarios.items():
        engine = BacktestEngine(
            TelegramBot(backtest_mode=True),
            notify_trades=False,
            notify_risk=False,
            rsi_threshold=best.rsi_threshold,
            volume_multiplier=best.volume_multiplier,
            zone_b_profit_target=best.zone_b_profit_target,
            zone_c_stop_loss=best.zone_c_stop_loss,
            collect_trades=True,
            collect_equity=True,
        )
        metrics = engine.run(scenario.df)
        metrics_by_zone[zone] = metrics
        title = f"{symbol} Zone {zone} | 수익 {metrics['total_return_pct']:.2f}%"
        chart_path = visualizer.plot_dual_timeframe(
            scenario.df,
            daily_df,
            metrics["trade_log"],
            metrics.get("pause_periods", []),
            f"{symbol.lower()}_zone_{zone}.png",
            title,
        )
        chart_paths.append(chart_path)
        zoom_paths.extend(
            visualizer.plot_zoomed_trades(
                daily_df,
                scenario.df,
                metrics["trade_log"],
                scenario_label=f"{symbol}_{zone}",
                pause_periods=metrics.get("pause_periods", []),
            )
        )

    summary_lines = [
        f"[{symbol}] 더블 볼린저밴드 전략_V1 최적화 결과 요약",
        f"최적 파라미터 | RSI {best.rsi_threshold}, Vol {best.volume_multiplier}, "
        f"ZoneN {best.zone_b_profit_target*100:.1f}%, ZoneW {best.zone_c_stop_loss*100:.1f}%",
        f"평균수익 {best.avg_return:.2f}%, 평균승률 {best.avg_win_rate:.2f}%, 평균MDD {best.avg_mdd:.2f}%",
        f"거래수 {best.total_trades} (S:{best.trades_by_zone.get('S', 0)}, "
        f"N:{best.trades_by_zone.get('N', 0)}, W:{best.trades_by_zone.get('W', 0)})",
    ]
    summary_text = "\n".join(summary_lines)

    html_path = html_dir / f"optimization_summary_{run_name}.html"
    gallery_html = "\n".join(
        f'      <img src="../chart_gallery/{path.name}" alt="{path.name}" />' for path in chart_paths
    )
    zoom_html = "\n".join(
        f'      <img src="../chart_gallery/{path.name}" alt="{path.name}" />' for path in zoom_paths
    )
    html_content = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DBB V1 {symbol} 최적화 요약</title>
  <style>
    body {{ font-family: 'Noto Sans CJK KR', sans-serif; margin: 24px; color: #111; }}
    .container {{ max-width: 980px; margin: 0 auto; }}
    h1 {{ margin-bottom: 8px; }}
    pre {{ background: #f7f7f7; padding: 12px; border-radius: 8px; }}
    img {{ width: 100%; border-radius: 8px; margin: 12px 0; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>{symbol} 최적화 요약</h1>
    <pre>{summary_text}</pre>
    <h2>시나리오 차트</h2>
{gallery_html}
    <h2>확대 스냅샷</h2>
{zoom_html}
  </div>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")

    TelegramBot(backtest_mode=True).send_message(summary_text)

    return {
        "symbol": symbol,
        "best": best,
        "results_path": results_path,
        "html_path": html_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DBB V1 멀티자산 최적화")
    parser.add_argument(
        "--symbols",
        default="BTC,ETH,XRP",
        help="실행할 심볼 목록 (예: BTC,ETH)",
    )
    return parser.parse_args()


def main() -> None:
    setup_korean_font()
    args = parse_args()
    symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
    summaries = []
    for symbol in symbols:
        print(f"\n▶ {symbol} 최적화 시작")
        summaries.append(run_symbol(symbol))

    print("\n📊 자산별 최적화 결과 비교")
    for item in summaries:
        best = item["best"]
        print(
            f"{item['symbol']} | RSI {best.rsi_threshold} | Vol {best.volume_multiplier} | "
            f"수익 {best.avg_return:.2f}% | MDD {best.avg_mdd:.2f}% | "
            f"S {best.metrics_by_zone['S']['total_return_pct']:.2f}% / "
            f"N {best.metrics_by_zone['N']['total_return_pct']:.2f}% / "
            f"W {best.metrics_by_zone['W']['total_return_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
