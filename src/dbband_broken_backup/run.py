from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .backtester import BacktestEngine
from .processor import DataProcessor
from .telegram_bot import TelegramBot


def setup_korean_font() -> None:
    # 시스템에 설치된 CJK 폰트를 우선 적용한다.
    preferred_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]
    from matplotlib import font_manager

    for path in preferred_paths:
        if Path(path).exists():
            # 폰트를 등록하고 지정한다.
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


def main() -> None:
    setup_korean_font()

    processor = DataProcessor("cache/KRWBTC_1m_2025-06-11_2026-01-11.csv")
    scenarios = processor.build_scenarios()
    print("선택된 시나리오 구간(UTC):")
    for zone, scenario in scenarios.items():
        print(f"Zone {zone}: {scenario.start.date()} ~ {scenario.end.date()}")

    results = {}
    equity_curves = {}
    output_dir = Path("outputs") / "dbband_V1"
    output_dir.mkdir(parents=True, exist_ok=True)
    bot = TelegramBot(backtest_mode=False)
    for zone, scenario in scenarios.items():
        engine = BacktestEngine(bot, notify_trades=False)
        metrics = engine.run(scenario.df)
        results[zone] = metrics
        equity_curve_df = pd.DataFrame(metrics["equity_curve"]).set_index("timestamp")
        equity_curves[zone] = equity_curve_df

        zone_dir = output_dir / f"zone_{zone}"
        zone_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(metrics["trade_log"]).to_csv(zone_dir / "trades.csv", index=False)
        equity_curve_df.to_csv(zone_dir / "equity_curve.csv")
        summary_df = pd.DataFrame(
            [
                {
                    "start_equity": metrics["start_equity"],
                    "end_equity": metrics["end_equity"],
                    "total_return": metrics["total_return_pct"],
                    "CAGR": metrics["cagr_pct"],
                    "Sharpe": metrics["sharpe"],
                    "MaxDD": metrics["mdd_pct"],
                    "num_trades": metrics["num_trades"],
                    "win_rate": metrics["win_rate_pct"],
                    "profit_factor": metrics["profit_factor"],
                    "avg_trade": metrics["avg_trade"],
                    "score": metrics["score"],
                }
            ]
        )
        summary_df.to_csv(zone_dir / "summary.csv", index=False)

        label = {"S": "강세장", "N": "일반", "W": "약세장"}[zone]
        print(
            f"🟦 시나리오 {zone} ({label}) 결과: "
            f"수익 {metrics['total_return_krw']:,.0f} KRW "
            f"({metrics['total_return_pct']:.2f}%), "
            f"승률 {metrics['win_rate_pct']:.2f}%, "
            f"MDD {metrics['mdd_pct']:.2f}%, "
            f"거래 {metrics['num_trades']}건"
        )

    output_path = output_dir / "dbband_v1_scenarios.png"
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    for idx, zone in enumerate(["S", "N", "W"]):
        curve = equity_curves[zone]
        axes[idx].plot(curve.index, curve["equity"], label="자산곡선", color="tab:orange")
        axes[idx].set_title(f"Zone {zone} 자산곡선")
        axes[idx].set_ylabel("KRW")
        axes[idx].grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print(f"결과 그래프 저장 경로: {output_path}")
    print(f"결과 폴더: {output_dir}")

    summary_lines = []
    for zone in ["S", "N", "W"]:
        label = {"S": "강세장", "N": "일반", "W": "약세장"}[zone]
        metrics = results[zone]
        summary_lines.append(
            f"Zone {zone}({label}) | Total Return {metrics['total_return_pct']:.2f}%, "
            f"MDD {metrics['mdd_pct']:.2f}%, Win Rate {metrics['win_rate_pct']:.2f}%"
        )
    summary_msg = "DBB V1 시나리오 요약\n" + "\n".join(summary_lines)
    bot.send_photo(str(output_path), caption=summary_msg)

    html_path = output_dir / "telegram_summary.html"
    html_content = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DBB V1 텔레그램 요약</title>
  <style>
    body {{ font-family: 'Noto Sans CJK KR', sans-serif; margin: 24px; color: #111; }}
    .container {{ max-width: 980px; margin: 0 auto; }}
    h1 {{ font-size: 20px; margin-bottom: 12px; }}
    pre {{ background: #f7f7f7; padding: 12px; border-radius: 8px; white-space: pre-wrap; }}
    img {{ width: 100%; height: auto; border: 1px solid #ddd; border-radius: 8px; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>DBB V1 텔레그램 요약</h1>
    <pre>{summary_msg}</pre>
    <img src="{output_path.name}" alt="시나리오별 자산곡선 그래프" />
  </div>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")


if __name__ == "__main__":
    main()
