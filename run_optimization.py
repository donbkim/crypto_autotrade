from __future__ import annotations

from pathlib import Path
from datetime import datetime
import json
import shutil

import matplotlib.pyplot as plt
import pandas as pd

from src.dbband.optimizer import GridSearchOptimizer
from src.dbband.telegram_bot import TelegramBot
from src.dbband.backtester import BacktestEngine
from src.dbband.processor import DataProcessor
from src.dbband.visualizer import TradeVisualizer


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


def main() -> None:
    setup_korean_font()
    target_symbol = "BTC"
    data_path = "cache/KRWBTC_1m_2025-06-11_2026-01-11.csv"
    print("✅ 타임머신 복구 완료 (Target: 20260116_211315)")
    print(f"📂 데이터 경로: {data_path}")
    base_dir = Path("outputs") / "dbband_V1" / target_symbol
    chart_gallery_dir = base_dir / "chart_gallery"
    optimization_dir = base_dir / "optimization"
    html_dir = base_dir / "html_reports"
    chart_gallery_dir.mkdir(parents=True, exist_ok=True)
    optimization_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    optimizer = GridSearchOptimizer(data_path)
    results = optimizer.run()

    run_name = f"opt_phase2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = optimization_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df = optimizer.to_dataframe(results)
    output_path = output_dir / "results.csv"
    results_df.to_csv(output_path, index=False)

    print("🏆 2차 최적화 결과 (통계적 검증 완료)")
    optimizer.print_top(results, top_n=5)
    print(f"\n최적화 결과 저장: {output_path}")

    code_dir = output_dir / "source_snapshot"
    code_dir.mkdir(parents=True, exist_ok=True)
    src_dir = Path("src")
    shutil.copytree(src_dir, code_dir / "src", dirs_exist_ok=True)
    shutil.copy2(Path(__file__), code_dir / "run_optimization.py")

    zone_w_positive = [
        res
        for res in results
        if res.metrics_by_zone.get("W", {}).get("total_return_pct", 0.0) >= 0
        and res.total_trades >= 10
    ]
    if zone_w_positive:
        best_result = zone_w_positive[0]
    else:
        best_result = max(
            results,
            key=lambda res: res.metrics_by_zone.get("W", {}).get("total_return_pct", -1e9),
        )

    best_params_path = output_dir / "best_params.json"
    best_params_path.write_text(
        json.dumps(
            {
                "rsi_threshold": best_result.rsi_threshold,
                "volume_multiplier": best_result.volume_multiplier,
                "zone_n_profit_target": best_result.zone_b_profit_target,
                "zone_w_stop_loss": best_result.zone_c_stop_loss,
                "score": best_result.score,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    processor = DataProcessor(data_path)
    scenarios = processor.build_scenarios()
    minute_df = processor.load_minute_data()
    daily_df = processor.build_daily_regime(minute_df)
    zone_counts = daily_df["zone"].value_counts().reindex(["S", "N", "W"], fill_value=0)
    zone_total = int(zone_counts.sum())
    if zone_total > 0:
        zone_dist = (zone_counts / zone_total * 100.0).round(1)
        zone_msg = f"S:{zone_dist['S']}% N:{zone_dist['N']}% W:{zone_dist['W']}%"
    else:
        zone_msg = "S:0% N:0% W:0%"
    print(f"📊 BTC Zone 분포: {zone_msg}")
    if zone_total > 0 and zone_counts.get("W", 0) == zone_total:
        raise RuntimeError("Zone W가 100%로 확인되었습니다. 데이터/지표 계산을 점검해야 합니다.")

    default_params = {
        "name": "기본",
        "rsi_threshold": 28,
        "volume_multiplier": 1.8,
        "zone_b_profit_target": 0.015,
        "zone_c_stop_loss": -0.025,
    }
    phase1_params = {
        "name": "Phase1",
        "rsi_threshold": 25,
        "volume_multiplier": 2.5,
        "zone_b_profit_target": 0.01,
        "zone_c_stop_loss": -0.02,
    }
    phase2_params = {
        "name": "Phase2",
        "rsi_threshold": best_result.rsi_threshold,
        "volume_multiplier": best_result.volume_multiplier,
        "zone_b_profit_target": best_result.zone_b_profit_target,
        "zone_c_stop_loss": best_result.zone_c_stop_loss,
    }

    def run_scenarios(params: dict) -> dict:
        metrics_by_zone = {}
        curves_by_zone = {}
        trades_by_zone = {}
        for zone, scenario in scenarios.items():
            engine = BacktestEngine(
                TelegramBot(backtest_mode=True),
                notify_trades=False,
                rsi_threshold=params["rsi_threshold"],
                volume_multiplier=params["volume_multiplier"],
                zone_b_profit_target=params["zone_b_profit_target"],
                zone_c_stop_loss=params["zone_c_stop_loss"],
                collect_trades=True,
                collect_equity=True,
            )
            metrics = engine.run(scenario.df)
            metrics_by_zone[zone] = metrics
            curves_by_zone[zone] = pd.DataFrame(metrics["equity_curve"]).set_index("timestamp")
            trades_by_zone[zone] = metrics["trade_log"]
        return {"metrics": metrics_by_zone, "curves": curves_by_zone, "trades": trades_by_zone}

    baseline = run_scenarios(default_params)
    phase1 = run_scenarios(phase1_params)
    phase2 = run_scenarios(phase2_params)

    print("\nZone W 성능 분석")
    zone_w_best = max(
        results,
        key=lambda res: res.metrics_by_zone.get("W", {}).get("total_return_pct", -1e9),
    )
    print(
        f"Zone W(약세장)에서는 RSI {zone_w_best.rsi_threshold} / "
        f"손절 {zone_w_best.zone_c_stop_loss*100:.1f}% 설정이 가장 방어력이 좋았습니다."
    )

    rsi_group = {}
    for res in results:
        rsi_group.setdefault(res.rsi_threshold, []).append(res.metrics_by_zone["W"]["total_return_pct"])
    rsi_avg = {rsi: sum(vals) / len(vals) for rsi, vals in rsi_group.items()}
    best_rsi = max(rsi_avg.items(), key=lambda item: item[1])[0]
    print(f"Zone W에서 가장 성과가 좋았던 RSI는 {best_rsi}입니다.")

    phase1_candidate = next(
        (
            res
            for res in results
            if res.rsi_threshold == 25
            and res.volume_multiplier == 2.5
            and res.zone_b_profit_target == 0.01
            and res.zone_c_stop_loss == -0.02
        ),
        None,
    )
    if phase1_candidate and phase1_candidate.total_trades < 10:
        print(
            f"경고: 이전 최적(RSI 25/Vol 2.5)은 거래 횟수가 {phase1_candidate.total_trades}회로 "
            "표본이 부족합니다."
        )

    def avg_metrics(metrics_by_zone: dict) -> dict:
        returns = []
        mdds = []
        for zone in ["S", "N", "W"]:
            returns.append(metrics_by_zone[zone]["total_return_pct"])
            mdds.append(abs(metrics_by_zone[zone]["mdd_pct"]))
        return {"avg_return": float(sum(returns) / len(returns)), "avg_mdd": float(sum(mdds) / len(mdds))}

    def monthly_analysis(curve_df: pd.DataFrame, label: str) -> dict:
        if curve_df.empty:
            return {"monthly": pd.Series(dtype="float64"), "avg": 0.0, "total": 0.0, "best": None, "worst": None}
        series = curve_df["equity"].copy()
        if series.index.tz is None:
            series.index = series.index.tz_localize("UTC")
        series = series.tz_convert("Asia/Seoul")
        monthly_first = series.resample("ME").first()
        monthly_last = series.resample("ME").last()
        monthly = (monthly_last / monthly_first - 1.0).dropna()
        total_return = (series.iloc[-1] / series.iloc[0] - 1.0) * 100.0 if len(series) > 1 else 0.0
        avg_return = float(monthly.mean() * 100.0) if not monthly.empty else 0.0
        print(f"\n📅 월별 성과 분석 ({label})")
        for idx, value in monthly.items():
            sign = "+" if value >= 0 else "-"
            print(f"- {idx.strftime('%Y-%m')}: {sign}{abs(value) * 100:.2f}%")
        best_month = None
        worst_month = None
        if not monthly.empty:
            best_month = monthly.idxmax()
            worst_month = monthly.idxmin()
            print(f"👉 월평균 수익률: {avg_return:+.2f}% (총 누적: {total_return:+.2f}%)")
            print(f"✅ 최고 월: {best_month.strftime('%Y-%m')} ({monthly[best_month]*100:.2f}%)")
            print(f"⚠️ 최저 월: {worst_month.strftime('%Y-%m')} ({monthly[worst_month]*100:.2f}%)")
        return {
            "monthly": monthly,
            "avg": avg_return,
            "total": total_return,
            "best": best_month,
            "worst": worst_month,
        }

    baseline_avg = avg_metrics(baseline["metrics"])
    phase1_avg = avg_metrics(phase1["metrics"])
    phase2_avg = avg_metrics(phase2["metrics"])

    print("\n기본 설정 vs 1차 최적화 vs 2차 정밀 최적화 비교")
    print(f"기본 설정 | 평균수익 {baseline_avg['avg_return']:.2f}%, 평균MDD {baseline_avg['avg_mdd']:.2f}%")
    print(f"1차 최적화 | 평균수익 {phase1_avg['avg_return']:.2f}%, 평균MDD {phase1_avg['avg_mdd']:.2f}%")
    print(f"2차 정밀 최적화 | 평균수익 {phase2_avg['avg_return']:.2f}%, 평균MDD {phase2_avg['avg_mdd']:.2f}%")

    monthly_results = {}
    for zone in ["S", "N", "W"]:
        monthly_results[zone] = monthly_analysis(phase2["curves"][zone], f"Zone {zone}")

    print("\n존별 요약 (Phase2)")
    for zone in ["S", "N", "W"]:
        metrics = phase2["metrics"][zone]
        print(
            f"Zone {zone} | 수익 {metrics['total_return_pct']:.2f}% | "
            f"승률 {metrics['win_rate_pct']:.2f}% | 거래 {metrics['num_trades']}건"
        )

    print("\n📊 차트 생성 완료:")
    visualizer = TradeVisualizer(output_dir=str(chart_gallery_dir))
    chart_paths = []
    zoom_items = []
    for zone in ["S", "N", "W"]:
        visualizer.analyze_bandwidth(scenarios[zone].df)
        title = f"Zone {zone} | Phase2 수익 {phase2['metrics'][zone]['total_return_pct']:.2f}%"
        chart_path = visualizer.plot_dual_timeframe(
            scenarios[zone].df,
            daily_df,
            phase2["trades"][zone],
            None,
            f"phase2_zone_{zone}.png",
            title,
        )
        chart_paths.append(chart_path)
        print(f"- {chart_path}")
        zoom_paths = visualizer.plot_zoomed_trades(
            daily_df,
            scenarios[zone].df,
            phase2["trades"][zone],
            scenario_label=zone,
        )
        for idx, zoom_path in enumerate(zoom_paths, start=1):
            zoom_items.append((zoom_path, f"Zone {zone} 확대 {idx}"))
            print(f"- {zoom_path}")

    print(f"\n📸 확대 스냅샷 생성 완료 (총 {len(zoom_items)}장):")
    for path, _ in zoom_items:
        print(f"- {path}")

    plot_path = output_dir / "comparison_plot.png"
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    for idx, zone in enumerate(["S", "N", "W"]):
        axes[idx].plot(
            baseline["curves"][zone].index,
            baseline["curves"][zone]["equity"],
            label="기본",
            color="tab:gray",
        )
        axes[idx].plot(
            phase1["curves"][zone].index,
            phase1["curves"][zone]["equity"],
            label="Phase1",
            color="tab:blue",
        )
        axes[idx].plot(
            phase2["curves"][zone].index,
            phase2["curves"][zone]["equity"],
            label="Phase2",
            color="tab:orange",
        )
        axes[idx].set_title(f"Zone {zone} 비교")
        axes[idx].set_ylabel("KRW")
        axes[idx].grid(True, alpha=0.2)
        axes[idx].legend()
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    gallery_plot_path = chart_gallery_dir / f"comparison_plot_{run_name}.png"
    shutil.copy2(plot_path, gallery_plot_path)

    zone_monthly_avg_values = [monthly_results[z]["avg"] for z in monthly_results]
    zone_monthly_avg = sum(zone_monthly_avg_values) / len(zone_monthly_avg_values) if zone_monthly_avg_values else 0.0

    summary_lines = [
        "더블 볼린저밴드 전략_V1 최적화 결과 요약",
        f"최적 파라미터 | RSI {best_result.rsi_threshold}, Vol {best_result.volume_multiplier}, "
        f"ZoneN {best_result.zone_b_profit_target*100:.1f}%, ZoneW {best_result.zone_c_stop_loss*100:.1f}%",
        f"평균수익 {best_result.avg_return:.2f}%, 평균승률 {best_result.avg_win_rate:.2f}%, 평균MDD {best_result.avg_mdd:.2f}%",
        f"거래수 {best_result.total_trades} (S:{best_result.trades_by_zone.get('S', 0)}, "
        f"N:{best_result.trades_by_zone.get('N', 0)}, W:{best_result.trades_by_zone.get('W', 0)})",
        f"기본 vs Phase2 | 수익 {baseline_avg['avg_return']:.2f}% -> {phase2_avg['avg_return']:.2f}%, "
        f"MDD {baseline_avg['avg_mdd']:.2f}% -> {phase2_avg['avg_mdd']:.2f}%",
        f"월평균 수익률(Zone 평균): {zone_monthly_avg:+.2f}%",
        "",
        "존별 요약:",
        f"Zone S | 수익 {phase2['metrics']['S']['total_return_pct']:.2f}% | "
        f"승률 {phase2['metrics']['S']['win_rate_pct']:.2f}% | 거래 {phase2['metrics']['S']['num_trades']}건",
        f"Zone N | 수익 {phase2['metrics']['N']['total_return_pct']:.2f}% | "
        f"승률 {phase2['metrics']['N']['win_rate_pct']:.2f}% | 거래 {phase2['metrics']['N']['num_trades']}건",
        f"Zone W | 수익 {phase2['metrics']['W']['total_return_pct']:.2f}% | "
        f"승률 {phase2['metrics']['W']['win_rate_pct']:.2f}% | 거래 {phase2['metrics']['W']['num_trades']}건",
        "",
        "월별 성과 요약:",
    ]

    for zone in ["S", "N", "W"]:
        monthly_series = monthly_results[zone]["monthly"]
        summary_lines.append(f"[Zone {zone} 월별 성과]")
        if monthly_series.empty:
            summary_lines.append("데이터 없음")
            continue
        for idx, value in monthly_series.items():
            sign = "+" if value >= 0 else "-"
            summary_lines.append(f"{idx.strftime('%Y-%m')}: {sign}{abs(value)*100:.2f}%")
        best_month = monthly_results[zone]["best"]
        worst_month = monthly_results[zone]["worst"]
        if best_month is not None and worst_month is not None:
            summary_lines.append(
                f"최고 월: {best_month.strftime('%Y-%m')} ({monthly_series[best_month]*100:.2f}%)"
            )
            summary_lines.append(
                f"최저 월: {worst_month.strftime('%Y-%m')} ({monthly_series[worst_month]*100:.2f}%)"
            )

    summary_text = "\n".join(summary_lines)

    bot = TelegramBot(backtest_mode=False)
    print("\n📱 텔레그램 메시지 미리보기:")
    print(summary_text)
    bot.send_summary_report(summary_text)

    image_items = [(str(plot_path), "종합 수익 곡선")]
    for zone, path in zip(["S", "N", "W"], chart_paths):
        image_items.append((str(path), f"Zone {zone} 매매 타점"))
    image_items.extend([(str(path), title) for path, title in zoom_items])
    bot.send_chart_gallery(image_items)

    html_path = html_dir / f"optimization_summary_{run_name}.html"
    gallery_html = "\n".join(
        f'      <img src="../chart_gallery/{path.name}" alt="{path.name}" />' for path in chart_paths
    )
    zoom_html = "\n".join(
        f'      <img src="../chart_gallery/{path.name}" alt="{path.name}" />' for path, _ in zoom_items
    )
    html_content = f"""<!doctype html>
<html lang=\"ko\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>DBB V1 최적화 요약</title>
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
    <h1>DBB V1 최적화 요약</h1>
    <pre>{summary_text}</pre>
    <img src=\"../chart_gallery/{gallery_plot_path.name}\" alt=\"최적화 비교 그래프\" />
    <h2>시나리오별 거래 차트</h2>
    <div>
{gallery_html}
    </div>
    <h2>확대 스냅샷</h2>
    <div>
{zoom_html}
    </div>
  </div>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")


if __name__ == "__main__":
    main()
