from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import os

import pandas as pd

from .backtester import BacktestEngine
from .processor import DataProcessor
from .telegram_bot import TelegramBot
from .visualizer import TradeVisualizer


@dataclass(frozen=True)
class GridParams:
    rsi_period: int
    bb_period: int
    bb_std: float
    vol_sma_period: int
    rsi_s_threshold: float
    rsi_n_threshold: float
    rsi_threshold: float
    volume_multiplier: float
    zone_n_profit_target: float
    zone_w_stop_loss: float

    def to_dict(self) -> dict:
        return {
            "rsi_period": self.rsi_period,
            "bb_period": self.bb_period,
            "bb_std": self.bb_std,
            "vol_sma_period": self.vol_sma_period,
            "rsi_s_threshold": self.rsi_s_threshold,
            "rsi_n_threshold": self.rsi_n_threshold,
            "rsi_threshold": self.rsi_threshold,
            "volume_multiplier": self.volume_multiplier,
            "zone_n_profit_target": self.zone_n_profit_target,
            "zone_w_stop_loss": self.zone_w_stop_loss,
        }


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


def build_daily_regime(
    minute_df: pd.DataFrame, bb_period: int, bb_std: float, *, daily_tz: str = "UTC"
) -> pd.DataFrame:
    df = minute_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    if daily_tz.upper() == "KST":
        df = df.tz_convert("Asia/Seoul")
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    bb = DataProcessor._bollinger_bands(daily["close"], window=bb_period, num_std=bb_std)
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
    if daily_tz.upper() == "KST":
        daily.index = daily.index.tz_convert("UTC")
    return daily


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
    return df


def compute_indicators(
    df: pd.DataFrame,
    *,
    bb_period: int,
    bb_std: float,
    rsi_period: int,
    vol_sma_period: int,
) -> pd.DataFrame:
    bb = DataProcessor._bollinger_bands(df["close"], window=bb_period, num_std=bb_std)
    df["bb_lower"] = bb["bb_lower"]
    df["bb_upper"] = bb["bb_upper"]
    df["bb_mid"] = bb["bb_mid"]
    df["rsi_14"] = DataProcessor._rsi(df["close"], window=rsi_period)
    df["vol_sma_20"] = df["volume"].rolling(window=vol_sma_period, min_periods=vol_sma_period).mean()
    return df


def build_recent_dataset(
    minute_df: pd.DataFrame,
    params: GridParams,
    *,
    lookback_days: int = 60,
    eval_days: int = 30,
    daily_tz: str = "UTC",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    end_ts = minute_df.index.max()
    eval_start = end_ts - pd.Timedelta(days=eval_days)
    lookback_start = end_ts - pd.Timedelta(days=lookback_days)
    lookback_df = minute_df.loc[minute_df.index >= lookback_start].copy()
    daily_df = build_daily_regime(lookback_df, params.bb_period, params.bb_std, daily_tz=daily_tz)
    merged = merge_daily(lookback_df, daily_df)
    merged = compute_indicators(
        merged,
        bb_period=params.bb_period,
        bb_std=params.bb_std,
        rsi_period=params.rsi_period,
        vol_sma_period=params.vol_sma_period,
    )
    merged = merged.loc[merged.index >= eval_start].copy()
    return merged, daily_df


def evaluate_params(
    df: pd.DataFrame,
    params: GridParams,
) -> Dict[str, float]:
    engine = BacktestEngine(
        TelegramBot(backtest_mode=True),
        notify_trades=False,
        notify_risk=False,
        rsi_threshold=params.rsi_threshold,
        rsi_threshold_s=params.rsi_s_threshold,
        rsi_threshold_n=params.rsi_n_threshold,
        volume_multiplier=params.volume_multiplier,
        zone_b_profit_target=params.zone_n_profit_target,
        zone_c_stop_loss=params.zone_w_stop_loss,
        enable_circuit_breaker=True,
        enable_regime_eject=True,
        drawdown_halt_pct=0.03,
        zone_w_trading_enabled=False,
        collect_trades=False,
        collect_equity=False,
    )
    metrics = engine.run(df)
    return {
        "total_return_pct": float(metrics.get("total_return_pct", 0.0)),
        "mdd_pct": float(metrics.get("mdd_pct", 0.0)),
        "win_rate_pct": float(metrics.get("win_rate_pct", 0.0)),
        "num_trades": float(metrics.get("num_trades", 0)),
    }


def build_param_grid() -> List[GridParams]:
    grid = []
    for values in product(
        [14, 18],  # rsi_period
        [20, 26],  # bb_period
        [1.8, 2.0],  # bb_std
        [20, 30],  # vol_sma_period
        [40, 45],  # rsi_s_threshold
        [20, 24],  # rsi_n_threshold
        [26],  # rsi_threshold (fallback)
        [2.5, 3.0],  # volume_multiplier
        [0.012, 0.015, 0.018],  # zone_n_profit_target
        [-0.006, -0.008, -0.010],  # zone_w_stop_loss
    ):
        grid.append(GridParams(*values))
    return grid


def summarize_top(df: pd.DataFrame, top_n: int = 5) -> str:
    lines = ["상위 파라미터 Top 5:"]
    for idx, row in df.head(top_n).iterrows():
        lines.append(
            f"{idx+1}) 수익 {row['total_return_pct']:.2f}% | "
            f"RSI({int(row['rsi_period'])}) S<{row['rsi_s_threshold']:.0f} / N<{row['rsi_n_threshold']:.0f} | "
            f"BB {int(row['bb_period'])}/{row['bb_std']:.1f} | "
            f"Vol×{row['volume_multiplier']:.1f} | TP {row['zone_n_profit_target']*100:.1f}% | "
            f"SL {row['zone_w_stop_loss']*100:.1f}%"
        )
    return "\n".join(lines)


def run_for_symbol(symbol: str, csv_path: str, output_root: Path) -> dict:
    setup_korean_font()
    processor = DataProcessor(csv_path=csv_path, symbol=symbol)
    minute_df = processor.load_minute_data()
    end_ts = minute_df.index.max()
    daily_tz = os.environ.get("DAILY_TZ", "UTC")
    print(f"✅ {symbol} 최근 30일 파라미터 확장 백테스트 시작 ({end_ts})")
    print(f"일봉 기준: {daily_tz.upper()}")

    params_grid = build_param_grid()
    results = []
    for params in params_grid:
        df, daily_df = build_recent_dataset(minute_df, params, daily_tz=daily_tz)
        metrics = evaluate_params(df, params)
        results.append({**params.to_dict(), **metrics})

    results_df = pd.DataFrame(results).sort_values(
        ["total_return_pct", "mdd_pct"], ascending=[False, False]
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = output_root / symbol / timestamp
    chart_dir = base_dir / "chart_gallery"
    html_dir = base_dir / "html_reports"
    chart_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(base_dir / "grid_results.csv", index=False)
    best = results_df.iloc[0]
    best_params = GridParams(
        int(best["rsi_period"]),
        int(best["bb_period"]),
        float(best["bb_std"]),
        int(best["vol_sma_period"]),
        float(best["rsi_s_threshold"]),
        float(best["rsi_n_threshold"]),
        float(best["rsi_threshold"]),
        float(best["volume_multiplier"]),
        float(best["zone_n_profit_target"]),
        float(best["zone_w_stop_loss"]),
    )

    best_df, best_daily = build_recent_dataset(minute_df, best_params, daily_tz=daily_tz)
    engine = BacktestEngine(
        TelegramBot(backtest_mode=True),
        notify_trades=False,
        notify_risk=False,
        rsi_threshold=best_params.rsi_threshold,
        rsi_threshold_s=best_params.rsi_s_threshold,
        rsi_threshold_n=best_params.rsi_n_threshold,
        volume_multiplier=best_params.volume_multiplier,
        zone_b_profit_target=best_params.zone_n_profit_target,
        zone_c_stop_loss=best_params.zone_w_stop_loss,
        enable_circuit_breaker=True,
        enable_regime_eject=True,
        drawdown_halt_pct=0.03,
        zone_w_trading_enabled=False,
    )
    metrics = engine.run(best_df)

    trades_df = pd.DataFrame(metrics["trade_log"])
    equity_df = pd.DataFrame(metrics["equity_curve"]).set_index("timestamp")

    visualizer = TradeVisualizer(output_dir=str(chart_dir))
    equity_path = visualizer.plot_full_period(
        equity_df,
        metrics.get("pause_periods", []),
        f"daily30_equity_{timestamp}.png",
        f"{symbol} 최근 30일 자산곡선",
    )
    overview_path = visualizer.plot_dual_timeframe(
        best_df,
        best_daily,
        trades_df.to_dict("records"),
        metrics.get("pause_periods", []),
        f"daily30_overview_{timestamp}.png",
        f"{symbol} 최근 30일 듀얼 타임프레임",
    )
    zone_equity_paths = visualizer.plot_zone_equities(trades_df.to_dict("records"), best_daily)
    zoom_paths = visualizer.plot_zoomed_trades(
        best_daily,
        best_df,
        trades_df.to_dict("records"),
        scenario_label=None,
        pause_periods=metrics.get("pause_periods", []),
        select_best_worst=True,
    )

    summary_lines = [
        f"{symbol} 최근 30일 확장 그리드 결과 요약",
        (
            f"BEST | RSI({best_params.rsi_period}) "
            f"S<{best_params.rsi_s_threshold:.0f} / N<{best_params.rsi_n_threshold:.0f} | "
            f"BB {best_params.bb_period}/{best_params.bb_std:.1f} | "
            f"Vol×{best_params.volume_multiplier:.1f} | "
            f"TP {best_params.zone_n_profit_target*100:.1f}% | "
            f"SL {best_params.zone_w_stop_loss*100:.1f}%"
        ),
        f"총 수익률: {metrics['total_return_pct']:.2f}%",
        f"승률: {metrics['win_rate_pct']:.2f}%",
        f"MDD: {metrics['mdd_pct']:.2f}%",
        f"거래 수: {metrics['num_trades']}건",
        "",
        summarize_top(results_df, top_n=5),
    ]
    summary_text = "\n".join(summary_lines)

    html_path = html_dir / f"daily30_summary_{timestamp}.html"
    zone_equity_html = "\n".join(
        f'    <img src="../chart_gallery/{path.name}" alt="{path.name}" />'
        for path in zone_equity_paths.values()
    )
    snapshot_html = "\n".join(
        f'    <img src="../chart_gallery/{path.name}" alt="{path.name}" />'
        for path in zoom_paths
    )
    html_content = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{symbol} 최근 30일 확장 그리드 요약</title>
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
  <div class="container">
    <h1>{symbol} 최근 30일 확장 그리드 요약</h1>
    <pre>{summary_text}</pre>
    <img src="../chart_gallery/{overview_path.name}" alt="최근 30일 듀얼 타임프레임" />
    <img src="../chart_gallery/{equity_path.name}" alt="최근 30일 자산곡선" />
    <h2>Zone별 누적 수익</h2>
{zone_equity_html}
    <h2>Best/Worst 스냅샷 (Zone S/N/W 각 2장)</h2>
{snapshot_html}
  </div>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")

    (base_dir / "summary.txt").write_text(summary_text, encoding="utf-8")

    bot = TelegramBot(backtest_mode=False)
    bot.send_summary_report(summary_text)
    bot.send_photo(str(overview_path), caption=f"{symbol} 최근 30일 듀얼 타임프레임")
    bot.send_photo(str(equity_path), caption=f"{symbol} 최근 30일 자산곡선")
    for path in zone_equity_paths.values():
        bot.send_photo(str(path), caption=f"{symbol} Zone 누적 수익")
    for path in zoom_paths:
        bot.send_photo(str(path), caption=f"{symbol} Best/Worst 스냅샷")

    print(f"✅ {symbol} 결과 저장 완료: {base_dir}")
    return {
        "symbol": symbol,
        "base_dir": str(base_dir),
        "summary": summary_text,
    }


def main() -> None:
    output_root = Path("outputs") / "dbband_V1" / "daily_opt"
    targets = {
        "BTC": "cache/KRWBTC_1m_2025-06-11_2026-01-11.csv",
        "ETH": "cache/KRWETH_1m_2025-06-11_2026-01-11.csv",
        "XRP": "cache/KRWXRP_1m_2025-06-11_2026-01-11.csv",
    }
    target_env = os.environ.get("TARGET_SYMBOLS")
    if target_env:
        keep = {sym.strip().upper() for sym in target_env.split(",") if sym.strip()}
        targets = {sym: path for sym, path in targets.items() if sym in keep}
    summaries: List[dict] = []
    for symbol, csv_path in targets.items():
        summaries.append(run_for_symbol(symbol, csv_path, output_root))
    summary_blocks = []
    for item in summaries:
        summary_blocks.append(f"[{item['symbol']}]")
        summary_blocks.append(item["summary"])
        summary_blocks.append("")
    combined = "\n".join(summary_blocks).strip() + "\n"
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "summary_latest.txt").write_text(combined, encoding="utf-8")
    print(combined)


if __name__ == "__main__":
    main()
