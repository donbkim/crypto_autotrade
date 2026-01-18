from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Deque
from collections import deque

import matplotlib.pyplot as plt
import pandas as pd


class TradeVisualizer:
    def __init__(self, output_dir: str = "outputs/dbband_V1/chart_gallery") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_full_period(
        self,
        equity_df: pd.DataFrame,
        pause_periods: List[tuple[pd.Timestamp, pd.Timestamp]] | None,
        filename: str,
        title: str,
    ) -> Path:
        plot_path = self.output_dir / filename
        if equity_df.empty:
            return plot_path

        plt.figure(figsize=(12, 5))
        if pause_periods:
            for start, end in pause_periods:
                plt.axvspan(start, end, color="#ffcccc", alpha=0.3)
        plt.plot(equity_df.index, equity_df["equity"], color="tab:blue", label="자산곡선")
        plt.title(title)
        plt.grid(True, alpha=0.2)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        return plot_path

    @staticmethod
    def analyze_bandwidth(df: pd.DataFrame) -> float:
        if "bb_mid" in df.columns:
            mid = df["bb_mid"]
        elif "bb_upper" in df.columns and "bb_lower" in df.columns:
            mid = (df["bb_upper"] + df["bb_lower"]) / 2.0
        else:
            mid = df["close"].rolling(window=20, min_periods=20).mean()
        upper = df["bb_upper"] if "bb_upper" in df.columns else mid + (df["close"].rolling(20).std() * 2)
        lower = df["bb_lower"] if "bb_lower" in df.columns else mid - (df["close"].rolling(20).std() * 2)
        bandwidth = (upper - lower) / mid * 100.0
        avg_bandwidth = float(bandwidth.dropna().mean()) if not bandwidth.empty else 0.0
        print(f"📉 밴드폭 분석: 1분봉 평균 밴드폭은 약 {avg_bandwidth:.2f}%입니다. (매우 좁음이 정상)")
        return avg_bandwidth

    @staticmethod
    def _daily_bands(df: pd.DataFrame) -> pd.DataFrame:
        daily = df.resample("1D").agg({"close": "last"})
        mid = daily["close"].rolling(window=20, min_periods=20).mean()
        std = daily["close"].rolling(window=20, min_periods=20).std()
        upper = mid + 2 * std
        lower = mid - 2 * std
        daily_bands = pd.DataFrame({"daily_upper": upper, "daily_lower": lower})
        daily_bands = daily_bands.reindex(df.index, method="ffill")
        return daily_bands

    def plot_dual_timeframe(
        self,
        minute_df: pd.DataFrame,
        daily_df: pd.DataFrame,
        trade_log: Iterable[dict],
        pause_periods: List[tuple[pd.Timestamp, pd.Timestamp]] | None,
        filename: str,
        title: str,
    ) -> Path:
        plot_path = self.output_dir / filename
        daily_bands = daily_df[["bb_upper", "bb_mid", "bb_lower"]].rename(
            columns={
                "bb_upper": "daily_upper",
                "bb_mid": "daily_mid",
                "bb_lower": "daily_lower",
            }
        )
        daily_bands = daily_bands.reindex(minute_df.index, method="ffill")

        trades_df = pd.DataFrame(trade_log)
        if trades_df.empty or "timestamp" not in trades_df.columns:
            buy_trades = trades_df.iloc[0:0]
            sell_trades = trades_df.iloc[0:0]
        else:
            trades_df["timestamp"] = pd.to_datetime(trades_df["timestamp"], utc=True)
            buy_trades = trades_df[trades_df["action"] == "BUY"]
            sell_trades = trades_df[trades_df["action"].isin(["SELL_PARTIAL", "SELL_ALL"])]

        plt.figure(figsize=(12, 6))
        if pause_periods:
            for start, end in pause_periods:
                plt.axvspan(start, end, color="#ffcccc", alpha=0.3, label="거래중지")
        plt.plot(
            minute_df.index,
            daily_bands["daily_upper"],
            color="#b0b0b0",
            linewidth=2,
            alpha=0.5,
            drawstyle="steps-post",
            label="일봉 상단",
        )
        plt.plot(
            minute_df.index,
            daily_bands["daily_mid"],
            color="orange",
            linewidth=1.5,
            alpha=0.6,
            drawstyle="steps-post",
            label="일봉 중단",
        )
        plt.plot(
            minute_df.index,
            daily_bands["daily_lower"],
            color="#b0b0b0",
            linewidth=2,
            alpha=0.5,
            drawstyle="steps-post",
            label="일봉 하단",
        )

        plt.plot(minute_df.index, minute_df["close"], color="gray", label="가격")
        plt.plot(minute_df.index, minute_df["bb_upper"], linestyle="--", color="blue", label="1분 상단")
        plt.plot(minute_df.index, minute_df["bb_lower"], linestyle="--", color="red", label="1분 하단")

        marker_size = 120
        if not buy_trades.empty:
            plt.scatter(
                buy_trades["timestamp"],
                buy_trades["price"],
                marker="^",
                color="green",
                s=marker_size,
                label="매수",
                zorder=5,
            )
        if not sell_trades.empty:
            plt.scatter(
                sell_trades["timestamp"],
                sell_trades["price"],
                marker="v",
                color="red",
                s=marker_size,
                label="매도",
                zorder=5,
            )
            for _, row in sell_trades.iterrows():
                if pd.isna(row["pnl"]) or row["price"] == 0:
                    continue
                pnl_pct = (row["pnl"] / row["price"]) * 100.0
                plt.annotate(
                    f"{pnl_pct:.2f}%",
                    (row["timestamp"], row["price"]),
                    textcoords="offset points",
                    xytext=(4, 6),
                    fontsize=8,
                    color="black",
                )

        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        return plot_path

    def plot_trades(
        self,
        df: pd.DataFrame,
        trade_log: Iterable[dict],
        filename: str,
        title: str,
        include_daily_bands: bool = True,
    ) -> Path:
        plot_path = self.output_dir / filename
        trades_df = pd.DataFrame(trade_log)
        trades_df["timestamp"] = pd.to_datetime(trades_df["timestamp"], utc=True)

        buy_trades = trades_df[trades_df["action"] == "BUY"]
        sell_trades = trades_df[trades_df["action"].isin(["SELL_PARTIAL", "SELL_ALL"])]

        plt.figure(figsize=(12, 6))
        plt.plot(df.index, df["close"], color="gray", label="가격")
        plt.plot(df.index, df["bb_upper"], linestyle="--", color="blue", label="상단 밴드")
        plt.plot(df.index, df["bb_lower"], linestyle="--", color="red", label="하단 밴드")
        if include_daily_bands:
            daily_bands = self._daily_bands(df)
            plt.plot(
                df.index,
                daily_bands["daily_upper"],
                linestyle="-",
                color="blue",
                alpha=0.3,
                drawstyle="steps-post",
                label="일봉 상단",
            )
            plt.plot(
                df.index,
                daily_bands["daily_lower"],
                linestyle="-",
                color="red",
                alpha=0.3,
                drawstyle="steps-post",
                label="일봉 하단",
            )

        marker_size = 120
        if not buy_trades.empty:
            plt.scatter(
                buy_trades["timestamp"],
                buy_trades["price"],
                marker="^",
                color="green",
                s=marker_size,
                label="매수",
                zorder=5,
            )

        if not sell_trades.empty:
            plt.scatter(
                sell_trades["timestamp"],
                sell_trades["price"],
                marker="v",
                color="red",
                s=marker_size,
                label="매도",
                zorder=5,
            )
            for _, row in sell_trades.iterrows():
                if pd.isna(row["pnl"]) or row["price"] == 0:
                    continue
                pnl_pct = (row["pnl"] / row["price"]) * 100.0
                plt.annotate(
                    f"{pnl_pct:.2f}%",
                    (row["timestamp"], row["price"]),
                    textcoords="offset points",
                    xytext=(4, 6),
                    fontsize=8,
                    color="black",
                )

        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        return plot_path

    def plot_zoomed_trades(
        self,
        daily_df: pd.DataFrame,
        minute_df: pd.DataFrame,
        trade_log: Iterable[dict],
        scenario_label: str | None,
        pause_periods: List[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
        max_trades: int = 2,
        select_best_worst: bool = False,
    ) -> List[Path]:
        trades_df = pd.DataFrame(trade_log)
        if trades_df.empty or "timestamp" not in trades_df.columns:
            return []
        trades_df["timestamp"] = pd.to_datetime(trades_df["timestamp"], utc=True)
        trades_df = trades_df.sort_values("timestamp")

        buys: Deque[dict] = deque()
        trade_pairs = []
        for row in trades_df.itertuples():
            if row.action == "BUY":
                buys.append(
                    {
                        "timestamp": row.timestamp,
                        "price": row.price,
                        "qty": row.qty,
                        "entry_price": row.entry_price or row.price,
                    }
                )
            elif row.action in {"SELL_PARTIAL", "SELL_ALL"}:
                if not buys:
                    continue
                buy = buys.popleft()
                if buy["qty"] and buy["entry_price"]:
                    pnl_pct = (row.pnl / (buy["entry_price"] * buy["qty"])) * 100.0
                else:
                    pnl_pct = 0.0
                trade_pairs.append(
                    {
                        "entry_time": buy["timestamp"],
                        "entry_price": buy["price"],
                        "exit_time": row.timestamp,
                        "exit_price": row.price,
                        "pnl": row.pnl,
                        "pnl_pct": pnl_pct,
                    }
                )

        daily_zone = daily_df["zone"].copy().sort_index()
        for trade in trade_pairs:
            trade["zone"] = daily_zone.asof(trade["exit_time"])

        if select_best_worst:
            selected = []
            for zone in ["S", "N", "W"]:
                zone_trades = [t for t in trade_pairs if t.get("zone") == zone]
                if not zone_trades:
                    continue
                best_trade = dict(max(zone_trades, key=lambda item: item["pnl_pct"]))
                worst_trade = dict(min(zone_trades, key=lambda item: item["pnl_pct"]))
                best_trade["rank_label"] = "BEST"
                worst_trade["rank_label"] = "WORST"
                selected.extend([best_trade, worst_trade])
        else:
            trade_pairs.sort(key=lambda item: item["pnl"], reverse=True)
            selected = trade_pairs[:max_trades]
        output_paths: List[Path] = []

        rank_counts: dict[str, int] = {"S": 0, "N": 0, "W": 0}
        for idx, trade in enumerate(selected, start=1):
            entry_time = trade["entry_time"]
            exit_time = trade["exit_time"]
            window_start = entry_time - pd.Timedelta(minutes=60)
            window_end = exit_time + pd.Timedelta(minutes=60)
            window_df = minute_df.loc[window_start:window_end]
            if window_df.empty:
                continue
            daily_bands = daily_df[["bb_upper", "bb_mid", "bb_lower"]].rename(
                columns={
                    "bb_upper": "daily_upper",
                    "bb_mid": "daily_mid",
                    "bb_lower": "daily_lower",
                }
            )
            daily_bands = daily_bands.reindex(window_df.index, method="ffill")
            zone_label = trade.get("zone", scenario_label or "X")
            if zone_label in rank_counts:
                rank_counts[zone_label] += 1
            rank_label = trade.get("rank_label")
            if select_best_worst and rank_label in {"BEST", "WORST"}:
                filename = f"trade_snapshot_zone_{zone_label}_{rank_label.lower()}.png"
            else:
                filename = f"trade_snapshot_zone_{zone_label}_{rank_counts.get(zone_label, idx)}.png"
            plot_path = self.output_dir / filename
            plt.figure(figsize=(10, 4))
            if pause_periods:
                for start, end in pause_periods:
                    span_start = max(start, window_df.index[0])
                    span_end = min(end, window_df.index[-1])
                    if span_start <= span_end:
                        plt.axvspan(span_start, span_end, color="#ffcccc", alpha=0.3, label="거래중지")
            plt.plot(
                window_df.index,
                daily_bands["daily_upper"],
                color="#b0b0b0",
                linewidth=2,
                alpha=0.5,
                drawstyle="steps-post",
                label="일봉 상단",
            )
            plt.plot(
                window_df.index,
                daily_bands["daily_mid"],
                color="orange",
                linewidth=1.5,
                alpha=0.6,
                drawstyle="steps-post",
                label="일봉 중단",
            )
            plt.plot(
                window_df.index,
                daily_bands["daily_lower"],
                color="#b0b0b0",
                linewidth=2,
                alpha=0.5,
                drawstyle="steps-post",
                label="일봉 하단",
            )
            plt.plot(window_df.index, window_df["close"], color="gray", label="가격")
            plt.plot(window_df.index, window_df["bb_upper"], linestyle="--", color="blue", label="상단 밴드")
            plt.plot(window_df.index, window_df["bb_lower"], linestyle="--", color="red", label="하단 밴드")
            plt.scatter(
                [entry_time],
                [trade["entry_price"]],
                marker="^",
                color="green",
                s=120,
                label="매수",
                zorder=5,
            )
            plt.scatter(
                [exit_time],
                [trade["exit_price"]],
                marker="v",
                color="red",
                s=120,
                label="매도",
                zorder=5,
            )
            plt.plot(
                [entry_time, exit_time],
                [trade["entry_price"], trade["exit_price"]],
                linestyle=":",
                color="black",
                linewidth=1,
            )
            plt.annotate(
                f"{trade['pnl_pct']:.2f}%",
                (exit_time, trade["exit_price"]),
                textcoords="offset points",
                xytext=(4, 6),
                fontsize=8,
                color="black",
            )
            if rank_label:
                plt.title(f"Zone {zone_label} | {rank_label} Trade")
            else:
                plt.title(f"Zone {zone_label} | Trade {idx} 확대")
            plt.legend()
            plt.grid(True, alpha=0.2)
            plt.tight_layout()
            plt.savefig(plot_path)
            plt.close()
            output_paths.append(plot_path)
        return output_paths

    def plot_zone_equities(
        self,
        trade_log: Iterable[dict],
        daily_df: pd.DataFrame,
    ) -> dict[str, Path]:
        trades_df = pd.DataFrame(trade_log)
        if trades_df.empty or "timestamp" not in trades_df.columns:
            return {}
        trades_df = trades_df[trades_df["action"].isin(["SELL_PARTIAL", "SELL_ALL"])].copy()
        if trades_df.empty:
            return {}
        trades_df["timestamp"] = pd.to_datetime(trades_df["timestamp"], utc=True)
        zone_series = daily_df["zone"].copy().sort_index()
        trades_df["zone"] = trades_df["timestamp"].apply(zone_series.asof)

        results: dict[str, Path] = {}
        zone_colors = {"S": "green", "N": "orange", "W": "red"}
        for zone in ["S", "N", "W"]:
            zone_trades = trades_df[trades_df["zone"] == zone]
            if zone_trades.empty:
                continue
            zone_trades = zone_trades.sort_values("timestamp")
            equity = zone_trades["pnl"].cumsum()
            plot_path = self.output_dir / f"equity_zone_{zone}.png"
            plt.figure(figsize=(10, 4))
            plt.plot(zone_trades["timestamp"], equity, color=zone_colors[zone])
            plt.title(f"Zone {zone} 누적 수익")
            plt.ylabel("KRW")
            plt.grid(True, alpha=0.2)
            plt.tight_layout()
            plt.savefig(plot_path)
            plt.close()
            results[zone] = plot_path
        return results
