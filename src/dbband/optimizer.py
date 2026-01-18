from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, List

import numpy as np
import pandas as pd

from .backtester import BacktestEngine
from .processor import DataProcessor
from .telegram_bot import TelegramBot


@dataclass
class OptimizationResult:
    rsi_threshold: float
    volume_multiplier: float
    zone_b_profit_target: float
    zone_c_stop_loss: float
    metrics_by_zone: Dict[str, Dict[str, float]]
    avg_return: float
    avg_win_rate: float
    avg_mdd: float
    total_trades: int
    trades_by_zone: Dict[str, int]
    score: float


class GridSearchOptimizer:
    def __init__(self, csv_path: str | None = None, symbol: str | None = None) -> None:
        self.csv_path = csv_path
        self.symbol = symbol.upper() if symbol else None
        self.processor = DataProcessor(csv_path=csv_path, symbol=symbol)
        self.bot = TelegramBot(backtest_mode=True)

        self.rsi_thresholds = [20, 22, 24, 25, 26]
        self.volume_multipliers = [2.5, 2.8, 3.0, 3.2]
        self.zone_b_targets = [0.008, 0.01, 0.012, 0.015]
        self.zone_c_stops = [-0.015, -0.02, -0.025]

    def _run_backtest(
        self,
        df: pd.DataFrame,
        rsi_threshold: float,
        volume_multiplier: float,
        zone_b_profit_target: float,
        zone_c_stop_loss: float,
    ) -> Dict[str, float]:
        engine = BacktestEngine(
            self.bot,
            notify_trades=False,
            rsi_threshold=rsi_threshold,
            volume_multiplier=volume_multiplier,
            zone_b_profit_target=zone_b_profit_target,
            zone_c_stop_loss=zone_c_stop_loss,
            collect_trades=False,
            collect_equity=False,
        )
        metrics = engine.run(df)
        return {
            "total_return_pct": metrics["total_return_pct"],
            "win_rate_pct": metrics["win_rate_pct"],
            "mdd_pct": metrics["mdd_pct"],
            "num_trades": metrics["num_trades"],
        }

    @staticmethod
    def _normalize(values: List[float]) -> List[float]:
        min_val = float(np.min(values))
        max_val = float(np.max(values))
        if max_val == min_val:
            return [0.0 for _ in values]
        return [(val - min_val) / (max_val - min_val) for val in values]

    def run(self) -> List[OptimizationResult]:
        scenarios = self.processor.build_scenarios()
        zone_frames = {zone: scenario.df for zone, scenario in scenarios.items()}

        results: List[OptimizationResult] = []
        for rsi, vol, zone_b, zone_c in product(
            self.rsi_thresholds, self.volume_multipliers, self.zone_b_targets, self.zone_c_stops
        ):
            metrics_by_zone = {}
            returns = []
            wins = []
            mdds = []
            trades = []
            trades_by_zone = {}
            for zone, df in zone_frames.items():
                metrics = self._run_backtest(df, rsi, vol, zone_b, zone_c)
                metrics_by_zone[zone] = metrics
                returns.append(metrics["total_return_pct"])
                wins.append(metrics["win_rate_pct"])
                mdds.append(abs(metrics["mdd_pct"]))
                trades.append(metrics["num_trades"])
                trades_by_zone[zone] = metrics["num_trades"]

            avg_return = float(np.mean(returns))
            avg_win_rate = float(np.mean(wins))
            avg_mdd = float(np.mean(mdds))
            total_trades = int(np.sum(trades))
            results.append(
                OptimizationResult(
                    rsi_threshold=rsi,
                    volume_multiplier=vol,
                    zone_b_profit_target=zone_b,
                    zone_c_stop_loss=zone_c,
                    metrics_by_zone=metrics_by_zone,
                    avg_return=avg_return,
                    avg_win_rate=avg_win_rate,
                    avg_mdd=avg_mdd,
                    total_trades=total_trades,
                    trades_by_zone=trades_by_zone,
                    score=0.0,
                )
            )

        return self._score_results(results)

    def _score_results(self, results: List[OptimizationResult]) -> List[OptimizationResult]:
        returns = [res.avg_return for res in results]
        win_rates = [res.avg_win_rate for res in results]
        mdds = [res.avg_mdd for res in results]

        return_norm = self._normalize(returns)
        win_norm = self._normalize(win_rates)
        mdd_norm = self._normalize(mdds)

        scored_results = []
        for idx, res in enumerate(results):
            mdd_component = 1.0 / (mdd_norm[idx] + 0.5)
            score = (return_norm[idx] * 0.4) + (win_norm[idx] * 0.3) + (mdd_component * 0.3)
            if res.total_trades < 10:
                score *= 0.1
            scored_results.append(
                OptimizationResult(
                    rsi_threshold=res.rsi_threshold,
                    volume_multiplier=res.volume_multiplier,
                    zone_b_profit_target=res.zone_b_profit_target,
                    zone_c_stop_loss=res.zone_c_stop_loss,
                    metrics_by_zone=res.metrics_by_zone,
                    avg_return=res.avg_return,
                    avg_win_rate=res.avg_win_rate,
                    avg_mdd=res.avg_mdd,
                    total_trades=res.total_trades,
                    trades_by_zone=res.trades_by_zone,
                    score=score,
                )
            )
        scored_results.sort(key=lambda item: item.score, reverse=True)
        return scored_results

    def to_dataframe(self, results: List[OptimizationResult]) -> pd.DataFrame:
        rows = []
        for res in results:
            row = {
                "symbol": self.symbol or "",
                "rsi_threshold": res.rsi_threshold,
                "volume_multiplier": res.volume_multiplier,
                "zone_b_profit_target": res.zone_b_profit_target,
                "zone_c_stop_loss": res.zone_c_stop_loss,
                "avg_return_pct": res.avg_return,
                "avg_win_rate_pct": res.avg_win_rate,
                "avg_mdd_pct": res.avg_mdd,
                "total_trades": res.total_trades,
                "S_trades": res.trades_by_zone.get("S", 0),
                "N_trades": res.trades_by_zone.get("N", 0),
                "W_trades": res.trades_by_zone.get("W", 0),
                "score": res.score,
            }
            for zone, metrics in res.metrics_by_zone.items():
                row[f"{zone}_return_pct"] = metrics["total_return_pct"]
                row[f"{zone}_win_rate_pct"] = metrics["win_rate_pct"]
                row[f"{zone}_mdd_pct"] = metrics["mdd_pct"]
                row[f"{zone}_trades"] = metrics["num_trades"]
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def print_top(results: List[OptimizationResult], top_n: int = 5) -> None:
        print("\n상위 파라미터 조합 Top 5")
        for idx, res in enumerate(results[:top_n], start=1):
            zone_s = res.metrics_by_zone.get("S", {})
            zone_n = res.metrics_by_zone.get("N", {})
            zone_w = res.metrics_by_zone.get("W", {})
            print(
                f"Rank {idx}: RSI {res.rsi_threshold} / Vol {res.volume_multiplier} | "
                f"Score: {res.score:.4f} | Trades: {res.total_trades} "
                f"(S:{res.trades_by_zone.get('S', 0)}, "
                f"N:{res.trades_by_zone.get('N', 0)}, "
                f"W:{res.trades_by_zone.get('W', 0)}) | "
                f"WinRate: {res.avg_win_rate:.2f}% | "
                f"S {zone_s.get('total_return_pct', 0.0):.2f}%, "
                f"N {zone_n.get('total_return_pct', 0.0):.2f}%, "
                f"W {zone_w.get('total_return_pct', 0.0):.2f}%"
            )
