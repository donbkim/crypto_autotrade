from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


def compute_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().fillna(0.0)


def max_drawdown(equity: pd.Series) -> float:
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    return float(dd.min())


def sharpe(returns: pd.Series, periods_per_year: int) -> float:
    ar = returns.mean() * periods_per_year
    vr = returns.var() * periods_per_year
    if vr <= 0:
        return 0.0
    return float(ar / np.sqrt(vr))


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    start = float(equity.iloc[0])
    end = float(equity.iloc[-1])
    if start <= 0:
        return 0.0
    dt_days = (equity.index[-1] - equity.index[0]).days + (equity.index[-1] - equity.index[0]).seconds / 86400
    years = max(dt_days / 365.25, 1e-9)
    return float((end / start) ** (1 / years) - 1)


@dataclass
class ScoreWeights:
    w_sharpe: float = 1.0
    w_cagr: float = 0.3
    w_pf: float = 0.3
    dd_cap: float = 0.05
    lambda_dd: float = 2.0
    nt_min: int = 20
    lambda_nt: float = 0.2


def composite_score(summary: dict, weights: ScoreWeights) -> float:
    sharpe_val = float(summary.get("Sharpe", 0.0) or 0.0)
    cagr_val = float(summary.get("CAGR", 0.0) or 0.0)
    pf = float(summary.get("profit_factor", 0.0) or 0.0)
    pf_term = math.sqrt(max(pf, 0.0)) if pf > 0 else 0.0
    max_dd = float(summary.get("MaxDD", 0.0) or 0.0)
    num_trades = float(summary.get("num_trades", 0) or 0)

    score = (
        weights.w_sharpe * sharpe_val
        + weights.w_cagr * (100.0 * cagr_val)
        + weights.w_pf * pf_term
    )

    dd_excess = max(0.0, abs(max_dd) - weights.dd_cap)
    if dd_excess > 0:
        score -= weights.lambda_dd * dd_excess * 100.0

    trade_shortfall = max(0.0, weights.nt_min - num_trades)
    if trade_shortfall > 0:
        score -= weights.lambda_nt * trade_shortfall

    return score


def summarize(equity: pd.Series, trades: pd.DataFrame, timeframe: str, score_weights: ScoreWeights | None = None) -> dict:
    tf_map = {
        "1m": 365 * 24 * 60,
        "5m": 365 * 24 * 12,
        "15m": 365 * 24 * 4,
        "1h": 365 * 24,
        "4h": 365 * 6,
        "1d": 365,
    }
    ppy = tf_map.get(timeframe, 365 * 24)

    rets = compute_returns(equity)
    summary = {
        "start_equity": float(equity.iloc[0]),
        "end_equity": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "CAGR": cagr(equity),
        "Sharpe": sharpe(rets, ppy),
        "MaxDD": max_drawdown(equity),
        "num_trades": int(len(trades)),
        "win_rate": float((trades["pnl"] > 0).mean()) if len(trades) else 0.0,
        "profit_factor": float(
            trades.loc[trades["pnl"] > 0, "pnl"].sum()
            / max(1e-12, -trades.loc[trades["pnl"] < 0, "pnl"].sum())
        ) if len(trades) else 0.0,
        "avg_trade": float(trades["pnl"].mean()) if len(trades) else 0.0,
    }

    weights = score_weights or ScoreWeights()
    summary["score"] = composite_score(summary, weights)
    return summary
