from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import optuna
import pandas as pd

from .backtester import BrokerConfig, run_backtest
from .constants import UPBIT_TAKER_FEE_BPS
from .data_loader import load_ohlcv_csv
from .indicators import add_indicators
from .strategies.bbands_v4 import BBandsV4Params, generate_signals
from .telegram_bot import send_message


@dataclass
class FocusConfig:
    data_path: str
    start: pd.Timestamp
    end: pd.Timestamp
    trials: int
    time_limit: Optional[int]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV path for OHLCV data")
    ap.add_argument("--start", required=True, help="YYYY-MM-DD or ISO8601")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD or ISO8601")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--time_limit", type=int, default=None, help="Optional time limit in seconds")
    return ap.parse_args()


def _parse_ts(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _load_window(cfg: FocusConfig) -> pd.DataFrame:
    df = load_ohlcv_csv(cfg.data_path)
    df = df.loc[(df.index >= cfg.start) & (df.index <= cfg.end)]
    return df


def _objective(df: pd.DataFrame) -> callable:
    def run(trial: optuna.Trial) -> float:
        params = BBandsV4Params(
            bb_period=trial.suggest_int("bb_period", 10, 60),
            bb_std=trial.suggest_float("bb_std", 1.5, 3.5),
            breakout_threshold=trial.suggest_float("breakout_threshold", 0.0, 0.002),
            atr_stop_mult=trial.suggest_float("atr_stop_mult", 0.5, 4.0),
            atr_take_mult=trial.suggest_float("atr_take_mult", 1.0, 6.0),
            adx_threshold=trial.suggest_float("adx_threshold", 15.0, 40.0),
            volatility_threshold=trial.suggest_float("volatility_threshold", 0.01, 0.3),
        )
        df_ind = add_indicators(
            df,
            bb_period=params.bb_period,
            bb_std=params.bb_std,
            ma_period=params.ma_period,
            ma_type="sma",
            atr_period=14,
        ).dropna()

        signals = generate_signals(df_ind, params, "breakout")
        cfg = BrokerConfig(
            initial_cash=10000.0,
            fee_bps=UPBIT_TAKER_FEE_BPS,
            slippage_bps=5.0,
            risk_per_trade_pct=1.0,
            allow_short=False,
        )
        result = run_backtest(df_ind, signals, cfg)
        start_equity = cfg.initial_cash
        end_equity = float(result.summary.get("end_equity", start_equity))
        trial.set_user_attr("num_trades", int(result.summary.get("num_trades", 0)))
        return (end_equity - start_equity) / start_equity

    return run


def main() -> None:
    args = parse_args()
    cfg = FocusConfig(
        data_path=args.data,
        start=_parse_ts(args.start),
        end=_parse_ts(args.end),
        trials=args.trials,
        time_limit=args.time_limit,
    )
    df = _load_window(cfg)
    if df.empty:
        raise SystemExit("No data in selected window.")

    study = optuna.create_study(direction="maximize")
    status = "completed"
    best = None
    start_time = time.time()
    try:
        study.optimize(_objective(df), n_trials=cfg.trials, timeout=cfg.time_limit)
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as exc:
        status = f"failed: {exc}"
    finally:
        end_time = time.time()
        elapsed = int(end_time - start_time)
        minutes, seconds = divmod(elapsed, 60)
        duration_text = f"{minutes:02d}분 {seconds:02d}초"

        best = study.best_trial if study.trials else None
        print("=== Best Params ===")
        if best is None:
            print("No trials completed.")
        else:
            for key, value in best.params.items():
                print(f"{key}: {value}")
            print(f"best_total_return: {best.value:.6f}")

        best_return_pct = 0.0 if best is None else best.value * 100
        best_trades = 0
        if best is not None:
            best_trades = int(best.user_attrs.get("num_trades", 0))
        result_lines = [
            "[최적화 리포트]",
            f"⏱ 소요 시간: {duration_text}",
            f"💰 최고 수익률: {best_return_pct:.2f}%",
            f"🧾 총 거래 횟수: {best_trades}회",
            "📊 최적 파라미터:",
        ]
        if best is None:
            result_lines.append("- No trials completed.")
        else:
            for key, value in best.params.items():
                result_lines.append(f"- {key}: {value}")

        result_text = "\n".join(result_lines)
        with open("optimization_result.txt", "w", encoding="utf-8") as handle:
            handle.write(result_text)
        try:
            send_message(result_text)
        except Exception as exc:
            print(f"telegram: 전송 실패 ({exc})")


if __name__ == "__main__":
    main()
