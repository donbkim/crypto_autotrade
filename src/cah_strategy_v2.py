import argparse
import os
from datetime import datetime
from dataclasses import dataclass
from collections import deque
from typing import Deque, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests

BACKTEST_MODE = True
VERSION_TAG = "v2"


class TelegramBot:
    def __init__(self, token: str, chat_id: str, backtest_mode: bool = True) -> None:
        self.token = token
        self.chat_id = chat_id
        self.backtest_mode = backtest_mode
        self.messages: List[str] = []

    def send_message(self, msg: str) -> None:
        self.messages.append(msg)
        if self.backtest_mode:
            print(msg)
            return
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        payload = {"chat_id": self.chat_id, "text": msg}
        try:
            requests.post(url, data=payload, timeout=10)
        except requests.RequestException as exc:
            print(f"[TelegramBot] Failed to send message: {exc}")


class TelegramSender(TelegramBot):
    pass


@dataclass
class Position:
    entry_price: float
    qty: float
    entry_fee: float
    time: pd.Timestamp


class CAHStrategy:
    def __init__(
        self,
        initial_capital: float,
        entry_pct: float,
        max_positions: int,
        fee_rate: float,
        telegram_bot: TelegramBot,
    ) -> None:
        self.initial_capital = initial_capital
        self.entry_value = initial_capital * entry_pct
        self.max_positions = max_positions
        self.fee_rate = fee_rate
        self.telegram_bot = telegram_bot

        self.cash = initial_capital
        self.positions: Deque[Position] = deque()
        self.trade_log: List[Dict[str, object]] = []
        self.equity_curve: List[Dict[str, object]] = []
        self.closed_pnls: List[float] = []
        self.last_buy_timestamp: Optional[pd.Timestamp] = None
        self.final_equity: Optional[float] = None
        self.max_exposure: float = 0.0

    @staticmethod
    def _bollinger_bands(series: pd.Series, window: int, num_std: float) -> pd.DataFrame:
        ma = series.rolling(window=window, min_periods=window).mean()
        std = series.rolling(window=window, min_periods=window).std()
        upper = ma + num_std * std
        lower = ma - num_std * std
        return pd.DataFrame({"bb_mid": ma, "bb_upper": upper, "bb_lower": lower})

    @staticmethod
    def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.rolling(window=window, min_periods=window).mean()
        avg_loss = loss.rolling(window=window, min_periods=window).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def _max_drawdown(equity: pd.Series) -> float:
        running_max = equity.cummax()
        drawdown = (equity - running_max) / running_max
        return drawdown.min()

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").set_index("timestamp")

        daily = df.resample("1D").agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )

        daily_bb = self._bollinger_bands(daily["close"], window=20, num_std=2)
        daily["sma_5"] = daily["close"].rolling(window=5, min_periods=5).mean()
        daily["sma_20"] = daily["close"].rolling(window=20, min_periods=20).mean()
        daily["sma_60"] = daily["close"].rolling(window=60, min_periods=60).mean()
        daily["bb_mid"] = daily_bb["bb_mid"]
        daily["bb_upper"] = daily_bb["bb_upper"]
        daily["bb_lower"] = daily_bb["bb_lower"]

        daily = daily.shift(1)

        minute_bb = self._bollinger_bands(df["close"], window=20, num_std=2)
        df["bb_mid"] = minute_bb["bb_mid"]
        df["bb_upper"] = minute_bb["bb_upper"]
        df["bb_lower"] = minute_bb["bb_lower"]
        df["rsi_14"] = self._rsi(df["close"], window=14)
        df["vol_sma_20"] = df["volume"].rolling(window=20, min_periods=20).mean()

        daily_indicators = daily[
            ["close", "sma_5", "sma_20", "sma_60", "bb_mid", "bb_upper", "bb_lower"]
        ].rename(columns={"close": "daily_close"}).reset_index()
        df = df.reset_index()
        df = pd.merge_asof(
            df,
            daily_indicators,
            on="timestamp",
            direction="backward",
        )
        return df.set_index("timestamp")

    def _determine_zone(self, row: pd.Series) -> str:
        daily_upper = row["bb_upper_y"]
        daily_mid = row["bb_mid_y"]
        daily_close = row["daily_close"]

        if pd.isna(daily_upper) or pd.isna(daily_mid):
            return "C"
        if daily_close >= daily_upper:
            return "A"
        if daily_close >= daily_mid:
            return "B"
        return "C"

    def _weighted_average_price(self) -> float:
        total_qty = sum(pos.qty for pos in self.positions)
        if total_qty == 0:
            return 0.0
        weighted_sum = sum(pos.entry_price * pos.qty for pos in self.positions)
        return weighted_sum / total_qty

    def check_entry(self, row: pd.Series) -> bool:
        if pd.isna(row["bb_lower_x"]) or pd.isna(row["rsi_14"]) or pd.isna(row["vol_sma_20"]):
            return False
        if self.last_buy_timestamp is not None and row.name == self.last_buy_timestamp:
            return False
        price = row["close"]
        return (
            price <= row["bb_lower_x"]
            and row["rsi_14"] < 28.0
            and row["volume"] > 1.8 * row["vol_sma_20"]
        )

    def _log_trade(self, timestamp: pd.Timestamp, action: str, price: float, pnl: float, reason: str) -> None:
        self.trade_log.append(
            {
                "timestamp": timestamp,
                "action": action,
                "price": price,
                "pnl": pnl,
                "reason": reason,
            }
        )

    def _buy(self, timestamp: pd.Timestamp, price: float, rsi: float) -> None:
        fee = self.entry_value * self.fee_rate
        total_cost = self.entry_value + fee
        if self.cash < total_cost:
            return
        qty = self.entry_value / price
        self.cash -= total_cost
        self.positions.append(Position(entry_price=price, qty=qty, entry_fee=fee, time=timestamp))
        self.last_buy_timestamp = timestamp
        self._log_trade(timestamp, "BUY", price, 0.0, "entry")
        self.telegram_bot.send_message(f"[BUY] Price: {price:.2f}, RSI: {rsi:.2f}")

    def _sell_position(self, timestamp: pd.Timestamp, price: float, position: Position, reason: str) -> float:
        proceeds = position.qty * price
        exit_fee = proceeds * self.fee_rate
        pnl = proceeds - (position.qty * position.entry_price) - position.entry_fee - exit_fee
        self.cash += proceeds - exit_fee
        self.closed_pnls.append(pnl)
        self._log_trade(timestamp, "SELL_PARTIAL", price, pnl, reason)
        self.telegram_bot.send_message(f"[SELL] Price: {price:.2f}, PnL: {pnl:.0f}, Reason: {reason}")
        return pnl

    def _sell_all(self, timestamp: pd.Timestamp, price: float, reason: str) -> None:
        total_pnl = 0.0
        for position in list(self.positions):
            proceeds = position.qty * price
            exit_fee = proceeds * self.fee_rate
            pnl = proceeds - (position.qty * position.entry_price) - position.entry_fee - exit_fee
            total_pnl += pnl
            self.cash += proceeds - exit_fee
            self.closed_pnls.append(pnl)
        self.positions.clear()
        self._log_trade(timestamp, "SELL_ALL", price, total_pnl, reason)
        self.telegram_bot.send_message(f"[STOP] Price: {price:.2f}, PnL: {total_pnl:.0f}, Reason: {reason}")

    def check_exit(self, row: pd.Series) -> bool:
        if not self.positions:
            return False

        price = row["close"]
        zone = row["zone"]
        weighted_avg = self._weighted_average_price()
        if weighted_avg == 0.0:
            return False

        if zone == "A":
            if (price - weighted_avg) / weighted_avg < -0.05:
                self._sell_all(row.name, price, "stop_loss_zone_a")
                return True
        elif zone == "B":
            if not pd.isna(row["sma_20"]) and price < row["sma_20"]:
                self._sell_all(row.name, price, "stop_loss_zone_b_sma20")
                return True
        else:
            if (price - weighted_avg) / weighted_avg < -0.025:
                self._sell_all(row.name, price, "stop_loss_zone_c")
                return True
        return False

    def execute_trade(self, row: pd.Series) -> None:
        price = row["close"]
        zone = row["zone"]

        if self.check_exit(row):
            return

        if zone == "B":
            for position in list(self.positions):
                profit = (price - position.entry_price) / position.entry_price
                if profit >= 0.015 or (not pd.isna(row["bb_upper_x"]) and price >= row["bb_upper_x"]):
                    self.positions.remove(position)
                    self._sell_position(row.name, price, position, "take_profit_zone_b")
        elif zone == "C":
            for position in list(self.positions):
                profit = (price - position.entry_price) / position.entry_price
                if profit >= 0.008:
                    self.positions.remove(position)
                    self._sell_position(row.name, price, position, "take_profit_zone_c")

        if (
            self.check_entry(row)
            and len(self.positions) < self.max_positions
            and self.cash >= self.entry_value * (1.0 + self.fee_rate)
        ):
            self._buy(row.name, price, row["rsi_14"])

    def finalize(self, timestamp: pd.Timestamp, price: float) -> None:
        if self.positions:
            self._sell_all(timestamp, price, "end_of_test")
        equity = self.cash
        self.final_equity = equity
        self.equity_curve.append({"timestamp": timestamp, "equity": equity})

    def run(self, df: pd.DataFrame) -> Dict[str, float]:
        for _, row in df.iterrows():
            row["zone"] = self._determine_zone(row)
            self.execute_trade(row)
            position_value = sum(pos.qty * row["close"] for pos in self.positions)
            equity = self.cash + position_value
            if position_value > self.max_exposure:
                self.max_exposure = position_value
            self.equity_curve.append({"timestamp": row.name, "equity": equity})

        last_timestamp = df.index[-1]
        last_price = df.iloc[-1]["close"]
        self.finalize(last_timestamp, last_price)

        equity_series = pd.Series([point["equity"] for point in self.equity_curve])
        total_return = (equity_series.iloc[-1] / self.initial_capital - 1.0) * 100.0
        win_rate = 0.0
        if self.closed_pnls:
            win_rate = (np.sum(np.array(self.closed_pnls) > 0) / len(self.closed_pnls)) * 100.0
        mdd = self._max_drawdown(equity_series)
        return {
            "total_return_pct": total_return,
            "win_rate_pct": win_rate,
            "mdd_pct": mdd * 100.0,
            "mdd_krw": mdd * self.initial_capital,
        }


def build_benchmark(df: pd.DataFrame, initial_capital: float, fee_rate: float) -> pd.Series:
    first_price = df.iloc[0]["close"]
    qty = (initial_capital * (1.0 - fee_rate)) / first_price
    return qty * df["close"]


def main() -> None:
    parser = argparse.ArgumentParser(description="CAH Strategy v2 Backtest")
    parser.add_argument(
        "--data",
        default="KRWBTC_1m_2025-06-11_2026-01-11.csv",
        help="CSV file with minute OHLCV data",
    )
    parser.add_argument("--output-dir", default="outputs", help="Directory for outputs")
    parser.add_argument("--token", default="YOUR_TOKEN", help="Telegram bot token")
    parser.add_argument("--chat-id", default="YOUR_CHAT_ID", help="Telegram chat id")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    os.makedirs(args.output_dir, exist_ok=True)

    telegram_bot = TelegramBot(token=args.token, chat_id=args.chat_id, backtest_mode=BACKTEST_MODE)
    strategy = CAHStrategy(
        initial_capital=10_000_000,
        entry_pct=0.10,
        max_positions=10,
        fee_rate=0.0005,
        telegram_bot=telegram_bot,
    )

    processed = strategy.preprocess_data(df)
    metrics = strategy.run(processed)

    trade_log_df = pd.DataFrame(strategy.trade_log)
    trade_log_path = f"{args.output_dir}/cah_v2_trades.csv"
    trade_log_df.to_csv(trade_log_path, index=False)

    equity_df = pd.DataFrame(strategy.equity_curve).set_index("timestamp")
    benchmark = build_benchmark(processed, strategy.initial_capital, strategy.fee_rate)

    plt.figure(figsize=(12, 6))
    plt.plot(equity_df.index, equity_df["equity"], label="CAH v2 Equity")
    plt.plot(processed.index, benchmark, label="Buy & Hold", linestyle="--")
    plt.title("CAH v2 Equity Curve vs Benchmark")
    plt.xlabel("Time")
    plt.ylabel("Equity (KRW)")
    plt.legend()
    plt.tight_layout()
    plot_path = f"{args.output_dir}/cah_v2_equity.png"
    plt.savefig(plot_path)
    plt.close()

    versioned_path = f"{args.output_dir}/cah_strategy_{VERSION_TAG}_{datetime.utcnow().strftime('%Y%m%d')}.py"
    with open(__file__, "r", encoding="utf-8") as src_handle:
        with open(versioned_path, "w", encoding="utf-8") as dst_handle:
            dst_handle.write(src_handle.read())

    final_equity = strategy.final_equity if strategy.final_equity is not None else equity_df["equity"].iloc[-1]
    total_trades = len(strategy.closed_pnls)
    wins = int(np.sum(np.array(strategy.closed_pnls) > 0))
    losses = total_trades - wins
    avg_win = float(np.mean([pnl for pnl in strategy.closed_pnls if pnl > 0])) if wins else 0.0
    avg_loss = float(np.mean([pnl for pnl in strategy.closed_pnls if pnl <= 0])) if losses else 0.0
    telegram_bot.send_message(
        "[BACKTEST COMPLETE] "
        f"Return: {metrics['total_return_pct']:.2f}%, "
        f"Win Rate: {metrics['win_rate_pct']:.2f}%, "
        f"MDD: {metrics['mdd_pct']:.2f}% ({metrics['mdd_krw']:,.0f} KRW), "
        f"Final Equity: {final_equity:,.0f} KRW, "
        f"Trades: {total_trades} (W:{wins}/L:{losses}), "
        f"Avg Win: {avg_win:,.0f} KRW, Avg Loss: {avg_loss:,.0f} KRW, "
        f"Max Exposure: {strategy.max_exposure:,.0f} KRW"
    )

    summary_path = f"{args.output_dir}/cah_v2_telegram_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(telegram_bot.messages))
        handle.write("\n")

    print("Performance Metrics")
    print(f"Total Return: {metrics['total_return_pct']:.2f}%")
    print(f"Win Rate: {metrics['win_rate_pct']:.2f}%")
    print(f"MDD: {metrics['mdd_pct']:.2f}%")
    print(f"Trade log saved to: {trade_log_path}")
    print(f"Equity curve saved to: {plot_path}")
    print(f"Telegram summary saved to: {summary_path}")
    print(f"Versioned strategy saved to: {versioned_path}")


if __name__ == "__main__":
    main()
