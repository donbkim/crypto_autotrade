import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from matplotlib import font_manager

BACKTEST_MODE = True


class TelegramBot:
    def __init__(self, token: str, chat_id: str, backtest_mode: bool = True) -> None:
        self.token = token
        self.chat_id = chat_id
        self.backtest_mode = backtest_mode

    def send_message(self, msg: str) -> None:
        if self.backtest_mode:
            print(f"[텔레그램 모의] {msg}")
            return
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        payload = {"chat_id": self.chat_id, "text": msg}
        try:
            requests.post(url, data=payload, timeout=10)
        except requests.RequestException as exc:
            print(f"[TelegramBot] Failed to send message: {exc}")


@dataclass
class Position:
    entry_price: float
    qty: float
    entry_fee: float
    timestamp: pd.Timestamp


class DataProcessor:
    def __init__(self, csv_path: str) -> None:
        self.csv_path = csv_path

    @staticmethod
    def _bollinger_bands(series: pd.Series, window: int, num_std: float) -> pd.DataFrame:
        ma = series.rolling(window=window, min_periods=window).mean()
        std = series.rolling(window=window, min_periods=window).std()
        upper = ma + num_std * std
        lower = ma - num_std * std
        return pd.DataFrame({"bb_mid": ma, "bb_upper": upper, "bb_lower": lower})

    def load_minute_data(self) -> pd.DataFrame:
        df = pd.read_csv(self.csv_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").set_index("timestamp")
        return df

    def build_daily_regime(self, minute_df: pd.DataFrame) -> pd.DataFrame:
        daily = minute_df.resample("1D").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        )
        bb = self._bollinger_bands(daily["close"], window=20, num_std=2)
        daily["bb_mid"] = bb["bb_mid"]
        daily["bb_upper"] = bb["bb_upper"]
        daily["bb_lower"] = bb["bb_lower"]
        daily["sma_20"] = daily["close"].rolling(window=20, min_periods=20).mean()

        zones = []
        for _, row in daily.iterrows():
            if pd.isna(row["bb_mid"]) or pd.isna(row["bb_upper"]):
                zones.append(np.nan)
            elif row["close"] > row["bb_upper"]:
                zones.append("A")
            elif row["close"] > row["bb_mid"]:
                zones.append("B")
            else:
                zones.append("C")
        daily["zone"] = zones
        return daily

    @staticmethod
    def _best_window(zone_series: pd.Series, target_zone: str, min_days: int, max_days: int) -> Tuple[pd.Timestamp, pd.Timestamp]:
        best_score = -1
        best_window: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None
        for window in range(min_days, max_days + 1):
            for start_idx in range(0, len(zone_series) - window + 1):
                window_slice = zone_series.iloc[start_idx : start_idx + window]
                score = int((window_slice == target_zone).sum())
                if score > best_score:
                    best_score = score
                    best_window = (window_slice.index[0], window_slice.index[-1])
        if best_window is None:
            raise ValueError(f"Unable to find window for zone {target_zone}")
        return best_window

    def extract_scenarios(
        self,
        minute_df: pd.DataFrame,
        daily_df: pd.DataFrame,
        min_days: int = 5,
        max_days: int = 7,
    ) -> Dict[str, Tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame]]:
        daily_valid = daily_df.dropna(subset=["zone"])
        scenarios = {}
        for zone in ["A", "B", "C"]:
            start, end = self._best_window(daily_valid["zone"], zone, min_days, max_days)
            start_ts = pd.Timestamp(start)
            end_ts = pd.Timestamp(end)
            if start_ts.tzinfo is None:
                start_ts = start_ts.tz_localize("UTC")
            else:
                start_ts = start_ts.tz_convert("UTC")
            if end_ts.tzinfo is None:
                end_ts = end_ts.tz_localize("UTC")
            else:
                end_ts = end_ts.tz_convert("UTC")
            end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)
            scenario_df = minute_df.loc[start_ts:end_ts].copy()
            scenarios[zone] = (start_ts, end_ts, scenario_df)
        return scenarios


class BacktestEngine:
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
        self.positions: List[Position] = []
        self.closed_pnls: List[float] = []
        self.last_buy_timestamp: Optional[pd.Timestamp] = None
        self.equity_curve: List[Dict[str, float]] = []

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

    def _weighted_average_price(self) -> float:
        total_qty = sum(pos.qty for pos in self.positions)
        if total_qty == 0:
            return 0.0
        weighted_sum = sum(pos.entry_price * pos.qty for pos in self.positions)
        return weighted_sum / total_qty

    def prepare_data(self, df: pd.DataFrame, daily_df: pd.DataFrame) -> pd.DataFrame:
        minute_bb = self._bollinger_bands(df["close"], window=20, num_std=2)
        df["bb_mid"] = minute_bb["bb_mid"]
        df["bb_upper"] = minute_bb["bb_upper"]
        df["bb_lower"] = minute_bb["bb_lower"]
        df["rsi_14"] = self._rsi(df["close"], window=14)
        df["vol_sma_20"] = df["volume"].rolling(window=20, min_periods=20).mean()

        daily_indicators = (
            daily_df[["bb_mid", "bb_upper", "sma_20", "zone"]]
            .shift(1)
            .rename(
                columns={
                    "bb_mid": "daily_bb_mid",
                    "bb_upper": "daily_bb_upper",
                    "sma_20": "daily_sma_20",
                }
            )
            .reset_index()
        )
        df = df.reset_index()
        df = pd.merge_asof(df, daily_indicators, on="timestamp", direction="backward")
        return df.set_index("timestamp")

    def _log_buy(self, timestamp: pd.Timestamp, price: float, rsi: float) -> None:
        self.telegram_bot.send_message(f"[매수] 가격: {price:.2f}, RSI: {rsi:.2f}")

    def _log_sell(self, timestamp: pd.Timestamp, price: float, pnl: float, reason: str) -> None:
        self.telegram_bot.send_message(f"[매도] 가격: {price:.2f}, 손익: {pnl:,.0f}, 사유: {reason}")

    def _log_stop(self, timestamp: pd.Timestamp, price: float, reason: str) -> None:
        self.telegram_bot.send_message(f"[손절] 가격: {price:.2f}, 사유: {reason}")

    def _buy(self, timestamp: pd.Timestamp, price: float, rsi: float) -> None:
        fee = self.entry_value * self.fee_rate
        total_cost = self.entry_value + fee
        if self.cash < total_cost:
            return
        qty = self.entry_value / price
        self.cash -= total_cost
        self.positions.append(Position(entry_price=price, qty=qty, entry_fee=fee, timestamp=timestamp))
        self.last_buy_timestamp = timestamp
        self._log_buy(timestamp, price, rsi)

    def _sell_position(self, timestamp: pd.Timestamp, price: float, position: Position, reason: str) -> None:
        proceeds = position.qty * price
        exit_fee = proceeds * self.fee_rate
        pnl = proceeds - (position.qty * position.entry_price) - position.entry_fee - exit_fee
        self.cash += proceeds - exit_fee
        self.closed_pnls.append(pnl)
        self._log_sell(timestamp, price, pnl, reason)

    def _sell_all(self, timestamp: pd.Timestamp, price: float, reason: str) -> None:
        for position in list(self.positions):
            proceeds = position.qty * price
            exit_fee = proceeds * self.fee_rate
            pnl = proceeds - (position.qty * position.entry_price) - position.entry_fee - exit_fee
            self.cash += proceeds - exit_fee
            self.closed_pnls.append(pnl)
        self.positions.clear()
        self._log_stop(timestamp, price, reason)

    def run(self, df: pd.DataFrame) -> Dict[str, float]:
        for _, row in df.iterrows():
            if pd.isna(row["zone"]):
                continue

            price = row["close"]
            zone = row["zone"]
            weighted_avg = self._weighted_average_price()

            if self.positions:
                if zone == "A":
                    if weighted_avg > 0 and (price - weighted_avg) / weighted_avg < -0.05:
                        self._sell_all(row.name, price, "stop_loss_zone_a")
                elif zone == "B":
                    if not pd.isna(row["daily_sma_20"]) and price < row["daily_sma_20"]:
                        self._sell_all(row.name, price, "stop_loss_zone_b_sma20")
                else:
                    if weighted_avg > 0 and (price - weighted_avg) / weighted_avg < -0.025:
                        self._sell_all(row.name, price, "stop_loss_zone_c")

            if zone == "B" and self.positions:
                for position in list(self.positions):
                    profit = (price - position.entry_price) / position.entry_price
                    if profit >= 0.015 or (not pd.isna(row["bb_upper"]) and price >= row["bb_upper"]):
                        self.positions.remove(position)
                        self._sell_position(row.name, price, position, "take_profit_zone_b")
            elif zone == "C" and self.positions:
                for position in list(self.positions):
                    profit = (price - position.entry_price) / position.entry_price
                    if profit >= 0.008:
                        self.positions.remove(position)
                        self._sell_position(row.name, price, position, "take_profit_zone_c")

            if (
                self.positions is not None
                and len(self.positions) < self.max_positions
                and self.last_buy_timestamp != row.name
                and not pd.isna(row["bb_lower"])
                and not pd.isna(row["rsi_14"])
                and not pd.isna(row["vol_sma_20"])
                and price <= row["bb_lower"]
                and row["rsi_14"] < 28.0
                and row["volume"] > 1.8 * row["vol_sma_20"]
            ):
                self._buy(row.name, price, row["rsi_14"])

            position_value = sum(pos.qty * price for pos in self.positions)
            equity = self.cash + position_value
            self.equity_curve.append({"timestamp": row.name, "equity": equity})

        if self.positions:
            last_row = df.iloc[-1]
            self._sell_all(last_row.name, last_row["close"], "end_of_period")
            self.equity_curve.append({"timestamp": last_row.name, "equity": self.cash})

        equity_series = pd.Series([point["equity"] for point in self.equity_curve])
        total_return = (equity_series.iloc[-1] / self.initial_capital - 1.0) * 100.0
        total_return_krw = equity_series.iloc[-1] - self.initial_capital
        win_rate = 0.0
        if self.closed_pnls:
            win_rate = (np.sum(np.array(self.closed_pnls) > 0) / len(self.closed_pnls)) * 100.0
        mdd = self._max_drawdown(equity_series) * 100.0
        return {
            "total_return_pct": total_return,
            "total_return_krw": total_return_krw,
            "win_rate_pct": win_rate,
            "mdd_pct": mdd,
            "num_trades": len(self.closed_pnls),
        }


def setup_korean_font() -> None:
    preferred_fonts = ["NanumGothic", "AppleGothic", "Malgun Gothic"]
    available_names = set()
    for path in font_manager.findSystemFonts():
        try:
            name = font_manager.FontProperties(fname=path).get_name()
            available_names.add(name)
        except (RuntimeError, ValueError):
            continue
    for font_name in preferred_fonts:
        if font_name in available_names:
            plt.rcParams["font.family"] = font_name
            break
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    parser = argparse.ArgumentParser(description="CAH Strategy v2 Scenario Backtest")
    parser.add_argument(
        "--data",
        default="KRWBTC_1m_2025-06-11_2026-01-11.csv",
        help="CSV file with minute OHLCV data",
    )
    parser.add_argument("--token", default="YOUR_TOKEN", help="Telegram bot token")
    parser.add_argument("--chat-id", default="YOUR_CHAT_ID", help="Telegram chat id")
    parser.add_argument("--output", default="outputs/cah_v2_scenarios.png", help="Plot output path")
    args = parser.parse_args()
    setup_korean_font()

    processor = DataProcessor(args.data)
    minute_df = processor.load_minute_data()
    daily_df = processor.build_daily_regime(minute_df)
    scenarios = processor.extract_scenarios(minute_df, daily_df)

    print("선택된 시나리오 구간 (UTC):")
    for zone, (start, end, _) in scenarios.items():
        print(f"Zone {zone}: {start.date()} ~ {end.date()}")

    results = {}
    equity_curves = {}
    price_series = {}
    for zone, (start, end, scenario_df) in scenarios.items():
        bot = TelegramBot(args.token, args.chat_id, backtest_mode=BACKTEST_MODE)
        engine = BacktestEngine(
            initial_capital=10_000_000,
            entry_pct=0.10,
            max_positions=10,
            fee_rate=0.0005,
            telegram_bot=bot,
        )
        prepared = engine.prepare_data(scenario_df.copy(), daily_df)
        metrics = engine.run(prepared)
        results[zone] = metrics
        equity_curves[zone] = pd.DataFrame(engine.equity_curve).set_index("timestamp")
        price_series[zone] = prepared["close"]

        print(f"\n시나리오 Zone {zone} 리포트")
        print(f"총 수익: {metrics['total_return_krw']:,.0f} KRW ({metrics['total_return_pct']:.2f}%)")
        print(f"승률: {metrics['win_rate_pct']:.2f}%")
        print(f"MDD: {metrics['mdd_pct']:.2f}%")
        print(f"거래 횟수: {metrics['num_trades']}")
        bot.send_message(
            "[백테스트 종료] "
            f"Zone {zone}, "
            f"총 수익: {metrics['total_return_krw']:,.0f} KRW ({metrics['total_return_pct']:.2f}%), "
            f"승률: {metrics['win_rate_pct']:.2f}%, "
            f"MDD: {metrics['mdd_pct']:.2f}%, "
            f"거래: {metrics['num_trades']}건"
        )

    print("\n전체 시나리오 요약")
    for zone in ["A", "B", "C"]:
        metrics = results[zone]
        print(
            f"Zone {zone} | "
            f"총 수익 {metrics['total_return_krw']:,.0f} KRW "
            f"({metrics['total_return_pct']:.2f}%), "
            f"승률 {metrics['win_rate_pct']:.2f}%, "
            f"MDD {metrics['mdd_pct']:.2f}%, "
            f"거래 {metrics['num_trades']}건"
        )

    if BACKTEST_MODE:
        summary_msg = (
            "[전체 백테스트 요약] "
            + " / ".join(
                [
                    f"Zone {zone}: {results[zone]['total_return_krw']:,.0f} KRW "
                    f"({results[zone]['total_return_pct']:.2f}%), "
                    f"승률 {results[zone]['win_rate_pct']:.2f}%, "
                    f"MDD {results[zone]['mdd_pct']:.2f}%, "
                    f"거래 {results[zone]['num_trades']}건"
                    for zone in ["A", "B", "C"]
                ]
            )
        )
        print(f"[텔레그램 모의] {summary_msg}")

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    for idx, zone in enumerate(["A", "B", "C"]):
        ax = axes[idx]
        ax.plot(price_series[zone].index, price_series[zone].values, label="Price", color="tab:blue", alpha=0.6)
        ax2 = ax.twinx()
        ax2.plot(
            equity_curves[zone].index,
            equity_curves[zone]["equity"].values,
            label="Equity",
            color="tab:orange",
        )
        ax.set_title(f"Zone {zone}: 가격 vs 자산곡선")
        ax.set_ylabel("Price")
        ax2.set_ylabel("Equity (KRW)")
        ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(args.output)
    plt.close()
    print(f"결과 그래프 저장 경로: {args.output}")
    print(f"결과 폴더: {Path(args.output).parent}")


if __name__ == "__main__":
    main()
