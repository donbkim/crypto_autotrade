from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .telegram_bot import TelegramBot


@dataclass
class Position:
    entry_price: float
    qty: float
    entry_fee: float
    timestamp: pd.Timestamp
    layer_num: int
    highest_price: float


class BacktestEngine:
    def __init__(
        self,
        telegram_bot: TelegramBot,
        initial_capital: float = 10_000_000,
        entry_pct: float = 0.10,
        max_positions: int = 10,
        fee_rate: float = 0.0005,
        notify_trades: bool = False,
        notify_risk: bool = True,
        rsi_threshold: float = 28.0,
        rsi_threshold_s: float | None = None,
        rsi_threshold_n: float | None = None,
        volume_multiplier: float = 1.8,
        zone_b_profit_target: float = 0.015,
        zone_c_stop_loss: float = -0.025,
        time_zone: str = "Asia/Seoul",
        collect_trades: bool = True,
        collect_equity: bool = True,
        enable_circuit_breaker: bool = True,
        enable_regime_eject: bool = False,
        drawdown_halt_pct: float = 0.04,
        zone_w_trading_enabled: bool = False,
    ) -> None:
        self.telegram_bot = telegram_bot
        self.initial_capital = initial_capital
        self.entry_value = initial_capital * entry_pct
        self.max_positions = max_positions
        self.fee_rate = fee_rate
        self.notify_trades = notify_trades
        self.notify_risk = notify_risk
        self.rsi_threshold = rsi_threshold
        self.rsi_threshold_s = rsi_threshold_s
        self.rsi_threshold_n = rsi_threshold_n
        self.volume_multiplier = volume_multiplier
        self.zone_b_profit_target = zone_b_profit_target
        self.zone_c_stop_loss = zone_c_stop_loss
        self.time_zone = time_zone
        self.collect_trades = collect_trades
        self.collect_equity = collect_equity
        self.enable_circuit_breaker = enable_circuit_breaker
        self.enable_regime_eject = enable_regime_eject
        self.drawdown_halt_pct = drawdown_halt_pct
        self.zone_w_trading_enabled = zone_w_trading_enabled

        self.cash = initial_capital
        self.positions: List[Position] = []
        self.trade_log: List[Dict[str, object]] = []
        self.equity_curve: List[Dict[str, object]] = []
        self.closed_pnls: List[float] = []
        self.last_buy_timestamp: Optional[pd.Timestamp] = None
        self.is_paused = False
        self.consecutive_losses = 0
        self.peak_equity = initial_capital
        self.pause_start: Optional[pd.Timestamp] = None
        self.pause_periods: List[tuple[pd.Timestamp, pd.Timestamp]] = []
        self.pause_events: List[Dict[str, object]] = []

    @staticmethod
    def _weighted_average_price(positions: List[Position]) -> float:
        total_qty = sum(pos.qty for pos in positions)
        if total_qty == 0:
            return 0.0
        weighted_sum = sum(pos.entry_price * pos.qty for pos in positions)
        return weighted_sum / total_qty

    def _format_time(self, timestamp: pd.Timestamp) -> str:
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        try:
            timestamp = timestamp.tz_convert(self.time_zone)
        except (TypeError, ValueError):
            pass
        return timestamp.strftime("%Y-%m-%d %H:%M")

    @staticmethod
    def _max_drawdown(equity: pd.Series) -> float:
        running_max = equity.cummax()
        drawdown = (equity - running_max) / running_max
        return drawdown.min()

    @staticmethod
    def _annualization_factor(index: pd.Index) -> float:
        if len(index) < 2:
            return 0.0
        deltas = index.to_series().diff().dropna()
        seconds = deltas.dt.total_seconds()
        if seconds.empty:
            return 0.0
        median_seconds = float(seconds.median())
        if median_seconds <= 0:
            return 0.0
        periods_per_year = (365 * 24 * 60 * 60) / median_seconds
        return float(np.sqrt(periods_per_year))

    @staticmethod
    def _profit_factor(pnls: List[float]) -> float:
        profits = sum(pnl for pnl in pnls if pnl > 0)
        losses = abs(sum(pnl for pnl in pnls if pnl < 0))
        if losses == 0:
            return 0.0
        return profits / losses

    def _log_trade(
        self,
        timestamp: pd.Timestamp,
        action: str,
        price: float,
        pnl: float,
        reason: str,
        qty: float | None = None,
        entry_price: float | None = None,
    ) -> None:
        if not self.collect_trades:
            return
        self.trade_log.append(
            {
                "timestamp": timestamp,
                "action": action,
                "price": price,
                "pnl": pnl,
                "reason": reason,
                "qty": qty,
                "entry_price": entry_price,
            }
        )

    def _buy(self, timestamp: pd.Timestamp, price: float, rsi: float) -> None:
        fee = self.entry_value * self.fee_rate
        total_cost = self.entry_value + fee
        if self.cash < total_cost:
            return
        qty = self.entry_value / price
        layer_num = len(self.positions) + 1
        self.cash -= total_cost
        self.positions.append(
            Position(
                entry_price=price,
                qty=qty,
                entry_fee=fee,
                timestamp=timestamp,
                layer_num=layer_num,
                highest_price=price,
            )
        )
        self.last_buy_timestamp = timestamp
        self._log_trade(timestamp, "BUY", price, 0.0, "진입", qty=qty, entry_price=price)
        time_str = self._format_time(timestamp)
        if self.notify_trades:
            self.telegram_bot.send_message(
                f"🔵 [매수] {time_str} | ₩{price:,.0f} | {qty:.6f} BTC | Layer #{layer_num}"
            )

    def _sell_position(self, timestamp: pd.Timestamp, price: float, position: Position, reason: str) -> None:
        proceeds = position.qty * price
        exit_fee = proceeds * self.fee_rate
        pnl = proceeds - (position.qty * position.entry_price) - position.entry_fee - exit_fee
        pnl_pct = (pnl / (position.entry_price * position.qty)) * 100.0
        self.cash += proceeds - exit_fee
        self.closed_pnls.append(pnl)
        self._update_loss_streak(pnl)
        self._log_trade(
            timestamp,
            "SELL_PARTIAL",
            price,
            pnl,
            reason,
            qty=position.qty,
            entry_price=position.entry_price,
        )
        time_str = self._format_time(timestamp)
        pnl_sign = "+" if pnl >= 0 else "-"
        pnl_value = abs(pnl)
        pnl_pct_value = abs(pnl_pct)
        if self.notify_trades:
            self.telegram_bot.send_message(
                f"🔴 [매도] {time_str} | ₩{price:,.0f} | Layer #{position.layer_num}\n"
                f"💰 손익: {pnl_sign}₩{pnl_value:,.0f} ({pnl_sign}{pnl_pct_value:.2f}%)\n"
                f"📋 원인: {reason}"
            )

    def _sell_all(self, timestamp: pd.Timestamp, price: float, reason: str) -> None:
        total_pnl = 0.0
        for position in list(self.positions):
            proceeds = position.qty * price
            exit_fee = proceeds * self.fee_rate
            pnl = proceeds - (position.qty * position.entry_price) - position.entry_fee - exit_fee
            total_pnl += pnl
            self.cash += proceeds - exit_fee
            self.closed_pnls.append(pnl)
            self._update_loss_streak(pnl)
            self._log_trade(
                timestamp,
                "SELL_PARTIAL",
                price,
                pnl,
                reason,
                qty=position.qty,
                entry_price=position.entry_price,
            )
            pnl_pct = (pnl / (position.entry_price * position.qty)) * 100.0
            time_str = self._format_time(timestamp)
            pnl_sign = "+" if pnl >= 0 else "-"
            pnl_value = abs(pnl)
            pnl_pct_value = abs(pnl_pct)
            if self.notify_trades:
                self.telegram_bot.send_message(
                    f"🔴 [매도] {time_str} | ₩{price:,.0f} | Layer #{position.layer_num}\n"
                    f"💰 손익: {pnl_sign}₩{pnl_value:,.0f} ({pnl_sign}{pnl_pct_value:.2f}%)\n"
                    f"📋 원인: {reason}"
                )
        self.positions.clear()
        self._log_trade(timestamp, "SELL_ALL", price, total_pnl, reason)

    def _update_loss_streak(self, pnl: float) -> None:
        if pnl < 0:
            self.consecutive_losses += 1
        elif pnl > 0:
            self.consecutive_losses = 0

    def _trigger_pause(self, timestamp: pd.Timestamp, price: float, reason: str) -> None:
        if self.positions:
            self._sell_all(timestamp, price, reason)
        self.is_paused = True
        self.pause_start = timestamp
        self.pause_events.append({"timestamp": timestamp, "action": "HALT", "reason": reason})
        if self.notify_risk:
            self.telegram_bot.send_message("⛔ [위험 감지] 거래를 일시 중지합니다. (누적 손실 과다)")

    def _resume_trading(self, timestamp: pd.Timestamp) -> None:
        self.is_paused = False
        self.consecutive_losses = 0
        self.peak_equity = self.cash
        if self.pause_start is not None:
            self.pause_periods.append((self.pause_start, timestamp))
        self.pause_start = None
        self.pause_events.append({"timestamp": timestamp, "action": "RESUME", "reason": "시장 회복"})
        if self.notify_risk:
            self.telegram_bot.send_message("✅ [장세 회복] 거래를 재개합니다. (Zone N 진입)")

    def run(self, df: pd.DataFrame) -> Dict[str, object]:
        running_max = self.initial_capital
        min_drawdown = 0.0
        for row in df.itertuples():
            zone = getattr(row, "daily_zone", None)
            if pd.isna(zone):
                continue

            timestamp = row.Index
            price = float(row.close)
            weighted_avg = self._weighted_average_price(self.positions)
            daily_sma_5 = getattr(row, "daily_sma_5", np.nan)
            daily_sma_20 = getattr(row, "daily_sma_20", np.nan)
            daily_mid = getattr(row, "daily_mid", np.nan)

            position_value = sum(pos.qty * price for pos in self.positions)
            equity = self.cash + position_value
            if equity > self.peak_equity:
                self.peak_equity = equity

            if self.enable_circuit_breaker and self.is_paused:
                if not pd.isna(daily_sma_20) and price > float(daily_sma_20):
                    self._resume_trading(timestamp)
                else:
                    if self.collect_equity:
                        self.equity_curve.append({"timestamp": timestamp, "equity": equity})
                    continue

            if self.enable_circuit_breaker and self.peak_equity > 0:
                drawdown = (equity - self.peak_equity) / self.peak_equity
                if drawdown < -abs(self.drawdown_halt_pct):
                    self._trigger_pause(
                        timestamp,
                        price,
                        f"MDD {abs(self.drawdown_halt_pct) * 100:.1f}% 초과",
                    )
                    if self.collect_equity:
                        self.equity_curve.append({"timestamp": timestamp, "equity": self.cash})
                    continue

            if self.positions:
                if (
                    self.enable_regime_eject
                    and self.zone_w_trading_enabled
                    and zone == "W"
                    and not pd.isna(daily_mid)
                ):
                    if price < float(daily_mid):
                        self._sell_all(timestamp, price, "존W 강제 청산")
                        if self.collect_equity:
                            self.equity_curve.append({"timestamp": timestamp, "equity": self.cash})
                        continue
                if zone == "S" and weighted_avg > 0:
                    for position in list(self.positions):
                        position.highest_price = max(position.highest_price, price)
                        current_profit = (price - position.entry_price) / position.entry_price
                        drop_from_peak = (price - position.highest_price) / position.highest_price
                        if current_profit >= 0.03 and drop_from_peak <= -0.01:
                            self.positions.remove(position)
                            self._sell_position(timestamp, price, position, "존S 트레일링 스탑")
                    if (price - weighted_avg) / weighted_avg < -0.05:
                        self._sell_all(timestamp, price, "존S 손절")
                    if not pd.isna(daily_sma_5) and price < float(daily_sma_5):
                        self._sell_all(timestamp, price, "존S 추세 이탈")
                elif zone == "W" and weighted_avg > 0:
                    if (price - weighted_avg) / weighted_avg < self.zone_c_stop_loss:
                        self._sell_all(timestamp, price, "존W 손절")

            if zone == "N":
                for position in list(self.positions):
                    profit = (price - position.entry_price) / position.entry_price
                    if profit >= self.zone_b_profit_target:
                        self.positions.remove(position)
                        self._sell_position(timestamp, price, position, "존N 익절")
            elif zone == "W":
                for position in list(self.positions):
                    profit = (price - position.entry_price) / position.entry_price
                    if profit >= 0.008:
                        self.positions.remove(position)
                        self._sell_position(timestamp, price, position, "존W 익절")

            if (
                len(self.positions) < self.max_positions
                and self.last_buy_timestamp != timestamp
                and (zone != "W" or self.zone_w_trading_enabled)
                and not pd.isna(row.bb_lower)
                and not pd.isna(row.rsi_14)
                and not pd.isna(row.vol_sma_20)
                and price < row.bb_lower
                and row.rsi_14 < (
                    self.rsi_threshold_s
                    if zone == "S" and self.rsi_threshold_s is not None
                    else self.rsi_threshold_n
                    if zone == "N" and self.rsi_threshold_n is not None
                    else self.rsi_threshold
                )
                and row.volume > self.volume_multiplier * row.vol_sma_20
            ):
                self._buy(timestamp, price, row.rsi_14)

            if self.enable_circuit_breaker and self.consecutive_losses >= 3 and not self.is_paused:
                self._trigger_pause(timestamp, price, "연속 손실 3회")

            position_value = sum(pos.qty * price for pos in self.positions)
            equity = self.cash + position_value
            if self.collect_equity:
                self.equity_curve.append({"timestamp": timestamp, "equity": equity})
            else:
                if equity > running_max:
                    running_max = equity
                if running_max > 0:
                    drawdown = (equity - running_max) / running_max
                    if drawdown < min_drawdown:
                        min_drawdown = drawdown

        if self.positions:
            last_row = df.iloc[-1]
            self._sell_all(last_row.name, float(last_row["close"]), "기간 종료 청산")
            if self.collect_equity:
                self.equity_curve.append({"timestamp": last_row.name, "equity": self.cash})
            else:
                if self.cash > running_max:
                    running_max = self.cash
                if running_max > 0:
                    drawdown = (self.cash - running_max) / running_max
                    if drawdown < min_drawdown:
                        min_drawdown = drawdown

        start_equity = float(self.initial_capital)
        if self.collect_equity and self.equity_curve:
            equity_series = pd.Series(
                [point["equity"] for point in self.equity_curve],
                index=pd.to_datetime([point["timestamp"] for point in self.equity_curve], utc=True),
            )
            end_equity = float(equity_series.iloc[-1])
        else:
            equity_series = pd.Series(dtype="float64")
            end_equity = float(self.cash)
        total_return_pct = (end_equity / start_equity - 1.0) * 100.0
        total_return_krw = end_equity - start_equity
        win_rate = 0.0
        if self.closed_pnls:
            win_rate = (np.sum(np.array(self.closed_pnls) > 0) / len(self.closed_pnls)) * 100.0
        if self.collect_equity and not equity_series.empty:
            mdd_pct = self._max_drawdown(equity_series) * 100.0
            ann_factor = self._annualization_factor(equity_series.index)
            returns = equity_series.pct_change().dropna()
            if not returns.empty and returns.std() != 0 and ann_factor > 0:
                sharpe = (returns.mean() / returns.std()) * ann_factor
            else:
                sharpe = 0.0
            days = (equity_series.index[-1] - equity_series.index[0]).total_seconds() / (24 * 60 * 60)
            if days > 0:
                cagr = (end_equity / start_equity) ** (365.0 / days) - 1.0
            else:
                cagr = 0.0
        else:
            mdd_pct = min_drawdown * 100.0
            sharpe = 0.0
            cagr = 0.0
        profit_factor = self._profit_factor(self.closed_pnls)
        avg_trade = float(np.mean(self.closed_pnls)) if self.closed_pnls else 0.0
        # 단순 스코어: 수익률과 리스크를 함께 반영하는 참고 지표
        score = total_return_pct + (win_rate / 100.0) * 10.0 - abs(mdd_pct)
        if self.enable_circuit_breaker and self.is_paused and self.pause_start is not None:
            self.pause_periods.append((self.pause_start, df.index[-1]))

        return {
            "trade_log": self.trade_log,
            "equity_curve": self.equity_curve,
            "pause_periods": self.pause_periods,
            "pause_events": self.pause_events,
            "start_equity": start_equity,
            "end_equity": end_equity,
            "total_return_pct": total_return_pct,
            "total_return_krw": total_return_krw,
            "cagr_pct": cagr * 100.0,
            "sharpe": float(sharpe),
            "mdd_pct": mdd_pct,
            "num_trades": len(self.closed_pnls),
            "win_rate_pct": win_rate,
            "profit_factor": profit_factor,
            "avg_trade": avg_trade,
            "score": score,
        }
