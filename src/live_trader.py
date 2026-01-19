from __future__ import annotations

import logging
from pathlib import Path
import time
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from .backtester import (
    BrokerConfig,
    Lot,
    _close_lot,
    _lot_fast_stop,
    _lot_gate_price,
    _size_by_cash,
    _compute_r,
)
from .visualization.live_dashboard import LiveDashboard
from .exchanges.upbit import UpbitClient, UpbitOrder
from .strategies.regime_live import RegimeStrategy, RegimeStrategyParams
from .telegram_bot import send_message, send_photo

logger = logging.getLogger(__name__)


@dataclass
class LiveTraderConfig:
    market: str
    interval_minutes: int
    quote_currency: str = "KRW"
    min_order_value: float = 5000.0
    trade_log_path: Path = field(default_factory=lambda: Path("outputs/live/trades_BTC.csv"))
    open_lots_path: Path = field(default_factory=lambda: Path("outputs/live/open_lots_BTC.csv"))
    history_window_minutes: int = 24 * 60
    strong_market_use_alt_exit: bool = True
    strong_market_take_profit_pct: float = 10.0
    take_profit_pct: float = 0.0
    stop_loss_pct: float = 0.0
    strategy_meta: Dict[str, Any] = field(default_factory=dict)
    zone_w_trading_enabled: bool = False
    golden_mode: bool = False
    golden_entry_pct: float = 0.10
    golden_max_positions: int = 10
    zone_n_profit_target: float = 0.015
    zone_w_stop_loss: float = -0.008
    rsi_threshold_s: Optional[float] = None
    rsi_threshold_n: Optional[float] = None


class LiveTrader:
    def __init__(
        self,
        client: UpbitClient,
        strategy: RegimeStrategy,
        broker_cfg: BrokerConfig,
        live_cfg: LiveTraderConfig,
        dashboard: Optional[LiveDashboard] = None,
    ) -> None:
        self.client = client
        self.strategy = strategy
        self.broker_cfg = broker_cfg
        self.live_cfg = live_cfg
        self.strong_market_use_alt_exit = bool(getattr(live_cfg, 'strong_market_use_alt_exit', True))
        strong_market_take_profit_pct = max(float(getattr(live_cfg, 'strong_market_take_profit_pct', 10.0)), 0.0)
        self.strong_market_take_profit_pct = strong_market_take_profit_pct
        self.strong_market_take_profit_ratio = strong_market_take_profit_pct / 100.0
        self.take_profit_ratio = max(float(getattr(live_cfg, 'take_profit_pct', 0.0)), 0.0) / 100.0
        self.stop_loss_ratio = max(float(getattr(live_cfg, 'stop_loss_pct', 0.0)), 0.0) / 100.0
        self.strategy_meta = dict(getattr(live_cfg, 'strategy_meta', {}) or {})
        self.market_strong_active = False
        self.trading_paused = False
        self.last_zone: Optional[str] = None
        self.allow_zone_notifications: bool = False
        self.lots: List[Lot] = []
        self.trade_seq = 0
        self.last_processed: Optional[pd.Timestamp] = None
        self.last_buy_timestamp: Optional[pd.Timestamp] = None
        self._allowed_markets: Optional[set[str]] = None
        self.last_signal: Optional[Dict[str, object]] = None
        self.total_equity_override: Optional[float] = None
        self.total_cash_override: Optional[float] = None
        try:
            self.latest_cash = client.get_balance(live_cfg.quote_currency)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to fetch initial balance: %s", exc)
            self.latest_cash = broker_cfg.initial_cash
        self.trades: List[dict] = []
        self.dashboard = dashboard
        self.log_path = live_cfg.trade_log_path
        self.history = pd.DataFrame()
        self.open_lots_path = live_cfg.open_lots_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.open_lots_path.parent.mkdir(parents=True, exist_ok=True)
        market_parts = live_cfg.market.split('-')
        if len(market_parts) != 2:
            raise ValueError(f"Unexpected market format: {live_cfg.market}")
        self.market_quote, self.market_base = market_parts[0], market_parts[1]
        self.dashboard_extra_assets: List[Dict[str, object]] = []

        self._load_state()

    # ------------------------------------------------------------------
    def step(self, candles: pd.DataFrame) -> Optional[pd.Timestamp]:
        df = candles.copy()
        rows_override = getattr(self.live_cfg, 'history_window', None)
        if rows_override is not None and rows_override > 0:
            max_rows = int(rows_override)
        else:
            window_minutes = getattr(self.live_cfg, 'history_window_minutes', 24 * 60) or (24 * 60)
            window_minutes = max(int(window_minutes), self.live_cfg.interval_minutes)
            max_rows = max(2, (window_minutes + self.live_cfg.interval_minutes - 1) // self.live_cfg.interval_minutes)
        if len(df) > max_rows:
            df = df.iloc[-max_rows:]
        self.history = df
        self.strategy.update_history(df)
        signal = self.strategy.evaluate()
        if not signal.get("ready"):
            if signal.get("reason") != "already_processed":
                logger.debug("Signal not ready: %s", signal.get("reason"))
            return None
        if logger.isEnabledFor(logging.DEBUG) and signal.get("exit_conditions") is None:
            logger.debug("Signal missing exit_conditions; keys=%s payload=%s", list(signal.keys()), signal)

        ts: pd.Timestamp = signal["timestamp"]
        self.last_signal = signal
        if self.last_processed is not None and ts <= self.last_processed:
            return None

        candle = candles.loc[ts]
        indicator = signal.get("indicator")

        analysis_data: Dict[str, Any] = signal.get("analysis") or {}
        market_strong_flag = bool(analysis_data.get('market_strong', False))
        self.market_strong_active = market_strong_flag
        close_now = float(candle['close'])

        logger.info(
            "[%s] close=%.2f entry=%s exit=%s lots=%d",
            ts,
            close_now,
            signal['long_entry'],
            signal['long_exit'],
            len(self.lots),
        )

        fifteen_min_price = None
        if indicator is not None and 'fifteen_min_price' in indicator and not pd.isna(indicator['fifteen_min_price']):
            fifteen_min_price = float(indicator['fifteen_min_price'])
        elif not self.history.empty:
            fifteen_min_price = float(self.history['close'].iloc[0])

        self._update_lot_state(candle, ts, fifteen_min_price)

        if self.live_cfg.golden_mode:
            zone = self._resolve_zone(indicator, close_now)
            weighted_avg = None
            total_qty = sum(lot.qty for lot in self.lots if lot.side == 'long')
            if total_qty > 0:
                weighted_avg = sum(lot.entry_price * lot.qty for lot in self.lots if lot.side == 'long') / total_qty
            daily = self.history.resample('1D').agg(close=('close', 'last')).dropna()
            daily_sma_5 = None
            if not daily.empty:
                daily_sma_5 = daily['close'].rolling(window=5, min_periods=5).mean().shift(1)
                daily_sma_5 = daily_sma_5.reindex(self.history.index.normalize(), method='ffill').iloc[-1]

            if self.lots:
                if zone == "S" and weighted_avg:
                    for lot in list(self.lots):
                        lot.high_price = max(lot.high_price, close_now)
                        current_profit = (close_now - lot.entry_price) / lot.entry_price
                        drop_from_peak = (close_now - lot.high_price) / lot.high_price
                        if current_profit >= 0.03 and drop_from_peak <= -0.01:
                            order = self._market_sell(lot, allow_gate=True)
                            if order is not None:
                                self._finalise_lot(lot, order, ts, reason="ZONE S 트레일링 스탑")
                    if weighted_avg and (close_now - weighted_avg) / weighted_avg < -0.05:
                        self._exit_all_by_price(ts, close_now, reason="ZONE S 손절")
                    if daily_sma_5 is not None and close_now < float(daily_sma_5):
                        self._exit_all_by_price(ts, close_now, reason="ZONE S 추세 이탈")
                elif zone == "W" and weighted_avg:
                    if (close_now - weighted_avg) / weighted_avg < float(self.live_cfg.zone_w_stop_loss):
                        self._exit_all_by_price(ts, close_now, reason="ZONE W 손절")

            if zone == "N":
                for lot in list(self.lots):
                    profit = (close_now - lot.entry_price) / lot.entry_price
                    if profit >= float(self.live_cfg.zone_n_profit_target):
                        order = self._market_sell(lot, allow_gate=True)
                        if order is not None:
                            self._finalise_lot(lot, order, ts, reason="ZONE N 익절")
            elif zone == "W":
                for lot in list(self.lots):
                    profit = (close_now - lot.entry_price) / lot.entry_price
                    if profit >= 0.008:
                        order = self._market_sell(lot, allow_gate=True)
                        if order is not None:
                            self._finalise_lot(lot, order, ts, reason="ZONE W 익절")

            entry_allowed = bool(signal.get("long_entry"))
            if entry_allowed and not getattr(self.live_cfg, "zone_w_trading_enabled", False):
                if zone == "W":
                    entry_allowed = False
            if entry_allowed and indicator is not None:
                rsi_val = indicator.get("rsi")
                if rsi_val is None:
                    rsi_val = indicator.get("rsi_14")
                if rsi_val is not None:
                    if zone == "S" and self.live_cfg.rsi_threshold_s is not None:
                        entry_allowed = float(rsi_val) < float(self.live_cfg.rsi_threshold_s)
                    elif zone == "N" and self.live_cfg.rsi_threshold_n is not None:
                        entry_allowed = float(rsi_val) < float(self.live_cfg.rsi_threshold_n)
            if not self.trading_paused and entry_allowed:
                self._enter_long(candle, ts, indicator)
        else:
            self._apply_take_profit(close_now, ts, market_strong_flag)
            self._apply_take_profit_pct(close_now, ts)
            self._check_upper_band_take_profit(indicator, candle, ts)

            entry_allowed = bool(signal.get("long_entry"))
            if entry_allowed and not getattr(self.live_cfg, "zone_w_trading_enabled", False):
                zone = self._resolve_zone(indicator, close_now)
                if zone == "W":
                    entry_allowed = False
            if entry_allowed and indicator is not None:
                rsi_val = indicator.get("rsi")
                if rsi_val is None:
                    rsi_val = indicator.get("rsi_14")
                if rsi_val is not None:
                    if zone == "S" and self.live_cfg.rsi_threshold_s is not None:
                        entry_allowed = float(rsi_val) < float(self.live_cfg.rsi_threshold_s)
                    elif zone == "N" and self.live_cfg.rsi_threshold_n is not None:
                        entry_allowed = float(rsi_val) < float(self.live_cfg.rsi_threshold_n)
            if not self.trading_paused and entry_allowed:
                self._enter_long(candle, ts, indicator)

            if signal["long_exit"]:
                self._exit_by_signal(ts, fifteen_min_price, close_now, market_strong_flag)

        if logger.isEnabledFor(logging.DEBUG) and indicator is not None:
            rsi_val = indicator.get("rsi")
            bb_lower = indicator.get("bb_lower")
            bb_mid = indicator.get("bb_mid")
            bb_upper = indicator.get("bb_upper")
            logger.debug(
                "조건 점검 %s | close=%.2f rsi=%s bb_lower=%s bb_mid=%s bb_upper=%s entry=%s exit=%s",
                self.live_cfg.market,
                close_now,
                f"{float(rsi_val):.2f}" if rsi_val is not None else "-",
                f"{float(bb_lower):.2f}" if bb_lower is not None else "-",
                f"{float(bb_mid):.2f}" if bb_mid is not None else "-",
                f"{float(bb_upper):.2f}" if bb_upper is not None else "-",
                signal.get("long_entry"),
                signal.get("long_exit"),
            )

        portfolio_snapshot: Optional[Dict[str, Any]] = None
        try:
            portfolio_snapshot = self._fetch_portfolio_snapshot()
            self._sync_lots_with_holdings(portfolio_snapshot)
            if portfolio_snapshot and portfolio_snapshot.get("cash") is not None:
                self.latest_cash = float(portfolio_snapshot["cash"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to refresh Upbit balances: %s", exc)
            portfolio_snapshot = None

        if self.dashboard is not None:
            try:
                enriched = self.history if not self.history.empty else (
                    self.strategy.last_enriched if getattr(self.strategy, "last_enriched", None) is not None else self.strategy.history
                )
                self.dashboard.update(
                    enriched,
                    indicator,
                    self.lots,
                    self.trades,
                    signal.get('analysis'),
                    signal.get('entry_conditions'),
                    signal.get('exit_conditions'),
                    self.latest_cash,
                    bool(signal.get('long_entry', False)),
                    bool(signal.get('long_exit', False)),
                    portfolio_snapshot=portfolio_snapshot,
                    strategy_meta=self.strategy_meta,
                    extra_assets=self.dashboard_extra_assets,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed to update dashboard: %s", exc)

        self._notify_zone_change(indicator, close_now, ts)
        self.last_processed = ts
        return ts

    def handle_manual_actions(self, actions: list[dict], candles: pd.DataFrame) -> None:
        if not actions or candles.empty:
            return
        ts = candles.index[-1]
        candle = candles.loc[ts]
        indicator = None
        signal = self.last_signal or {}
        if signal:
            indicator = signal.get("indicator")
        for action in actions:
            action_type = action.get("action")
            percent = action.get("percent")
            success = None
            if action_type == "pause":
                self.trading_paused = True
                success = True
            elif action_type == "resume":
                self.trading_paused = False
                success = True
            elif action_type == "buy":
                if percent:
                    success = self._enter_long_with_percent(candle, ts, indicator, percent)
                else:
                    success = self._enter_long(candle, ts, indicator)
            elif action_type == "sell":
                success = self._manual_sell(percent, ts)
            elif action_type == "sell_all":
                success = self._manual_sell(100, ts)
            if success is not None:
                symbol = self.live_cfg.market.split('-')[-1]
                percent_label = f" {percent}%" if percent else ""
                action_label = {
                    "buy": "매수",
                    "sell": "매도",
                    "sell_all": "전체청산",
                    "pause": "중지",
                    "resume": "재개",
                }.get(action_type, action_type)
                status = "성공" if success else "실패"
                if success and action_type in ("buy", "sell"):
                    pos_value, total_equity, _ = self._position_value_snapshot()
                    cash_value = self.latest_cash
                    send_message(
                        f"{symbol} {action_label}{percent_label} {status}\n"
                        f"포지션 밸류: {pos_value:,.0f} | 현금: {cash_value:,.0f}"
                    )
                else:
                    send_message(f"{symbol} {action_label}{percent_label} {status}")
        if self.dashboard is not None:
            try:
                enriched = self.history if not self.history.empty else (
                    self.strategy.last_enriched if getattr(self.strategy, "last_enriched", None) is not None else self.strategy.history
                )
                self.dashboard.update(
                    enriched,
                    indicator,
                    self.lots,
                    self.trades,
                    signal.get('analysis'),
                    signal.get('entry_conditions'),
                    signal.get('exit_conditions'),
                    self.latest_cash,
                    bool(signal.get('long_entry', False)),
                    bool(signal.get('long_exit', False)),
                    strategy_meta=self.strategy_meta,
                    extra_assets=self.dashboard_extra_assets,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed to update dashboard after manual action: %s", exc)

    # ------------------------------------------------------------------
    def _enter_long(self, candle: pd.Series, ts: pd.Timestamp, indicator: Optional[pd.Series]) -> bool:
        if self.live_cfg.golden_mode and len(self.lots) >= self.live_cfg.golden_max_positions:
            logger.debug("Golden max positions reached; skipping new entry")
            return False
        if not self.live_cfg.golden_mode and any(lot.side == 'long' for lot in self.lots):
            logger.debug("Long position already open; skipping new entry")
            return False
        if self.last_buy_timestamp is not None and ts == self.last_buy_timestamp:
            logger.debug("Duplicate entry timestamp; skipping new entry")
            return False

        portfolio_snapshot: Optional[Dict[str, Any]] = None
        try:
            portfolio_snapshot = self._fetch_portfolio_snapshot()
            self._sync_lots_with_holdings(portfolio_snapshot)
            if not self.live_cfg.golden_mode and any(lot.side == 'long' for lot in self.lots):
                logger.info("Detected existing long position after holdings sync; skipping duplicate entry")
                return False
            if portfolio_snapshot and portfolio_snapshot.get("cash") is not None:
                self.latest_cash = float(portfolio_snapshot["cash"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not sync holdings prior to entry: %s", exc)
            portfolio_snapshot = None

        balance: float
        if portfolio_snapshot and portfolio_snapshot.get("cash") is not None:
            balance = float(portfolio_snapshot["cash"])
        else:
            balance = self.client.get_balance(self.live_cfg.quote_currency)
        if self.live_cfg.golden_mode:
            risk_cash = self.broker_cfg.initial_cash * float(self.live_cfg.golden_entry_pct)
        else:
            risk_cash = balance * (self.broker_cfg.risk_per_trade_pct / 100)
        risk_cash = max(risk_cash, self.live_cfg.min_order_value)
        if risk_cash > balance:
            logger.warning("Insufficient balance: balance=%.2f risk=%.2f", balance, risk_cash)
            return False
        if self._execute_entry(candle, ts, indicator, risk_cash):
            self.last_buy_timestamp = ts
            return True
        return False

    def _enter_long_with_percent(
        self,
        candle: pd.Series,
        ts: pd.Timestamp,
        indicator: Optional[pd.Series],
        percent: int,
    ) -> bool:
        if percent <= 0:
            return False
        try:
            portfolio_snapshot = self._fetch_portfolio_snapshot()
            if portfolio_snapshot and portfolio_snapshot.get("cash") is not None:
                self.latest_cash = float(portfolio_snapshot["cash"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not sync holdings prior to entry: %s", exc)
        balance = self.latest_cash
        risk_cash = balance * (percent / 100.0)
        risk_cash = max(risk_cash, self.live_cfg.min_order_value)
        return self._execute_entry(candle, ts, indicator, risk_cash)

    def _execute_entry(
        self,
        candle: pd.Series,
        ts: pd.Timestamp,
        indicator: Optional[pd.Series],
        risk_cash: float,
    ) -> bool:
        if risk_cash <= 0:
            return False
        order = self.client.place_market_buy(self.live_cfg.market, risk_cash)
        if order.executed_volume <= 0:
            logger.warning("Market buy did not execute: %s", order)
            return False

        self.trade_seq += 1
        trade_id = f"{ts.strftime('%Y%m%d%H%M%S')}-{self.trade_seq:03d}"
        lot_id = f"{trade_id}-01"
        gate_price = _lot_gate_price(order.avg_price, (self.broker_cfg.fee_bps + self.broker_cfg.slippage_bps)/10_000.0, 'long')
        fast_stop_price = _lot_fast_stop(order.avg_price, self.broker_cfg, 'long', pd.Timestamp.utcnow())

        risk_unit = self._estimate_risk_unit(indicator, order.avg_price, 'long')

        lot = Lot(
            trade_id=trade_id,
            lot_id=lot_id,
            side='long',
            qty=order.executed_volume,
            entry_price=order.avg_price,
            entry_fee=order.paid_fee,
            entry_signal_time=ts,
            entry_fill_time=pd.Timestamp.utcnow(),
            gate_price=gate_price,
            fast_stop_price=fast_stop_price,
            stop_loss_price=None,
            high_price=float(max(candle['high'], order.avg_price)),
            last_close=float(candle['close']),
            risk_unit=risk_unit,
            add_index=0,
        )
        self.lots.append(lot)
        self.latest_cash -= order.avg_price * order.executed_volume + order.paid_fee
        logger.info("Entered long lot=%s qty=%.8f price=%.2f", lot.lot_id, lot.qty, lot.entry_price)
        self._persist_open_lots()
        zone_label = self._resolve_zone(None, order.avg_price) or "-"
        self._send_trade_snapshot(
            "매수",
            ts,
            order.avg_price,
            reason=f"자동 진입(Zone {zone_label})",
            entry_price=order.avg_price,
        )
        return True

    def _exit_by_signal(
        self,
        ts: pd.Timestamp,
        fifteen_min_price: Optional[float],
        close_price: float,
        market_strong: bool,
    ) -> None:
        for lot in list(self.lots):
            if (
                market_strong
                and self.strong_market_use_alt_exit
                and lot.side == 'long'
                and lot.entry_price > 0
            ):
                gain_ratio = (close_price - lot.entry_price) / lot.entry_price
                target = self.strong_market_take_profit_ratio
                if gain_ratio >= 0 and gain_ratio < target:
                    logger.info(
                        "Strong market detected; holding lot %s (gain %.2f%% < %.2f%% target)",
                        lot.lot_id,
                        gain_ratio * 100,
                        target * 100,
                    )
                    continue
            order = self._market_sell(lot, allow_gate=True)
            if order is None:
                continue
            self._finalise_lot(lot, order, ts, reason='signal')

    def _manual_sell(self, percent: Optional[int], ts: pd.Timestamp) -> bool:
        if not self.lots:
            return False
        if percent is None:
            percent = 100
        percent = max(1, min(int(percent), 100))
        ratio = percent / 100.0
        success = False
        for lot in list(self.lots):
            qty = lot.qty * ratio
            if self._sell_partial(lot, qty, ts, reason='manual_exit'):
                success = True
        return success

    def _sell_partial(self, lot: Lot, qty: float, ts: pd.Timestamp, reason: str) -> bool:
        if qty <= 0:
            return False
        qty = min(qty, lot.qty)
        order = self.client.place_market_sell(self.live_cfg.market, qty)
        if order.executed_volume <= 0:
            logger.warning("Partial sell did not execute for lot %s", lot.lot_id)
            return False
        if qty < lot.qty:
            partial_ratio = qty / lot.qty
            partial_fee = lot.entry_fee * partial_ratio
            temp_lot = Lot(
                trade_id=lot.trade_id,
                lot_id=lot.lot_id,
                side=lot.side,
                qty=qty,
                entry_price=lot.entry_price,
                entry_fee=partial_fee,
                entry_signal_time=lot.entry_signal_time,
                entry_fill_time=lot.entry_fill_time,
                gate_price=lot.gate_price,
                fast_stop_price=lot.fast_stop_price,
                stop_loss_price=getattr(lot, 'stop_loss_price', None),
                high_price=lot.high_price,
                last_close=lot.last_close,
                decline_triggered=lot.decline_triggered,
                risk_unit=lot.risk_unit,
                add_index=lot.add_index,
            )
            self._finalise_lot(temp_lot, order, ts, reason)
            lot.qty -= qty
            lot.entry_fee -= partial_fee
            self._persist_open_lots()
        else:
            self._finalise_lot(lot, order, ts, reason)
        return True

    def _update_lot_state(self, candle: pd.Series, ts: pd.Timestamp, fifteen_min_price: Optional[float]) -> None:
        if not self.lots:
            return
        high_now = float(candle['high'])
        low_now = float(candle['low'])
        close_now = float(candle['close'])

        for lot in list(self.lots):
            if self.stop_loss_ratio > 0 and lot.entry_price > 0:
                stop_price = (
                    lot.entry_price * (1 - self.stop_loss_ratio)
                    if lot.side == 'long'
                    else lot.entry_price * (1 + self.stop_loss_ratio)
                )
                if (lot.side == 'long' and low_now <= stop_price) or (
                    lot.side == 'short' and high_now >= stop_price
                ):
                    order = self._market_sell(lot)
                    if order is not None:
                        self._finalise_lot(lot, order, ts, reason='stop_loss')
                    continue
            if fifteen_min_price is not None:
                threshold = fifteen_min_price * (1 - self.broker_cfg.fast_stop_pct) if lot.side == 'long' else fifteen_min_price * (1 + self.broker_cfg.fast_stop_pct)
                if (lot.side == 'long' and close_now <= threshold) or (lot.side == 'short' and close_now >= threshold):
                    order = self._market_sell(lot)
                    if order is not None:
                        self._finalise_lot(lot, order, ts, reason='stop_loss')
                    continue
            # update high watermark
            if high_now > lot.high_price:
                lot.high_price = high_now
                lot.decline_triggered = False
            elif close_now < lot.last_close - 1e-12:
                lot.decline_triggered = True
            lot.last_close = close_now

            # Fast stop based on original stop price
            if lot.fast_stop_price is not None:
                if (lot.side == 'long' and low_now <= lot.fast_stop_price) or (lot.side == 'short' and high_now >= lot.fast_stop_price):
                    order = self._market_sell(lot)
                    if order is not None:
                        self._finalise_lot(lot, order, ts, reason='stop_loss')
                    continue

            # Decline exit gating
            if lot.decline_triggered:
                order = self._market_sell(lot, allow_gate=True)
                if order is not None:
                    self._finalise_lot(lot, order, ts, reason='decline')

    def _apply_take_profit(self, close_price: float, ts: pd.Timestamp, market_strong: bool) -> None:
        if not market_strong or not self.strong_market_use_alt_exit:
            return
        if self.strong_market_take_profit_ratio <= 0:
            return
        for lot in list(self.lots):
            if lot.side != 'long' or lot.entry_price <= 0:
                continue
            gain_ratio = (close_price - lot.entry_price) / lot.entry_price
            if gain_ratio >= self.strong_market_take_profit_ratio:
                order = self._market_sell(lot, allow_gate=True)
                if order is not None:
                    logger.info(
                        "Take profit hit %.2f%% for lot %s (close=%.2f, entry=%.2f)",
                        gain_ratio * 100,
                        lot.lot_id,
                        close_price,
                        lot.entry_price,
                    )
                    self._finalise_lot(lot, order, ts, reason='take_profit')

    def _apply_take_profit_pct(self, close_price: float, ts: pd.Timestamp) -> None:
        if self.take_profit_ratio <= 0:
            return
        for lot in list(self.lots):
            if lot.side != 'long' or lot.entry_price <= 0:
                continue
            gain_ratio = (close_price - lot.entry_price) / lot.entry_price
            if gain_ratio >= self.take_profit_ratio:
                order = self._market_sell(lot, allow_gate=True)
                if order is not None:
                    logger.info(
                        "Fixed take profit hit %.2f%% for lot %s (close=%.2f, entry=%.2f)",
                        gain_ratio * 100,
                        lot.lot_id,
                        close_price,
                        lot.entry_price,
                    )
                    self._finalise_lot(lot, order, ts, reason='take_profit')

    def _check_upper_band_take_profit(
        self,
        indicator: Optional[pd.Series],
        candle: pd.Series,
        ts: pd.Timestamp,
    ) -> None:
        if not self.lots or indicator is None:
            return
        bb_upper = indicator.get('bb_upper')
        if bb_upper is None or pd.isna(bb_upper):
            return
        high_now = float(candle['high'])
        close_now = float(candle['close'])
        hit_upper = high_now >= float(bb_upper)

        ticker_price = close_now
        try:
            ticker = self.client.get_ticker([self.live_cfg.market])[0]
            ticker_price = float(ticker.get('trade_price', close_now))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to refresh ticker for upper-band check: %s", exc)
        current_price = ticker_price if hit_upper else ticker_price
        profit_threshold = 0.10
        for lot in list(self.lots):
            if lot.side != 'long' or lot.entry_price <= 0:
                continue
            profit_ratio = (current_price - lot.entry_price) / lot.entry_price
            trigger_hit_upper = hit_upper
            trigger_profit = profit_ratio >= profit_threshold
            if not (trigger_hit_upper or trigger_profit):
                continue
            reason = 'upper_band_touch' if trigger_hit_upper else 'profit_10pct'
            order = self._market_sell(lot, allow_gate=True)
            if order is None:
                continue
            self._finalise_lot(lot, order, ts, reason=reason)
            logger.info(
                "Sold lot %s due to %s (profit %.2f%%, price %.2f, entry %.2f)",
                lot.lot_id,
                reason,
                profit_ratio * 100,
                current_price,
                lot.entry_price,
            )

    def _fetch_portfolio_snapshot(self) -> Dict[str, Any]:
        """Return current Upbit balances denominated in the quote currency."""
        balances = self.client.get_balances()
        quote = self.live_cfg.quote_currency
        cash = 0.0
        holdings: List[Dict[str, Any]] = []
        markets: set[str] = set()

        if self._allowed_markets is None:
            try:
                self._allowed_markets = set(self.client.get_markets(self.live_cfg.quote_currency))
            except Exception as exc:  # noqa: BLE001
                logger.info("Could not fetch Upbit market list: %s", exc)
                self._allowed_markets = set()

        for entry in balances:
            currency = str(entry.get('currency') or '')
            if not currency:
                continue
            try:
                balance = float(entry.get('balance', 0) or 0)
                locked = float(entry.get('locked', 0) or 0)
            except (TypeError, ValueError):
                continue
            total_units = balance + locked
            if total_units <= 0:
                continue
            unit_currency = str(entry.get('unit_currency') or quote)
            if currency == quote:
                cash += total_units
                continue
            if unit_currency != quote:
                # Skip assets not priced in the configured quote currency.
                continue
            market = f"{unit_currency}-{currency}"
            if self._allowed_markets and market not in self._allowed_markets:
                logger.debug("Skipping unsupported market %s", market)
                continue
            holdings.append(
                {
                    'currency': currency,
                    'units': total_units,
                    'avg_buy_price': float(entry.get('avg_buy_price', 0) or 0),
                    'market': market,
                }
            )
            markets.add(market)

        prices: Dict[str, float] = {}
        tickers: List[Dict[str, Any]] = []
        if markets:
            try:
                tickers = self.client.get_ticker(sorted(markets))
            except Exception as exc:  # noqa: BLE001
                logger.debug("Bulk ticker query failed (%s); falling back to per-market lookups", exc)
                tickers = []
                for market in sorted(markets):
                    try:
                        single = self.client.get_ticker([market])
                    except Exception as market_exc:  # noqa: BLE001
                        logger.info("Skipping holding %s: ticker lookup failed (%s)", market, market_exc)
                        continue
                    if single:
                        tickers.append(single[0])
        for ticker in tickers:
            market = ticker.get('market')
            if not market:
                continue
            try:
                prices[market] = float(ticker.get('trade_price', 0) or 0)
            except (TypeError, ValueError):
                continue

        total_equity = cash
        for item in holdings:
            price = prices.get(item['market']) or item['avg_buy_price']
            value = item['units'] * price
            item['last_price'] = price
            item['value'] = value
            total_equity += value

        return {
            'cash': cash,
            'total_equity': total_equity,
            'holdings': holdings,
            'quote_currency': quote,
            'timestamp': pd.Timestamp.utcnow(),
        }

    def _sync_lots_with_holdings(self, portfolio_snapshot: Optional[Dict[str, Any]]) -> None:
        """Ensure saved lot state matches the actual holdings on the exchange."""
        if not portfolio_snapshot:
            return
        holdings = portfolio_snapshot.get('holdings') or []
        target_market = self.live_cfg.market
        holding_entry: Optional[Dict[str, Any]] = None
        for item in holdings:
            if str(item.get('market')) == target_market:
                holding_entry = item
                break

        actual_units = 0.0
        avg_price = 0.0
        last_price = 0.0
        if holding_entry is not None:
            try:
                actual_units = float(holding_entry.get('units', 0) or 0.0)
            except (TypeError, ValueError):  # pragma: no cover - defensive
                actual_units = 0.0
            try:
                avg_price = float(holding_entry.get('avg_buy_price', 0) or 0.0)
            except (TypeError, ValueError):
                avg_price = 0.0
            try:
                last_price = float(holding_entry.get('last_price', 0) or 0.0)
            except (TypeError, ValueError):
                last_price = 0.0

        recorded_units = sum(lot.qty for lot in self.lots if lot.side == 'long')
        tolerance = max(1e-8, actual_units * 1e-4, recorded_units * 1e-4)
        if abs(actual_units - recorded_units) <= tolerance:
            return

        if actual_units <= tolerance:
            if recorded_units > tolerance:
                logger.warning(
                    "Clearing recorded lots for %s (%.8f) because exchange holdings are flat",
                    target_market,
                    recorded_units,
                )
                self.lots.clear()
                self._persist_open_lots()
            return

        price_reference = avg_price if avg_price > 0 else last_price
        if price_reference <= 0 and not self.history.empty:
            try:
                price_reference = float(self.history['close'].iloc[-1])
            except Exception:  # pragma: no cover - fallback guard
                price_reference = 0.0
        if price_reference <= 0:
            price_reference = 1.0
        now = pd.Timestamp.utcnow()
        lot: Lot
        created_new = False
        if self.lots:
            lot = self.lots[0]
        else:
            self.trade_seq += 1
            trade_id = f"reconcile-{now.strftime('%Y%m%d%H%M%S')}-{self.trade_seq:03d}"
            lot = Lot(
                trade_id=trade_id,
                lot_id=f"{trade_id}-01",
                side='long',
                qty=0.0,
                entry_price=price_reference,
                entry_fee=0.0,
                entry_signal_time=now,
                entry_fill_time=now,
                gate_price=None,
                fast_stop_price=None,
                stop_loss_price=None,
                high_price=price_reference,
                last_close=price_reference,
                risk_unit=max(price_reference * 0.01, 1e-6),
                add_index=0,
            )
            created_new = True

        lot.qty = actual_units
        lot.entry_price = price_reference
        lot.entry_fee = actual_units * price_reference * (self.broker_cfg.fee_bps / 10_000.0)
        if created_new:
            lot.entry_signal_time = now
            lot.entry_fill_time = now
        lot.gate_price = _lot_gate_price(
            price_reference,
            (self.broker_cfg.fee_bps + self.broker_cfg.slippage_bps) / 10_000.0,
            'long',
        )
        lot.fast_stop_price = _lot_fast_stop(price_reference, self.broker_cfg, 'long', now)
        ref_price_for_marks = last_price if last_price > 0 else price_reference
        if created_new:
            lot.high_price = ref_price_for_marks
            lot.last_close = ref_price_for_marks
        else:
            lot.high_price = max(lot.high_price, ref_price_for_marks)
            lot.last_close = ref_price_for_marks
        lot.decline_triggered = False
        lot.risk_unit = max(price_reference * 0.01, 1e-6)

        self.lots = [lot]
        logger.warning(
            "Reconciled live lots with exchange holdings: recorded=%.8f → %.8f",
            recorded_units,
            actual_units,
        )
        self._persist_open_lots()

    def _market_sell(self, lot: Lot, allow_gate: bool = False) -> Optional[UpbitOrder]:
        if allow_gate and lot.gate_price is not None:
            ticker = self.client.get_ticker([self.live_cfg.market])[0]
            current_price = float(ticker.get('trade_price', lot.gate_price))
            if current_price < lot.gate_price:
                logger.debug(
                    "Gate not met for lot %s (current %.2f < gate %.2f)",
                    lot.lot_id,
                    current_price,
                    lot.gate_price,
                )
                return None
        order = self.client.place_market_sell(self.live_cfg.market, lot.qty)
        if order.executed_volume <= 0:
            logger.warning("Market sell did not execute for lot %s", lot.lot_id)
            return None
        return order

    def _finalise_lot(self, lot: Lot, order: UpbitOrder, ts: pd.Timestamp, reason: str) -> None:
        cash_before = self.latest_cash
        cash_after, trade = _close_lot(
            lot,
            order.avg_price,
            ts,
            reason,
            cash_before,
            self.broker_cfg,
            actual_exit_fee=order.paid_fee,
        )
        self.latest_cash = cash_after
        trade['lot_id'] = lot.lot_id
        trade['paid_fee'] = order.paid_fee
        logger.info("Closed lot %s at %.2f reason=%s", lot.lot_id, order.avg_price, reason)
        self.lots.remove(lot)
        self.trades.append(trade)
        self._append_trade_log(trade)
        self._persist_open_lots()
        self._send_trade_snapshot("청산", ts, order.avg_price, reason=reason, trade=trade)

    def _exit_all_by_price(self, ts: pd.Timestamp, price: float, reason: str) -> None:
        for lot in list(self.lots):
            order = self._market_sell(lot, allow_gate=True)
            if order is None:
                continue
            self._finalise_lot(lot, order, ts, reason=reason)

    def _estimate_risk_unit(self, indicator: Optional[pd.Series], price: float, side: str) -> float:
        if indicator is None:
            return max(price * 0.01, 1e-6)
        return _compute_r(indicator, side, self.broker_cfg, price)

    # ------------------------------------------------------------------
    def _load_state(self) -> None:
        # load previous trades for dashboard
        if self.log_path.exists():
            try:
                trades_df = pd.read_csv(self.log_path, parse_dates=['entry_time', 'exit_time'])
                records = trades_df.to_dict('records')
                if self.dashboard:
                    records = records[-self.dashboard.max_trades :]
                self.trades = records
                for record in records:
                    self._bump_trade_seq_from_id(record.get('trade_id'))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load trade log: %s", exc)

        # load open lots from file
        if self.open_lots_path.exists():
            try:
                open_df = pd.read_csv(
                    self.open_lots_path,
                    parse_dates=['entry_signal_time', 'entry_fill_time'],
                )
                self.lots = [
                    Lot(
                        trade_id=str(row['trade_id']),
                        lot_id=str(row['lot_id']),
                        side=str(row['side']),
                        qty=float(row['qty']),
                        entry_price=float(row['entry_price']),
                        entry_fee=float(row.get('entry_fee', 0.0) or 0.0),
                        entry_signal_time=row['entry_signal_time'],
                        entry_fill_time=row['entry_fill_time'],
                        gate_price=float(row['gate_price']) if not pd.isna(row['gate_price']) else None,
                        fast_stop_price=float(row['fast_stop_price']) if not pd.isna(row['fast_stop_price']) else None,
                        stop_loss_price=float(row['stop_loss_price'])
                        if not pd.isna(row.get('stop_loss_price'))
                        else None,
                        high_price=float(row.get('high_price', row['entry_price'])),
                        last_close=float(row.get('last_close', row['entry_price'])),
                        decline_triggered=bool(row.get('decline_triggered', False)),
                        risk_unit=float(row.get('risk_unit', row['entry_price'] * 0.01)),
                        add_index=int(row.get('add_index', 0)),
                    )
                    for _, row in open_df.iterrows()
                ]
                for lot in self.lots:
                    self._bump_trade_seq_from_id(lot.trade_id)
                if self.lots:
                    logger.info("Restored %d open lot(s) from %s", len(self.lots), self.open_lots_path)
                    return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to restore open lots: %s", exc)

        # no saved lots, attempt to reconstruct from balance
        self._reconstruct_from_balance()

    def _reconstruct_from_balance(self) -> None:
        try:
            balances = self.client.get_balances()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not fetch balances for reconstruction: %s", exc)
            return

        base, asset = self.live_cfg.market.split('-')
        for entry in balances:
            if entry.get('currency') != asset:
                continue
            qty = float(entry.get('balance', 0) or 0)
            if qty <= 0:
                continue
            avg_price = float(entry.get('avg_buy_price', 0) or 0)
            if avg_price <= 0:
                # fallback to current ticker price
                ticker = self.client.get_ticker([self.live_cfg.market])[0]
                avg_price = float(ticker.get('trade_price', 0))
            self.trade_seq += 1
            trade_id = f"existing-{int(time.time())}-{self.trade_seq:03d}"
            lot_id = f"{trade_id}-01"
            gate_price = _lot_gate_price(avg_price, (self.broker_cfg.fee_bps + self.broker_cfg.slippage_bps) / 10_000.0, 'long')
            fast_stop_price = _lot_fast_stop(avg_price, self.broker_cfg, 'long', pd.Timestamp.utcnow())
            risk_unit = max(avg_price * 0.01, 1e-6)
            lot = Lot(
                trade_id=trade_id,
                lot_id=lot_id,
                side='long',
                qty=qty,
                entry_price=avg_price,
                entry_fee=0.0,
                entry_signal_time=pd.Timestamp.utcnow(),
                entry_fill_time=pd.Timestamp.utcnow(),
                gate_price=gate_price,
                fast_stop_price=fast_stop_price,
                stop_loss_price=None,
                high_price=avg_price,
                last_close=avg_price,
                risk_unit=risk_unit,
                add_index=0,
            )
            self.lots.append(lot)
            logger.info("Reconstructed existing lot from balance qty=%.6f price=%.2f", qty, avg_price)
        try:
            self.latest_cash = self.client.get_balance(self.live_cfg.quote_currency)
        except Exception:
            pass
        self._persist_open_lots()

    def _persist_open_lots(self) -> None:
        if not self.lots:
            if self.open_lots_path.exists():
                try:
                    self.open_lots_path.unlink()
                except OSError:
                    pass
            return
        df = pd.DataFrame([
            {
                'trade_id': lot.trade_id,
                'lot_id': lot.lot_id,
                'side': lot.side,
                'qty': lot.qty,
                'entry_price': lot.entry_price,
                'entry_fee': lot.entry_fee,
                'entry_signal_time': lot.entry_signal_time,
                'entry_fill_time': lot.entry_fill_time,
                'gate_price': lot.gate_price,
                'fast_stop_price': lot.fast_stop_price,
                'stop_loss_price': getattr(lot, 'stop_loss_price', None),
                'high_price': lot.high_price,
                'last_close': lot.last_close,
                'decline_triggered': lot.decline_triggered,
                'risk_unit': lot.risk_unit,
                'add_index': lot.add_index,
            }
            for lot in self.lots
        ])
        df.to_csv(self.open_lots_path, index=False)

    def _bump_trade_seq_from_id(self, trade_id: Optional[str]) -> None:
        if not trade_id:
            return
        tail = str(trade_id).split('-')[-1]
        if tail.isdigit():
            try:
                self.trade_seq = max(self.trade_seq, int(tail))
            except ValueError:  # pragma: no cover - defensive
                pass

    def _append_trade_log(self, trade: dict) -> None:
        df = pd.DataFrame([trade])
        df.to_csv(self.log_path, mode='a', index=False, header=not self.log_path.exists())
        max_trades = self.dashboard.max_trades if self.dashboard else 500
        if len(self.trades) > max_trades:
            self.trades = self.trades[-max_trades:]

    def _estimate_risk_unit(self, candle: pd.Series, price: float, side: str) -> float:
        atr = candle.get('atr')
        if pd.isna(atr) or atr is None:
            return max(price * 0.01, 1e-6)
        return float(atr)

    def _notify_zone_change(self, indicator: Optional[pd.Series], close_price: float, ts: pd.Timestamp) -> None:
        if not self.allow_zone_notifications:
            return
        zone = self._resolve_zone(indicator, close_price)
        if not zone or zone == self.last_zone:
            return
        prev_zone = self.last_zone or "-"
        self.last_zone = zone
        self._send_trade_snapshot("ZONE 변경", ts, close_price, reason=f"ZONE {prev_zone} -> {zone}")

    def _resolve_zone(self, indicator: Optional[pd.Series], close_price: float) -> Optional[str]:
        upper = None
        mid = None
        if indicator is not None:
            upper = indicator.get('daily_bb_upper')
            mid = indicator.get('daily_bb_mid')
        if (upper is None or mid is None or pd.isna(upper) or pd.isna(mid)) and not self.history.empty:
            last_row = self.history.iloc[-1]
            upper = last_row.get('daily_bb_upper')
            mid = last_row.get('daily_bb_mid')
        if upper is None or mid is None or pd.isna(upper) or pd.isna(mid):
            return None
        if close_price > float(upper):
            return "S"
        if close_price > float(mid):
            return "N"
        return "W"

    def _position_value_snapshot(self) -> tuple[float, float, float]:
        if self.history.empty:
            position_value = sum(lot.qty * lot.entry_price for lot in self.lots if lot.side == 'long')
        else:
            last_close = float(self.history['close'].iloc[-1])
            position_value = sum(lot.qty * last_close for lot in self.lots if lot.side == 'long')
        if self.total_equity_override is not None:
            total_equity = float(self.total_equity_override)
            cash_value = float(self.total_cash_override) if self.total_cash_override is not None else self.latest_cash
        else:
            cash_value = self.latest_cash
            total_equity = float(cash_value) + position_value
        ratio = (position_value / total_equity * 100.0) if total_equity > 0 else 0.0
        return position_value, total_equity, ratio

    def _send_trade_snapshot(
        self,
        event: str,
        ts: pd.Timestamp,
        price: float,
        reason: str,
        *,
        trade: Optional[Dict[str, Any]] = None,
        entry_price: Optional[float] = None,
    ) -> None:
        if self.history.empty:
            send_message(f"{self.live_cfg.market} {event} | 가격 {price:,.0f} | 사유: {reason}")
            return
        snapshot_dir = Path("outputs/live/snapshots")
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{self.live_cfg.market.replace('-', '')}_{ts.strftime('%Y%m%d_%H%M%S')}_{event}.png"
        path = snapshot_dir / filename
        try:
            import matplotlib.pyplot as plt
            from .indicators import bollinger_bands
            from matplotlib import font_manager

            font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
            if Path(font_path).exists():
                font_manager.fontManager.addfont(font_path)
                font_name = font_manager.FontProperties(fname=font_path).get_name()
                plt.rcParams["font.family"] = "sans-serif"
                plt.rcParams["font.sans-serif"] = [font_name]
                plt.rcParams["axes.unicode_minus"] = False

            window_minutes = 7 * 24 * 60
            ts_utc = ts.tz_convert('UTC') if ts.tzinfo else ts.tz_localize('UTC')
            start_ts = ts_utc - pd.Timedelta(minutes=window_minutes)
            end_ts = ts_utc
            df = self.history.loc[start_ts:end_ts].copy()
            if df.empty:
                df = self.history.copy().tail(window_minutes)
            if df.index.tz is None:
                df.index = df.index.tz_localize('UTC')
            df.index = df.index.tz_convert('Asia/Seoul')
            close = df['close']
            daily_upper = df['daily_bb_upper'] if 'daily_bb_upper' in df.columns else None
            daily_mid = df['daily_bb_mid'] if 'daily_bb_mid' in df.columns else None
            daily_lower = df['daily_bb_lower'] if 'daily_bb_lower' in df.columns else None
            if daily_upper is None or daily_mid is None or daily_lower is None or daily_upper.isna().all():
                daily_src = self.history.copy()
                daily = daily_src.resample('1D').agg(close=('close', 'last'))
                daily = daily.dropna(subset=['close'])
                if not daily.empty:
                    d_upper, d_mid, d_lower = bollinger_bands(daily['close'], period=20, std_mult=2)
                    daily['daily_upper'] = d_upper.shift(1)
                    daily['daily_mid'] = d_mid.shift(1)
                    daily['daily_lower'] = d_lower.shift(1)
                    day_index = df.index.normalize()
                    daily_upper = daily['daily_upper'].reindex(day_index, method='ffill')
                    daily_mid = daily['daily_mid'].reindex(day_index, method='ffill')
                    daily_lower = daily['daily_lower'].reindex(day_index, method='ffill')
            event_label_map = {
                "매수": "BUY",
                "청산": "SELL",
                "ZONE 변경": "ZONE",
            }
            event_label = event_label_map.get(event, "EVENT")
            plt.figure(figsize=(8, 4))
            zone_colors = {
                'S': '#2ecc71',
                'N': '#808080',
                'W': '#e74c3c',
            }
            if daily_upper is not None and daily_mid is not None and daily_lower is not None:
                zone_series: list[str] = []
                for close_val, upper_val, mid_val in zip(close.values, daily_upper, daily_mid):
                    if pd.isna(upper_val) or pd.isna(mid_val):
                        zone_series.append('N')
                    elif close_val > float(upper_val):
                        zone_series.append('S')
                    elif close_val > float(mid_val):
                        zone_series.append('N')
                    else:
                        zone_series.append('W')
                segments: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
                current_zone = None
                segment_start = None
                for ts_idx, label in zip(close.index, zone_series):
                    if current_zone is None:
                        current_zone = label
                        segment_start = ts_idx
                        continue
                    if label != current_zone:
                        if segment_start is not None:
                            segments.append((current_zone, segment_start, ts_idx))
                        current_zone = label
                        segment_start = ts_idx
                if current_zone is not None and segment_start is not None:
                    segments.append((current_zone, segment_start, close.index[-1]))
                for zone, start_ts, end_ts in segments:
                    color = zone_colors.get(zone, None)
                    if color is None:
                        continue
                    plt.axvspan(start_ts, end_ts, color=color, alpha=0.35)
            plt.plot(close.index, close.values, label="Close", color="#222")
            if daily_upper is not None and daily_mid is not None and daily_lower is not None:
                plt.plot(df.index, daily_upper, label="Daily BB Upper", linestyle="-", color="#de2d26", linewidth=2.5)
                plt.plot(df.index, daily_mid, label="Daily BB Mid", linestyle="-", color="#ffa500", linewidth=2.5)
                plt.plot(df.index, daily_lower, label="Daily BB Lower", linestyle="-", color="#1e90ff", linewidth=2.5)
            zone_label = self._resolve_zone(None, price) or "-"
            if event == "매수":
                plt.scatter([ts], [price], color="#2ca02c", marker="^", s=120, label="Entry")
                plt.title(f"ZONE {zone_label}|Trade Entry 확대")
            elif event == "청산":
                entry_val = None
                if trade is not None:
                    entry_val = float(trade.get("entry_price") or 0) or None
                if entry_val is None:
                    entry_val = entry_price
                if entry_val is not None:
                    plt.scatter([ts], [price], color="#d62728", marker="v", s=120, label="Exit")
                    plt.scatter([ts], [entry_val], color="#2ca02c", marker="^", s=120, label="Entry")
                    if entry_val is not None:
                        price_diff = float(price) - float(entry_val)
                        diff_sign = "+" if price_diff >= 0 else "-"
                        plt.text(ts, price, f"{diff_sign}{abs(price_diff):,.0f}", color="#333", fontsize=9)
                plt.title(f"ZONE {zone_label}|Trade 1 확대")
            else:
                plt.scatter([ts], [price], color="#2ca02c", marker="o", s=120)
                plt.title(f"ZONE {zone_label}|{event_label} Snapshot")
            plt.legend(loc="best")
            plt.tight_layout()
            plt.savefig(path)
            plt.close()
            ts_kst = ts.tz_convert('Asia/Seoul') if ts.tzinfo else ts
            ts_label = ts_kst.strftime('%Y-%m-%d %H:%M')
            pos_value, total_equity, ratio = self._position_value_snapshot()
            cash_value = self.latest_cash
            pnl_diff_label = ""
            pnl_real_label = ""
            if event == "청산":
                diff_val = None
                entry_val = None
                if trade is not None:
                    entry_val = trade.get("entry_price")
                    diff_val = float(trade.get("exit_price", price)) - float(trade.get("entry_price", price))
                    pnl_val = trade.get("pnl")
                    if pnl_val is not None:
                        pnl_sign = "+" if pnl_val >= 0 else "-"
                        pnl_real_label = f"\nPNL(실현손익): {pnl_sign}{abs(float(pnl_val)):,.0f}"
                if diff_val is None and entry_price is not None:
                    entry_val = entry_price
                    diff_val = float(price) - float(entry_price)
                if diff_val is not None:
                    diff_sign = "+" if diff_val >= 0 else "-"
                    pnl_diff_label = f"\nPNL(가격차이): {diff_sign}{abs(diff_val):,.0f}"
                if entry_val is None and entry_price is not None:
                    entry_val = entry_price
            event_title = event
            reason_label = reason
            if event == "ZONE 변경":
                reason_label = "ZONE 전환"
                if reason.startswith("ZONE ") and "->" in reason:
                    event_title = f"ZONE 변경 {reason.replace('ZONE ', '')}"
            caption = (
                f"{self.live_cfg.market} {event_title} | {ts_label} | 가격 {price:,.0f}\n"
                f"{'' if event == 'ZONE 변경' else f'ZONE: {zone_label}\\n'}"
                f"사유: {reason_label}{pnl_diff_label}{pnl_real_label}\n"
                f"포지션 밸류: {pos_value:,.0f} ({ratio:.1f}%) / "
                f"현금 {cash_value:,.0f} ({(cash_value / total_equity * 100.0) if total_equity > 0 else 0.0:.1f}%) / "
                f"전체 자산 {total_equity:,.0f}"
            )
            thread = threading.Thread(
                target=send_photo,
                args=(str(path), caption),
                kwargs={"timeout_sec": 6},
                daemon=True,
            )
            thread.start()
        except Exception as exc:  # noqa: BLE001
            send_message(f"{self.live_cfg.market} {event} | 가격 {price:,.0f} | 사유: {reason} (스냅샷 실패: {exc})")
