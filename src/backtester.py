from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List

import pandas as pd

from .constants import UPBIT_TAKER_FEE_BPS


@dataclass
class BrokerConfig:
    initial_cash: float = 10000.0
    fee_bps: float = UPBIT_TAKER_FEE_BPS  # per fill (enter/exit)
    slippage_bps: float = 5.0        # applied to price when filling
    risk_per_trade_pct: float = 1.0  # % of equity per trade
    allow_short: bool = False
    pyramid_max: int = 0             # additional adds allowed beyond initial lot
    pyramid_scale: float = 1.0       # kth add size multiplier (scale**k)
    atr_mult: float = 1.0
    band_gap_mult: float = 1.0
    bbwidth_mult: float = 0.25
    rr_floor_pct: float = 0.002
    take_profit_rr: float = 0.0
    stop_loss_rr: float = 0.0
    stop_at_band_break: bool = False
    r_mode: str = "hybrid"
    fast_stop_pct: float = 0.10
    fast_stop_window_minutes: int = 15  # retained for compatibility but unused in fast stop
    enable_decline_exit: bool = True
    ignore_exit_signals: bool = False


@dataclass
class RunResult:
    equity: pd.Series
    trades: pd.DataFrame
    summary: dict


@dataclass
class Lot:
    trade_id: str
    lot_id: str
    side: str
    qty: float
    entry_price: float
    entry_fee: float
    entry_signal_time: pd.Timestamp
    entry_fill_time: pd.Timestamp
    gate_price: Optional[float]
    fast_stop_price: Optional[float]
    stop_loss_price: Optional[float]
    high_price: float
    last_close: float
    decline_triggered: bool = False
    risk_unit: float = 0.0
    add_index: int = 0


def _apply_slippage(price: float, bps: float, side: str, is_entry: bool) -> float:
    margin = bps / 10_000
    if side == "long":
        return price * (1 + margin) if is_entry else price * (1 - margin)
    return price * (1 - margin) if is_entry else price * (1 + margin)


def _size_by_cash(cash: float, price: float, risk_pct: float, scale: float, add_idx: int) -> float:
    return (cash * (risk_pct / 100.0) * (scale ** add_idx)) / max(price, 1e-12)


def _lot_gate_price(entry_price: float, gate_ratio: float, side: str) -> Optional[float]:
    if gate_ratio <= 0:
        return None
    if side == 'long':
        return entry_price * (1 + gate_ratio)
    return entry_price * (1 - gate_ratio)


def _lot_fast_stop(entry_price: float, cfg: BrokerConfig, side: str, fill_time: pd.Timestamp) -> Optional[float]:
    if cfg.fast_stop_pct <= 0:
        return None
    if side == 'long':
        price = entry_price * (1 - cfg.fast_stop_pct)
    else:
        price = entry_price * (1 + cfg.fast_stop_pct)
    return price


def _close_lot(
    lot: Lot,
    fill_price: float,
    exit_time: pd.Timestamp,
    reason: str,
    cash: float,
    cfg: BrokerConfig,
    *,
    actual_exit_fee: Optional[float] = None,
) -> Tuple[float, dict]:
    # 🧮 수수료 계산: 청산할 때도 거래 금액에 비례한 수수료가 빠져나가요.
    exit_fee = actual_exit_fee if actual_exit_fee is not None else abs(fill_price * lot.qty) * (cfg.fee_bps / 10_000)
    # 💼 롱은 팔아서 현금을 늘리고, 숏은 다시 사서 현금을 줄이며 포지션을 닫아요.
    if lot.side == 'long':
        cash += lot.qty * fill_price - exit_fee
        pnl = lot.qty * (fill_price - lot.entry_price) - lot.entry_fee - exit_fee
    else:
        cash -= lot.qty * fill_price + exit_fee
        pnl = lot.qty * (lot.entry_price - fill_price) - lot.entry_fee - exit_fee
    # 🧾 거래 기록: 언제 들어가고 나왔는지, 왜 나왔는지 등을 표 형태로 남깁니다.
    trade = {
        'trade_id': lot.trade_id,
        'lot_id': lot.lot_id,
        'entry_signal_time': lot.entry_signal_time,
        'entry_time': lot.entry_fill_time,
        'exit_time': exit_time,
        'side': lot.side,
        'entry_price': lot.entry_price,
        'exit_price': fill_price,
        'qty': lot.qty,
        'entry_fee': lot.entry_fee,
        'exit_fee': exit_fee,
        'pnl': pnl,
        'adds': lot.add_index,
        'take_profit': None,
        'stop_loss': lot.stop_loss_price if lot.stop_loss_price is not None else lot.fast_stop_price,
        'exit_reason': reason,
        'risk_unit': lot.risk_unit,
        'peak_price': lot.high_price,
    }
    return cash, trade


def run_backtest(df: pd.DataFrame, signals: pd.DataFrame, cfg: BrokerConfig) -> RunResult:
    """Lot-aware backtester with per-entry gating and fast-stop handling."""

    if len(df) == 0:
        return RunResult(pd.Series(dtype='float64'), pd.DataFrame(), summary={})

    df = df.copy()
    df['fifteen_min_price'] = df['close'].shift(1)
    sig = signals.copy()
    entries = sig[["long_entry", "short_entry"]].fillna(False)
    exits = sig[["long_exit", "short_exit"]].fillna(False)
    exit_reasons = None
    exit_prices = None
    stop_loss_prices = None
    if "long_exit_reason" in sig.columns or "short_exit_reason" in sig.columns:
        exit_reasons = sig.reindex(entries.index).copy()
    if "long_exit_price" in sig.columns or "short_exit_price" in sig.columns:
        exit_prices = sig.reindex(entries.index).copy()
    if "long_stop_loss_price" in sig.columns or "short_stop_loss_price" in sig.columns:
        stop_loss_prices = sig.reindex(entries.index).copy()
    pyramid_allowed = sig.get('allow_pyramid')
    if pyramid_allowed is not None:
        pyramid_allowed = pyramid_allowed.reindex(entries.index).fillna(False)

    cash = cfg.initial_cash
    lots: List[Lot] = []
    equity_series: List[Tuple[pd.Timestamp, float]] = []
    trades: List[dict] = []

    trade_sequence = 0
    lot_sequence_map: Dict[str, int] = {}
    active_trade_id = {'long': None, 'short': None}

    exit_gate_ratio = (cfg.fee_bps + cfg.slippage_bps) / 10_000.0

    for i in range(len(df) - 1):
        row = df.iloc[i]
        row_next = df.iloc[i + 1]
        t = row.name
        t_next = row_next.name

        close_now = float(row['close'])
        high_now = float(row.get('high', close_now))
        low_now = float(row.get('low', close_now))
        fifteen_price = row.get('fifteen_min_price')
        o_next = float(row_next['open'])

        position_value = sum((lot.qty if lot.side == 'long' else -lot.qty) * close_now for lot in lots)
        equity_series.append((t, cash + position_value))

        for lot in lots:
            if lot.side == 'long':
                # 🧗 롱 포지션이라면 새로 찍은 최고가를 기억하고, 가격이 꺾이면 하락 경보를 켭니다.
                if high_now > lot.high_price:
                    lot.high_price = high_now
                    lot.decline_triggered = False
                elif close_now < lot.last_close - 1e-12:
                    lot.decline_triggered = True
            else:
                # 📉 숏 포지션은 반대로 최저가를 추적하며, 반등이 나오면 하락 경보를 켜요.
                if low_now < lot.high_price:
                    lot.high_price = low_now
                    lot.decline_triggered = False
                elif close_now > lot.last_close + 1e-12:
                    lot.decline_triggered = True
            lot.last_close = close_now

        fast_stop_triggered: List[Lot] = []
        if lots and cfg.fast_stop_pct > 0 and fifteen_price is not None and not pd.isna(fifteen_price):
            for lot in lots:
                threshold = fifteen_price * (1 - cfg.fast_stop_pct) if lot.side == 'long' else fifteen_price * (1 + cfg.fast_stop_pct)
                if lot.side == 'long' and close_now <= threshold:
                    fast_stop_triggered.append(lot)
                elif lot.side == 'short' and close_now >= threshold:
                    fast_stop_triggered.append(lot)

        if fast_stop_triggered:
            for lot in list(fast_stop_triggered):
                # 🚪 다음 봉 시가에 바로 탈출한다고 가정하고 슬리피지(미끄러짐)를 적용합니다.
                fill_price = _apply_slippage(o_next, cfg.slippage_bps, lot.side, is_entry=False)
                cash, trade = _close_lot(lot, fill_price, t_next, 'stop_loss', cash, cfg)
                trades.append(trade)
                lots.remove(lot)
                if not any(other.trade_id == lot.trade_id for other in lots):
                    lot_sequence_map.pop(lot.trade_id, None)
                    active_trade_id[lot.side] = None
            continue

        # Hard stop from strategy (fixed stop price)
        for lot in list(lots):
            if lot.stop_loss_price is None:
                continue
            if (lot.side == 'long' and low_now <= lot.stop_loss_price) or (
                lot.side == 'short' and high_now >= lot.stop_loss_price
            ):
                if lot.side == 'long':
                    fill_price = lot.stop_loss_price * 0.998
                else:
                    fill_price = lot.stop_loss_price * 1.002
                cash, trade = _close_lot(lot, fill_price, t_next, 'HARD_STOP', cash, cfg)
                trades.append(trade)
                lots.remove(lot)
                if not any(other.trade_id == lot.trade_id for other in lots):
                    lot_sequence_map.pop(lot.trade_id, None)
                    active_trade_id[lot.side] = None

        for lot in list(lots):
            if lot.fast_stop_price is not None:
                if (lot.side == 'long' and low_now <= lot.fast_stop_price) or (lot.side == 'short' and high_now >= lot.fast_stop_price):
                    fill_price = _apply_slippage(o_next, cfg.slippage_bps, lot.side, is_entry=False)
                    cash, trade = _close_lot(lot, fill_price, t_next, 'stop_loss', cash, cfg)
                    trades.append(trade)
                    lots.remove(lot)
                    if not any(other.trade_id == lot.trade_id for other in lots):
                        lot_sequence_map.pop(lot.trade_id, None)
                        active_trade_id[lot.side] = None

        # Decline-driven exits
        if cfg.enable_decline_exit:
            for lot in list(lots):
                if lot.decline_triggered:
                    # 📉 가격이 계속 미끄러지면, 손실을 키우지 않도록 바로 탈출 준비를 합니다.
                    fill_price = _apply_slippage(o_next, cfg.slippage_bps, lot.side, is_entry=False)
                    gate_ok = True
                    if lot.gate_price is not None:
                        gate_ok = fill_price >= lot.gate_price if lot.side == 'long' else fill_price <= lot.gate_price
                    if gate_ok:
                        cash, trade = _close_lot(lot, fill_price, t_next, 'decline', cash, cfg)
                        trades.append(trade)
                        lots.remove(lot)
                        if not any(other.trade_id == lot.trade_id for other in lots):
                            lot_sequence_map.pop(lot.trade_id, None)
                            active_trade_id[lot.side] = None

        long_signal_exit = bool(exits.loc[t, 'long_exit']) if 'long_exit' in exits else False
        short_signal_exit = bool(exits.loc[t, 'short_exit']) if 'short_exit' in exits else False
        for lot in list(lots):
            need_exit = (lot.side == 'long' and long_signal_exit) or (lot.side == 'short' and short_signal_exit)
            if not need_exit:
                continue
            # ✅ 전략이 “지금이 청산 타이밍!”이라고 알려주면, 안전하게 빠져나갈 준비를 해요.
            fill_price = _apply_slippage(o_next, cfg.slippage_bps, lot.side, is_entry=False)
            gate_ok = True
            if lot.gate_price is not None:
                gate_ok = fill_price >= lot.gate_price if lot.side == 'long' else fill_price <= lot.gate_price
            if not gate_ok:
                continue
            reason = 'stop_loss' if cfg.ignore_exit_signals else 'signal'
            if exit_reasons is not None:
                reason_col = 'long_exit_reason' if lot.side == 'long' else 'short_exit_reason'
                if reason_col in exit_reasons.columns:
                    reason_value = exit_reasons.loc[t, reason_col]
                    if isinstance(reason_value, str) and reason_value:
                        reason = reason_value
            if exit_prices is not None:
                price_col = 'long_exit_price' if lot.side == 'long' else 'short_exit_price'
                if price_col in exit_prices.columns:
                    exec_price = exit_prices.loc[t, price_col]
                    if pd.notna(exec_price):
                        exec_price = float(exec_price)
                        if lot.side == 'long':
                            fill_price = exec_price * 0.998
                        else:
                            fill_price = exec_price * 1.002
            cash, trade = _close_lot(lot, fill_price, t_next, reason, cash, cfg)
            trades.append(trade)
            lots.remove(lot)
            if not any(other.trade_id == lot.trade_id for other in lots):
                lot_sequence_map.pop(lot.trade_id, None)
                active_trade_id[lot.side] = None

        if entries.loc[t, 'long_entry']:
            existing_long_lots = [lot for lot in lots if lot.side == 'long']
            if existing_long_lots:
                new_add_index = max(lot.add_index for lot in existing_long_lots) + 1
                can_add = new_add_index <= cfg.pyramid_max and (
                    pyramid_allowed is None or bool(pyramid_allowed.loc[t])
                )
            else:
                new_add_index = 0
                can_add = True

            if can_add:
                fill_price = _apply_slippage(o_next, cfg.slippage_bps, 'long', is_entry=True)
                qty = _size_by_cash(cash, fill_price, cfg.risk_per_trade_pct, cfg.pyramid_scale, new_add_index)
                if qty > 0:
                    entry_fee = fill_price * qty * (cfg.fee_bps / 10_000)
                    cash -= fill_price * qty + entry_fee

                    if new_add_index == 0 or active_trade_id['long'] is None:
                        trade_sequence += 1
                        trade_id = f"{t.strftime('%Y%m%d%H%M%S')}-{trade_sequence:03d}"
                        active_trade_id['long'] = trade_id
                        lot_sequence_map[trade_id] = 0
                    trade_id = active_trade_id['long']
                    lot_sequence_map[trade_id] = lot_sequence_map.get(trade_id, 0) + 1
                    lot_id = f"{trade_id}-{lot_sequence_map[trade_id]:02d}"

                    gate_price = _lot_gate_price(fill_price, exit_gate_ratio, 'long')
                    fast_stop_price = _lot_fast_stop(fill_price, cfg, 'long', t_next)
                    stop_loss_price = None
                    if stop_loss_prices is not None and 'long_stop_loss_price' in stop_loss_prices.columns:
                        candidate = stop_loss_prices.loc[t, 'long_stop_loss_price']
                        if pd.notna(candidate):
                            stop_loss_price = float(candidate)
                    risk_unit = _compute_r(row, 'long', cfg, fill_price)
                    high_price = float(row.get('high', fill_price))
                    last_close = float(row.get('close', fill_price))

                    lot = Lot(
                        trade_id=trade_id,
                        lot_id=lot_id,
                        side='long',
                        qty=qty,
                        entry_price=fill_price,
                        entry_fee=entry_fee,
                        entry_signal_time=t,
                        entry_fill_time=t_next,
                        gate_price=gate_price,
                        fast_stop_price=fast_stop_price,
                        stop_loss_price=stop_loss_price,
                        high_price=high_price,
                        last_close=last_close,
                        risk_unit=risk_unit,
                        add_index=new_add_index,
                    )
                    lots.append(lot)

    t_last = df.index[-1]
    close_last = float(df.iloc[-1]['close'])
    position_value = sum((lot.qty if lot.side == 'long' else -lot.qty) * close_last for lot in lots)
    equity_series.append((t_last, cash + position_value))

    eq_index = [ts for ts, _ in equity_series]
    eq_values = [val for _, val in equity_series]
    equity_series_pd = pd.Series(eq_values, index=eq_index, dtype='float64')
    trades_df = pd.DataFrame(trades)
    return RunResult(equity_series_pd, trades_df, summary={})


def _compute_r(row: pd.Series, side: str, cfg: BrokerConfig, entry_price: float) -> float:
    upper = float(row.get('bb_upper', float('nan')))
    lower = float(row.get('bb_lower', float('nan')))
    atr_val = float(row.get('atr', float('nan')))
    bbw = upper - lower if pd.notna(upper) and pd.notna(lower) else float('nan')

    if side == 'long':
        band_gap = abs(entry_price - lower) if pd.notna(lower) else float('nan')
    else:
        band_gap = abs(upper - entry_price) if pd.notna(upper) else float('nan')

    candidates: List[float] = []
    if cfg.atr_mult > 0 and pd.notna(atr_val):
        candidates.append(cfg.atr_mult * atr_val)
    if cfg.band_gap_mult > 0 and pd.notna(band_gap):
        candidates.append(cfg.band_gap_mult * band_gap)
    if cfg.bbwidth_mult > 0 and pd.notna(bbw):
        candidates.append(cfg.bbwidth_mult * bbw)
    if cfg.rr_floor_pct > 0:
        candidates.append(cfg.rr_floor_pct * max(entry_price, 1e-12))

    r_value = max(candidates) if candidates else abs(entry_price) * 0.01
    return max(r_value, 1e-12)


def _compute_targets(row: pd.Series, side: str, entry_price: float, cfg: BrokerConfig, r_value: float, previous_stop: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    if cfg.take_profit_rr > 0:
        if side == 'long':
            take_profit = entry_price + cfg.take_profit_rr * r_value
        else:
            take_profit = entry_price - cfg.take_profit_rr * r_value
    else:
        take_profit = None

    stop_loss = previous_stop
    if cfg.stop_loss_rr > 0:
        candidate = entry_price - cfg.stop_loss_rr * r_value if side == 'long' else entry_price + cfg.stop_loss_rr * r_value
        if cfg.stop_at_band_break:
            lower = row.get('bb_lower')
            upper = row.get('bb_upper')
            if side == 'long' and pd.notna(lower):
                candidate = min(candidate, float(lower))
            if side == 'short' and pd.notna(upper):
                candidate = max(candidate, float(upper))
        if previous_stop is None:
            stop_loss = candidate
        else:
            if side == 'long':
                stop_loss = min(previous_stop, candidate)
            else:
                stop_loss = max(previous_stop, candidate)
    elif previous_stop is None:
        stop_loss = None

    return take_profit, stop_loss
