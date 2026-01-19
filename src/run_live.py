from __future__ import annotations

import argparse
import fcntl
import logging
import sys
import time
from pathlib import Path
from dataclasses import replace
from typing import Any, Dict, Optional
import os
import json
import re
from datetime import datetime, timezone

import pandas as pd
from pandas.errors import EmptyDataError
import yaml

from .backtester import BrokerConfig
from .exchanges.upbit import UpbitClient
from .live_trader import LiveTrader, LiveTraderConfig
from .visualization.live_dashboard import LiveDashboard
from .run_backtest import _load_env_file
from .strategies.regime_live import RegimeStrategy, RegimeStrategyParams
from .telegram_bot import get_telegram_config, fetch_updates, send_message
from .indicators import bollinger_bands

logger = logging.getLogger("live")


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        data = yaml.safe_load(fp)
    if not isinstance(data, dict) or "run" not in data:
        raise ValueError("Invalid config file format.")
    return data


def build_broker_config(run_cfg: Dict[str, Any]) -> BrokerConfig:
    return BrokerConfig(
        initial_cash=float(run_cfg.get("initial_cash", 1000000.0)),
        fee_bps=float(run_cfg.get("fee_bps", 5.0)),
        slippage_bps=float(run_cfg.get("slippage_bps", 5.0)),
        risk_per_trade_pct=float(run_cfg.get("risk_per_trade", run_cfg.get("risk_per_trade_pct", 1.0))),
        allow_short=bool(run_cfg.get("allow_short", False)),
        pyramid_max=int(run_cfg.get("pyramid_max", 0)),
        pyramid_scale=float(run_cfg.get("pyramid_scale", 1.0)),
        atr_mult=float(run_cfg.get("atr_mult", 1.0)),
        band_gap_mult=float(run_cfg.get("band_gap_mult", 1.0)),
        bbwidth_mult=float(run_cfg.get("bbwidth_mult", 0.25)),
        rr_floor_pct=float(run_cfg.get("rr_floor_pct", 0.0015)),
        take_profit_rr=float(run_cfg.get("take_profit_rr", 0.0)),
        stop_loss_rr=float(run_cfg.get("stop_loss_rr", 0.0)),
        stop_at_band_break=bool(run_cfg.get("stop_at_band_break", False)),
        fast_stop_pct=float(run_cfg.get("fast_stop_pct", 0.10)),
        fast_stop_window_minutes=int(run_cfg.get("fast_stop_window_minutes", 15)),
    )


def build_strategy_params(run_cfg: Dict[str, Any]) -> RegimeStrategyParams:
    common_conditions_raw = run_cfg.get("entry_common_conditions", [])
    if isinstance(common_conditions_raw, str):
        common_conditions_iter = [common_conditions_raw]
    elif isinstance(common_conditions_raw, (list, tuple, set)):
        common_conditions_iter = list(common_conditions_raw)
    else:
        common_conditions_iter = []
    common_entry_conditions = tuple(
        str(item)
        for item in common_conditions_iter
        if item not in (None, "")
    )

    return RegimeStrategyParams(
        bb_period=int(run_cfg.get("bb_period", 20)),
        bb_std=float(run_cfg.get("bb_std", 2.0)),
        ma_period=int(run_cfg.get("ma_period", 50)),
        ma_type=str(run_cfg.get("ma_type", "sma")),
        mid_slope_gate=float(run_cfg.get("mid_slope_gate", -0.25)),
        require_ma_trending_up=bool(run_cfg.get("require_ma_trending_up", True)),
        fast_stop_pct=float(run_cfg.get("fast_stop_pct", 0.10)),
        fast_stop_window_minutes=int(run_cfg.get("fast_stop_window_minutes", 15)),
        pyramid_max=int(run_cfg.get("pyramid_max", 0)),
        allow_short=bool(run_cfg.get("allow_short", False)),
        exit_at_mid=bool(run_cfg.get("exit_at_mid", False)),
        atr_period=int(run_cfg.get("atr_period", 56)),
        use_mid_slope_gate=bool(run_cfg.get("entry_use_mid_slope_gate", True)),
        use_below_mid=bool(run_cfg.get("entry_use_below_mid", True)),
        use_bullish_reversal=bool(run_cfg.get("entry_use_bullish_reversal", True)),
        use_crossed_lower_band=bool(run_cfg.get("entry_use_crossed_lower_band", False)),
        use_ema5_rebound=bool(run_cfg.get("entry_use_ema5_rebound", run_cfg.get("entry_use_pullback_rebound", True))),
        strong_market_mid_slope_gate=float(run_cfg.get("strong_market_mid_slope_gate", 0.05)),
        ema5_rebound_position_threshold=float(run_cfg.get("ema5_rebound_position_threshold", 50.0)),
        common_entry_conditions=common_entry_conditions,
        rsi_threshold=float(run_cfg.get("rsi_threshold", 26.0)),
        volume_multiplier=float(run_cfg.get("volume_multiplier", 3.0)),
        rsi_period=int(run_cfg.get("rsi_period", 14)),
        vol_sma_period=int(run_cfg.get("vol_sma_period", 20)),
        rsi_threshold_s=float(run_cfg.get("rsi_s_threshold", run_cfg.get("rsi_threshold", 26.0))),
        rsi_threshold_n=float(run_cfg.get("rsi_n_threshold", run_cfg.get("rsi_threshold", 26.0))),
        golden_entry_enabled=bool(run_cfg.get("golden_entry_enabled", True)),
    )


def _load_applied_params() -> Dict[str, Dict[str, float]]:
    path = Path("outputs/dbband_V1/daily_opt/applied_params.json")
    if not path.exists():
        return {}
    try:
        import json
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def resolve_golden_params(market: str) -> Dict[str, float]:
    base = market.split('-')[1] if '-' in market else market
    golden_map = {
        "BTC": {
            "take_profit_pct": 1.5,
            "stop_loss_pct": 0.8,
            "rsi_threshold": 26.0,
            "volume_multiplier": 3.0,
            "rsi_period": 14,
            "bb_period": 20,
            "bb_std": 2.0,
            "vol_sma_period": 20,
            "rsi_s_threshold": 40.0,
            "rsi_n_threshold": 20.0,
        },
        "ETH": {
            "take_profit_pct": 2.5,
            "stop_loss_pct": 1.3,
            "rsi_threshold": 26.0,
            "volume_multiplier": 3.0,
            "rsi_period": 14,
            "bb_period": 20,
            "bb_std": 2.0,
            "vol_sma_period": 20,
            "rsi_s_threshold": 40.0,
            "rsi_n_threshold": 20.0,
        },
        "XRP": {
            "take_profit_pct": 2.0,
            "stop_loss_pct": 1.3,
            "rsi_threshold": 26.0,
            "volume_multiplier": 3.0,
            "rsi_period": 14,
            "bb_period": 20,
            "bb_std": 2.0,
            "vol_sma_period": 20,
            "rsi_s_threshold": 40.0,
            "rsi_n_threshold": 20.0,
        },
    }
    params = golden_map.get(base, {"take_profit_pct": 1.5, "stop_loss_pct": 0.8})
    applied = _load_applied_params().get(base)
    if applied:
        params = params.copy()
        params["take_profit_pct"] = float(applied.get("zone_n_profit_target", params["take_profit_pct"]) * 100.0)
        params["stop_loss_pct"] = abs(float(applied.get("zone_w_stop_loss", -params["stop_loss_pct"] / 100.0)) * 100.0)
        params["rsi_threshold"] = float(applied.get("rsi_threshold", params.get("rsi_threshold", 26.0)))
        params["volume_multiplier"] = float(applied.get("volume_multiplier", params.get("volume_multiplier", 3.0)))
        params["rsi_period"] = int(applied.get("rsi_period", params.get("rsi_period", 14)))
        params["bb_period"] = int(applied.get("bb_period", params.get("bb_period", 20)))
        params["bb_std"] = float(applied.get("bb_std", params.get("bb_std", 2.0)))
        params["vol_sma_period"] = int(applied.get("vol_sma_period", params.get("vol_sma_period", 20)))
        params["rsi_s_threshold"] = float(applied.get("rsi_s_threshold", params.get("rsi_s_threshold", params["rsi_threshold"])))
        params["rsi_n_threshold"] = float(applied.get("rsi_n_threshold", params.get("rsi_n_threshold", params["rsi_threshold"])))
    return params


def candles_to_dataframe(candles: Any) -> pd.DataFrame:
    df = pd.DataFrame(candles)
    if df.empty:
        return df
    df['timestamp'] = pd.to_datetime(
        df['candle_date_time_utc'],
        format='%Y-%m-%dT%H:%M:%S',
        utc=True,
        errors='coerce',
    )
    df = df.dropna(subset=['timestamp'])
    df = df.sort_values('timestamp').set_index('timestamp')
    df = df.rename(columns={
        'opening_price': 'open',
        'high_price': 'high',
        'low_price': 'low',
        'trade_price': 'close',
        'candle_acc_trade_volume': 'volume',
    })[['open', 'high', 'low', 'close', 'volume']]
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    else:
        df.index = df.index.tz_convert('UTC')
    return df


def load_telegram_offset(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return int(data.get("last_update_id", 0))
    except (OSError, ValueError, json.JSONDecodeError):
        return 0


def save_telegram_offset(path: Path, offset: int) -> None:
    path.write_text(json.dumps({"last_update_id": offset}), encoding="utf-8")


def parse_telegram_command(text: str, market: str) -> Optional[dict]:
    cleaned = text.strip().replace(" ", "")
    if not cleaned:
        return None
    buy_aliases = ("매수", "BUY")
    sell_aliases = ("청산", "매도", "SELL")
    pause_aliases = ("중지", "정지", "PAUSE", "STOP")
    resume_aliases = ("재개", "시작", "RESUME", "START")

    base = market.split('-')[-1].upper()
    symbol_prefix = rf"(?P<sym>[A-Za-z]*)"
    percent_suffix = r"(?P<pct>\d{1,3})(?:%|퍼센트)?"
    patterns = [
        (re.compile(rf"^{symbol_prefix}(?P<action>매수|BUY){percent_suffix}$", re.IGNORECASE), "buy"),
        (re.compile(rf"^{symbol_prefix}(?P<action>청산|매도|SELL){percent_suffix}$", re.IGNORECASE), "sell"),
        (re.compile(r"^전체청산$", re.IGNORECASE), "sell_all"),
        (re.compile(r"^전체거래중지$", re.IGNORECASE), "pause_all"),
        (re.compile(r"^전체거래재개$", re.IGNORECASE), "resume_all"),
        (re.compile(rf"^{symbol_prefix}(?P<action>중지|정지|PAUSE|STOP)$", re.IGNORECASE), "pause"),
        (re.compile(rf"^{symbol_prefix}(?P<action>재개|시작|RESUME|START)$", re.IGNORECASE), "resume"),
    ]
    for pattern, action in patterns:
        match = pattern.match(cleaned)
        if not match:
            continue
        sym_raw = (match.group("sym") or "").upper() if "sym" in match.groupdict() else ""
        sym_raw = sym_raw.replace("KRW-", "").replace("KRW", "")
        symbol = sym_raw if sym_raw else None
        pct = match.groupdict().get("pct")
        percent_value = int(pct) if pct and pct.isdigit() else None
        return {"action": action, "percent": percent_value, "symbol": symbol}

    action = None
    symbol = ""
    for suffix in buy_aliases:
        if cleaned.upper().endswith(suffix):
            action = "buy"
            symbol = cleaned[:-len(suffix)]
            break
    if action is None:
        for suffix in sell_aliases:
            if cleaned.upper().endswith(suffix):
                action = "sell"
                symbol = cleaned[:-len(suffix)]
                break
    if action is None:
        for suffix in pause_aliases:
            if cleaned.upper().endswith(suffix):
                action = "pause"
                symbol = cleaned[:-len(suffix)]
                break
    if action is None:
        for suffix in resume_aliases:
            if cleaned.upper().endswith(suffix):
                action = "resume"
                symbol = cleaned[:-len(suffix)]
                break
    if action is None:
        return None

    percent_value = None
    if symbol:
        if symbol.endswith("퍼센트"):
            raw = symbol[:-4]
            if raw.endswith("%"):
                raw = raw[:-1]
            if raw.isdigit():
                percent_value = int(raw)
                symbol = ""
        elif symbol.endswith("%"):
            raw = symbol[:-1]
            if raw.isdigit():
                percent_value = int(raw)
                symbol = ""
        else:
            digits = ""
            while symbol and symbol[-1].isdigit():
                digits = symbol[-1] + digits
                symbol = symbol[:-1]
            if digits:
                percent_value = int(digits)

    symbol = symbol.replace("KRW-", "").replace("KRW", "")
    symbol = symbol if symbol else None
    if action == "buy" and percent_value is None:
        percent_value = 30
    return {"action": action, "percent": percent_value, "symbol": symbol}


def _load_minute_cache(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, parse_dates=['timestamp'])
    except EmptyDataError:
        logger.warning("Cache 파일이 비어 있습니다: %s", path)
        return pd.DataFrame()
    if df.empty:
        return df
    df = df.set_index('timestamp') if 'timestamp' in df.columns else df
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    else:
        if df.index.tz is None:
            df.index = df.index.tz_localize('UTC')
        else:
            df.index = df.index.tz_convert('UTC')
    return df.sort_index()


def _update_minute_cache(
    client: UpbitClient,
    market: str,
    cache_path: Path,
    max_lookback_minutes: int | None = None,
) -> pd.DataFrame:
    df = _load_minute_cache(cache_path)
    if max_lookback_minutes and max_lookback_minutes > 0 and not df.empty:
        now = pd.Timestamp.utcnow()
        if now.tzinfo is None:
            now = now.tz_localize('UTC')
        else:
            now = now.tz_convert('UTC')
        lookback_start = now - pd.Timedelta(minutes=max_lookback_minutes)
        df = df[df.index >= lookback_start]
    if df.empty:
        last_ts = None
    else:
        last_ts = df.index.max()
    now = pd.Timestamp.utcnow()
    if now.tzinfo is None:
        now = now.tz_localize('UTC')
    else:
        now = now.tz_convert('UTC')
    lookback_start = None
    if max_lookback_minutes and max_lookback_minutes > 0:
        lookback_start = now - pd.Timedelta(minutes=max_lookback_minutes)
        if last_ts is None:
            last_ts = lookback_start
        elif last_ts < lookback_start:
            logger.warning(
                "Cache %s가 오래되어 최근 %d분만 갱신합니다 (last_ts=%s)",
                market,
                max_lookback_minutes,
                last_ts,
            )
            last_ts = lookback_start
    new_rows: list[pd.DataFrame] = []
    cursor = now
    while True:
        params = {"market": market, "count": 200, "to": cursor.strftime('%Y-%m-%dT%H:%M:%SZ')}
        url = f"{client.base_url}/v1/candles/minutes/1"
        resp = client.session.get(url, params=params, timeout=10)
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            break
        batch = candles_to_dataframe(rows)
        if batch.empty:
            break
        batch = batch.sort_index()
        if last_ts is not None:
            batch = batch[batch.index > last_ts]
        if batch.empty:
            break
        new_rows.append(batch)
        cursor = batch.index.min() - pd.Timedelta(minutes=1)
        if last_ts is not None and cursor <= last_ts:
            break
        time.sleep(0.1)
    if new_rows:
        df = pd.concat([df] + new_rows).sort_index()
        df = df[~df.index.duplicated(keep='last')]
        if lookback_start is not None:
            df = df[df.index >= lookback_start]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index_label='timestamp')
    return df


def _maybe_backfill_missing(
    client: UpbitClient,
    market: str,
    cache_path: Path,
    store_df: pd.DataFrame,
    interval_minutes: int,
    max_lookback_minutes: int | None = None,
) -> pd.DataFrame:
    if store_df.empty or not isinstance(store_df.index, pd.DatetimeIndex):
        return store_df
    gap = store_df.index.to_series().diff().max()
    if gap is not pd.NaT and gap > pd.Timedelta(minutes=interval_minutes * 2):
        try:
            return _update_minute_cache(client, market, cache_path, max_lookback_minutes)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to backfill %s gaps: %s", market, exc)
    return store_df


def _compute_daily_bands(minute_df: pd.DataFrame) -> pd.DataFrame:
    if minute_df.empty:
        return pd.DataFrame()
    daily = minute_df.resample('1D', label='left', closed='left').agg(
        open=('open', 'first'),
        high=('high', 'max'),
        low=('low', 'min'),
        close=('close', 'last'),
        volume=('volume', 'sum'),
    )
    daily = daily.dropna(subset=['close'])
    upper, mid, lower = bollinger_bands(daily['close'], period=20, std_mult=2.0)
    daily['daily_bb_upper'] = upper.shift(1)
    daily['daily_bb_mid'] = mid.shift(1)
    daily['daily_bb_lower'] = lower.shift(1)
    return daily[['daily_bb_upper', 'daily_bb_mid', 'daily_bb_lower']]


def _attach_daily_bands(minute_df: pd.DataFrame, daily_df: pd.DataFrame) -> pd.DataFrame:
    if minute_df.empty or daily_df.empty:
        return minute_df
    daily_map = daily_df.reindex(daily_df.index.normalize())
    day_index = minute_df.index.normalize()
    minute_df = minute_df.copy()
    minute_df['daily_bb_upper'] = daily_map['daily_bb_upper'].reindex(day_index, method='ffill').values
    minute_df['daily_bb_mid'] = daily_map['daily_bb_mid'].reindex(day_index, method='ffill').values
    if 'daily_bb_lower' in daily_map.columns:
        minute_df['daily_bb_lower'] = daily_map['daily_bb_lower'].reindex(day_index, method='ffill').values
    return minute_df


def load_trade_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        return []
    if df.empty:
        return []
    return df.to_dict(orient='records')


def poll_telegram_commands(offset_path: Path, market: str) -> list[dict]:
    config = get_telegram_config()
    if not config:
        return []
    _, chat_id = config
    last_offset = load_telegram_offset(offset_path)
    updates = fetch_updates(offset=last_offset + 1 if last_offset else None, timeout=0)
    actions: list[dict] = []
    max_update = last_offset
    for update in updates:
        update_id = update.get("update_id")
        if isinstance(update_id, int):
            max_update = max(max_update, update_id)
        message = update.get("message") or {}
        if str(message.get("chat", {}).get("id")) != str(chat_id):
            continue
        text = message.get("text") or ""
        action = parse_telegram_command(text, market)
        if action:
            actions.append(action)
    if max_update > last_offset:
        save_telegram_offset(offset_path, max_update)
    return actions


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run live trading loop")
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--interval', type=int, default=None, help='Minutes between checks (defaults to config timeframe)')
    parser.add_argument('--once', action='store_true', help='Run a single cycle then exit')
    args = parser.parse_args(argv)

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(level=log_level, format='[%(asctime)s] %(levelname)s %(name)s: %(message)s')

    _load_env_file()
    config = load_config(Path(args.config))
    run_cfg = config['run']

    market = str(run_cfg.get('symbol', 'KRW-BTC'))
    backup_cache_paths = {
        "KRW-BTC": Path("cache/KRWBTC_1m_2025-06-11_2026-01-11.csv"),
        "KRW-ETH": Path("cache/KRWETH_1m_2025-06-11_2026-01-11.csv"),
        "KRW-XRP": Path("cache/KRWXRP_1m_2025-06-11_2026-01-11.csv"),
    }
    live_cache_dir = Path(run_cfg.get("live_cache_dir", "outputs/live/cache"))
    live_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_paths: Dict[str, Path] = {}
    for cache_market, backup_path in backup_cache_paths.items():
        live_path = live_cache_dir / backup_path.name
        cache_paths[cache_market] = live_path
        if live_path.exists() and live_path.stat().st_size > 0:
            continue
        if backup_path.exists() and backup_path.stat().st_size > 0:
            try:
                live_path.write_bytes(backup_path.read_bytes())
                logger.info("Live cache seeded from backup: %s -> %s", backup_path, live_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Live cache seed failed (%s): %s", live_path, exc)
    interval_minutes = args.interval or int(run_cfg.get('timeframe', '15m').rstrip('m'))
    history_window_minutes = int(run_cfg.get('history_window_minutes', 24 * 60))
    log_path = Path(run_cfg.get('trade_log_path', 'outputs/live/trades_BTC.csv'))
    open_lots_path = Path(run_cfg.get('open_lots_path', 'outputs/live/open_lots_BTC.csv'))
    golden_params = resolve_golden_params(market)
    strategy_meta = {
        "market": market,
        "strategy": "DBB Golden",
        "rsi_threshold": golden_params.get("rsi_threshold", 26.0),
        "volume_multiplier": golden_params.get("volume_multiplier", 3.0),
        "rsi_period": golden_params.get("rsi_period", 14),
        "vol_sma_period": golden_params.get("vol_sma_period", 20),
        "rsi_s_threshold": golden_params.get("rsi_s_threshold", golden_params.get("rsi_threshold", 26.0)),
        "rsi_n_threshold": golden_params.get("rsi_n_threshold", golden_params.get("rsi_threshold", 26.0)),
        "zone_n_profit_target": golden_params["take_profit_pct"],
        "zone_w_stop_loss": golden_params["stop_loss_pct"],
        "golden_entry_pct": float(run_cfg.get("golden_entry_pct", 0.10)) * 100.0,
        "golden_max_positions": int(run_cfg.get("golden_max_positions", 10)),
        "bb_period": int(golden_params.get("bb_period", run_cfg.get("bb_period", 20))),
        "bb_std": float(golden_params.get("bb_std", run_cfg.get("bb_std", 2.0))),
    }
    manual = (
        "명령 예시:\n"
        "BTC매수30 / BTC청산 / BTC매도10%\n"
        "BTC매도10퍼센트 / 전체청산 / 전체거래중지 / 전체거래재개"
    )
    strategy_params = build_strategy_params(run_cfg)
    strategy_params = replace(
        strategy_params,
        rsi_threshold=float(golden_params.get("rsi_threshold", 26.0)),
        volume_multiplier=float(golden_params.get("volume_multiplier", 3.0)),
        rsi_period=int(golden_params.get("rsi_period", 14)),
        vol_sma_period=int(golden_params.get("vol_sma_period", 20)),
        rsi_threshold_s=float(golden_params.get("rsi_s_threshold", golden_params.get("rsi_threshold", 26.0))),
        rsi_threshold_n=float(golden_params.get("rsi_n_threshold", golden_params.get("rsi_threshold", 26.0))),
        bb_period=int(golden_params.get("bb_period", strategy_params.bb_period)),
        bb_std=float(golden_params.get("bb_std", strategy_params.bb_std)),
    )
    live_cfg = LiveTraderConfig(
        market=market,
        interval_minutes=interval_minutes,
        quote_currency=market.split('-')[0],
        trade_log_path=log_path,
        open_lots_path=open_lots_path,
        history_window_minutes=int(run_cfg.get('history_window_minutes', 24 * 60)),
        strong_market_use_alt_exit=bool(run_cfg.get('strong_market_use_alt_exit', True)),
        strong_market_take_profit_pct=float(run_cfg.get('strong_market_take_profit_pct', 10.0)),
        take_profit_pct=float(golden_params["take_profit_pct"]),
        stop_loss_pct=float(golden_params["stop_loss_pct"]),
        strategy_meta=strategy_meta,
        zone_w_trading_enabled=bool(run_cfg.get("zone_w_trading_enabled", False)),
        golden_mode=bool(run_cfg.get("golden_mode", True)),
        golden_entry_pct=float(run_cfg.get("golden_entry_pct", 0.10)),
        golden_max_positions=int(run_cfg.get("golden_max_positions", 10)),
        zone_n_profit_target=float(golden_params["take_profit_pct"]) / 100.0,
        zone_w_stop_loss=-float(golden_params["stop_loss_pct"]) / 100.0,
        rsi_threshold_s=float(golden_params.get("rsi_s_threshold", golden_params.get("rsi_threshold", 26.0))),
        rsi_threshold_n=float(golden_params.get("rsi_n_threshold", golden_params.get("rsi_threshold", 26.0))),
    )
    logger.info(
        "Live params %s: RSI=%s Vol=%s TP=%.2f%% SL=%.2f%% BB=%s/%s",
        market,
        strategy_meta.get("rsi_threshold"),
        strategy_meta.get("volume_multiplier"),
        float(golden_params["take_profit_pct"]),
        float(golden_params["stop_loss_pct"]),
        strategy_meta.get("bb_period"),
        strategy_meta.get("bb_std"),
    )

    lock_path = Path(run_cfg.get('lock_path', 'outputs/live/run.lock'))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = lock_path.open("w")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        logger.error("Another live trading process appears to be running (lock: %s). Exiting.", lock_path)
        return 1

    broker_cfg = build_broker_config(run_cfg)
    client = UpbitClient()
    minute_store: Dict[str, pd.DataFrame] = {}
    daily_bands: Dict[str, pd.DataFrame] = {}
    for cache_market, cache_path in cache_paths.items():
        try:
            minute_df = _update_minute_cache(
                client,
                cache_market,
                cache_path,
                history_window_minutes,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to update cache for %s: %s", cache_market, exc)
            minute_df = _load_minute_cache(cache_path)
            if minute_df.empty:
                backup_path = backup_cache_paths.get(cache_market)
                if backup_path and backup_path.exists() and backup_path.stat().st_size > 0:
                    try:
                        minute_df = _load_minute_cache(backup_path)
                        if not minute_df.empty:
                            cache_path.write_bytes(backup_path.read_bytes())
                            logger.info("Live cache restored from backup for %s", cache_market)
                    except Exception as exc2:  # noqa: BLE001
                        logger.warning("Backup cache restore failed for %s: %s", cache_market, exc2)
        minute_store[cache_market] = minute_df
        daily_bands[cache_market] = _compute_daily_bands(minute_df)
    dashboard_path = Path(run_cfg.get('dashboard_path', 'outputs/live/dashboard.html'))
    dashboard_max_trades = int(run_cfg.get('dashboard_max_trades', 10))
    dashboard = LiveDashboard(dashboard_path, max_trades=dashboard_max_trades)
    strategy = RegimeStrategy(strategy_params)
    trader = LiveTrader(client, strategy, broker_cfg, live_cfg, dashboard=dashboard)
    extra_traders: Dict[str, LiveTrader] = {}
    for extra_market in ("KRW-ETH", "KRW-XRP"):
        if extra_market == market:
            continue
        extra_params = resolve_golden_params(extra_market)
        symbol = extra_market.split("-")[-1]
        extra_meta = {
            "market": extra_market,
            "strategy": "DBB Golden",
            "rsi_threshold": extra_params.get("rsi_threshold", 26.0),
            "volume_multiplier": extra_params.get("volume_multiplier", 3.0),
            "rsi_period": extra_params.get("rsi_period", 14),
            "vol_sma_period": extra_params.get("vol_sma_period", 20),
            "rsi_s_threshold": extra_params.get("rsi_s_threshold", extra_params.get("rsi_threshold", 26.0)),
            "rsi_n_threshold": extra_params.get("rsi_n_threshold", extra_params.get("rsi_threshold", 26.0)),
            "zone_n_profit_target": extra_params["take_profit_pct"],
            "zone_w_stop_loss": extra_params["stop_loss_pct"],
            "golden_entry_pct": float(run_cfg.get("golden_entry_pct", 0.10)) * 100.0,
            "golden_max_positions": int(run_cfg.get("golden_max_positions", 10)),
            "bb_period": int(extra_params.get("bb_period", run_cfg.get("bb_period", 20))),
            "bb_std": float(extra_params.get("bb_std", run_cfg.get("bb_std", 2.0))),
        }
        logger.info(
            "Live params %s: RSI=%s Vol=%s TP=%.2f%% SL=%.2f%% BB=%s/%s",
            extra_market,
            extra_meta.get("rsi_threshold"),
            extra_meta.get("volume_multiplier"),
            float(extra_params["take_profit_pct"]),
            float(extra_params["stop_loss_pct"]),
            extra_meta.get("bb_period"),
            extra_meta.get("bb_std"),
        )
        extra_strategy_params = replace(
            strategy_params,
            rsi_threshold=float(extra_params.get("rsi_threshold", 26.0)),
            volume_multiplier=float(extra_params.get("volume_multiplier", 3.0)),
            rsi_period=int(extra_params.get("rsi_period", 14)),
            vol_sma_period=int(extra_params.get("vol_sma_period", 20)),
            rsi_threshold_s=float(extra_params.get("rsi_s_threshold", extra_params.get("rsi_threshold", 26.0))),
            rsi_threshold_n=float(extra_params.get("rsi_n_threshold", extra_params.get("rsi_threshold", 26.0))),
            bb_period=int(extra_params.get("bb_period", strategy_params.bb_period)),
            bb_std=float(extra_params.get("bb_std", strategy_params.bb_std)),
        )
        extra_cfg = LiveTraderConfig(
            market=extra_market,
            interval_minutes=interval_minutes,
            quote_currency=extra_market.split('-')[0],
            trade_log_path=Path(f"outputs/live/trades_{symbol}.csv"),
            open_lots_path=Path(f"outputs/live/open_lots_{symbol}.csv"),
            history_window_minutes=int(run_cfg.get('history_window_minutes', 24 * 60)),
            strong_market_use_alt_exit=bool(run_cfg.get('strong_market_use_alt_exit', True)),
            strong_market_take_profit_pct=float(run_cfg.get('strong_market_take_profit_pct', 10.0)),
            take_profit_pct=float(extra_params["take_profit_pct"]),
            stop_loss_pct=float(extra_params["stop_loss_pct"]),
            strategy_meta=extra_meta,
            zone_w_trading_enabled=bool(run_cfg.get("zone_w_trading_enabled", False)),
            golden_mode=bool(run_cfg.get("golden_mode", True)),
            golden_entry_pct=float(run_cfg.get("golden_entry_pct", 0.10)),
            golden_max_positions=int(run_cfg.get("golden_max_positions", 10)),
            zone_n_profit_target=float(extra_params["take_profit_pct"]) / 100.0,
            zone_w_stop_loss=-float(extra_params["stop_loss_pct"]) / 100.0,
            rsi_threshold_s=float(extra_params.get("rsi_s_threshold", extra_params.get("rsi_threshold", 26.0))),
            rsi_threshold_n=float(extra_params.get("rsi_n_threshold", extra_params.get("rsi_threshold", 26.0))),
        )
        extra_strategy = RegimeStrategy(extra_strategy_params)
        extra_traders[extra_market] = LiveTrader(client, extra_strategy, broker_cfg, extra_cfg, dashboard=None)
    telegram_offset_path = Path(run_cfg.get('telegram_offset_path', 'outputs/live/telegram_offset.json'))

    interval_seconds = interval_minutes * 60
    logger.info('Starting live trading loop for %s (interval=%d min)', market, interval_minutes)
    send_message(f"🧭 실거래 수동 명령 안내\n{manual}")
    param_order = ["KRW-BTC", "KRW-ETH", "KRW-XRP"]
    param_lines = []
    for sym in param_order:
        params = resolve_golden_params(sym)
        param_lines.append(
            f"{sym.split('-')[-1]} RSI({params.get('rsi_period', 14)}) "
            f"S<{params.get('rsi_s_threshold', params.get('rsi_threshold', 26.0)):.0f} "
            f"N<{params.get('rsi_n_threshold', params.get('rsi_threshold', 26.0)):.0f} / "
            f"BB {params.get('bb_period', 20)}/{params.get('bb_std', 2.0):.1f} / "
            f"VolSMA {params.get('vol_sma_period', 20)} / "
            f"Vol×{params.get('volume_multiplier', 3.0):.1f} / "
            f"TP {params['take_profit_pct']:.2f}% / SL {params['stop_loss_pct']:.2f}%"
        )
    if param_lines:
        send_message("📌 LIVE 파라미터\n" + "\n".join(param_lines))
    sent_zone_status = False
    try:
        while True:
            try:
                candles_raw = client.fetch_candles(market, minutes=interval_minutes, count=strategy.lookback)
                candles_df = candles_to_dataframe(candles_raw)
                store_df = minute_store.get(market, pd.DataFrame())
                store_df = pd.concat([store_df, candles_df]).sort_index()
                store_df = store_df[~store_df.index.duplicated(keep='last')]
                store_df = _maybe_backfill_missing(
                    client,
                    market,
                    cache_paths[market],
                    store_df,
                    interval_minutes,
                    history_window_minutes,
                )
                if not store_df.empty:
                    store_df = store_df[store_df.index >= store_df.index.max() - pd.Timedelta(days=120)]
                minute_store[market] = store_df
                daily_bands[market] = _compute_daily_bands(store_df)
                store_df = _attach_daily_bands(store_df, daily_bands[market])
                minute_store[market] = store_df
                candles_df = store_df
                candle_map: Dict[str, pd.DataFrame] = {market: candles_df}
                extra_assets: list[dict] = []
                for extra_market, extra_trader in extra_traders.items():
                    try:
                        extra_raw = client.fetch_candles(extra_market, minutes=interval_minutes, count=extra_trader.strategy.lookback)
                        extra_df = candles_to_dataframe(extra_raw)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed to load %s candles: %s", extra_market, exc)
                        continue
                    store_df = minute_store.get(extra_market, pd.DataFrame())
                    store_df = pd.concat([store_df, extra_df]).sort_index()
                    store_df = store_df[~store_df.index.duplicated(keep='last')]
                    store_df = _maybe_backfill_missing(
                        client,
                        extra_market,
                        cache_paths[extra_market],
                        store_df,
                        interval_minutes,
                        history_window_minutes,
                    )
                    if not store_df.empty:
                        store_df = store_df[store_df.index >= store_df.index.max() - pd.Timedelta(days=120)]
                    minute_store[extra_market] = store_df
                    daily_bands[extra_market] = _compute_daily_bands(store_df)
                    store_df = _attach_daily_bands(store_df, daily_bands[extra_market])
                    minute_store[extra_market] = store_df
                    candle_map[extra_market] = store_df
                    extra_trader.step(store_df)
                    enriched = extra_trader.history if not extra_trader.history.empty else (
                        extra_trader.strategy.last_enriched if extra_trader.strategy.last_enriched is not None else extra_trader.strategy.history
                    )
                    extra_assets.append(
                        {
                            "market": extra_market,
                            "candles": enriched,
                            "trades": extra_trader.trades,
                            "lots": extra_trader.lots,
                            "signal": extra_trader.last_signal,
                            "strategy_meta": extra_trader.strategy_meta,
                            "cash": extra_trader.latest_cash,
                        }
                    )
                trader.total_cash_override = trader.latest_cash
                total_position_value = 0.0
                if not candles_df.empty:
                    btc_close = float(candles_df['close'].iloc[-1])
                    total_position_value += sum(lot.qty * btc_close for lot in trader.lots if lot.side == 'long')
                for asset in extra_assets:
                    asset_df = asset.get("candles")
                    if isinstance(asset_df, pd.DataFrame) and not asset_df.empty:
                        asset_close = float(asset_df['close'].iloc[-1])
                        total_position_value += sum(
                            lot.qty * asset_close for lot in (asset.get("lots") or []) if lot.side == 'long'
                        )
                total_equity = trader.latest_cash + total_position_value
                trader.total_equity_override = total_equity
                for extra_market, extra_trader in extra_traders.items():
                    extra_trader.total_cash_override = trader.latest_cash
                    extra_trader.total_equity_override = total_equity
                trader.dashboard_extra_assets = extra_assets
                zone_map: Dict[str, str] = {}
                for asset in extra_assets:
                    market_name = str(asset.get("market", "") or "")
                    candles = asset.get("candles")
                    if not isinstance(candles, pd.DataFrame) or candles.empty:
                        continue
                    last_row = candles.iloc[-1]
                    close_val = float(last_row["close"])
                    zone_val = (
                        extra_traders.get(market_name)._resolve_zone(last_row, close_val)
                        if market_name in extra_traders
                        else None
                    )
                    if zone_val:
                        zone_map[market_name] = zone_val
                if not candles_df.empty:
                    last_row = candles_df.iloc[-1]
                    close_val = float(last_row["close"])
                    zone_val = trader._resolve_zone(last_row, close_val)
                    if zone_val:
                        zone_map[market] = zone_val
                if zone_map and not sent_zone_status:
                    ordered_markets = ["KRW-BTC", "KRW-ETH", "KRW-XRP"]
                    zone_text = " / ".join(
                        f"{key.split('-')[-1]} {zone_map.get(key, '-')}" for key in ordered_markets
                    )
                    send_message(f"📌 현재 ZONE 현황: {zone_text}")
                    for key in ordered_markets:
                        close_df = candle_map.get(key)
                        if not isinstance(close_df, pd.DataFrame) or close_df.empty:
                            continue
                        last_ts = close_df.index[-1]
                        last_row = close_df.iloc[-1]
                        last_close = float(last_row['close'])
                        trader_ref = trader if key == market else extra_traders.get(key)
                        if trader_ref is None:
                            continue
                        if getattr(trader_ref, "history", pd.DataFrame()).empty:
                            trader_ref.history = close_df.copy()
                        trader_ref.last_zone = zone_map.get(key)
                        trader_ref._send_trade_snapshot(
                            "ZONE 변경",
                            last_ts,
                            last_close,
                            reason=f"ZONE {zone_map.get(key, '-')}",
                        )
                        trader_ref.allow_zone_notifications = True
                    sent_zone_status = True
                ts = trader.step(candles_df)
                if ts is not None:
                    logger.info('Processed candle at %s', ts)
                actions = poll_telegram_commands(telegram_offset_path, market)
                if actions:
                    market_map = {market.split("-")[-1].upper(): market}
                    for extra_market in extra_traders.keys():
                        market_map[extra_market.split("-")[-1].upper()] = extra_market
                    for action in actions:
                        symbol = (action.get("symbol") or market.split("-")[-1]).upper()
                        action_type = action.get("action")
                        if action_type in ("sell_all", "pause_all", "resume_all"):
                            per_action = "sell_all"
                            if action_type == "pause_all":
                                per_action = "pause"
                            elif action_type == "resume_all":
                                per_action = "resume"
                            for target_market, target_trader in [(market, trader), *extra_traders.items()]:
                                target_candles = candle_map.get(target_market)
                                if target_candles is None:
                                    continue
                                target_trader.handle_manual_actions([{"action": per_action}], target_candles)
                            continue
                        target_market = market_map.get(symbol)
                        if not target_market:
                            send_message(f"⚠️ 알 수 없는 심볼: {symbol}")
                            continue
                        target_trader = trader if target_market == market else extra_traders.get(target_market)
                        target_candles = candle_map.get(target_market)
                        if target_trader is None or target_candles is None:
                            send_message(f"⚠️ 대상 데이터 없음: {symbol}")
                            continue
                        target_trader.handle_manual_actions([action], target_candles)
            except Exception as exc:  # noqa: BLE001
                logger.exception('Live trading step failed: %s', exc)
            if args.once:
                break
            now = pd.Timestamp.utcnow()
            if now.tzinfo is None:
                now = now.tz_localize('UTC')
            expected_next = now.floor(f'{interval_minutes}min') + pd.Timedelta(minutes=interval_minutes)
            delta = (expected_next - now).total_seconds()
            if delta < 0:
                delta = interval_seconds
            sleep_for = max(5.0, min(interval_seconds, delta))
            wake_time_local = (now + pd.Timedelta(seconds=sleep_for)).tz_convert('Asia/Seoul')
            logger.info('Sleeping %.0f seconds (next check around %s)', sleep_for, wake_time_local.strftime('%Y-%m-%d %H:%M:%S KST'))
            time.sleep(sleep_for)
    finally:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            lock_file.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
