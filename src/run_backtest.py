from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Dict

import pandas as pd
import yaml

from .data_loader import load_ohlcv_csv
from .constants import UPBIT_TAKER_FEE_BPS
from .gemini_client import GeminiConfig, GeminiError, review_backtest
from .indicators import (
    bollinger_bands,
    sma,
    ema,
    bb_width,
    percent_b,
    mid_cross_frequency,
    atr,
    adx,
)
from .strategies.bbands import BBandsParams, generate_signals as generate_basic_signals
from .strategies.bbands_v2 import BBandsV2Params, generate_signals as generate_v2_signals
from .strategies.bbands_v3 import BBandsV3Params, generate_signals as generate_v3_signals
from .strategies.bbands_v4 import BBandsV4Params, generate_signals as generate_v4_signals
from .strategies.bbands_v5 import BBandsV5Params, generate_signals as generate_v5_signals, strategy_ver as bbands_v5_ver
from .strategies.cap_rebound import CapReboundParams, generate_capitulation_rebound_signals
from .backtester import run_backtest, BrokerConfig
from .metrics import summarize, ScoreWeights
from .plotter import plot_bbands
from .diagnostics import (
    generate_report,
    _pick_pnl_column,
    _build_chart,
    _load_equity_curve,
    _build_equity_chart,
)
from .utils.telegram_sender import send_message, send_photo


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _load_env_file(path: Path = Path('.env')) -> None:
    if not path.exists():
        return
    try:
        for raw in path.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, default=None)
    ap.add_argument('--data', type=str)
    ap.add_argument('--symbol', type=str, default='UNKNOWN')
    ap.add_argument('--timeframe', type=str, default='1h')
    ap.add_argument('--strategy', type=str, default='mean_reversion', choices=['mean_reversion', 'breakout', 'bbands_v2', 'bbands_v3', 'bbands_v4', 'bbands_v5', 'bbands_regime', 'capitulation_rebound'])
    ap.add_argument('--allow_short', type=str, default='false')
    ap.add_argument('--initial_cash', type=float, default=1000000000.0)
    ap.add_argument('--risk_per_trade', type=float, default=0.01)
    ap.add_argument('--fee_bps', type=float, default=UPBIT_TAKER_FEE_BPS)
    ap.add_argument('--slippage_bps', type=float, default=5.0)
    ap.add_argument('--bb_period', type=int, default=20)
    ap.add_argument('--bb_std', type=float, default=2.0)
    ap.add_argument('--ma_period', type=int, default=50)
    ap.add_argument('--ma_type', type=str, default='sma', choices=['sma', 'ema'])
    ap.add_argument('--exit_at_mid', type=str, default='false')
    ap.add_argument('--stop_at_band_break', type=str, default='false')
    ap.add_argument('--plot', type=str, default='true')
    ap.add_argument('--out_dir', type=str, default='./outputs')
    ap.add_argument('--display_tz', type=str, default=None)
    ap.add_argument('--pyramid_max', type=int, default=100)
    ap.add_argument('--pyramid_scale', type=float, default=1.0)
    ap.add_argument('--atr_period', type=int, default=14)
    ap.add_argument('--atr_mult', type=float, default=1.0)
    ap.add_argument('--band_gap_mult', type=float, default=1.0)
    ap.add_argument('--bbwidth_mult', type=float, default=1.0)
    ap.add_argument('--rr_floor_pct', type=float, default=0.002)
    ap.add_argument('--take_profit_rr', type=float, default=0.0)
    ap.add_argument('--stop_loss_rr', type=float, default=0.0)
    ap.add_argument('--mid_slope_gate', type=float, default=-0.25,
                    help='Minimum Bollinger midline slope required to allow long entries')
    ap.add_argument('--fast_stop_pct', type=float, default=0.10,
                    help='Fractional drawdown (e.g., 0.10 = 10%) triggering fast stop')
    ap.add_argument('--fast_stop_window_minutes', type=int, default=15,
                    help='Window in minutes for fast stop evaluation')
    ap.add_argument('--r_mode', type=str, default='hybrid', choices=['hybrid'])
    ap.add_argument('--cap_window', type=int, default=30)
    ap.add_argument('--cap_dd', type=float, default=0.08)
    ap.add_argument('--cap_atr_mult', type=float, default=3.0)
    ap.add_argument('--cap_atr_z_window', type=int, default=100)
    ap.add_argument('--cap_atr_z_thresh', type=float, default=2.0)
    ap.add_argument('--cap_volume_window', type=int, default=40)
    ap.add_argument('--cap_volume_ratio', type=float, default=3.0)
    ap.add_argument('--cap_min_green', type=int, default=0)
    ap.add_argument('--cap_cooldown', type=int, default=5)
    ap.add_argument('--cap_require_bb', type=str, default='true')
    ap.add_argument('--cap_use_trend_exit', type=str, default='true')
    ap.add_argument('--score_w_sharpe', type=float, default=1.0)
    ap.add_argument('--score_w_cagr', type=float, default=0.3)
    ap.add_argument('--score_w_pf', type=float, default=0.3)
    ap.add_argument('--score_dd_cap', type=float, default=0.05)
    ap.add_argument('--score_lambda_dd', type=float, default=2.0)
    ap.add_argument('--score_nt_min', type=int, default=20)
    ap.add_argument('--score_lambda_nt', type=float, default=0.2)
    ap.add_argument('--width_z_window', type=int, default=300)
    ap.add_argument('--start', type=str, default=None, help='Backtest start timestamp (UTC)')
    ap.add_argument('--end', type=str, default=None, help='Backtest end timestamp (UTC)')
    ap.add_argument('--breakout_threshold', type=float, default=0.0)
    ap.add_argument('--adx_threshold', type=float, default=20.0)
    ap.add_argument('--volatility_threshold', type=float, default=0.005)
    ap.add_argument('--atr_stop_mult', type=float, default=2.0)
    ap.add_argument('--atr_take_mult', type=float, default=4.0)
    ap.add_argument('--force_entry_on_start', type=str, default='false')
    ap.add_argument('--ignore_exit_signals', type=str, default='false')
    ap.add_argument('--disable_decline', type=str, default='true')
    ap.add_argument('--max_stop_pct', type=float, default=0.03)
    ap.add_argument('--use_trailing_stop', type=str, default='true')
    ap.add_argument('--trailing_stop_pct', type=float, default=0.04)
    # Gemini
    ap.add_argument('--gemini_review', type=str, default='auto', help='true/false/auto (auto runs if GEMINI_API_KEY exists)')
    ap.add_argument('--gemini_model', type=str, default='gemini-1.5-flash')
    ap.add_argument('--gemini_out', type=str, default=None)
    ap.add_argument('--gemini_max_trades', type=int, default=5)
    ap.add_argument('--telegram', action='store_true', help='Send diagnostics to Telegram after backtest')
    return ap.parse_args()


def load_config(path: str) -> Dict:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except UnicodeDecodeError:
        with open(path, 'r', encoding='cp949') as f:
            return yaml.safe_load(f)


def str2bool(value: str) -> bool:
    return str(value).lower() in {"1", "true", "yes", "y"}


def optional_bool(value) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"", "auto", "default"}:
        return None
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean from '{value}'")


def _bool_with_default(value, default: bool) -> bool:
    result = optional_bool(value)
    return default if result is None else result


def _write_telegram_msg(run_dir: Path, message: str) -> Path:
    msg_path = run_dir / "telegram_msg.txt"
    msg_path.write_text(message, encoding="utf-8")
    return msg_path


def _run_telegram_diagnostics(trades_path: Path, run_dir: Path, symbol: str | None = None, strategy_ver: str | None = None) -> None:
    prefix = f"[{strategy_ver}] " if strategy_ver else ""
    if symbol:
        prefix = f"{prefix}[{symbol}] "
    try:
        df = pd.read_csv(trades_path)
    except pd.errors.EmptyDataError:
        msg = f"{prefix}[진단 결과]\n거래 기록이 없어 리포트를 생성할 수 없음."
        print(msg)
        _write_telegram_msg(run_dir, msg)
        send_message(msg)
        equity_df = _load_equity_curve(str(trades_path))
        equity_chart = run_dir / "latest_equity_curve.png"
        if equity_df is not None and _build_equity_chart(equity_df, str(equity_chart)):
            send_photo(str(equity_chart), caption="📉 [진단 시각화] Equity Curve")
        return

    report = generate_report(df, trades_path=str(trades_path))
    print(report)
    msg = f"{prefix}{report}"
    _write_telegram_msg(run_dir, msg)
    send_message(msg)

    pnl_col = _pick_pnl_column(df)
    if pnl_col:
        chart_path = run_dir / "latest_diagnosis.png"
        if _build_chart(df, pnl_col=pnl_col, out_path=str(chart_path)):
            send_photo(str(chart_path), caption=f"{prefix}📈 [진단 시각화] 누적 수익 곡선")

    equity_df = _load_equity_curve(str(trades_path))
    equity_chart = run_dir / "latest_equity_curve.png"
    if equity_df is not None and _build_equity_chart(equity_df, str(equity_chart)):
        send_photo(str(equity_chart), caption=f"{prefix}📉 [진단 시각화] Equity Curve")


def _get_score_value(cfg: Dict, keys, default):
    for key in keys:
        if key in cfg and cfg[key] is not None:
            return cfg[key]
    return default


def _parse_filter_ts(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def generate_regime_signals(df_ind: pd.DataFrame, params: Dict[str, float], *, allow_short: bool, exit_at_mid: bool) -> pd.DataFrame:
    close = df_ind['close']
    upper = df_ind['bb_upper']
    mid = df_ind['bb_mid']
    lower = df_ind['bb_lower']
    ma = df_ind['ma']

    width = bb_width(upper, lower, close)
    width_slope = width.diff()
    ma_slope = ma.diff()
    mid_slope = mid.diff()
    gate_threshold = float(params.get('mid_slope_gate', -0.25))

    mid_slope_gate = (mid_slope > gate_threshold).fillna(False)
    high = df_ind['high']
    open_ = df_ind['open']
    crossed_lower = (close >= lower) & (close.shift(1) < lower.shift(1))
    prev_inside_upper = close.shift(1) <= upper.shift(1)
    touched_upper = high >= upper
    red_candle = close >= open_
    crossed_upper = prev_inside_upper & touched_upper & red_candle
    below_mid = close <= mid
    bullish_reversal = (close > close.shift(1)) & (close > df_ind['open'])
    use_mid_gate = bool(params.get('entry_use_mid_slope_gate', True))
    use_below_mid = bool(params.get('entry_use_below_mid', True))
    use_bullish_reversal = bool(params.get('entry_use_bullish_reversal', True))
    use_crossed_lower = bool(params.get('entry_use_crossed_lower_band', False))
    use_ma_trend = bool(params.get('entry_use_ma_trend', params.get('require_ma_trending_up', True)))
    use_ema5_rebound = bool(params.get('entry_use_ema5_rebound', params.get('entry_use_pullback_rebound', False)))
    use_ema5_break_upper = bool(params.get('entry_use_ema5_break_upper', True))

    common_conditions_raw = params.get('entry_common_conditions', ())
    if isinstance(common_conditions_raw, str):
        common_conditions_iter = [common_conditions_raw]
    elif isinstance(common_conditions_raw, (list, tuple, set)):
        common_conditions_iter = list(common_conditions_raw)
    else:
        common_conditions_iter = []
    common_conditions = {
        str(name).lower()
        for name in common_conditions_iter
        if name not in (None, "")
    }
    if use_mid_gate:
        common_conditions.update({'mid_slope_gate_ok', 'mid_slope_gate'})

    def is_common(name: str) -> bool:
        return name.lower() in common_conditions

    trend_up = ma_slope > 0 if use_ma_trend else pd.Series(True, index=df_ind.index)
    trend_up_series = trend_up.fillna(False)

    ema_fast = ema(close, 5)
    ema_fast_slope = ema_fast.diff()
    ema_fast_slope_cross = (ema_fast_slope > 0) & (ema_fast_slope.shift(1) < 0)

    ema5_rebound = ema_fast_slope_cross
    ema5_rebound_threshold = float(params.get('ema5_rebound_position_threshold', 50.0))

    ema5_break_upper = (ema_fast > upper) & (ema_fast.shift(1) <= upper.shift(1))
    ema5_break_upper = ema5_break_upper.fillna(False)
    if not use_ema5_break_upper:
        ema5_break_upper = pd.Series(False, index=df_ind.index)

    half_width = (upper - lower) / 2.0
    bb_position_pct = pd.Series(0.0, index=df_ind.index)
    nonzero_half_width = half_width != 0
    bb_position_pct.loc[nonzero_half_width] = (
        (close.loc[nonzero_half_width] - mid.loc[nonzero_half_width]) / half_width.loc[nonzero_half_width]
    ) * 100.0

    common_group_entry = pd.Series(True, index=df_ind.index, dtype=bool)
    if use_mid_gate:
        mid_gate_series = mid_slope_gate.fillna(False)
        if is_common('mid_slope_gate_ok'):
            common_group_entry &= mid_gate_series
    if use_below_mid and is_common('below_mid'):
        common_group_entry &= below_mid.fillna(False)
    if use_bullish_reversal and is_common('bullish_reversal'):
        common_group_entry &= bullish_reversal.fillna(False)
    if use_crossed_lower and is_common('crossed_lower_band'):
        common_group_entry &= crossed_lower.fillna(False)
    if use_ma_trend and is_common('ma_trending_up'):
        common_group_entry &= trend_up_series

    group_a_series = pd.Series(True, index=df_ind.index, dtype=bool)
    if use_below_mid:
        group_a_series &= below_mid.fillna(False)
    if use_bullish_reversal:
        group_a_series &= bullish_reversal.fillna(False)
    if use_crossed_lower:
        group_a_series &= crossed_lower.fillna(False)
    if use_ma_trend:
        group_a_series &= trend_up_series

    group_a_entry = group_a_series.fillna(False)

    ema5_rebound_condition = pd.Series(False, index=df_ind.index)
    if use_ema5_rebound:
        ema5_rebound_condition = ema5_rebound.fillna(False)
        ema5_rebound_condition &= (bb_position_pct < ema5_rebound_threshold).fillna(False)
        ema5_rebound_condition &= (mid_slope > 5000).fillna(False)
        if use_ma_trend:
            ema5_rebound_condition &= trend_up_series
        if is_common('ema5_rebound') or is_common('ema5_rebound_condition'):
            common_group_entry &= ema5_rebound_condition.fillna(False)

    if is_common('ema5_break_upper'):
        common_group_entry &= ema5_break_upper.fillna(False)

    ema5_signal = ema5_rebound_condition | ema5_break_upper
    if use_ma_trend and not use_ema5_rebound:
        ema5_signal &= trend_up_series
    if is_common('ema5_signal'):
        common_group_entry &= ema5_signal.fillna(False)

    group_b_entry = ema5_signal.copy()
    if use_ma_trend:
        group_b_entry &= trend_up_series

    long_entry = ((group_a_entry | group_b_entry) & common_group_entry).fillna(False)

    result = pd.DataFrame({
        'long_entry': long_entry,
        'long_exit': pd.Series(False, index=df_ind.index),
        'short_entry': pd.Series(False, index=df_ind.index),
        'short_exit': pd.Series(False, index=df_ind.index),
        'bb_width': width,
        'bb_width_slope': width_slope,
        'mid_slope': mid_slope,
        'mid_slope_gate': mid_slope_gate,
        'below_mid': below_mid,
        'bullish_reversal': bullish_reversal,
        'crossed_lower': crossed_lower,
        'crossed_upper': crossed_upper,
        'ema5_rebound': ema5_rebound,
        'bb_position_pct': bb_position_pct,
        'ema_fast': ema_fast,
        'ema_fast_slope': ema_fast_slope,
        'ema_fast_slope_cross_up': ema_fast_slope_cross,
        'ema5_break_upper': ema5_break_upper,
        'ema5_rebound_condition': ema5_rebound_condition,
        'ema5_signal': ema5_signal.fillna(False),
        'group_a_entry': group_a_entry,
        'group_b_entry': group_b_entry.fillna(False),
        'common_group_entry': common_group_entry.fillna(False),
        'allow_pyramid': pd.Series(False, index=df_ind.index),
    }, index=df_ind.index)

    return result


def _convert_index_tz(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    if tz and isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df = df.copy()
        df.index = df.index.tz_convert(tz)
    return df


def _convert_frame_tz(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    if not tz:
        return df
    df = _convert_index_tz(df, tz)
    datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64tz_dtype(df[c])]
    if datetime_cols:
        df = df.copy()
        for col in datetime_cols:
            df[col] = df[col].dt.tz_convert(tz)
    return df


def main() -> None:
    _load_env_file()
    args = parse_args()

    cli_allow_short = str2bool(args.allow_short)
    cli_exit_at_mid = str2bool(args.exit_at_mid)
    cli_plot = str2bool(args.plot)
    cli_stop_at_band = str2bool(args.stop_at_band_break)
    cli_gemini_review = optional_bool(args.gemini_review)

    if args.config:
        cfg = load_config(args.config)
        run_cfg = cfg.get('run', {}) or {}

        data_path = run_cfg.get('data_path', args.data)
        symbol = run_cfg.get('symbol', args.symbol)
        timeframe = run_cfg.get('timeframe', args.timeframe)
        strategy = run_cfg.get('strategy', args.strategy)

        allow_short = run_cfg.get('allow_short', cli_allow_short)
        if not isinstance(allow_short, bool):
            allow_short = str2bool(str(allow_short))

        initial_cash = float(run_cfg.get('initial_cash', args.initial_cash))
        risk_per_trade = float(run_cfg.get('risk_per_trade', args.risk_per_trade))
        fee_bps = float(run_cfg.get('fee_bps', args.fee_bps if args.fee_bps is not None else UPBIT_TAKER_FEE_BPS))
        slippage_bps = float(run_cfg.get('slippage_bps', args.slippage_bps))
        bb_period = int(run_cfg.get('bb_period', args.bb_period))
        bb_std = float(run_cfg.get('bb_std', args.bb_std))
        ma_period = int(run_cfg.get('ma_period', args.ma_period))
        ma_type = run_cfg.get('ma_type', args.ma_type)

        exit_at_mid = run_cfg.get('exit_at_mid', cli_exit_at_mid)
        if not isinstance(exit_at_mid, bool):
            exit_at_mid = str2bool(str(exit_at_mid))

        plot = run_cfg.get('plot', cli_plot)
        if not isinstance(plot, bool):
            plot = str2bool(str(plot))

        stop_at_band_break = run_cfg.get('stop_at_band_break', cli_stop_at_band)
        if not isinstance(stop_at_band_break, bool):
            stop_at_band_break = str2bool(str(stop_at_band_break))

        out_dir = run_cfg.get('out_dir', args.out_dir)
        display_tz = run_cfg.get('display_tz', args.display_tz)

        mid_slope_gate = float(run_cfg.get('mid_slope_gate', args.mid_slope_gate))
        require_ma_trending_up = bool(run_cfg.get('require_ma_trending_up', True))
        fast_stop_pct = float(run_cfg.get('fast_stop_pct', args.fast_stop_pct))
        fast_stop_window = int(run_cfg.get('fast_stop_window_minutes', args.fast_stop_window_minutes))
        freq_window = int(run_cfg.get('freq_window', 192))
        freq_high = float(run_cfg.get('freq_high', 0.25))
        pyramid_max = int(run_cfg.get('pyramid_max', args.pyramid_max))
        pyramid_scale = float(run_cfg.get('pyramid_scale', args.pyramid_scale))
        atr_period = int(run_cfg.get('atr_period', args.atr_period))
        atr_mult = float(run_cfg.get('atr_mult', args.atr_mult))
        band_gap_mult = float(run_cfg.get('band_gap_mult', args.band_gap_mult))
        bbwidth_mult = float(run_cfg.get('bbwidth_mult', args.bbwidth_mult))
        rr_floor_pct = float(run_cfg.get('rr_floor_pct', args.rr_floor_pct))
        take_profit_rr = float(run_cfg.get('take_profit_rr', args.take_profit_rr))
        stop_loss_rr = float(run_cfg.get('stop_loss_rr', args.stop_loss_rr))
        r_mode = run_cfg.get('r_mode', args.r_mode)
        breakout_threshold = float(run_cfg.get('breakout_threshold', args.breakout_threshold))
        adx_threshold = float(run_cfg.get('adx_threshold', args.adx_threshold))
        volatility_threshold = float(run_cfg.get('volatility_threshold', args.volatility_threshold))
        atr_stop_mult = float(run_cfg.get('atr_stop_mult', args.atr_stop_mult))
        atr_take_mult = float(run_cfg.get('atr_take_mult', args.atr_take_mult))
        max_stop_pct = float(run_cfg.get('max_stop_pct', args.max_stop_pct))
        use_trailing_stop = run_cfg.get('use_trailing_stop', args.use_trailing_stop)
        if not isinstance(use_trailing_stop, bool):
            use_trailing_stop = str2bool(str(use_trailing_stop))
        trailing_stop_pct = float(run_cfg.get('trailing_stop_pct', args.trailing_stop_pct))
        force_entry_on_start = run_cfg.get('force_entry_on_start', args.force_entry_on_start)
        if not isinstance(force_entry_on_start, bool):
            force_entry_on_start = str2bool(str(force_entry_on_start))
        ignore_exit_signals = run_cfg.get('ignore_exit_signals', args.ignore_exit_signals)
        if not isinstance(ignore_exit_signals, bool):
            ignore_exit_signals = str2bool(str(ignore_exit_signals))
        disable_decline = run_cfg.get('disable_decline', args.disable_decline)
        if not isinstance(disable_decline, bool):
            disable_decline = str2bool(str(disable_decline))
        cap_window = int(run_cfg.get('cap_window', args.cap_window))
        cap_dd = float(run_cfg.get('cap_dd', args.cap_dd))
        cap_atr_mult = float(run_cfg.get('cap_atr_mult', args.cap_atr_mult))
        cap_atr_z_window = int(run_cfg.get('cap_atr_z_window', args.cap_atr_z_window))
        cap_atr_z_thresh = float(run_cfg.get('cap_atr_z_thresh', args.cap_atr_z_thresh))
        cap_volume_window = int(run_cfg.get('cap_volume_window', args.cap_volume_window))
        cap_volume_ratio = float(run_cfg.get('cap_volume_ratio', args.cap_volume_ratio))
        cap_min_green = int(run_cfg.get('cap_min_green', args.cap_min_green))
        cap_cooldown = int(run_cfg.get('cap_cooldown', args.cap_cooldown))
        cap_require_bb = _bool_with_default(run_cfg.get('cap_require_bb', args.cap_require_bb), True)
        cap_use_trend_exit = _bool_with_default(run_cfg.get('cap_use_trend_exit', args.cap_use_trend_exit), True)

        gemini_review = optional_bool(run_cfg.get('gemini_review', cli_gemini_review))
        gemini_model = run_cfg.get('gemini_model', args.gemini_model)
        gemini_out = run_cfg.get('gemini_out', args.gemini_out)
        gemini_max_trades = int(run_cfg.get('gemini_max_trades', args.gemini_max_trades))
        telegram = run_cfg.get('telegram', args.telegram)
        if not isinstance(telegram, bool):
            telegram = str2bool(str(telegram))
        score_cfg = run_cfg.get('score', {}) or {}
        start_filter = run_cfg.get('start', args.start)
        end_filter = run_cfg.get('end', args.end)
    else:
        data_path = args.data
        symbol = args.symbol
        timeframe = args.timeframe
        strategy = args.strategy
        allow_short = cli_allow_short
        initial_cash = args.initial_cash
        risk_per_trade = args.risk_per_trade
        fee_bps = args.fee_bps
        slippage_bps = args.slippage_bps
        bb_period = args.bb_period
        bb_std = args.bb_std
        ma_period = args.ma_period
        ma_type = args.ma_type
        exit_at_mid = cli_exit_at_mid
        plot = cli_plot
        out_dir = args.out_dir
        display_tz = args.display_tz
        width_z_window = args.width_z_window
        mid_slope_gate = args.mid_slope_gate
        require_ma_trending_up = True
        fast_stop_pct = args.fast_stop_pct
        fast_stop_window = args.fast_stop_window_minutes
        freq_window = 192
        freq_high = 0.25
        pyramid_max = args.pyramid_max
        pyramid_scale = args.pyramid_scale
        stop_at_band_break = cli_stop_at_band
        atr_period = args.atr_period
        atr_mult = args.atr_mult
        band_gap_mult = args.band_gap_mult
        bbwidth_mult = args.bbwidth_mult
        rr_floor_pct = args.rr_floor_pct
        take_profit_rr = args.take_profit_rr
        stop_loss_rr = args.stop_loss_rr
        mid_slope_gate = args.mid_slope_gate
        r_mode = args.r_mode
        breakout_threshold = args.breakout_threshold
        adx_threshold = args.adx_threshold
        volatility_threshold = args.volatility_threshold
        atr_stop_mult = args.atr_stop_mult
        atr_take_mult = args.atr_take_mult
        max_stop_pct = args.max_stop_pct
        use_trailing_stop = str2bool(args.use_trailing_stop)
        trailing_stop_pct = args.trailing_stop_pct
        force_entry_on_start = str2bool(args.force_entry_on_start)
        ignore_exit_signals = str2bool(args.ignore_exit_signals)
        disable_decline = str2bool(args.disable_decline)
        cap_window = args.cap_window
        cap_dd = args.cap_dd
        cap_atr_mult = args.cap_atr_mult
        cap_atr_z_window = args.cap_atr_z_window
        cap_atr_z_thresh = args.cap_atr_z_thresh
        cap_volume_window = args.cap_volume_window
        cap_volume_ratio = args.cap_volume_ratio
        cap_min_green = args.cap_min_green
        cap_cooldown = args.cap_cooldown
        cap_require_bb = _bool_with_default(args.cap_require_bb, True)
        cap_use_trend_exit = _bool_with_default(args.cap_use_trend_exit, True)
        score_cfg = {}
        gemini_review = cli_gemini_review
        gemini_model = args.gemini_model
        gemini_out = args.gemini_out
        gemini_max_trades = args.gemini_max_trades
        telegram = args.telegram
        start_filter = args.start
        end_filter = args.end

    if not data_path:
        raise SystemExit('--data or config.run.data_path is required')

    df = load_ohlcv_csv(data_path)
    if start_filter:
        df = df[df.index >= _parse_filter_ts(start_filter)]
    if end_filter:
        df = df[df.index <= _parse_filter_ts(end_filter)]

    # Indicators
    upper, mid, lower = bollinger_bands(df['close'], period=bb_period, std_mult=bb_std)
    ma = ema(df['close'], ma_period) if ma_type == 'ema' else sma(df['close'], ma_period)
    df_ind = df.copy()
    df_ind['bb_upper'] = upper
    df_ind['bb_mid'] = mid
    df_ind['bb_lower'] = lower
    df_ind['ma'] = ma
    df_ind.attrs['ma_period'] = ma_period
    df_ind['ema_fast'] = ema(df['close'], 9)
    df_ind['ema_slow'] = ema(df['close'], 21)
    df_ind['atr'] = atr(df_ind['high'], df_ind['low'], df_ind['close'], period=atr_period)
    df_ind['adx'] = adx(df_ind['high'], df_ind['low'], df_ind['close'], period=atr_period)
    df_ind = df_ind.dropna().copy()
    print(f"DEBUG: Data Length = {len(df_ind)}")

    # Signals
    if strategy in {'mean_reversion', 'breakout'}:
        params = BBandsParams(
            bb_period=bb_period,
            bb_std=bb_std,
            ma_period=ma_period,
            allow_short=allow_short,
            exit_at_mid=exit_at_mid,
        )
        signals = generate_basic_signals(df_ind, params, strategy)
        df_ind['bb_width'] = bb_width(df_ind['bb_upper'], df_ind['bb_lower'], df_ind['close'])
        df_ind['pct_b'] = percent_b(df_ind['close'], df_ind['bb_upper'], df_ind['bb_lower'])
        df_ind['vol_freq'] = mid_cross_frequency(df_ind['close'], df_ind['bb_mid'], int(freq_window))
        df_ind['noise_zone'] = df_ind['vol_freq'] >= freq_high
        df_ind['regime'] = 'N'
        df_ind['allow_pyramid'] = False
    elif strategy == 'bbands_v2':
        params = BBandsV2Params(
            bb_period=bb_period,
            bb_std=bb_std,
            ma_period=ma_period,
            allow_short=allow_short,
            exit_at_mid=exit_at_mid,
        )
        signals = generate_v2_signals(df_ind, params, 'breakout')
        df_ind['bb_width'] = bb_width(df_ind['bb_upper'], df_ind['bb_lower'], df_ind['close'])
        df_ind['pct_b'] = percent_b(df_ind['close'], df_ind['bb_upper'], df_ind['bb_lower'])
        df_ind['vol_freq'] = mid_cross_frequency(df_ind['close'], df_ind['bb_mid'], int(freq_window))
        df_ind['noise_zone'] = df_ind['vol_freq'] >= freq_high
        df_ind['regime'] = 'N'
        df_ind['allow_pyramid'] = False
    elif strategy == 'bbands_v3':
        params = BBandsV3Params(
            bb_period=bb_period,
            bb_std=bb_std,
            ma_period=ma_period,
            allow_short=allow_short,
            exit_at_mid=exit_at_mid,
        )
        signals = generate_v3_signals(df_ind, params, 'breakout')
        df_ind['bb_width'] = bb_width(df_ind['bb_upper'], df_ind['bb_lower'], df_ind['close'])
        df_ind['pct_b'] = percent_b(df_ind['close'], df_ind['bb_upper'], df_ind['bb_lower'])
        df_ind['vol_freq'] = mid_cross_frequency(df_ind['close'], df_ind['bb_mid'], int(freq_window))
        df_ind['noise_zone'] = df_ind['vol_freq'] >= freq_high
        df_ind['regime'] = 'N'
        df_ind['allow_pyramid'] = False
    elif strategy == 'bbands_v4':
        params = BBandsV4Params(
            bb_period=bb_period,
            bb_std=bb_std,
            ma_period=ma_period,
            allow_short=allow_short,
            exit_at_mid=exit_at_mid,
            breakout_threshold=breakout_threshold,
            atr_stop_mult=atr_stop_mult,
            atr_take_mult=atr_take_mult,
            adx_threshold=adx_threshold,
            volatility_threshold=volatility_threshold,
            force_entry_on_start=force_entry_on_start,
            ignore_exit_signals=ignore_exit_signals,
        )
        signals = generate_v4_signals(df_ind, params, 'breakout')
        df_ind['bb_width'] = bb_width(df_ind['bb_upper'], df_ind['bb_lower'], df_ind['close'])
        df_ind['pct_b'] = percent_b(df_ind['close'], df_ind['bb_upper'], df_ind['bb_lower'])
        df_ind['vol_freq'] = mid_cross_frequency(df_ind['close'], df_ind['bb_mid'], int(freq_window))
        df_ind['noise_zone'] = df_ind['vol_freq'] >= freq_high
        df_ind['regime'] = 'N'
        df_ind['allow_pyramid'] = False
    elif strategy == 'bbands_v5':
        params = BBandsV5Params(
            bb_period=bb_period,
            bb_std=bb_std,
            ma_period=ma_period,
            allow_short=allow_short,
            breakout_threshold=breakout_threshold,
            atr_stop_mult=atr_stop_mult,
            atr_take_mult=atr_take_mult,
            adx_threshold=adx_threshold,
            volatility_threshold=volatility_threshold,
            max_stop_pct=max_stop_pct,
            use_trailing_stop=use_trailing_stop,
            trailing_stop_pct=trailing_stop_pct,
        )
        signals = generate_v5_signals(df_ind, params, 'mean_reversion', symbol)
        df_ind['bb_width'] = bb_width(df_ind['bb_upper'], df_ind['bb_lower'], df_ind['close'])
        df_ind['pct_b'] = percent_b(df_ind['close'], df_ind['bb_upper'], df_ind['bb_lower'])
        df_ind['vol_freq'] = mid_cross_frequency(df_ind['close'], df_ind['bb_mid'], int(freq_window))
        df_ind['noise_zone'] = df_ind['vol_freq'] >= freq_high
        df_ind['regime'] = 'N'
        df_ind['allow_pyramid'] = False
    elif strategy == 'capitulation_rebound':
        cap_params = CapReboundParams(
            window=cap_window,
            dd=cap_dd,
            atr_mult=cap_atr_mult,
            atr_z_window=cap_atr_z_window,
            atr_z_threshold=cap_atr_z_thresh,
            volume_window=cap_volume_window,
            volume_ratio=cap_volume_ratio,
            min_green=cap_min_green,
            cooldown=cap_cooldown,
            require_bb_reentry=cap_require_bb,
            use_trend_exit=cap_use_trend_exit,
        )
        signals = generate_capitulation_rebound_signals(df_ind, cap_params, allow_short=allow_short)
        df_ind['bb_width'] = bb_width(df_ind['bb_upper'], df_ind['bb_lower'], df_ind['close'])
        df_ind['pct_b'] = percent_b(df_ind['close'], df_ind['bb_upper'], df_ind['bb_lower'])
        df_ind['vol_freq'] = mid_cross_frequency(df_ind['close'], df_ind['bb_mid'], int(freq_window))
        df_ind['noise_zone'] = df_ind['vol_freq'] >= freq_high
        df_ind['regime'] = 'N'
    else:
        regime_params = dict(
            mid_slope_gate=mid_slope_gate,
            require_ma_trending_up=require_ma_trending_up,
            entry_use_mid_slope_gate=bool(run_cfg.get('entry_use_mid_slope_gate', True)),
            entry_use_below_mid=bool(run_cfg.get('entry_use_below_mid', True)),
            entry_use_bullish_reversal=bool(run_cfg.get('entry_use_bullish_reversal', True)),
            entry_use_crossed_lower_band=bool(run_cfg.get('entry_use_crossed_lower_band', False)),
            entry_use_ma_trend=bool(run_cfg.get('entry_use_ma_trending_up', require_ma_trending_up)),
            ema5_rebound_position_threshold=float(run_cfg.get('ema5_rebound_position_threshold', 50.0)),
        )
        signals = generate_regime_signals(df_ind, regime_params, allow_short=allow_short, exit_at_mid=exit_at_mid)
        for col in ['bb_width', 'bb_width_slope', 'mid_slope', 'mid_slope_gate', 'allow_pyramid']:
            df_ind[col] = signals[col]

    broker = BrokerConfig(
        initial_cash=initial_cash,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        risk_per_trade_pct=risk_per_trade,
        allow_short=allow_short,
        pyramid_max=pyramid_max,
        pyramid_scale=pyramid_scale,
        atr_mult=atr_mult,
        band_gap_mult=band_gap_mult,
        bbwidth_mult=bbwidth_mult,
        rr_floor_pct=rr_floor_pct,
        take_profit_rr=take_profit_rr,
        stop_loss_rr=stop_loss_rr,
        stop_at_band_break=stop_at_band_break,
        r_mode=r_mode,
        fast_stop_pct=fast_stop_pct,
        fast_stop_window_minutes=fast_stop_window,
        enable_decline_exit=not disable_decline,
        ignore_exit_signals=ignore_exit_signals,
    )
    result = run_backtest(df_ind, signals, broker)

    score_weights = ScoreWeights(
        w_sharpe=float(_get_score_value(score_cfg, ['w_sharpe', 'wS'], args.score_w_sharpe)),
        w_cagr=float(_get_score_value(score_cfg, ['w_cagr', 'wC'], args.score_w_cagr)),
        w_pf=float(_get_score_value(score_cfg, ['w_pf', 'wP'], args.score_w_pf)),
        dd_cap=float(_get_score_value(score_cfg, ['dd_cap', 'DD_cap'], args.score_dd_cap)),
        lambda_dd=float(_get_score_value(score_cfg, ['lambda_dd', 'lambdaDD'], args.score_lambda_dd)),
        nt_min=int(_get_score_value(score_cfg, ['nt_min', 'NT_min'], args.score_nt_min)),
        lambda_nt=float(_get_score_value(score_cfg, ['lambda_nt', 'lambdaNT'], args.score_lambda_nt)),
    )

    summary = summarize(result.equity, result.trades, timeframe, score_weights=score_weights)

    out_root = Path(out_dir)
    stamp = pd.Timestamp.utcnow().strftime('%Y-%m-%d_%H%M%S')
    run_dir = out_root / f"{symbol}_{timeframe}_{strategy}_{stamp}"
    _ensure_dir(run_dir)
    source_dir = run_dir / "source_code"
    _ensure_dir(source_dir)
    try:
        shutil.copy2(Path(__file__).parent / "strategies" / "bbands_v5.py", source_dir / "bbands_v5.py")
    except OSError as exc:
        print(f"[warn] Failed to capture bbands_v5.py: {exc}")

    pd.DataFrame([summary]).to_csv(run_dir / 'summary.csv', index=False)
    trades_export = _convert_frame_tz(result.trades, display_tz)
    trades_path = run_dir / 'trades.csv'
    trades_export.to_csv(trades_path, index=False)
    equity_export = _convert_index_tz(result.equity.rename('equity').to_frame(), display_tz)
    equity_export.to_csv(run_dir / 'equity_curve.csv')
    data_export = _convert_index_tz(df_ind, display_tz)
    data_export.to_csv(run_dir / 'data_with_indicators.csv')

    if plot:
        plot_bbands(
            df_ind,
            str(run_dir / 'chart.png'),
            title=f"{symbol} {timeframe} ({strategy})",
            display_tz=display_tz,
        )

    print('=== Summary ===')
    for k, v in summary.items():
        print(f"{k}: {v}")
    print('\nSaved to:', run_dir)
    if telegram:
        _run_telegram_diagnostics(trades_path, run_dir, symbol, bbands_v5_ver)

    gemini_api_key = os.getenv('GEMINI_API_KEY')
    should_review = False
    if gemini_review is None:
        should_review = bool(gemini_api_key)
    else:
        should_review = gemini_review and bool(gemini_api_key)

    if gemini_review and not gemini_api_key:
        print('[Gemini] GEMINI_API_KEY 환경 변수가 없어 요약을 건너뜁니다.')

    if should_review:
        cfg = GeminiConfig(
            api_key=gemini_api_key,
            model=gemini_model,
            max_trades=max(1, int(gemini_max_trades)),
        )
        try:
            review_text = review_backtest(
                summary,
                result.trades,
                symbol=symbol,
                timeframe=timeframe,
                strategy=strategy,
                cfg=cfg,
            )
        except GeminiError as exc:
            print(f'[Gemini] 요약 실패: {exc}')
        else:
            review_path = Path(gemini_out) if gemini_out else run_dir / 'gemini_review.txt'
            review_path.parent.mkdir(parents=True, exist_ok=True)
            review_path.write_text(review_text, encoding='utf-8')
            print('\n[Gemini Review]\n' + review_text)
            print('\nGemini review saved to:', review_path)
    else:
        if gemini_review:
            print('[Gemini] 리뷰가 요청되었지만 실행할 수 없습니다. (API 키 확인)')
        else:
            print('[Gemini] 리뷰가 비활성화되어 건너뜁니다.')


if __name__ == '__main__':
    main()
