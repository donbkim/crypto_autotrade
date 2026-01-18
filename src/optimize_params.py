from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from dataclasses import dataclass, field

import numpy as np
import optuna
import pandas as pd

from .data_loader import load_ohlcv_csv
from .metrics import ScoreWeights, summarize
from .indicators import atr, bollinger_bands, ema, sma
from .strategies.bbands import BBandsParams, generate_signals as generate_basic_signals
from .backtester import BrokerConfig, run_backtest
from .run_backtest import generate_regime_signals
from .diagnostics import run_diagnostics as run_regime_diagnostics
from .constants import UPBIT_TAKER_FEE_BPS


MIN_TRADES_PER_FOLD = 20

DIAGNOSTICS_PARAM_KEYS: List[str] = [
    "bb_period",
    "bb_std",
    "ma_period",
    "mid_slope_gate",
    "fast_stop_pct",
    "fast_stop_window_minutes",
]


@dataclass
class DiagnosticsOptions:
    enabled: bool = False
    root: Path = field(default_factory=lambda: Path("./outputs/optuna_diagnostics"))
    max_trials: int | None = None

    def allow_trial(self, trial_number: int, stage: str = "fold") -> bool:
        if not self.enabled:
            return False
        if stage == "holdout":
            return True
        if self.max_trials is None:
            return True
        return trial_number < self.max_trials


@dataclass
class DiagnosticsRuntime:
    options: DiagnosticsOptions
    trial_number: int
    stage: str = "fold"
    fold_index: int | None = None
    emitted: bool = False

    def should_emit(self) -> bool:
        return (not self.emitted) and self.options.allow_trial(self.trial_number, self.stage)

    def output_dir(self) -> Path:
        base_dir = self.options.root / f"trial_{self.trial_number:04d}"
        if self.stage == "holdout":
            return base_dir / "holdout"
        if self.fold_index is not None:
            return base_dir / f"fold_{self.fold_index:02d}"
        return base_dir


def _coerce_for_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _coerce_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_coerce_for_json(v) for v in value]
    if isinstance(value, (np.floating, np.float32, np.float64)):
        return float(value)
    if isinstance(value, (np.integer, np.int32, np.int64)):
        return int(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def maybe_emit_diagnostics(
    runtime: DiagnosticsRuntime | None,
    df_raw: pd.DataFrame,
    df_with_indicators: pd.DataFrame,
    params: Dict[str, Any],
    result: Any,
    summary: Dict[str, Any],
    timeframe: str,
    base: Dict[str, Any],
) -> None:
    if runtime is None or not runtime.should_emit():
        return

    out_base = runtime.output_dir()
    out_base.mkdir(parents=True, exist_ok=True)

    df_raw.to_csv(out_base / "raw_ohlcv.csv")
    df_with_indicators.to_csv(out_base / "data_with_indicators.csv")

    trades_obj = getattr(result, "trades", None)
    trades_df = trades_obj.copy() if isinstance(trades_obj, pd.DataFrame) else pd.DataFrame(trades_obj or [])
    trades_df.to_csv(out_base / "trades.csv", index=False)

    (out_base / "summary.json").write_text(json.dumps(_coerce_for_json(summary), indent=2))

    params_subset = {key: params.get(key) for key in DIAGNOSTICS_PARAM_KEYS if params.get(key) is not None}
    params_clean = _coerce_for_json(params_subset)
    (out_base / "params.json").write_text(json.dumps(params_clean, indent=2))

    params_for_diag = params_clean.copy()
    params_for_diag.setdefault("z_up", 0.7)
    params_for_diag.setdefault("z_down", -0.7)
    params_for_diag.setdefault("width_z_window", 300)
    params_for_diag.setdefault("freq_window", 192)
    params_for_diag.setdefault("freq_high", 0.25)

    diag_dir = out_base / "diagnostics"
    tz = base.get("diagnostics_tz") or base.get("tz") or "Asia/Seoul"

    try:
        run_regime_diagnostics(df_raw, params_for_diag, diag_dir, timeframe=timeframe, tz=tz)
        print(f"[diagnostics] wrote artifacts -> {out_base}")
    except Exception as exc:  # noqa: BLE001
        print(f"[diagnostics] failed for trial {runtime.trial_number}: {exc}")
    finally:
        runtime.emitted = True

def sanitize_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = summary.copy()
    if 'stress_results' in cleaned:
        cleaned['stress_results'] = json.dumps(cleaned['stress_results'])
    if 'score_list' in cleaned:
        cleaned['score_list'] = json.dumps(cleaned['score_list'])
    return cleaned



SEARCH_SPACE: Dict[str, List[Any]] = {
    "bb_period": [30, 35, 40],
    "bb_std": [1.8, 2.0, 2.2],
    "ma_period": [40, 50, 60],
    "mid_slope_gate": [-0.30, -0.25, -0.20],
    "fast_stop_pct": [0.08, 0.10, 0.12],
    "fast_stop_window_minutes": [10, 15, 20],
    "atr_period": [42, 56],
}

PARAM_KEYS = set(SEARCH_SPACE.keys())


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Optuna sweep for 15m regime band strategy")
    ap.add_argument('--config', type=str, default='config.yaml')
    ap.add_argument('--output_dir', type=str, default='./outputs/optuna')
    ap.add_argument('--study_name', type=str, default='bbands_regime_optuna')
    ap.add_argument('--storage', type=str, default=None, help='Optuna storage URI (optional)')
    ap.add_argument('--n_trials', type=int, default=60)
    ap.add_argument('--timeout', type=int, default=None, help='Seconds')
    ap.add_argument('--n_folds', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--seed_trials', type=str, default=None, help='CSV or JSON file with initial candidates')
    ap.add_argument('--no_prune', action='store_true')
    ap.add_argument('--study_resume', action='store_true', help='Use existing study if available')
    ap.add_argument('--score_w_sharpe', type=float, default=None)
    ap.add_argument('--score_w_cagr', type=float, default=None)
    ap.add_argument('--score_w_pf', type=float, default=None)
    ap.add_argument('--score_dd_cap', type=float, default=None)
    ap.add_argument('--score_lambda_dd', type=float, default=None)
    ap.add_argument('--score_nt_min', type=int, default=None)
    ap.add_argument('--score_lambda_nt', type=float, default=None)
    ap.add_argument('--min_bars', type=int, default=400, help='Minimum bars per fold')
    ap.add_argument('--dump-diagnostics', action='store_true', help='Write diagnostics artifacts for selected trials')
    ap.add_argument('--diagnostics-root', type=str, default='./outputs/optuna_diagnostics', help='Destination folder for diagnostics exports')
    ap.add_argument('--diagnostics-max-trials', type=int, default=3, help='Limit diagnostics exports to this many trials (negative for unlimited)')
    return ap.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    cfg_path = Path(path)
    with cfg_path.open('r', encoding='utf-8') as fp:
        return json.load(fp) if cfg_path.suffix.lower() == '.json' else yaml_safe_load(fp.read())


def yaml_safe_load(text: str) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit('PyYAML is required to load YAML configs.') from exc
    return yaml.safe_load(text)


def str2bool(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean from '{value}'")


def optional_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"", "auto", "default"}:
        return default
    return str2bool(text)


def ensure_utc_index(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise ValueError('DataFrame index must be DatetimeIndex')
    if idx.tz is None:
        df = df.copy()
        df.index = df.index.tz_localize('UTC')
    else:
        df = df.copy()
        df.index = df.index.tz_convert('UTC')
    return df


def slice_by_range(df: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
    if start is not None:
        df = df.loc[df.index >= start]
    if end is not None:
        df = df.loc[df.index < end]
    return df


def parse_timestamp(value: Any) -> pd.Timestamp | None:
    if value in (None, '', 'null'):
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize('UTC')
    else:
        ts = ts.tz_convert('UTC')
    return ts


def create_time_folds(df: pd.DataFrame, n_folds: int) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    if n_folds <= 1 or len(df) == 0:
        return [(df.index[0], df.index[-1])]
    idx = df.index.sort_values()
    start, end = idx[0], idx[-1]
    boundaries = pd.date_range(start=start, end=end, periods=n_folds + 1, tz=idx.tz)
    folds: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    for i in range(n_folds):
        fold_start = boundaries[i]
        fold_end = boundaries[i + 1]
        if i == n_folds - 1:
            folds.append((fold_start, fold_end + pd.Timedelta(microseconds=1)))
        else:
            folds.append((fold_start, fold_end))
    return folds


def sample_params(trial: optuna.Trial) -> Dict[str, Any]:
    params = {
        'bb_period': trial.suggest_categorical('bb_period', SEARCH_SPACE['bb_period']),
        'bb_std': trial.suggest_categorical('bb_std', SEARCH_SPACE['bb_std']),
        'ma_period': trial.suggest_categorical('ma_period', SEARCH_SPACE['ma_period']),
        'mid_slope_gate': trial.suggest_categorical('mid_slope_gate', SEARCH_SPACE['mid_slope_gate']),
        'fast_stop_pct': trial.suggest_categorical('fast_stop_pct', SEARCH_SPACE['fast_stop_pct']),
        'fast_stop_window_minutes': trial.suggest_categorical('fast_stop_window_minutes', SEARCH_SPACE['fast_stop_window_minutes']),
        'atr_period': trial.suggest_categorical('atr_period', SEARCH_SPACE['atr_period']),
    }
    return params


def evaluate_strategy(
    df: pd.DataFrame,
    base: Dict[str, Any],
    params: Dict[str, Any],
    score_weights: ScoreWeights,
    diagnostics: DiagnosticsRuntime | None = None,
) -> Dict[str, Any]:
    strategy = base.get('strategy', 'bbands_regime')
    timeframe = base.get('timeframe', '1h')
    allow_short = optional_bool(base.get('allow_short'), False)
    exit_at_mid = optional_bool(base.get('exit_at_mid'), False)
    stop_at_band_break = optional_bool(base.get('stop_at_band_break'), False)
    risk_per_trade = float(base.get('risk_per_trade', base.get('risk_per_trade_pct', 1.0)))
    fee_bps = float(base.get('fee_bps', UPBIT_TAKER_FEE_BPS))
    slippage_bps = float(base.get('slippage_bps', 5))
    r_mode = str(base.get('r_mode', 'hybrid'))

    params = params.copy()
    bb_period = int(params.get('bb_period', base.get('bb_period', 40)))
    bb_std = float(params.get('bb_std', base.get('bb_std', 2.0)))
    ma_period = int(params.get('ma_period', base.get('ma_period', 50)))
    mid_slope_gate = float(params.get('mid_slope_gate', base.get('mid_slope_gate', -0.25)))
    fast_stop_pct = float(params.get('fast_stop_pct', base.get('fast_stop_pct', 0.10)))
    fast_stop_window = int(params.get('fast_stop_window_minutes', base.get('fast_stop_window_minutes', 15)))
    atr_period = int(params.get('atr_period', base.get('atr_period', 56)))

    params.setdefault('bb_period', bb_period)
    params.setdefault('bb_std', bb_std)
    params.setdefault('ma_period', ma_period)
    params.setdefault('mid_slope_gate', mid_slope_gate)
    params.setdefault('fast_stop_pct', fast_stop_pct)
    params.setdefault('fast_stop_window_minutes', fast_stop_window)

    df_ind = df.copy()
    upper, mid, lower = bollinger_bands(df_ind['close'], period=bb_period, std_mult=bb_std)
    df_ind['bb_upper'] = upper
    df_ind['bb_mid'] = mid
    df_ind['bb_lower'] = lower
    ma_type = base.get('ma_type', 'sma')
    df_ind['ma'] = ema(df_ind['close'], ma_period) if ma_type == 'ema' else sma(df_ind['close'], ma_period)
    df_ind['ema_fast'] = ema(df_ind['close'], 9)
    df_ind['ema_slow'] = ema(df_ind['close'], 21)
    df_ind['ema_fast'] = ema(df_ind['close'], 9)
    df_ind['ema_slow'] = ema(df_ind['close'], 21)
    df_ind['atr'] = atr(df_ind['high'], df_ind['low'], df_ind['close'], period=atr_period)
    df_ind = df_ind.dropna().copy()

    supports_diagnostics = strategy not in {'mean_reversion', 'breakout'}

    if not supports_diagnostics:
        basic_params = BBandsParams(
            bb_period=bb_period,
            bb_std=bb_std,
            ma_period=ma_period,
            allow_short=allow_short,
            exit_at_mid=exit_at_mid,
        )
        signals = generate_basic_signals(df_ind, basic_params, strategy)
        signals['allow_pyramid'] = False
    else:
        regime_params = dict(mid_slope_gate=mid_slope_gate)
        signals = generate_regime_signals(df_ind, regime_params, allow_short=allow_short, exit_at_mid=exit_at_mid)

    pyramid_max = int(base.get('pyramid_max', 0))
    pyramid_scale = float(base.get('pyramid_scale', 1.0))
    atr_mult = float(base.get('atr_mult', 1.0))
    band_gap_mult = float(base.get('band_gap_mult', 1.0))
    bbwidth_mult = float(base.get('bbwidth_mult', 0.25))
    rr_floor_pct = float(base.get('rr_floor_pct', 0.0015))
    take_profit_rr = float(base.get('take_profit_rr', 0.0))
    stop_loss_rr = float(base.get('stop_loss_rr', 0.0))

    broker = BrokerConfig(
        initial_cash=float(base.get('initial_cash', 10000.0)),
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
    )

    base_pair = (fee_bps, slippage_bps)
    stress_pairs = [base_pair]

    stress_results: List[Dict[str, Any]] = []
    for fee_bps_i, slippage_bps_i in stress_pairs:
        broker = BrokerConfig(
            initial_cash=float(base.get('initial_cash', 10000.0)),
            fee_bps=float(fee_bps_i),
            slippage_bps=float(slippage_bps_i),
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
        )

        result = run_backtest(df_ind, signals, broker)
        summary_i = summarize(result.equity, result.trades, timeframe, score_weights=score_weights)
        summary_i['score'] = float(summary_i.get('score', 0.0))
        summary_i['fee_bps'] = float(fee_bps_i)
        summary_i['slippage_bps'] = float(slippage_bps_i)
        summary_i['num_trades'] = int(summary_i.get('num_trades', 0))
        stress_results.append(summary_i)

        if supports_diagnostics:
            maybe_emit_diagnostics(
                diagnostics,
                df,
                df_ind,
                params,
                result,
                summary_i,
                timeframe,
                base,
            )

    scores = [s['score'] for s in stress_results]
    agg_idx = int(np.argmin(scores))
    agg_summary = stress_results[agg_idx].copy()
    agg_summary['score'] = float(np.min(scores))
    agg_summary['score_mean'] = float(np.mean(scores))
    agg_summary['score_list'] = [float(x) for x in scores]
    agg_summary['stress_results'] = stress_results
    return agg_summary


def prepare_score_weights(base: Dict[str, Any], args: argparse.Namespace) -> ScoreWeights:
    score_cfg = base.get('score', {}) or {}
    weights = ScoreWeights(
        w_sharpe=float(score_cfg.get('w_sharpe', score_cfg.get('wS', ScoreWeights().w_sharpe))),
        w_cagr=float(score_cfg.get('w_cagr', score_cfg.get('wC', ScoreWeights().w_cagr))),
        w_pf=float(score_cfg.get('w_pf', score_cfg.get('wP', ScoreWeights().w_pf))),
        dd_cap=float(score_cfg.get('dd_cap', score_cfg.get('DD_cap', ScoreWeights().dd_cap))),
        lambda_dd=float(score_cfg.get('lambda_dd', score_cfg.get('lambdaDD', ScoreWeights().lambda_dd))),
        nt_min=int(score_cfg.get('nt_min', score_cfg.get('NT_min', ScoreWeights().nt_min))),
        lambda_nt=float(score_cfg.get('lambda_nt', score_cfg.get('lambdaNT', ScoreWeights().lambda_nt))),
    )
    if args.score_w_sharpe is not None:
        weights.w_sharpe = args.score_w_sharpe
    if args.score_w_cagr is not None:
        weights.w_cagr = args.score_w_cagr
    if args.score_w_pf is not None:
        weights.w_pf = args.score_w_pf
    if args.score_dd_cap is not None:
        weights.dd_cap = args.score_dd_cap
    if args.score_lambda_dd is not None:
        weights.lambda_dd = args.score_lambda_dd
    if args.score_nt_min is not None:
        weights.nt_min = args.score_nt_min
    if args.score_lambda_nt is not None:
        weights.lambda_nt = args.score_lambda_nt
    return weights


def make_objective(
    train_df: pd.DataFrame,
    folds: Sequence[Tuple[pd.Timestamp, pd.Timestamp]],
    base: Dict[str, Any],
    score_weights: ScoreWeights,
    min_bars: int,
    diag_options: DiagnosticsOptions | None = None,
) -> callable:
    def objective(trial: optuna.Trial) -> float:
        params = sample_params(trial)
        scores: List[float] = []
        for fold_idx, (fold_start, fold_end) in enumerate(folds):
            fold_df = slice_by_range(train_df, fold_start, fold_end)
            if len(fold_df) < min_bars:
                scores.append(-1e9)
                continue
            diagnostics = None
            if diag_options and diag_options.enabled:
                diagnostics = DiagnosticsRuntime(
                    options=diag_options,
                    trial_number=trial.number,
                    fold_index=fold_idx,
                )
            summary = evaluate_strategy(fold_df, base, params, score_weights, diagnostics=diagnostics)
            score = float(summary['score'])
            scores.append(score)
            trial.report(score, step=fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if not scores:
            return -1e9

        median_score = float(np.median(scores))
        return float(median_score)

    return objective


def enqueue_seed_trials(study: optuna.Study, seed_path: Path | None) -> None:
    if not seed_path or not seed_path.exists():
        return
    candidates: List[Dict[str, Any]] = []
    if seed_path.suffix.lower() == '.csv':
        df = pd.read_csv(seed_path)
        for _, row in df.iterrows():
            cand = {k: row[k] for k in PARAM_KEYS if k in row and not pd.isna(row[k])}
            if cand:
                candidates.append(cand)
    elif seed_path.suffix.lower() in {'.json', '.jsonl'}:
        data = json.loads(seed_path.read_text())
        if isinstance(data, list):
            for entry in data:
                cand = {k: entry.get(k) for k in PARAM_KEYS if k in entry}
                if cand:
                    candidates.append(cand)
    else:
        print(f"[enqueue] Unsupported seed file format: {seed_path}")
        return

    for cand in candidates:
        study.enqueue_trial(cand)
    print(f"Enqueued {len(candidates)} seed trials from {seed_path}")


def summarize_holdout_details(
    df: pd.DataFrame,
    base: Dict[str, Any],
    params: Dict[str, Any],
    score_weights: ScoreWeights,
    diagnostics: DiagnosticsRuntime | None = None,
) -> Dict[str, Any]:
    df = df.copy()
    strategy = base.get('strategy', 'bbands_regime')
    timeframe = base.get('timeframe', '1h')
    params = params.copy()
    params.setdefault('bb_period', base.get('bb_period', 40))
    params.setdefault('bb_std', base.get('bb_std', 2.0))
    params.setdefault('ma_period', base.get('ma_period', 50))
    params.setdefault('mid_slope_gate', base.get('mid_slope_gate', -0.25))
    params.setdefault('fast_stop_pct', base.get('fast_stop_pct', 0.10))
    params.setdefault('fast_stop_window_minutes', base.get('fast_stop_window_minutes', 15))
    params.setdefault('atr_period', base.get('atr_period', 56))
    fee_bps = float(base.get('fee_bps', UPBIT_TAKER_FEE_BPS))
    slippage_bps = float(base.get('slippage_bps', 5))
    agg_summary = evaluate_strategy(df, base, params, score_weights)

    supports_diagnostics = strategy not in {'mean_reversion', 'breakout'}

    # Re-run with base execution settings to capture trades/equity for export
    allow_short = optional_bool(base.get('allow_short'), False)
    exit_at_mid = optional_bool(base.get('exit_at_mid'), False)
    stop_at_band_break = optional_bool(base.get('stop_at_band_break'), False)
    risk_per_trade = float(base.get('risk_per_trade', base.get('risk_per_trade_pct', 1.0)))
    fee_bps = float(base.get('fee_bps', UPBIT_TAKER_FEE_BPS))
    slippage_bps = float(base.get('slippage_bps', 5))
    r_mode = str(base.get('r_mode', 'hybrid'))
    band_gap_mult = float(base.get('band_gap_mult', 1.0))

    bb_period = int(params['bb_period'])
    bb_std = float(params['bb_std'])
    ma_period = int(params['ma_period'])
    mid_slope_gate = float(params['mid_slope_gate'])
    fast_stop_pct = float(params['fast_stop_pct'])
    fast_stop_window = int(params['fast_stop_window_minutes'])
    atr_period = int(params['atr_period'])

    df_ind = df.copy()
    upper, mid, lower = bollinger_bands(df_ind['close'], period=bb_period, std_mult=bb_std)
    df_ind['bb_upper'] = upper
    df_ind['bb_mid'] = mid
    df_ind['bb_lower'] = lower
    ma_type = base.get('ma_type', 'sma')
    df_ind['ma'] = ema(df_ind['close'], ma_period) if ma_type == 'ema' else sma(df_ind['close'], ma_period)
    df_ind['ema_fast'] = ema(df_ind['close'], 9)
    df_ind['ema_slow'] = ema(df_ind['close'], 21)
    df_ind['ema_fast'] = ema(df_ind['close'], 9)
    df_ind['ema_slow'] = ema(df_ind['close'], 21)
    df_ind['atr'] = atr(df_ind['high'], df_ind['low'], df_ind['close'], period=atr_period)
    df_ind = df_ind.dropna().copy()

    if strategy in {'mean_reversion', 'breakout'}:
        basic_params = BBandsParams(
            bb_period=bb_period,
            bb_std=bb_std,
            ma_period=ma_period,
            allow_short=allow_short,
            exit_at_mid=exit_at_mid,
        )
        signals = generate_basic_signals(df_ind, basic_params, strategy)
        signals['allow_pyramid'] = False
    else:
        regime_params = dict(mid_slope_gate=mid_slope_gate)
        signals = generate_regime_signals(df_ind, regime_params, allow_short=allow_short, exit_at_mid=exit_at_mid)

    pyramid_max = int(base.get('pyramid_max', 0))
    pyramid_scale = float(base.get('pyramid_scale', 1.0))
    atr_mult = float(base.get('atr_mult', 1.0))
    bbwidth_mult = float(base.get('bbwidth_mult', 0.25))
    rr_floor_pct = float(base.get('rr_floor_pct', 0.0015))
    take_profit_rr = float(base.get('take_profit_rr', 0.0))
    stop_loss_rr = float(base.get('stop_loss_rr', 0.0))

    broker = BrokerConfig(
        initial_cash=float(base.get('initial_cash', 1000000.0)),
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
    )

    result = run_backtest(df_ind, signals, broker)
    holdout_summary = summarize(result.equity, result.trades, timeframe, score_weights=score_weights)
    holdout_summary['score'] = float(holdout_summary.get('score', 0.0))

    if supports_diagnostics:
        maybe_emit_diagnostics(
            diagnostics,
            df,
            df_ind,
            params,
            result,
            holdout_summary,
            timeframe,
            base,
        )
    return {
        'summary': agg_summary,
        'trades': result.trades,
        'equity': result.equity,
    }


def to_python_floats(params: Dict[str, Any]) -> Dict[str, Any]:
    clean = {}
    for k, v in params.items():
        if isinstance(v, (np.floating, np.float32, np.float64)):
            clean[k] = float(v)
        elif isinstance(v, (np.integer, np.int32, np.int64)):
            clean[k] = int(v)
        else:
            clean[k] = v
    return clean


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    base = cfg.get('run', {})
    score_weights = prepare_score_weights(base, args)

    diag_options: DiagnosticsOptions | None = None
    if args.dump_diagnostics:
        max_trials = None if args.diagnostics_max_trials < 0 else args.diagnostics_max_trials
        diag_options = DiagnosticsOptions(
            enabled=True,
            root=Path(args.diagnostics_root),
            max_trials=max_trials,
        )
        diag_options.root.mkdir(parents=True, exist_ok=True)

    data_path = base.get('data_path')
    if not data_path:
        raise SystemExit('config.run.data_path is required')

    df = ensure_utc_index(load_ohlcv_csv(data_path))

    train_range = base.get('train_range', {}) or {}
    holdout_range = base.get('holdout_range', {}) or {}
    train_start = parse_timestamp(train_range.get('start'))
    train_end = parse_timestamp(train_range.get('end'))
    holdout_start = parse_timestamp(holdout_range.get('start'))
    holdout_end = parse_timestamp(holdout_range.get('end'))

    train_df = slice_by_range(df, train_start, train_end)
    holdout_df = slice_by_range(df, holdout_start, holdout_end) if holdout_start else pd.DataFrame()

    if len(train_df) < args.min_bars:
        raise SystemExit('Training data is too small for the requested folds.')

    folds = create_time_folds(train_df, args.n_folds)
    objective = make_objective(train_df, folds, base, score_weights, args.min_bars, diag_options=diag_options)

    sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, consider_prior=True)
    pruner = optuna.pruners.NopPruner()

    if args.storage:
        study = optuna.create_study(
            direction='maximize',
            sampler=sampler,
            pruner=pruner,
            study_name=args.study_name,
            storage=args.storage,
            load_if_exists=args.study_resume,
        )
    else:
        study = optuna.create_study(direction='maximize', sampler=sampler, pruner=pruner, study_name=args.study_name)

    seed_path = Path(args.seed_trials) if args.seed_trials else None
    enqueue_seed_trials(study, seed_path)

    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout, show_progress_bar=False)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trials_df = study.trials_dataframe(attrs=('number', 'value', 'state', 'params', 'user_attrs'))
    trials_df.to_csv(output_dir / 'optuna_trials.csv', index=False)

    best_params = to_python_floats(study.best_params)
    (output_dir / 'best_params.json').write_text(json.dumps(best_params, indent=2))

    print('\nBest trial:')
    print(f"  value (score): {study.best_value:.4f}")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    if len(holdout_df) > 0:
        holdout_runtime = None
        if diag_options and diag_options.enabled:
            try:
                best_trial_number = study.best_trial.number
            except ValueError:
                best_trial_number = 0
            holdout_runtime = DiagnosticsRuntime(
                options=diag_options,
                trial_number=best_trial_number,
                stage="holdout",
            )
        holdout_result = summarize_holdout_details(holdout_df, base, best_params, score_weights, diagnostics=holdout_runtime)
        holdout_summary = pd.DataFrame([sanitize_summary(holdout_result['summary'])])
        holdout_summary.to_csv(output_dir / 'holdout_summary.csv', index=False)
        holdout_result['trades'].to_csv(output_dir / 'holdout_trades.csv', index=False)
        holdout_result['equity'].rename('equity').to_frame().to_csv(output_dir / 'holdout_equity.csv')
        print('\nHoldout summary:')
        for k, v in holdout_result['summary'].items():
            print(f"  {k}: {v}")
    else:
        print('Holdout range is empty; skipping holdout evaluation.')


if __name__ == '__main__':
    try:
        import yaml  # noqa: F401
    except ImportError:
        pass
    main()
