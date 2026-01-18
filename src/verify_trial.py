from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import optuna
import pandas as pd

from .data_loader import load_ohlcv_csv
from .optimize_params import (
    evaluate_strategy,
    prepare_score_weights,
    summarize_holdout_details,
    sanitize_summary,
    ensure_utc_index,
    slice_by_range,
    parse_timestamp,
    load_config,
    to_python_floats,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate a specific Optuna trial on train/holdout data")
    ap.add_argument('--config', type=str, default='config.yaml')
    ap.add_argument('--storage', type=str, required=True, help='Optuna storage URI (e.g., sqlite:///./outputs_opt/study.db)')
    ap.add_argument('--study_name', type=str, required=True, help='Optuna study name')
    ap.add_argument('--trial_number', type=int, default=None, help='Specific trial number to evaluate (default: best_trial)')
    ap.add_argument('--output_dir', type=str, default='./outputs/verify_trial', help='Directory to write summary/trades/equity CSVs')
    ap.add_argument('--train', action='store_true', help='Also evaluate full train range summary (default prints only)')
    return ap.parse_args()


def fetch_trial(study: optuna.Study, trial_number: int | None) -> optuna.trial.FrozenTrial:
    if trial_number is None:
        return study.best_trial
    for trial in study.get_trials(deepcopy=False):
        if trial.number == trial_number:
            return trial
    raise ValueError(f"Trial number {trial_number} not found in study '{study.study_name}'")


def evaluate_ranges(df: pd.DataFrame, base: Dict[str, Any], params: Dict[str, Any], score_weights) -> Dict[str, Any]:
    results: Dict[str, Any] = {}

    train_range = base.get('train_range', {}) or {}
    holdout_range = base.get('holdout_range', {}) or {}

    train_start = parse_timestamp(train_range.get('start'))
    train_end = parse_timestamp(train_range.get('end'))
    holdout_start = parse_timestamp(holdout_range.get('start'))
    holdout_end = parse_timestamp(holdout_range.get('end'))

    if train_start is not None:
        df_train = slice_by_range(df, train_start, train_end)
        if len(df_train):
            results['train_summary'] = evaluate_strategy(df_train, base, params, score_weights)

    if holdout_start is not None:
        df_holdout = slice_by_range(df, holdout_start, holdout_end)
        if len(df_holdout):
            results['holdout'] = summarize_holdout_details(df_holdout, base, params, score_weights)

    return results


def write_outputs(results: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if 'train_summary' in results:
        train_summary = sanitize_summary(results['train_summary'])
        pd.DataFrame([train_summary]).to_csv(output_dir / 'train_summary.csv', index=False)

    if 'holdout' in results:
        hold = results['holdout']
        hold_summary = sanitize_summary(hold['summary'])
        pd.DataFrame([hold_summary]).to_csv(output_dir / 'holdout_summary.csv', index=False)
        hold['trades'].to_csv(output_dir / 'holdout_trades.csv', index=False)
        hold['equity'].rename('equity').to_frame().to_csv(output_dir / 'holdout_equity.csv')


def main() -> None:
    args = parse_args()

    cfg = load_config(args.config)
    base = cfg.get('run', {})
    score_args = argparse.Namespace(
        score_w_sharpe=None,
        score_w_cagr=None,
        score_w_pf=None,
        score_dd_cap=None,
        score_lambda_dd=None,
        score_nt_min=None,
        score_lambda_nt=None,
    )
    score_weights = prepare_score_weights(base, score_args)

    storage = optuna.storages.RDBStorage(args.storage)
    study = optuna.load_study(storage=storage, study_name=args.study_name)
    trial = fetch_trial(study, args.trial_number)
    params = to_python_floats(trial.params)

    print(f"Evaluating trial #{trial.number} (value={trial.value})")
    print(json.dumps(params, indent=2))

    data_path = base.get('data_path')
    if not data_path:
        raise SystemExit('config.run.data_path is required')

    df = ensure_utc_index(load_ohlcv_csv(data_path))

    results = evaluate_ranges(df, base, params, score_weights)

    if args.train and 'train_summary' in results:
        print("\n[Train Summary]")
        for k, v in results['train_summary'].items():
            print(f"  {k}: {v}")

    if 'holdout' in results:
        print("\n[Holdout Summary]")
        for k, v in results['holdout']['summary'].items():
            print(f"  {k}: {v}")
    else:
        print('\n[Holdout Summary] No holdout data available.')

    output_dir = Path(args.output_dir) / f"trial_{trial.number}"
    write_outputs(results, output_dir)
    print(f"\nSaved evaluation artifacts -> {output_dir}")


if __name__ == '__main__':
    main()

