# Next Steps

## Current State Summary (Latest Session)
- `run_backtest.py` now supports `--telegram` and auto-sends diagnostics to Telegram after a run (no separate CLI call).
- Backtest defaults adjusted for capacity testing:
  - `--initial_cash` default 1,000,000,000
  - `--risk_per_trade` default 0.01 (1% per entry)
  - `--pyramid_max` default 100
- `bbands_v5` is heavily modified for debugging/volume stress:
  - Entry logic simplified to `current_close > current_open` (no filters).
  - Midline exit added: if `current_close < bb_mid` => exit with reason `MID_TOUCH`.
  - `max_stop_pct` and `trailing_stop_pct` defaults set to 0.001.
  - Debug prints: first 5 candles, per-signal timestamps, and total raw signal count.
- Filters in `BBandsV5Params` defaults are hardcoded to `0.0`.

## Latest Verified Results
- V11 "machine-gun" test (1m, no filters, midline exits, zero stops):
  - Output: `outputs/final_v11_true_1m/KRW-BTC_1m_bbands_v5_2026-01-12_145059`
  - Total raw signals: 78,319
  - Trades: 78,319
  - Total return: -2.69%
  - MDD: -2.69%
  - Telegram auto-report succeeded via `--telegram`

## Files Modified (This Session)
- `src/run_backtest.py`
  - Added `--telegram` flag with integrated diagnostics + Telegram sending.
  - Default `initial_cash=1_000_000_000`, `risk_per_trade=0.01`, `pyramid_max=100`.
- `src/strategies/bbands_v5.py`
  - Entry logic simplified, midline exit, debug prints, default thresholds set to 0.
  - Tight stops (`max_stop_pct`, `trailing_stop_pct`) set to 0.001.

## How To Re-run Latest V11 Machine-Gun Test
```bash
/home/donbkim/project/auto_trading/.venv/bin/python -m src.run_backtest \
  --data cache/KRWBTC_1m_2025-06-11_2026-01-11.csv \
  --symbol KRW-BTC --timeframe 1m --strategy bbands_v5 \
  --out_dir outputs/final_v11_true_1m \
  --volatility_threshold 0.0 --adx_threshold 0.0 --breakout_threshold 0.0 \
  --trailing_stop_pct 0.0 --max_stop_pct 0.0 \
  --disable_decline true --telegram
```

## Next Actions (Recommended)
1) Roll back debug-only logic in `src/strategies/bbands_v5.py`:
   - Remove per-signal prints, `Close/Open` debug, and raw signal counter.
   - Restore sensible entry/exit logic (Bollinger breakout + filters).
2) Keep `--telegram` integration but guard it behind a config flag in YAML (optional).
3) Rebuild the strategy with:
   - Reasonable entry filters (ADX/volatility) but less strict.
   - Shorter holding periods without forcing midline exits.
4) Investigate why previous runs showed only 28 trades despite 1m data:
   - Compare `long_entry` count vs. `trades.csv` count.
   - Log entry blocking reasons (position already open / gating / exit logic).
