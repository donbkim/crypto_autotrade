from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd

from ..indicators import bollinger_bands, ema, bb_width, percent_b, mid_cross_frequency, atr
from ..run_backtest import generate_regime_signals

logger = logging.getLogger(__name__)


@dataclass
class RegimeStrategyParams:
    bb_period: int
    bb_std: float
    ma_period: int
    ma_type: str
    mid_slope_gate: float
    require_ma_trending_up: bool
    fast_stop_pct: float
    fast_stop_window_minutes: int
    pyramid_max: int
    allow_short: bool
    exit_at_mid: bool
    atr_period: int
    use_mid_slope_gate: bool = True
    use_below_mid: bool = True
    use_bullish_reversal: bool = True
    use_crossed_lower_band: bool = False
    use_ema5_rebound: bool = True
    strong_market_mid_slope_gate: float = 0.05
    ema5_rebound_position_threshold: float = 50.0
    common_entry_conditions: tuple[str, ...] = ()
    rsi_threshold: float = 26.0
    volume_multiplier: float = 3.0
    rsi_period: int = 14
    vol_sma_period: int = 20
    rsi_threshold_s: float = 40.0
    rsi_threshold_n: float = 20.0
    golden_entry_enabled: bool = False


class RegimeStrategy:
    """Realtime version of the Bollinger regime strategy. Keeps a rolling history of candles."""

    def __init__(self, params: RegimeStrategyParams, *, lookback: Optional[int] = None) -> None:
        self.params = params
        self.lookback = lookback or max(200, params.bb_period * 5)
        self.history = pd.DataFrame()
        self.last_timestamp: Optional[pd.Timestamp] = None
        self.last_enriched: Optional[pd.DataFrame] = None

    def update_history(self, candles: pd.DataFrame) -> None:
        """Replace history with the provided candle dataframe (indexed by datetime ascending)."""
        if len(candles) > self.lookback:
            candles = candles.iloc[-self.lookback :]
        self.history = candles.copy()

    def evaluate(self) -> Dict[str, object]:
        if self.history.empty:
            return {"ready": False, "reason": "no_data"}
        df = self.history
        if len(df) < max(self.params.bb_period, 60):
            return {"ready": False, "reason": "insufficient_history"}

        ts = df.index[-1]
        if self.last_timestamp is not None and ts <= self.last_timestamp:
            return {"ready": False, "reason": "already_processed"}

        close = df['close']
        upper, mid, lower = bollinger_bands(close, period=self.params.bb_period, std_mult=self.params.bb_std)
        ma = ema(close, self.params.ma_period) if self.params.ma_type == 'ema' else close.rolling(self.params.ma_period).mean()

        df_ind = df.copy()
        df_ind['bb_upper'] = upper
        df_ind['bb_mid'] = mid
        df_ind['bb_lower'] = lower
        df_ind['ma'] = ma
        rsi_period = int(getattr(self.params, 'rsi_period', 14))
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1 / rsi_period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / rsi_period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, pd.NA)
        rsi = 100 - (100 / (1 + rs))
        df_ind['rsi_14'] = rsi
        df_ind['rsi'] = rsi
        vol_window = int(getattr(self.params, 'vol_sma_period', 20))
        df_ind['vol_sma_20'] = df_ind['volume'].rolling(window=vol_window, min_periods=vol_window).mean()
        ema_fast = ema(close, 5)
        df_ind['ema_fast'] = ema_fast
        df_ind['ema_fast_slope'] = ema_fast.diff()
        df_ind['ema_fast_slope_cross_up'] = (df_ind['ema_fast_slope'] > 0) & (df_ind['ema_fast_slope'].shift(1) <= 0)
        df_ind.attrs['ma_period'] = self.params.ma_period
        df_ind['bb_width'] = bb_width(upper, lower, close)
        df_ind['bb_width_slope'] = df_ind['bb_width'].diff()
        df_ind['pct_b'] = percent_b(close, upper, lower)
        df_ind['vol_freq'] = mid_cross_frequency(close, mid, 48)
        df_ind['allow_pyramid'] = df_ind['vol_freq'] < 1  # placeholder
        df_ind['atr'] = atr(df['high'], df['low'], df['close'], period=self.params.atr_period)
        df_ind['fifteen_min_price'] = df_ind['close'].shift(1)
        df_ind.attrs['ma_period'] = self.params.ma_period
        df_ind.attrs['strong_market_mid_slope_gate'] = self.params.strong_market_mid_slope_gate
        df_ind.attrs['ema5_rebound_position_threshold'] = getattr(self.params, 'ema5_rebound_position_threshold', 50.0)
        regime_params = {
            'width_z_window': 300,
            'z_up': 0.7,
            'z_down': -0.7,
            'width_slope_ema': 20,
            'slope_thresh': 0.0,
            'freq_window': 192,
            'freq_high': 0.25,
            'mid_slope_gate': self.params.mid_slope_gate,
            'require_ma_trending_up': self.params.require_ma_trending_up,
            'entry_use_mid_slope_gate': self.params.use_mid_slope_gate,
            'entry_use_below_mid': self.params.use_below_mid,
            'entry_use_bullish_reversal': self.params.use_bullish_reversal,
            'entry_use_crossed_lower_band': self.params.use_crossed_lower_band,
            'entry_use_ma_trend': self.params.require_ma_trending_up,
            'entry_use_ema5_rebound': self.params.use_ema5_rebound,
            'entry_common_conditions': tuple(self.params.common_entry_conditions),
        }
        self.last_enriched = df_ind

        signals = generate_regime_signals(
            df_ind,
            regime_params,
            allow_short=self.params.allow_short,
            exit_at_mid=self.params.exit_at_mid,
        )
        last_signal = signals.iloc[-1]
        indicator_row = df_ind.iloc[-1]
        prev_row = df_ind.iloc[-2] if len(df_ind) > 1 else indicator_row

        crossed_lower_series = (df_ind['close'] >= df_ind['bb_lower']) & (df_ind['close'].shift(1) < df_ind['bb_lower'].shift(1))
        prev_inside_upper = df_ind['close'].shift(1) <= df_ind['bb_upper'].shift(1)
        touched_upper = df_ind['high'] >= df_ind['bb_upper']
        red_candle = df_ind['close'] >= df_ind['open']
        crossed_upper_series = prev_inside_upper & touched_upper & red_candle
        mid_slope = float(indicator_row['bb_mid'] - prev_row['bb_mid']) if pd.notna(prev_row['bb_mid']) else 0.0
        df_ind['crossed_lower'] = crossed_lower_series
        df_ind['crossed_upper'] = crossed_upper_series
        df_ind['below_mid'] = df_ind['close'] <= df_ind['bb_mid']
        bullish_reversal_series = (df_ind['close'] > df_ind['close'].shift(1)) & (df_ind['close'] > df_ind['open'])
        df_ind['bullish_reversal'] = bullish_reversal_series
        ma_slope_series = df_ind['ma'].diff()
        df_ind['ma_slope'] = ma_slope_series
        df_ind['ma_trending_up'] = ma_slope_series > 0
        df_ind['ema5_rebound'] = signals['ema5_rebound']
        df_ind['mid_slope'] = signals['mid_slope']
        df_ind['bb_position_pct'] = signals.get('bb_position_pct', 0.0)
        df_ind['ema_fast'] = signals.get('ema_fast', df_ind['ema_fast'])
        df_ind['ema_fast_slope'] = signals.get('ema_fast_slope', df_ind['ema_fast_slope'])
        df_ind['ema_fast_slope_cross_up'] = signals.get('ema_fast_slope_cross_up', df_ind['ema_fast_slope_cross_up'])
        df_ind['ema5_break_upper'] = signals.get('ema5_break_upper', False)
        df_ind['ema5_signal'] = signals.get('ema5_signal', False)
        df_ind['group_a_entry'] = signals.get('group_a_entry', False)
        df_ind['group_b_entry'] = signals.get('group_b_entry', False)
        df_ind['ema5_rebound_condition'] = signals.get('ema5_rebound_condition', False)
        df_ind['common_group_entry'] = signals.get('common_group_entry', False)

        ma_slope = float(ma_slope_series.iloc[-1]) if pd.notna(ma_slope_series.iloc[-1]) else 0.0
        mid_slope_gate_ok = mid_slope > self.params.mid_slope_gate
        below_mid_flag = bool(df_ind['below_mid'].iloc[-1])
        bullish_reversal_flag = bool(bullish_reversal_series.iloc[-1])
        crossed_lower_flag = bool(crossed_lower_series.iloc[-1])
        crossed_upper_flag = bool(crossed_upper_series.iloc[-1])
        ma_trending_up_flag = ma_slope > 0
        ema5_rebound_flag = bool(df_ind['ema5_rebound'].iloc[-1])
        bb_position_pct_value = float(df_ind['bb_position_pct'].iloc[-1]) if pd.notna(df_ind['bb_position_pct'].iloc[-1]) else 0.0
        ema_fast_slope_series = df_ind['ema_fast_slope']
        ema_fast_slope_value = float(ema_fast_slope_series.iloc[-1]) if pd.notna(ema_fast_slope_series.iloc[-1]) else 0.0
        if len(ema_fast_slope_series) > 1 and pd.notna(ema_fast_slope_series.iloc[-2]):
            ema_fast_slope_prev_value = float(ema_fast_slope_series.iloc[-2])
        else:
            ema_fast_slope_prev_value = None
        ema_fast_slope_cross_flag = bool(df_ind['ema_fast_slope_cross_up'].iloc[-1])
        ema5_break_upper_flag = bool(df_ind['ema5_break_upper'].iloc[-1])
        ema5_signal_flag = bool(df_ind['ema5_signal'].iloc[-1])
        ema5_rebound_condition_flag = bool(df_ind['ema5_rebound_condition'].iloc[-1])
        group_a_entry_flag = bool(df_ind['group_a_entry'].iloc[-1])
        group_b_entry_flag = bool(df_ind['group_b_entry'].iloc[-1])
        common_entry_series = signals.get('common_group_entry')
        common_entry_flag = (
            bool(common_entry_series.iloc[-1])
            if common_entry_series is not None and len(common_entry_series) > 0
            else True
        )
        market_strong_flag = (
            ma_trending_up_flag
            and mid_slope > self.params.strong_market_mid_slope_gate
        )
        raw_common = getattr(self.params, 'common_entry_conditions', ()) or ()
        common_condition_names = {str(name).lower() for name in raw_common if name not in (None, "")}

        def is_common_condition(name: str, *aliases: str) -> bool:
            keys = (name,) + aliases
            return any(str(key).lower() in common_condition_names for key in keys)

        analysis = {
            'common_group_entry': common_entry_flag,
            'group_a_entry': group_a_entry_flag,
            'group_b_entry': group_b_entry_flag,
            'below_mid': below_mid_flag,
            'bullish_reversal': bullish_reversal_flag,
            'crossed_lower_band': crossed_lower_flag,
            'crossed_upper_band': crossed_upper_flag,
            'ma_slope': ma_slope,
            'ma_trending_up': ma_trending_up_flag,
            'mid_slope': mid_slope,
            'mid_slope_gate_ok': mid_slope_gate_ok,
            'bb_width_slope': indicator_row.get('bb_width_slope', 0.0),
            'market_strong': market_strong_flag,
            'strong_market_mid_slope_gate': self.params.strong_market_mid_slope_gate,
            'ema_fast_slope': ema_fast_slope_value,
            'ema_fast_slope_cross_up': ema_fast_slope_cross_flag,
            'ema_fast_slope_prev': ema_fast_slope_prev_value,
            'bb_position_pct': bb_position_pct_value,
            'ema5_rebound_threshold': self.params.ema5_rebound_position_threshold,
            'ema5_break_upper': ema5_break_upper_flag,
            'ema5_signal': ema5_signal_flag,
            'ema5_rebound_condition': ema5_rebound_condition_flag,
        }

        group_a_conditions = {
            'below_mid': {'enabled': self.params.use_below_mid, 'value': below_mid_flag, 'common': is_common_condition('below_mid')},
            'bullish_reversal': {'enabled': self.params.use_bullish_reversal, 'value': bullish_reversal_flag, 'common': is_common_condition('bullish_reversal')},
            'crossed_lower_band': {'enabled': self.params.use_crossed_lower_band, 'value': crossed_lower_flag, 'common': is_common_condition('crossed_lower_band', 'crossed_lower')},
            'ma_trending_up': {'enabled': self.params.require_ma_trending_up, 'value': ma_trending_up_flag, 'common': is_common_condition('ma_trending_up', 'trend_up')},
        }
        group_b_conditions = {
            'ma_trending_up': {'enabled': self.params.require_ma_trending_up, 'value': ma_trending_up_flag, 'common': is_common_condition('ma_trending_up', 'trend_up')},
            'ema5_signal': {'enabled': True, 'value': ema5_signal_flag, 'common': is_common_condition('ema5_signal')},
            'ema5_rebound_condition': {'enabled': self.params.use_ema5_rebound, 'value': ema5_rebound_condition_flag, 'common': is_common_condition('ema5_rebound_condition', 'ema5_rebound')},
            'ema5_break_upper': {'enabled': True, 'value': ema5_break_upper_flag, 'common': is_common_condition('ema5_break_upper')},
        }
        common_group_conditions = {}
        if is_common_condition('mid_slope_gate_ok', 'mid_slope_gate') and self.params.use_mid_slope_gate:
            common_group_conditions['mid_slope_gate_ok'] = {
                'enabled': self.params.use_mid_slope_gate,
                'value': mid_slope_gate_ok,
                'common': True,
            }
        if is_common_condition('below_mid') and self.params.use_below_mid:
            common_group_conditions['below_mid'] = {
                'enabled': self.params.use_below_mid,
                'value': below_mid_flag,
                'common': True,
            }
        if is_common_condition('bullish_reversal') and self.params.use_bullish_reversal:
            common_group_conditions['bullish_reversal'] = {
                'enabled': self.params.use_bullish_reversal,
                'value': bullish_reversal_flag,
                'common': True,
            }
        if is_common_condition('crossed_lower_band', 'crossed_lower') and self.params.use_crossed_lower_band:
            common_group_conditions['crossed_lower_band'] = {
                'enabled': self.params.use_crossed_lower_band,
                'value': crossed_lower_flag,
                'common': True,
            }
        if is_common_condition('ma_trending_up', 'trend_up') and self.params.require_ma_trending_up:
            common_group_conditions['ma_trending_up'] = {
                'enabled': self.params.require_ma_trending_up,
                'value': ma_trending_up_flag,
                'common': True,
            }
        if is_common_condition('ema5_rebound', 'ema5_rebound_condition') and self.params.use_ema5_rebound:
            common_group_conditions['ema5_rebound'] = {
                'enabled': self.params.use_ema5_rebound,
                'value': ema5_rebound_condition_flag,
                'common': True,
            }
        if is_common_condition('ema5_break_upper'):
            common_group_conditions['ema5_break_upper'] = {
                'enabled': True,
                'value': ema5_break_upper_flag,
                'common': True,
            }
        if is_common_condition('ema5_signal'):
            common_group_conditions['ema5_signal'] = {
                'enabled': True,
                'value': ema5_signal_flag,
                'common': True,
            }

        entry_conditions: Dict[str, Dict[str, object]] = {'__group_logic__': 'OR'}
        if common_group_conditions:
            entry_conditions['common'] = {
                'label': 'Common',
                'logic': 'AND',
                'result': common_entry_flag,
                'conditions': common_group_conditions,
            }
        entry_conditions['group_a'] = {
            'label': 'Group A · Pullback',
            'logic': 'AND',
            'result': group_a_entry_flag,
            'conditions': group_a_conditions,
        }
        entry_conditions['group_b'] = {
            'label': 'Group B · EMA Momentum',
            'logic': 'AND',
            'result': group_b_entry_flag,
            'conditions': group_b_conditions,
        }

        exit_conditions = {
            'long_exit_signal': {'enabled': True, 'value': bool(last_signal.get('long_exit', False))},
            'price_above_mid': {'enabled': True, 'value': bool(indicator_row['close'] >= indicator_row['bb_mid']) if pd.notna(indicator_row.get('bb_mid')) else False},
            'ma_trending_down': {'enabled': True, 'value': ma_slope < 0},
        }

        golden_entry_series = (
            (df_ind['close'] <= df_ind['bb_lower'])
            & (df_ind['rsi'] < self.params.rsi_threshold)
            & (df_ind['volume'] > (df_ind['vol_sma_20'] * self.params.volume_multiplier))
        )
        golden_entry_flag = bool(golden_entry_series.iloc[-1]) if not golden_entry_series.empty else False
        if self.params.golden_entry_enabled:
            entry_conditions = {
                '__group_logic__': 'AND',
                'golden_entry': {
                    'label': 'Golden Entry',
                    'logic': 'AND',
                    'result': golden_entry_flag,
                    'conditions': {
                        'price_below_lower': {
                            'enabled': True,
                            'value': bool(df_ind['close'].iloc[-1] <= df_ind['bb_lower'].iloc[-1]) if pd.notna(df_ind['bb_lower'].iloc[-1]) else False,
                        },
                        'rsi_below': {
                            'enabled': True,
                            'value': bool(df_ind['rsi'].iloc[-1] < self.params.rsi_threshold) if pd.notna(df_ind['rsi'].iloc[-1]) else False,
                        },
                        'volume_spike': {
                            'enabled': True,
                            'value': bool(df_ind['volume'].iloc[-1] > (df_ind['vol_sma_20'].iloc[-1] * self.params.volume_multiplier)) if pd.notna(df_ind['vol_sma_20'].iloc[-1]) else False,
                        },
                    },
                },
            }
            analysis['rsi_14'] = float(df_ind['rsi'].iloc[-1]) if pd.notna(df_ind['rsi'].iloc[-1]) else None
            analysis['vol_sma_20'] = float(df_ind['vol_sma_20'].iloc[-1]) if pd.notna(df_ind['vol_sma_20'].iloc[-1]) else None

        self.last_timestamp = ts
        result = {
            "ready": True,
            "timestamp": ts,
            "long_entry": bool(golden_entry_flag) if self.params.golden_entry_enabled else bool(last_signal.get('long_entry', False)),
            "long_exit": False if self.params.golden_entry_enabled else bool(last_signal.get('long_exit', False)),
            "raw": last_signal,
            "indicator": indicator_row,
            "analysis": analysis,
            "entry_conditions": entry_conditions,
            "exit_conditions": exit_conditions,
        }
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "evaluate ready=%s keys=%s analysis=%s entry_conditions=%s exit_conditions=%s",
                result["ready"],
                list(result.keys()),
                list(analysis.keys()),
                list(entry_conditions.keys()),
                list(exit_conditions.keys()),
            )
        return result
