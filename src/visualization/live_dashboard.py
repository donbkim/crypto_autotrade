from __future__ import annotations

import html
import logging
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from datetime import timezone

from ..backtester import Lot
from ..indicators import bollinger_bands

logger = logging.getLogger(__name__)

CHECK = "✅"
CROSS = "❌"


def bool_icon(value: bool) -> str:
    return CHECK if value else CROSS


class LiveDashboard:
    """Generates an HTML dashboard showing price, indicators, and trade state."""

    def __init__(self, output_path: Path, *, max_trades: int = 200) -> None:
        self.output_path = output_path
        self.max_trades = max_trades
        self.strategy_meta: Dict[str, object] = {}
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_plotlyjs()

    def _collect_snapshot_examples(self) -> Dict[str, str]:
        snapshot_dir = self.output_path.parent / "snapshots"
        if not snapshot_dir.exists():
            return {}

        def _latest_matching(suffixes: Iterable[str]) -> Optional[str]:
            for suffix in suffixes:
                matches = sorted(snapshot_dir.glob(f"*{suffix}.png"), key=lambda p: p.stat().st_mtime, reverse=True)
                if matches:
                    return f"snapshots/{matches[0].name}"
            return None
            if not matches:
                return None
            return f"snapshots/{matches[0].name}"

        examples: Dict[str, str] = {}
        entry_img = _latest_matching(("_매수", "_BUY"))
        exit_img = _latest_matching(("_청산", "_SELL"))
        zone_img = _latest_matching(("_존변경", "_ZONE 변경"))
        if entry_img:
            examples["entry"] = entry_img
        if exit_img:
            examples["exit"] = exit_img
        if zone_img:
            examples["zone"] = zone_img
        return examples

    def _ensure_plotlyjs(self) -> None:
        plotly_path = self.output_path.parent / "plotly.min.js"
        if plotly_path.exists() and plotly_path.stat().st_size > 0:
            return
        try:
            plotly_path.write_text(get_plotlyjs(), encoding="utf-8")
            logger.info("dashboard: plotly.min.js 저장 완료 (path=%s)", plotly_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("dashboard: plotly.min.js 저장 실패 (%s)", exc)

    def update(
        self,
        candles: pd.DataFrame,
        indicator: Optional[pd.Series],
        lots: Iterable[Lot],
        trades: List[dict],
        analysis: Optional[Dict[str, object]],
        entry_conditions: Optional[Dict[str, Dict[str, object]]],
        exit_conditions: Optional[Dict[str, Dict[str, object]]],
        cash: float,
        entry_flag: bool = False,
        exit_flag: bool = False,
        portfolio_snapshot: Optional[Dict[str, object]] = None,
        strategy_meta: Optional[Dict[str, object]] = None,
        extra_assets: Optional[List[Dict[str, object]]] = None,
    ) -> None:
        if candles.empty:
            return
        df = candles.copy()
        if strategy_meta:
            self.strategy_meta = dict(strategy_meta)
        fig = self._build_chart(df, trades, lots, strategy_meta=self.strategy_meta)
        chart_blocks = [("BTC", fig, "price-chart")]
        extra_assets = extra_assets or []
        for asset in extra_assets:
            market = str(asset.get("market", "") or "").replace("KRW-", "")
            asset_df = asset.get("candles")
            if not isinstance(asset_df, pd.DataFrame) or asset_df.empty:
                continue
            asset_fig = self._build_chart(
                asset_df,
                asset.get("trades") or [],
                asset.get("lots") or [],
                strategy_meta=asset.get("strategy_meta") or self.strategy_meta,
            )
            chart_blocks.append((market, asset_fig, f"price-chart-{market.lower()}"))
        entry_conditions = entry_conditions or {}
        exit_conditions = exit_conditions or {}
        strategy_meta = strategy_meta or {}
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "dashboard.update path=%s entry_keys=%s exit_keys=%s analysis_keys=%s entry_flag=%s exit_flag=%s",
                self.output_path,
                list(entry_conditions.keys()),
                list(exit_conditions.keys()),
                list((analysis or {}).keys()) if isinstance(analysis, dict) else type(analysis),
                entry_flag,
                exit_flag,
            )
        entry_analysis_keys = [key for key in entry_conditions.keys() if not key.startswith('__')]
        signal_tips = {
            'zone': '현재 존(S=강세, N=보합, W=약세)',
            'crossed_lower_band': '가격이 볼린저 하단선 아래 갔다가 되돌아왔나요? (과매도 복귀)',
            'below_mid': '현재 종가가 여전히 볼린저 중앙선 아래에 있나요?',
            'bullish_reversal': '직전 대비 종가가 반등(양봉)했나요?',
            'ma_trending_up': '이동평균이 위로 기울어졌나요? (추세가 올라가나요)',
            'ma_trending_down': '이동평균이 아래로 기울었나요? (추세가 약해졌나요?)',
            'ma_slope': '이동평균 기울기 (양수면 상승, 음수면 하락)',
            'mid_slope': '중심선 기울기 (양수면 위로, 음수면 아래로)',
            'mid_slope_gate_ok': '중심선 기울기 조건을 만족했나요? (너무 기울기가 마이너스면 위험)',
            'bb_width_slope': '볼린저 폭이 넓어지는 중인가요? (변동성 증가 신호)',
            'price_above_mid': '가격이 볼린저 중앙선을 회복했나요? (익절 타이밍?)',
            'long_exit_signal': '전략이 청산 신호를 냈나요? (전략 로직에서 정의한 조건 충족 시)',
            'ema5_rebound': 'EMA5 기울기가 음수→양수로 전환됐나요? (빠른 반등 포착)',
            'market_strong': '시장이 강하게 상승 중인가요? (중앙선 기울기+추세 기준)',
            'strong_market_mid_slope_gate': '시장을 강하게 판단하는 중앙선 기울기 기준값',
            'ema_fast_slope': 'EMA(5) 기울기 값 (음수→양수 전환 여부 확인)',
            'ema_fast_slope_cross_up': 'EMA(5) 기울기가 음수에서 양수로 바뀌었나요? (눌림목 반등)',
            'ema_fast_slope_prev': '이전 캔들의 EMA(5) 기울기 값',
            'bb_position_pct': '현재 가격이 볼린저 밴드에서 어디쯤인가요? (중앙=0%, 상단=+100%, 하단=-100%)',
            'ema5_rebound_threshold': 'EMA5 반등 색상 기준으로 쓰는 밴드 위치 임계값 (%)',
            'ema5_signal': 'EMA5 반등(기울기 전환) 또는 EMA5가 상단 밴드를 돌파했나요?',
            'ema5_break_upper': 'EMA5가 볼린저 상단선을 돌파했나요? (강한 모멘텀 여부)',
            'ema5_rebound_condition': 'EMA5 반등 조건(밴드 위치/기울기)이 충족됐나요?',
            'common': '공통 조건 묶음이 모두 충족됐나요?',
            'common_group_entry': '선택한 공통 조건이 모두 만족됐나요?',
        }
        analysis_data = dict(analysis or {})
        zone_label = self._resolve_zone(indicator, df)
        if zone_label:
            analysis_data['zone'] = zone_label
        for key in entry_analysis_keys:
            analysis_data.pop(key, None)
        analysis_data = self._filter_analysis(analysis_data)
        entry_conditions = dict(entry_conditions)
        trades_html = self._trades_table(trades)
        extra_trade_tables: List[str] = []
        for asset in extra_assets:
            market = str(asset.get("market", "") or "").replace("KRW-", "")
            asset_trades = asset.get("trades")
            if not isinstance(asset_trades, list) or not asset_trades:
                trade_block = "<p>No trades completed yet.</p>"
            else:
                trade_block = self._trades_table(asset_trades)
            extra_trade_tables.append(
                f"<div class='asset-trades'><h3>{html.escape(market)} 최근 거래</h3>{trade_block}</div>"
            )
        open_positions_html = self._open_positions_table_multi(df, lots, extra_assets)
        strategy_html = self._strategy_summary_multi(strategy_meta, extra_assets)
        snapshot_examples = self._collect_snapshot_examples()
        zone_rules_html = self._zone_rules_table_multi(strategy_meta, extra_assets, snapshot_examples)
        btc_signal = {
            "long_entry": entry_flag,
            "long_exit": exit_flag,
        }


        chart_html_blocks = []
        for label, fig_item, div_id in chart_blocks:
            fig_html = fig_item.to_html(full_html=False, include_plotlyjs=False, div_id=div_id)
            chart_html_blocks.append(f"<div class='asset-chart'><h2>{html.escape(label)} 차트</h2>{fig_html}</div>")
        charts_html = "\n".join(chart_html_blocks)
        asset_summary_html = self._asset_summary_table(
            df,
            extra_assets,
            lots,
            trades,
            btc_signal,
            cash,
        )

        html_content = f"""<html>
<head>
<meta charset='utf-8'/><meta http-equiv='refresh' content='60'/>
<title>Live Bollinger Dashboard</title>
<script src='plotly.min.js'></script>
<style>
body {{ font-family: Arial, sans-serif; margin: 20px; }}
h1 {{ margin-bottom: 0.2rem; }}
.section {{ margin-top: 2rem; }}
table {{ border-collapse: collapse; width: 100%; table-layout: fixed; }}
th, td {{ border: 1px solid #ccc; padding: 0.4rem; text-align: left; }}
th {{ background: #f0f0f0; }}
.asset-table th, .asset-table td {{ text-align: center; }}
.rule-icon svg {{ vertical-align: middle; }}
.badge {{ padding: 0.2rem 0.5rem; border-radius: 0.3rem; margin-right: 0.2rem; }}
.good {{ background: #d4edda; color: #155724; }}
.bad {{ background: #f8d7da; color: #721c24; }}
.cond-grid {{ display: flex; gap: 1rem; flex-wrap: wrap; align-items: flex-start; }}
.cond-common {{ margin-bottom: 1rem; }}
.cond-column {{ flex: 1 1 240px; }}
.cond-table {{ width: 100%; border-collapse: collapse; }}
.cond-table th, .cond-table td {{ border: 1px solid #ccc; padding: 0.4rem; text-align: left; vertical-align: top; }}
.cond-switch {{ display: inline-block; min-width: 2.6rem; padding: 0.1rem 0.45rem; border-radius: 0.4rem; margin-right: 0.35rem; font-weight: 600; font-size: 0.8rem; text-align: center; }}
.cond-switch.on {{ background: #d4edda; color: #155724; }}
.cond-switch.off {{ background: #f8d7da; color: #721c24; }}
.cond-disabled {{ opacity: 0.55; }}
.cond-title {{ margin: 0 0 0.4rem; font-size: 1.05rem; }}
.cond-group th {{ background: #eef6ff; }}
.cond-logic {{ font-size: 0.85rem; color: #555; margin-left: 0.35rem; font-weight: 500; }}
.cond-legend {{ font-size: 0.85rem; color: #555; margin-bottom: 0.4rem; }}
.cond-tag {{ display: inline-block; margin-left: 0.35rem; padding: 0.12rem 0.45rem; border-radius: 0.4rem; font-size: 0.75rem; font-weight: 600; background: #e9ecef; color: #495057; border: 1px solid #d6d8db; }}
.cond-tag-common {{ background: #fff3cd; color: #856404; border-color: #ffe8a1; }}
.chart-controls {{ margin-bottom: 0.75rem; display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: flex-end; font-size: 0.9rem; }}
.chart-controls label {{ display: flex; flex-direction: column; gap: 0.2rem; font-weight: 600; color: #333; }}
.chart-controls input {{ width: 7rem; padding: 0.25rem 0.4rem; border: 1px solid #bbb; border-radius: 0.3rem; font-size: 0.9rem; }}
.chart-controls button {{ padding: 0.3rem 0.8rem; border: 1px solid #888; border-radius: 0.35rem; background: #f5f5f5; cursor: pointer; font-size: 0.9rem; }}
.chart-controls button:hover {{ background: #e9ecef; }}
.chart-controls span {{ font-weight: 400; color: #555; font-size: 0.85rem; }}
.snapshot-cell {{ width: 220px; }}
.snapshot-wrap {{ position: relative; width: 210px; height: 120px; overflow: hidden; border-radius: 6px; border: 1px solid #ccc; background: #f8f9fa; }}
.snapshot-wrap img {{ width: 210px; height: 120px; object-fit: cover; display: block; }}
.snapshot-icon {{ position: absolute; right: 6px; top: 6px; background: rgba(0,0,0,0.65); color: #fff; padding: 2px 6px; border-radius: 10px; font-size: 0.7rem; font-weight: 700; }}
.snapshot-missing {{ color: #888; font-size: 0.85rem; }}
</style>
</head>
<body>
<h1>Live Bollinger Dashboard</h1>
<p>Last update: {df.index[-1].tz_convert('Asia/Seoul').strftime('%Y-%m-%d %H:%M:%S KST')}</p>
<div class='section'>
<form class='chart-controls' id='yaxis-form'>
  <label>Y Min<span>(숫자 입력)</span><input type='number' step='any' id='ymin-input' placeholder='auto'/></label>
  <label>Y Max<span>(숫자 입력)</span><input type='number' step='any' id='ymax-input' placeholder='auto'/></label>
  <button type='submit'>범위 적용</button>
  <button type='button' id='yaxis-reset'>자동 범위</button>
</form>
{charts_html}
</div>
<div class='section'>
<h2>자산 요약</h2>
{asset_summary_html}
</div>
<div class='section'>
<h2>전략 파라메터</h2>
{strategy_html}
</div>
<div class='section'>
<h2>ZONE별 진입/청산 조건</h2>
{zone_rules_html}
</div>
<div class='section'>
<h2>Open Positions</h2>
{open_positions_html}
</div>
<div class='section'>
<h2>Recent Trades</h2>
{trades_html}
{"".join(extra_trade_tables)}
</div>
<script>
document.addEventListener('DOMContentLoaded', function () {{
  const chartId = 'price-chart';
  const form = document.getElementById('yaxis-form');
  const minInput = document.getElementById('ymin-input');
  const maxInput = document.getElementById('ymax-input');
  const resetBtn = document.getElementById('yaxis-reset');
  const chartDiv = document.getElementById(chartId);
  const storageKey = 'price-chart-yaxis-range';
  if (!form || !window.Plotly || !chartDiv) {{
    return;
  }}
  const saveRange = function (minVal, maxVal) {{
    try {{
      window.localStorage.setItem(storageKey, JSON.stringify([minVal, maxVal]));
    }} catch (err) {{
      console.warn('Unable to store Y-axis range', err);
    }}
  }};
  const loadRange = function () {{
    try {{
      const raw = window.localStorage.getItem(storageKey);
      if (!raw) {{
        return null;
      }}
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed) || parsed.length !== 2) {{
        return null;
      }}
      const minVal = Number(parsed[0]);
      const maxVal = Number(parsed[1]);
      if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {{
        return null;
      }}
      return [minVal, maxVal];
    }} catch (err) {{
      console.warn('Unable to load stored Y-axis range', err);
      return null;
    }}
  }};
  const clearRange = function () {{
    try {{
      window.localStorage.removeItem(storageKey);
    }} catch (err) {{
      console.warn('Unable to clear stored Y-axis range', err);
    }}
  }};
  const applyRange = function (minVal, maxVal, skipStore) {{
    Plotly.relayout(chartDiv, {{
      'yaxis.autorange': false,
      'yaxis.range': [minVal, maxVal]
    }});
    if (!skipStore) {{
      saveRange(minVal, maxVal);
    }}
  }};
  const storedRange = loadRange();
  if (storedRange) {{
    const storedMin = storedRange[0];
    const storedMax = storedRange[1];
    minInput.value = storedMin;
    maxInput.value = storedMax;
    applyRange(storedMin, storedMax, true);
  }}
  form.addEventListener('submit', function (event) {{
    event.preventDefault();
    const minVal = parseFloat(minInput.value);
    const maxVal = parseFloat(maxInput.value);
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {{
      alert('Y축 범위를 숫자로 입력하세요.');
      return;
    }}
    if (minVal >= maxVal) {{
      alert('Y축 최소값은 최대값보다 작아야 합니다.');
      return;
    }}
    applyRange(minVal, maxVal);
  }});
  if (resetBtn) {{
    resetBtn.addEventListener('click', function () {{
      Plotly.relayout(chartDiv, {{ 'yaxis.autorange': true }});
      minInput.value = '';
      maxInput.value = '';
      clearRange();
    }});
  }}
}});
        </script>
</body>
</html>"""
        self.output_path.write_text(html_content, encoding="utf-8")
        logger.info("dashboard: 업데이트 완료 (path=%s)", self.output_path)

    def _build_chart(
        self,
        df: pd.DataFrame,
        trades: List[dict],
        lots: Iterable[Lot],
        *,
        strategy_meta: Optional[Dict[str, object]] = None,
    ) -> go.Figure:
        index = df.index
        if not isinstance(index, pd.DatetimeIndex):
            index = pd.DatetimeIndex(index)
        if index.tz is None:
            index = index.tz_localize('UTC')
        index_local = index.tz_convert('Asia/Seoul')
        full_df = df.copy()
        bb_period = 20
        bb_std = 2.0
        if strategy_meta:
            try:
                bb_period = int(float(strategy_meta.get("bb_period", bb_period)))
            except (TypeError, ValueError):
                bb_period = 20
            try:
                bb_std = float(strategy_meta.get("bb_std", bb_std))
            except (TypeError, ValueError):
                bb_std = 2.0
        if not {'bb_upper', 'bb_mid', 'bb_lower'}.issubset(full_df.columns):
            upper, mid, lower = bollinger_bands(full_df['close'], period=bb_period, std_mult=bb_std)
            full_df['bb_upper'] = upper
            full_df['bb_mid'] = mid
            full_df['bb_lower'] = lower
        window_end = index_local[-1]
        min_window_start = window_end - pd.Timedelta(days=7)
        if lots:
            entry_times = []
            for lot in lots:
                ts = lot.entry_fill_time or lot.entry_signal_time
                if isinstance(ts, pd.Timestamp):
                    if ts.tzinfo is None:
                        ts = ts.tz_localize('UTC')
                    entry_times.append(ts.tz_convert('Asia/Seoul'))
            if entry_times:
                window_start = max(min(entry_times), min_window_start)
            else:
                window_start = min_window_start
        else:
            window_start = min_window_start
        visible_mask = (index_local >= window_start) & (index_local <= window_end)
        df = full_df.loc[visible_mask].copy()
        if df.empty:
            fig = go.Figure()
            fig.update_layout(
                height=600,
                legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
            )
            fig.update_xaxes(range=[window_start, window_end])
            fig.update_yaxes(autorange=True)
            return fig
        index = df.index
        if index.tz is None:
            index = index.tz_localize('UTC')
        index_local = index.tz_convert('Asia/Seoul')

        def _safe_tz_convert(series: pd.Series) -> pd.Series:
            if series.empty:
                return series
            ser = series
            if ser.dtype == 'O':
                ser = pd.to_datetime(ser, errors='coerce', utc=True)
            elif getattr(ser.dt, 'tz', None) is None:
                ser = ser.dt.tz_localize('UTC')
            return ser.dt.tz_convert('Asia/Seoul')

        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=index_local,
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            increasing=dict(line=dict(color='red'), fillcolor='rgba(255,0,0,0.6)'),
            decreasing=dict(line=dict(color='blue'), fillcolor='rgba(0,0,255,0.6)'),
            name='Price',
        ))
        active_meta = strategy_meta or self.strategy_meta
        bb_period = active_meta.get("bb_period")
        bb_std = active_meta.get("bb_std")
        upper_series = None
        mid_series = None
        band_rows = []
        if {'bb_upper', 'bb_mid', 'bb_lower'}.issubset(df.columns):
            upper_series = df['bb_upper']
            mid_series = df['bb_mid']
            label_suffix = ""
            if isinstance(bb_period, (int, float)) and isinstance(bb_std, (int, float)):
                label_suffix = f" ({int(bb_period)}, {bb_std})"
            band_rows = [
                (df['bb_upper'], f"Upper Band{label_suffix}", 'rgba(222,45,38,0.5)'),
                (df['bb_mid'], f"Mid Band{label_suffix}", 'rgba(255,165,0,0.8)'),
                (df['bb_lower'], f"Lower Band{label_suffix}", 'rgba(30,144,255,0.6)'),
            ]
        elif isinstance(bb_period, (int, float)) and isinstance(bb_std, (int, float)):
            upper, mid, lower = bollinger_bands(df['close'], period=int(bb_period), std_mult=float(bb_std))
            upper_series = upper
            mid_series = mid
            band_rows = [
                (upper, f"Upper Band ({int(bb_period)}, {bb_std})", 'rgba(222,45,38,0.5)'),
                (mid, f"Mid Band ({int(bb_period)}, {bb_std})", 'rgba(255,165,0,0.8)'),
                (lower, f"Lower Band ({int(bb_period)}, {bb_std})", 'rgba(30,144,255,0.6)'),
            ]
        for series, name, color in band_rows:
            fig.add_trace(
                go.Scatter(
                    x=index_local,
                    y=series,
                    mode='lines',
                    name=name,
                    line=dict(color=color),
                    connectgaps=True,
                )
            )
        if 'ema_fast' in df:
            fig.add_trace(
                go.Scatter(
                    x=index_local,
                    y=df['ema_fast'],
                    mode='lines',
                    name='EMA 5',
                    line=dict(color='rgba(59,59,59,0.95)', width=2),
                    connectgaps=True,
                )
            )
        if 'crossed_lower' in df:
            crossed_series = df['crossed_lower'].fillna(False)
            if crossed_series.any():
                indices = crossed_series[crossed_series].index
                indices_local = [ts.tz_convert('Asia/Seoul') if isinstance(ts, pd.Timestamp) and ts.tzinfo else pd.Timestamp(ts).tz_localize('UTC').tz_convert('Asia/Seoul') for ts in indices]
                values = df.loc[indices, 'close'] if 'close' in df else df.loc[indices, 'bb_lower']
                fig.add_trace(
                    go.Scatter(
                        x=indices_local,
                        y=values,
                        mode='markers',
                        marker=dict(symbol='triangle-up', color='rgba(255,105,180,0.9)', size=11, line=dict(width=1, color='white')),
                        name='Lower Band Cross',
                        hovertemplate='Crossed Lower Band<br>%{x|%Y-%m-%d %H:%M:%S}<br>Close=%{y:.2f}<extra></extra>',
                    )
                )
        if 'crossed_upper' in df:
            upper_series = df['crossed_upper'].fillna(False)
            if upper_series.any():
                indices = upper_series[upper_series].index
                indices_local = [ts.tz_convert('Asia/Seoul') if isinstance(ts, pd.Timestamp) and ts.tzinfo else pd.Timestamp(ts).tz_localize('UTC').tz_convert('Asia/Seoul') for ts in indices]
                values = df.loc[indices, 'close'] if 'close' in df else df.loc[indices, 'bb_upper']
                fig.add_trace(
                    go.Scatter(
                        x=indices_local,
                        y=values,
                        mode='markers',
                        marker=dict(symbol='triangle-down', color='rgba(0,123,255,0.9)', size=11, line=dict(width=1, color='white')),
                        name='Upper Band Cross',
                        hovertemplate='Crossed Upper Band<br>%{x|%Y-%m-%d %H:%M:%S}<br>Close=%{y:.2f}<extra></extra>',
                    )
                )
        if 'ema5_rebound' in df:
            rebound_series = df['ema5_rebound'].fillna(False)
            if rebound_series.any():
                indices = rebound_series[rebound_series].index
                indices_local = [
                    ts.tz_convert('Asia/Seoul') if isinstance(ts, pd.Timestamp) and ts.tzinfo else pd.Timestamp(ts).tz_localize('UTC').tz_convert('Asia/Seoul')
                    for ts in indices
                ]
                values = df.loc[indices, 'close'] if 'close' in df else df.loc[indices, 'bb_mid']
                slopes = df.loc[indices, 'mid_slope'] if 'mid_slope' in df else pd.Series([None] * len(indices), index=indices)
                texts: List[str] = []
                colors: List[str] = []
                for ts_utc, ts_local, price, slope_val in zip(indices, indices_local, values, slopes):
                    slope_display = "n/a"
                    if pd.notna(slope_val):
                        slope_display = f"{float(slope_val):.4f}"
                    pct_display = "n/a"
                    pct_value = df.loc[ts_utc, 'bb_position_pct'] if 'bb_position_pct' in df else None
                    if pct_value is not None and pd.notna(pct_value):
                        pct_display = f"{float(pct_value):+.1f}%"
                    threshold = float(df.attrs.get('ema5_rebound_position_threshold', 50.0))
                    slope_ready = pd.notna(slope_val) and float(slope_val) > 5000.0
                    thresh_ready = pct_value is not None and pd.notna(pct_value) and float(pct_value) < threshold
                    is_entry_ready = slope_ready and thresh_ready
                    colors.append('rgba(30,144,255,0.95)' if is_entry_ready else 'rgba(255,193,7,0.95)')
                    texts.append(
                        f"EMA5 Rebound<br>{ts_local.strftime('%Y-%m-%d %H:%M:%S')}<br>Close={price:.2f}"
                        f"<br>Mid slope={slope_display}<br>BB pos={pct_display}<br>Entry Ready={'YES' if is_entry_ready else 'NO'}"
                    )
                fig.add_trace(
                    go.Scatter(
                        x=indices_local,
                        y=values,
                        mode='markers',
                        marker=dict(
                            symbol='star',
                            color=colors,
                            size=14,
                            line=dict(width=1, color='black'),
                        ),
                        name='EMA5 Rebound',
                        text=texts,
                        hovertemplate='%{text}<extra></extra>',
                    )
                )

        if 'daily_bb_upper' in full_df.columns and 'daily_bb_mid' in full_df.columns:
            daily_upper_series = full_df['daily_bb_upper']
            daily_mid_series = full_df['daily_bb_mid']
            daily_lower_series = full_df['daily_bb_lower'] if 'daily_bb_lower' in full_df.columns else None
        else:
            daily_upper_series = None
            daily_mid_series = None
            daily_lower_series = None
        if (
            daily_upper_series is None
            or daily_upper_series.isna().all()
            or daily_mid_series is None
            or daily_mid_series.isna().all()
        ):
            daily = full_df.resample('1D', label='left', closed='left').agg(
                close=('close', 'last'),
            )
            daily = daily.dropna(subset=['close'])
            if not daily.empty:
                d_upper, d_mid, d_lower = bollinger_bands(daily['close'], period=20, std_mult=2.0)
                daily['daily_bb_upper'] = d_upper.shift(1)
                daily['daily_bb_mid'] = d_mid.shift(1)
                daily['daily_bb_lower'] = d_lower.shift(1)
                day_index = df.index.normalize()
                daily_upper_series = daily['daily_bb_upper'].reindex(day_index, method='ffill')
                daily_mid_series = daily['daily_bb_mid'].reindex(day_index, method='ffill')
                daily_lower_series = daily['daily_bb_lower'].reindex(day_index, method='ffill')
        if daily_upper_series is not None and not daily_upper_series.empty:
            daily_upper_series = daily_upper_series.reindex(df.index, method='ffill')
        if daily_mid_series is not None and not daily_mid_series.empty:
            daily_mid_series = daily_mid_series.reindex(df.index, method='ffill')
        if daily_lower_series is not None and not daily_lower_series.empty:
            daily_lower_series = daily_lower_series.reindex(df.index, method='ffill')

        if daily_upper_series is not None and daily_mid_series is not None and daily_lower_series is not None:
            fig.add_trace(
                go.Scatter(
                    x=index_local,
                    y=daily_upper_series,
                    mode='lines',
                    name='Daily Upper',
                    line=dict(color='rgba(222,45,38,0.85)', dash='dot', width=2),
                    connectgaps=True,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=index_local,
                    y=daily_mid_series,
                    mode='lines',
                    name='Daily Mid',
                    line=dict(color='rgba(255,165,0,0.85)', dash='dot', width=2),
                    connectgaps=True,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=index_local,
                    y=daily_lower_series,
                    mode='lines',
                    name='Daily Lower',
                    line=dict(color='rgba(30,144,255,0.85)', dash='dot', width=2),
                    connectgaps=True,
                )
            )
        zone_upper_series = daily_upper_series if daily_upper_series is not None else upper_series
        zone_mid_series = daily_mid_series if daily_mid_series is not None else mid_series

        if zone_upper_series is not None and zone_mid_series is not None:
            zone_labels: List[str] = []
            for close_val, upper_val, mid_val in zip(df['close'], zone_upper_series, zone_mid_series):
                if pd.isna(upper_val) or pd.isna(mid_val):
                    zone_labels.append('neutral')
                elif close_val > upper_val:
                    zone_labels.append('S')
                elif close_val > mid_val:
                    zone_labels.append('N')
                else:
                    zone_labels.append('W')

            segments: List[tuple[str, pd.Timestamp, pd.Timestamp]] = []
            current_zone: Optional[str] = None
            segment_start: Optional[pd.Timestamp] = None
            for ts, label in zip(index_local, zone_labels):
                if label == 'neutral':
                    if current_zone is not None and segment_start is not None:
                        segments.append((current_zone, segment_start, ts))
                        current_zone = None
                        segment_start = None
                    continue
                if current_zone is None:
                    current_zone = label
                    segment_start = ts
                elif label != current_zone:
                    if segment_start is not None:
                        segments.append((current_zone, segment_start, ts))
                    current_zone = label
                    segment_start = ts
            if current_zone is not None and segment_start is not None:
                segments.append((current_zone, segment_start, index_local[-1]))

            if not segments:
                logger.info("dashboard: 존 음영 생성을 위한 일봉 밴드 데이터가 부족합니다.")

            zone_colors = {
                'S': ('rgba(46,204,113,0.7)', 'Zone S(강세)'),
                'N': ('rgba(128,128,128,0.4)', 'Zone N(보합)'),
                'W': ('rgba(192,57,43,0.7)', 'Zone W(약세)'),
            }
            legend_added: set[str] = set()
            for zone, x0, x1 in segments:
                color, label = zone_colors.get(zone, (None, None))
                if color is None or x0 is None or x1 is None or x1 <= x0:
                    continue
                fig.add_vrect(
                    x0=x0,
                    x1=x1,
                    fillcolor=color,
                    opacity=0.55,
                    layer='below',
                    line_width=0,
                )
                if zone not in legend_added and label is not None:
                    legend_added.add(zone)
                    fig.add_trace(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode='markers',
                            marker=dict(color=color.replace('0.2', '0.7').replace('0.25', '0.7'), size=10),
                            name=label,
                            hoverinfo='skip',
                            showlegend=True,
                            legendrank={'S': 10, 'N': 20, 'W': 30}.get(zone, 99),
                        )
                    )
            for zone in ("S", "N", "W"):
                color, label = zone_colors.get(zone, (None, None))
                if color is None:
                    continue
                if zone in legend_added:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode='markers',
                        marker=dict(color=color.replace('0.4', '0.7').replace('0.45', '0.7'), size=10),
                        name=label,
                        hoverinfo='skip',
                        showlegend=True,
                        legendrank={'S': 10, 'N': 20, 'W': 30}.get(zone, 99),
                    )
                )

        trades_df = pd.DataFrame(trades)
        if not trades_df.empty:
            trades_df = trades_df.tail(self.max_trades)
            cutoff_local = index_local[-1] - pd.Timedelta(hours=24)

            entry_mask = trades_df['entry_time'].notna() & trades_df['entry_price'].notna()
            if entry_mask.any():
                entry_df = trades_df[entry_mask]
                entry_times = _safe_tz_convert(entry_df['entry_time'])
                entry_exit_times = _safe_tz_convert(entry_df.get('exit_time'))
                recent_entry_mask = entry_exit_times.isna() | (entry_exit_times >= cutoff_local)
                entry_df = entry_df[recent_entry_mask]
                entry_times = entry_times[recent_entry_mask]
                fig.add_trace(
                    go.Scatter(
                        x=entry_times,
                        y=entry_df['entry_price'],
                        mode='markers',
                        marker=dict(symbol='circle', size=10, color='green', line=dict(width=1, color='white')),
                        name='Entries',
                        text=[
                            f"Lot {row.get('lot_id')} | entry {row['entry_price']:.0f} | qty {row.get('qty', 0):.4f}"
                            for _, row in entry_df.iterrows()
                        ],
                        hoverinfo='text',
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=entry_times,
                        y=entry_df['entry_price'],
                        mode='text',
                        text=[f"{row.get('lot_id')}\n{row['entry_price']:.0f}" for _, row in entry_df.iterrows()],
                        textposition='bottom center',
                        textfont=dict(size=10, color='green'),
                        name='Entry Labels',
                        hoverinfo='skip',
                        showlegend=False,
                    )
                )

            exit_mask = trades_df['exit_time'].notna() & trades_df['exit_price'].notna()
            if exit_mask.any():
                exit_df = trades_df[exit_mask]
                exit_times = _safe_tz_convert(exit_df['exit_time'])
                recent_exit_mask = exit_times >= cutoff_local
                exit_df = exit_df[recent_exit_mask]
                exit_times = exit_times[recent_exit_mask]
                fig.add_trace(
                    go.Scatter(
                        x=exit_times,
                        y=exit_df['exit_price'],
                        mode='markers',
                        marker=dict(symbol='x', size=10, color='red'),
                        name='Exits',
                        text=[
                            f"Lot {row.get('lot_id')} | {row.get('exit_reason')} | PnL {row.get('pnl', 0):.0f}"
                            for _, row in exit_df.iterrows()
                        ],
                        hoverinfo='text',
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=exit_times,
                        y=exit_df['exit_price'],
                        mode='text',
                        text=[f"{row.get('lot_id')}\n{row['exit_price']:.0f}" for _, row in exit_df.iterrows()],
                        textposition='top center',
                        textfont=dict(size=10, color='red'),
                        name='Exit Labels',
                        hoverinfo='skip',
                        showlegend=False,
                    )
                )
        lot_points_x_local: List[pd.Timestamp] = []
        lot_points_y: List[float] = []
        lot_custom: List[tuple[str, float, float]] = []

        def _to_local(ts: object) -> pd.Timestamp:
            stamp = ts if isinstance(ts, pd.Timestamp) else pd.Timestamp(ts)
            if stamp.tzinfo is None:
                stamp = stamp.tz_localize('UTC')
            return stamp.tz_convert('Asia/Seoul')

        last_index_local = index_local[-1]

        for lot in lots:
            try:
                entry_ts_local = _to_local(lot.entry_fill_time)
            except (TypeError, ValueError):
                # fall back to using the most recent candle timestamp
                entry_ts_local = last_index_local
            lot_points_x_local.append(entry_ts_local)
            lot_points_y.append(lot.entry_price)
            lot_custom.append((lot.lot_id, float(lot.qty), float(lot.entry_price)))

        if lot_points_x_local:
            fig.add_trace(
                go.Scatter(
                    x=lot_points_x_local,
                    y=lot_points_y,
                    mode='markers+text',
                    marker=dict(symbol='triangle-up', size=12, color='green'),
                    name='Open Lots',
                    text=[f"{lot_id}<br>{qty:.4f}@{price:.0f}" for lot_id, qty, price in lot_custom],
                    textposition='top center',
                    customdata=lot_custom,
                    hovertemplate="Lot %{customdata[0]}<br>Qty %{customdata[1]:.4f}<br>Entry %{customdata[2]:.2f}<extra></extra>",
                )
            )
            for x_val, y_val in zip(lot_points_x_local, lot_points_y):
                fig.add_shape(
                    type='line',
                    xref='x',
                    yref='y',
                    x0=x_val,
                    x1=last_index_local,
                    y0=y_val,
                    y1=y_val,
                    line=dict(color='green', dash='dot', width=1),
                )
        fig.update_layout(
            height=600,
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        fig.update_xaxes(range=[window_start, window_end])
        fig.update_yaxes(autorange=True)
        if 'bb_position_pct' in df:
            try:
                last_pct = float(df['bb_position_pct'].iloc[-1])
            except (TypeError, ValueError):
                last_pct = None
            if last_pct is not None and math.isfinite(last_pct):
                fig.add_annotation(
                    x=0.99,
                    y=1.06,
                    xref='paper',
                    yref='paper',
                    text=f"BB Pos: {last_pct:+.1f}%",
                    showarrow=False,
                    font=dict(color='#3b3b3b', size=12),
                    align='right',
                    bgcolor='rgba(248,248,248,0.85)',
                    bordercolor='rgba(59,59,59,0.4)',
                    borderwidth=1,
                )
        return fig

    def _analysis_table(self, analysis: Dict[str, object], tips: Optional[Dict[str, str]] = None) -> str:
        if not analysis:
            return "<p>No analysis available.</p>"
        rows = []
        label_overrides = {
            'zone': '현재 존',
            'bb_width_slope': 'BB Width Slope',
            'mid_slope': 'Mid Slope',
            'ma_slope': 'MA Slope',
            'market_strong': 'Market Strong',
            'strong_market_mid_slope_gate': 'Strong Market Mid Slope Gate',
            'ema_fast_slope': 'EMA5 Slope',
            'ema_fast_slope_cross_up': 'EMA5 Slope Cross Up',
            'ema_fast_slope_prev': 'EMA5 Slope Prev',
            'bb_position_pct': 'BB Position %',
            'ema5_rebound_threshold': 'EMA5 Rebound Threshold %',
            'common_group_entry': 'Common',
        }
        for key, value in analysis.items():
            label = label_overrides.get(key, key.replace('_', ' ').title())
            if isinstance(value, bool):
                badge_class = "good" if value else "bad"
                display = f"<span class='badge {badge_class}'>{bool_icon(value)}</span>"
            elif key == "zone":
                zone_value = str(value)
                if zone_value.startswith("S"):
                    badge_class = "good"
                elif zone_value.startswith("N"):
                    badge_class = "cond-tag"
                else:
                    badge_class = "bad"
                display = f"<span class='badge {badge_class}'>{html.escape(zone_value)}</span>"
            else:
                if isinstance(value, float):
                    display = '—' if not math.isfinite(value) else html.escape(f"{value:.6f}")
                else:
                    display = html.escape(str(value))
            tip = ""
            if tips and key in tips:
                tip = f"<div style='font-size:0.9em;color:#555;'>{html.escape(tips[key])}</div>"
            rows.append(f"<tr><th>{html.escape(label)}{tip}</th><td>{display}</td></tr>")
        return "<table>" + "".join(rows) + "</table>"

    def _resolve_zone(self, indicator: Optional[pd.Series], df: pd.DataFrame) -> str:
        if indicator is None or df.empty:
            return ""
        try:
            close = float(df['close'].iloc[-1])
            upper = float(indicator.get('bb_upper', float('nan')))
            mid = float(indicator.get('bb_mid', float('nan')))
        except (TypeError, ValueError):
            return ""
        if not math.isfinite(upper) or not math.isfinite(mid):
            return ""
        if close > upper:
            return "S (강세)"
        if close > mid:
            return "N (보합)"
        return "W (약세)"

    def _filter_analysis(self, analysis: Dict[str, object]) -> Dict[str, object]:
        allowed = {
            'zone',
            'market_strong',
            'mid_slope',
            'mid_slope_gate_ok',
            'bb_width_slope',
            'bb_position_pct',
            'ma_trending_up',
            'below_mid',
            'bullish_reversal',
            'ema_fast_slope',
            'ema_fast_slope_cross_up',
            'ema5_rebound_condition',
            'common_group_entry',
        }
        return {key: value for key, value in analysis.items() if key in allowed}

    def _strategy_summary(self, meta: Dict[str, object]) -> str:
        if not meta:
            return "<p>전략 메타 정보가 없습니다.</p>"
        rows = []
        ordered_keys = [
            ("market", "마켓"),
            ("strategy", "전략"),
            ("rsi_threshold", "RSI 기준"),
            ("volume_multiplier", "거래량 배수"),
            ("take_profit_pct", "익절 목표(%)"),
            ("stop_loss_pct", "손절 목표(%)"),
        ]
        for key, label in ordered_keys:
            if key not in meta:
                continue
            value = meta.get(key)
            if isinstance(value, float):
                display = html.escape(f"{value:.2f}")
            else:
                display = html.escape(str(value))
            rows.append(f"<tr><th>{label}</th><td>{display}</td></tr>")
        if not rows:
            return "<p>전략 메타 정보가 없습니다.</p>"
        return "<table>" + "".join(rows) + "</table>"

    def _signal_traffic_table(
        self,
        entry_flag: bool,
        exit_flag: bool,
        entry_conditions: Dict[str, Dict[str, object]],
        analysis: Dict[str, object],
    ) -> str:
        items = [
            ("진입 신호", entry_flag),
            ("청산 신호", exit_flag),
        ]
        key_map = [
            ("common_group_entry", "공통 조건"),
            ("below_mid", "중앙선 아래"),
            ("bullish_reversal", "반등 양봉"),
            ("crossed_lower_band", "하단선 회복"),
            ("ma_trending_up", "추세 상향"),
            ("market_strong", "강세장"),
            ("ema5_rebound_condition", "EMA5 반등"),
        ]
        for key, label in key_map:
            value = None
            if key in analysis:
                value = analysis.get(key)
            if value is None and key in entry_conditions:
                value = entry_conditions.get(key, {}).get("value")
            if value is None:
                continue
            items.append((label, bool(value)))
        rows = []
        for label, value in items:
            badge_class = "good" if value else "bad"
            rows.append(
                f"<tr><th>{html.escape(label)}</th>"
                f"<td><span class='badge {badge_class}'>{bool_icon(value)}</span></td></tr>"
            )
        return "<table>" + "".join(rows) + "</table>"

    def _trade_reason_summary(
        self,
        trades: List[dict],
        entry_conditions: Dict[str, Dict[str, object]],
    ) -> str:
        last_exit_reason = "없음"
        if trades:
            last = trades[-1]
            last_exit_reason = str(last.get("exit_reason") or last.get("reason") or "없음")

        entry_reason = self._summarize_conditions(entry_conditions)
        rows = [
            f"<tr><th>현재 진입 조건(ON)</th><td>{html.escape(entry_reason)}</td></tr>",
            f"<tr><th>최근 청산 사유</th><td>{html.escape(last_exit_reason)}</td></tr>",
        ]
        return "<table>" + "".join(rows) + "</table>"

    def _summarize_conditions(self, conditions: Dict[str, Dict[str, object]]) -> str:
        if not conditions:
            return "없음"
        label_overrides = {
            'mid_slope_gate_ok': 'Mid Slope Gate',
            'below_mid': 'Below Mid',
            'bullish_reversal': 'Bullish Reversal',
            'crossed_lower_band': 'Crossed Lower Band',
            'ma_trending_up': 'MA Trending Up',
            'long_exit_signal': 'Exit Signal',
            'price_above_mid': 'Price Above Mid',
            'ma_trending_down': 'MA Trending Down',
            'ema5_rebound': 'EMA5 Rebound',
            'ema5_signal': 'EMA5 Signal',
            'ema5_rebound_condition': 'EMA5 Rebound Ready',
            'ema5_break_upper': 'EMA5 Break Upper',
            'common': 'Common',
        }
        active = []
        for key, data in conditions.items():
            if key.startswith('__'):
                continue
            if not isinstance(data, dict):
                continue
            enabled = bool(data.get("enabled", True))
            value = data.get("value")
            if enabled and value is True:
                active.append(label_overrides.get(key, key.replace("_", " ").title()))
        return ", ".join(active) if active else "없음"

    def _conditions_table(
        self,
        conditions: Dict[str, Dict[str, object]],
        tips: Optional[Dict[str, str]] = None,
        *,
        title: str,
        badge_color: str = "good",
    ) -> str:
        if not conditions:
            return ""
        group_logic = conditions.get('__group_logic__')
        items = [(key, value) for key, value in conditions.items() if not key.startswith('__')]
        if not items:
            return ""
        rows: List[str] = []
        header = "<tr><th>Condition</th><th>Status</th></tr>"
        label_overrides = {
            'mid_slope_gate_ok': 'Mid Slope Gate',
            'below_mid': 'Below Mid',
            'bullish_reversal': 'Bullish Reversal',
            'crossed_lower_band': 'Crossed Lower Band',
            'ma_trending_up': 'MA Trending Up',
            'long_exit_signal': 'Exit Signal',
            'price_above_mid': 'Price Above Mid',
            'ma_trending_down': 'MA Trending Down',
            'ema5_rebound': 'EMA5 Rebound',
            'ema5_signal': 'EMA5 Signal',
            'ema5_rebound_condition': 'EMA5 Rebound Ready',
            'ema5_break_upper': 'EMA5 Break Upper',
        }

        def render_condition_row(
            key: str,
            data: Dict[str, object],
            *,
            indent: bool = False,
        ) -> str:
            enabled = bool(data.get('enabled', True))
            raw_value = data.get('value')
            label = label_overrides.get(key, key.replace('_', ' ').title())
            tip_html = ""
            if tips and key in tips:
                tip_html = f"<div style='font-size:0.9em;color:#555;'>{html.escape(tips[key])}</div>"
            if isinstance(raw_value, bool):
                value_display_raw = bool_icon(raw_value)
            elif raw_value is None:
                value_display_raw = '—'
            else:
                value_display_raw = html.escape(str(raw_value))
            enabled_class = 'on' if enabled else 'off'
            enabled_label = 'ON' if enabled else 'OFF'
            value_display = value_display_raw if enabled else f"<span class='cond-disabled'>{value_display_raw}</span>"
            indent_span = "&nbsp;&nbsp;" if indent else ""
            common_label = ""
            if bool(data.get('common')):
                common_label = " <span class='cond-tag cond-tag-common'>common</span>"
            label_html = f"{html.escape(label)}{common_label}{tip_html}"
            return (
                "<tr>"
                f"<th>{indent_span}<span class='cond-switch {enabled_class}'>{enabled_label}</span>{label_html}</th>"
                f"<td>{value_display}</td>"
                "</tr>"
            )
        for key, data in items:
            if isinstance(data, dict) and 'conditions' in data and isinstance(data['conditions'], dict):
                group_label = data.get('label', key.replace('_', ' ').title())
                logic_label = str(data.get('logic', 'AND')).upper()
                group_result = bool(data.get('result', False))
                if group_result:
                    badge_class = badge_color
                else:
                    badge_class = "bad" if badge_color == "good" else "good"
                rows.append(
                    "<tr class='cond-group'>"
                    f"<th colspan='2'>{html.escape(group_label)} "
                    f"<span class='cond-logic'>({logic_label})</span> "
                    f"<span class='badge {badge_class}'>{bool_icon(group_result)}</span>"
                    "</th>"
                    "</tr>"
                )
                for sub_key, sub_data in data.get('conditions', {}).items():
                    if isinstance(sub_data, dict):
                        rows.append(render_condition_row(sub_key, sub_data, indent=True))
                continue
            if isinstance(data, dict):
                rows.append(render_condition_row(key, data))
        table_html = "<table class='cond-table'>" + header + "".join(rows) + "</table>"
        logic_note = ""
        if group_logic:
            logic_note = f"<div class='cond-legend'>그룹 간 결합: <strong>{html.escape(str(group_logic).upper())}</strong></div>"
        return f"<h3 class='cond-title'>{html.escape(title)}</h3>{logic_note}" + table_html

    def _open_positions_table_multi(
        self,
        df: pd.DataFrame,
        lots: Iterable[Lot],
        extra_assets: List[Dict[str, object]],
    ) -> str:
        assets: List[Dict[str, object]] = [
            {"market": "BTC", "candles": df, "lots": list(lots)},
        ]
        for asset in extra_assets:
            market = str(asset.get("market", "") or "").replace("KRW-", "")
            asset_df = asset.get("candles")
            if isinstance(asset_df, pd.DataFrame):
                assets.append(
                    {
                        "market": market,
                        "candles": asset_df,
                        "lots": list(asset.get("lots") or []),
                    }
                )
        rows = []
        for asset in assets:
            market = asset["market"]
            asset_df = asset["candles"]
            for lot in asset["lots"]:
                last_close = float(asset_df['close'].iloc[-1]) if not asset_df.empty else float(lot.last_close)
                entry_price = float(lot.entry_price)
                qty = float(lot.qty)
                pnl_value = (last_close - entry_price) * qty if lot.side == 'long' else (entry_price - last_close) * qty
                pnl_pct = ((last_close - entry_price) / entry_price * 100.0) if entry_price else 0.0
                rows.append(
                    "<tr>"
                    f"<td>{html.escape(market)}</td>"
                    f"<td>{html.escape(lot.lot_id)}</td>"
                    f"<td>{qty:.6f}</td>"
                    f"<td>{entry_price:.2f}</td>"
                    f"<td>{last_close:.2f}</td>"
                    f"<td>{pnl_value:.0f}</td>"
                    f"<td>{pnl_pct:.2f}%</td>"
                    f"<td>{lot.high_price:.2f}</td>"
                    f"<td>{lot.fast_stop_price if lot.fast_stop_price else ''}</td>"
                    "</tr>"
                )
        if not rows:
            return "<p>No open positions.</p>"
        header = (
            "<tr><th>Asset</th><th>Lot ID</th><th>Qty</th><th>Entry</th><th>Last</th>"
            "<th>PnL</th><th>PnL %</th><th>Peak</th><th>Fast Stop</th></tr>"
        )
        return "<table>" + header + "".join(rows) + "</table>"

    def _signal_traffic_table_multi(
        self,
        entry_flag: bool,
        exit_flag: bool,
        entry_conditions: Dict[str, Dict[str, object]],
        analysis: Dict[str, object],
        trades: List[dict],
        extra_assets: List[Dict[str, object]],
    ) -> str:
        assets: List[Dict[str, object]] = [
            {
                "market": "BTC",
                "entry_flag": entry_flag,
                "exit_flag": exit_flag,
                "entry_conditions": entry_conditions,
                "analysis": analysis,
                "candles": None,
                "trades": trades,
            }
        ]
        for asset in extra_assets:
            signal = asset.get("signal") or {}
            assets.append(
                {
                    "market": str(asset.get("market", "") or "").replace("KRW-", ""),
                    "entry_flag": bool(signal.get("long_entry", False)),
                    "exit_flag": bool(signal.get("long_exit", False)),
                    "entry_conditions": signal.get("entry_conditions") or {},
                    "analysis": signal.get("analysis") or {},
                    "candles": asset.get("candles"),
                    "indicator": signal.get("indicator"),
                    "trades": asset.get("trades") or [],
                }
            )

        header = "<tr><th>항목</th>" + "".join(
            f"<th>{html.escape(asset['market'])}</th>" for asset in assets
        ) + "</tr>"

        def _zone_label(asset: Dict[str, object]) -> str:
            indicator = asset.get("indicator")
            candles = asset.get("candles")
            if isinstance(candles, pd.DataFrame) and not candles.empty:
                return self._resolve_zone(indicator, candles)
            analysis = asset.get("analysis") or {}
            return str(analysis.get("zone") or "-")

        zone_row = "<tr><th>현재 존</th>" + "".join(
            f"<td>{html.escape(_zone_label(asset) or '-')}</td>" for asset in assets
        ) + "</tr>"
        def _active_conditions(conds: Dict[str, Dict[str, object]]) -> str:
            if not conds:
                return "-"
            active = []
            for key, payload in conds.items():
                if key.startswith("__"):
                    continue
                if isinstance(payload, dict):
                    enabled = payload.get("enabled")
                    value = payload.get("value")
                    if enabled is True or value is True:
                        active.append(key)
                elif payload is True:
                    active.append(key)
            return ", ".join(active) if active else "-"

        def _last_exit_reason(trades_list: List[dict]) -> str:
            if not trades_list:
                return "-"
            df_trades = pd.DataFrame(trades_list)
            if df_trades.empty or "exit_time" not in df_trades:
                return "-"
            df_trades = df_trades.dropna(subset=["exit_time"]).sort_values("exit_time")
            if df_trades.empty:
                return "-"
            return str(df_trades.iloc[-1].get("exit_reason") or "-")

        entry_cond_row = "<tr><th>현재진입조건(ON)</th>" + "".join(
            f"<td>{html.escape(_active_conditions(asset.get('entry_conditions') or {}))}</td>" for asset in assets
        ) + "</tr>"
        exit_reason_row = "<tr><th>최근 청산 사유</th>" + "".join(
            f"<td>{html.escape(_last_exit_reason(asset.get('trades') or []))}</td>" for asset in assets
        ) + "</tr>"
        entry_row = "<tr><th>진입 신호</th>" + "".join(
            f"<td>{bool_icon(bool(asset.get('entry_flag')))}</td>" for asset in assets
        ) + "</tr>"
        exit_row = "<tr><th>청산 신호</th>" + "".join(
            f"<td>{bool_icon(bool(asset.get('exit_flag')))}</td>" for asset in assets
        ) + "</tr>"
        return (
            "<table class='asset-table'>"
            + header
            + zone_row
            + entry_cond_row
            + exit_reason_row
            + entry_row
            + exit_row
            + "</table>"
        )

    def _trades_table(self, trades: List[dict]) -> str:
        if not trades:
            return "<p>No trades completed yet.</p>"
        trades_df = pd.DataFrame(trades).tail(self.max_trades)
        trades_df = trades_df.sort_values('exit_time')
        rows = []
        escape = html.escape
        for _, row in trades_df.iterrows():
            entry_time = escape(str(row.get('entry_time', '')))
            exit_time = escape(str(row.get('exit_time', '')))
            exit_reason = escape(str(row.get('exit_reason', '')))
            qty = row.get('qty')
            entry_price = row.get('entry_price')
            exit_price = row.get('exit_price')
            pnl = row.get('pnl')
            qty_str = f"{qty:.6f}" if pd.notna(qty) else "-"
            entry_price_str = f"{entry_price:.2f}" if pd.notna(entry_price) else "-"
            exit_price_str = f"{exit_price:.2f}" if pd.notna(exit_price) else "-"
            pnl_str = f"{pnl:.2f}" if pd.notna(pnl) else "-"
            rows.append(
                "<tr>"
                f"<td>{escape(str(row.get('trade_id')))}</td>"
                f"<td>{escape(str(row.get('lot_id')))}</td>"
                f"<td>{entry_time}</td>"
                f"<td>{exit_time}</td>"
                f"<td>{exit_reason}</td>"
                f"<td>{qty_str}</td>"
                f"<td>{entry_price_str}</td>"
                f"<td>{exit_price_str}</td>"
                f"<td>{pnl_str}</td>"
                "</tr>"
            )
        header = "<tr><th>Trade</th><th>Lot</th><th>Entry Time</th><th>Exit Time</th><th>Reason</th><th>Qty</th><th>Entry</th><th>Exit</th><th>PNL</th></tr>"
        return "<table>" + header + "".join(rows) + "</table>"

    def _equity_summary(
        self,
        df: pd.DataFrame,
        lots: Iterable[Lot],
        cash: float,
        portfolio: Optional[Dict[str, object]] = None,
    ) -> str:
        close = float(df['close'].iloc[-1]) if not df.empty else 0.0
        entry_value = sum(
            lot.qty * lot.entry_price if lot.side == 'long' else -lot.qty * lot.entry_price for lot in lots
        )
        position_value = sum(lot.qty * close if lot.side == 'long' else -lot.qty * close for lot in lots)
        open_pnl = position_value - entry_value
        open_pnl_pct = (open_pnl / entry_value * 100.0) if entry_value else 0.0
        total_equity_est = cash + position_value
        strategy_rows = [
            f"<tr><th>Cash (tracker)</th><td>{cash:,.0f}</td></tr>",
            f"<tr><th>Position Value (est)</th><td>{position_value:,.0f}</td></tr>",
            f"<tr><th>Open PnL (est)</th><td>{open_pnl:,.0f}</td></tr>",
            f"<tr><th>Open PnL %</th><td>{open_pnl_pct:.2f}%</td></tr>",
            f"<tr><th>Total Equity (est)</th><td>{total_equity_est:,.0f}</td></tr>",
        ]
        strategy_table = "<table>" + "".join(strategy_rows) + "</table>"

        if not portfolio:
            return strategy_table

        try:
            portfolio_cash = float(portfolio.get('cash', cash) or 0.0)
        except (TypeError, ValueError):
            portfolio_cash = cash
        try:
            total_equity_actual = float(portfolio.get('total_equity', portfolio_cash) or portfolio_cash)
        except (TypeError, ValueError):
            total_equity_actual = portfolio_cash
        quote = str(portfolio.get('quote_currency') or 'KRW')
        quote_label = html.escape(quote)
        actual_rows = [
            f"<tr><th>{quote_label} Balance</th><td>{portfolio_cash:,.0f}</td></tr>",
            f"<tr><th>Total Equity ({quote_label})</th><td>{total_equity_actual:,.0f}</td></tr>",
        ]
        actual_table = "<table>" + "".join(actual_rows) + "</table>"

        holdings = portfolio.get('holdings') if isinstance(portfolio, dict) else None
        holdings_table = ""
        if isinstance(holdings, list) and holdings:
            holding_rows = []
            for item in holdings:
                currency = html.escape(str(item.get('currency', '')))
                units = item.get('units', 0)
                last_price = item.get('last_price', 0)
                value = item.get('value', 0)
                try:
                    units_val = float(units)
                except (TypeError, ValueError):
                    units_val = 0.0
                try:
                    last_price_val = float(last_price)
                except (TypeError, ValueError):
                    last_price_val = 0.0
                try:
                    value_val = float(value)
                except (TypeError, ValueError):
                    value_val = 0.0
                holding_rows.append(
                    "<tr>"
                    f"<td>{currency}</td>"
                    f"<td>{units_val:.6f}</td>"
                    f"<td>{last_price_val:,.0f}</td>"
                    f"<td>{value_val:,.0f}</td>"
                    "</tr>"
                )
            holdings_table = (
                "<table><tr><th>Asset</th><th>Units</th><th>Price</th><th>Value</th></tr>"
                + "".join(holding_rows)
                + "</table>"
            )

        sections = [f"<h3>Upbit Account</h3>{actual_table}"]
        if holdings_table:
            sections.append(holdings_table)
        sections.append(f"<h3>Strategy Estimate</h3>{strategy_table}")
        return "".join(sections)

    def _equity_summary_multi(
        self,
        df: pd.DataFrame,
        lots: Iterable[Lot],
        cash: float,
        extra_assets: List[Dict[str, object]],
    ) -> str:
        assets: List[Dict[str, object]] = [
            {
                "market": "BTC",
                "candles": df,
                "lots": list(lots),
                "cash": cash,
            }
        ]
        for asset in extra_assets:
            market = str(asset.get("market", "") or "").replace("KRW-", "")
            asset_df = asset.get("candles")
            if isinstance(asset_df, pd.DataFrame) and not asset_df.empty:
                assets.append(
                    {
                        "market": market,
                        "candles": asset_df,
                        "lots": list(asset.get("lots") or []),
                        "cash": float(asset.get("cash") or 0.0),
                    }
                )

        def _position_value(asset_df: pd.DataFrame, lots_list: List[Lot]) -> float:
            if asset_df.empty or not lots_list:
                return 0.0
            last_close = float(asset_df['close'].iloc[-1])
            return sum(lot.qty * last_close for lot in lots_list if lot.side == 'long')

        def _open_pnl_pct(asset_df: pd.DataFrame, lots_list: List[Lot]) -> str:
            if asset_df.empty or not lots_list:
                return "-"
            last_close = float(asset_df['close'].iloc[-1])
            entry_value = sum(lot.qty * lot.entry_price for lot in lots_list if lot.side == 'long')
            position_value = sum(lot.qty * last_close for lot in lots_list if lot.side == 'long')
            if entry_value <= 0:
                return "-"
            pnl_pct = (position_value - entry_value) / entry_value * 100.0
            return f"{pnl_pct:.2f}%"

        header = "<tr><th>항목</th>" + "".join(
            f"<th>{html.escape(asset['market'])}</th>" for asset in assets
        ) + "</tr>"
        pos_row = "<tr><th>Position Value (est)</th>" + "".join(
            f"<td>{_position_value(asset['candles'], asset['lots']):,.0f}</td>" for asset in assets
        ) + "</tr>"
        pnl_row = "<tr><th>Open PnL %</th>" + "".join(
            f"<td>{_open_pnl_pct(asset['candles'], asset['lots'])}</td>" for asset in assets
        ) + "</tr>"
        common_cash = float(assets[0].get("cash") or 0.0)
        total_position_value = sum(
            _position_value(asset['candles'], asset['lots']) for asset in assets
        )
        total_equity = common_cash + total_position_value
        colspan = len(assets) + 1
        cash_row = f"<tr><th colspan='{colspan}'>Cash (tracker): {common_cash:,.0f}</th></tr>"
        equity_row = f"<tr><th colspan='{colspan}'>Total Equity (est): {total_equity:,.0f}</th></tr>"
        return "<table class='asset-table'>" + header + pos_row + pnl_row + cash_row + equity_row + "</table>"

    def _strategy_summary_multi(
        self,
        strategy_meta: Dict[str, object],
        extra_assets: List[Dict[str, object]],
    ) -> str:
        assets: List[Dict[str, object]] = [
            {
                "market": "BTC",
                "meta": strategy_meta or {},
            }
        ]
        for asset in extra_assets:
            market = str(asset.get("market", "") or "").replace("KRW-", "")
            assets.append(
                {
                    "market": market,
                    "meta": asset.get("strategy_meta") or {},
                }
            )

        def _meta_value(meta: Dict[str, object], key: str, fallback: str = "-") -> str:
            value = meta.get(key)
            if value is None:
                return fallback
            try:
                if key in (
                    "golden_entry_pct",
                    "zone_n_profit_target",
                    "zone_w_stop_loss",
                ):
                    num = float(value)
                    if key.endswith("stop_loss"):
                        return f"-{abs(num):.2f}%"
                    return f"{num:.2f}%"
                if key in ("bb_std",):
                    return f"{float(value):.2f}"
                if key in ("bb_period", "rsi_threshold", "volume_multiplier"):
                    return str(value)
            except (TypeError, ValueError):
                return fallback
            return str(value)

        header = "<tr><th>항목</th>" + "".join(
            f"<th>{html.escape(asset['market'])}</th>" for asset in assets
        ) + "</tr>"
        rsi_row = "<tr><th>RSI(상대강도지수)</th>" + "".join(
            f"<td>{html.escape(_meta_value(asset['meta'], 'rsi_threshold'))}</td>" for asset in assets
        ) + "</tr>"
        vol_row = "<tr><th>Vol. multiplier(거래량 배수)</th>" + "".join(
            f"<td>{html.escape(_meta_value(asset['meta'], 'volume_multiplier'))}</td>" for asset in assets
        ) + "</tr>"
        entry_pct_row = "<tr><th>Entry Size(진입 비중)</th>" + "".join(
            f"<td>{html.escape(_meta_value(asset['meta'], 'golden_entry_pct'))}</td>" for asset in assets
        ) + "</tr>"
        max_layers_row = "<tr><th>Max Layers(최대 레이어)</th>" + "".join(
            f"<td>{html.escape(_meta_value(asset['meta'], 'golden_max_positions'))}</td>" for asset in assets
        ) + "</tr>"
        zone_n_tp_row = "<tr><th>Zone N TP(익절)</th>" + "".join(
            f"<td>{html.escape(_meta_value(asset['meta'], 'zone_n_profit_target'))}</td>" for asset in assets
        ) + "</tr>"
        zone_w_sl_row = "<tr><th>Zone W SL(손절)</th>" + "".join(
            f"<td>{html.escape(_meta_value(asset['meta'], 'zone_w_stop_loss'))}</td>" for asset in assets
        ) + "</tr>"
        bb_row = "<tr><th>BB(기간/표준편차)</th>" + "".join(
            f"<td>{html.escape(_meta_value(asset['meta'], 'bb_period'))} / {html.escape(_meta_value(asset['meta'], 'bb_std'))}</td>" for asset in assets
        ) + "</tr>"
        return (
            "<table class='asset-table'>"
            + header
            + rsi_row
            + vol_row
            + zone_n_tp_row
            + zone_w_sl_row
            + entry_pct_row
            + max_layers_row
            + bb_row
            + "</table>"
        )

    def _zone_rules_table_multi(
        self,
        strategy_meta: Dict[str, object],
        extra_assets: List[Dict[str, object]],
        snapshot_examples: Optional[Dict[str, str]] = None,
    ) -> str:
        assets: List[Dict[str, object]] = [
            {
                "market": "BTC",
                "meta": strategy_meta or {},
            }
        ]
        for asset in extra_assets:
            market = str(asset.get("market", "") or "").replace("KRW-", "")
            assets.append(
                {
                    "market": market,
                    "meta": asset.get("strategy_meta") or {},
                }
            )

        def _meta_float(meta: Dict[str, object], key: str, fallback: float) -> float:
            value = meta.get(key)
            try:
                return float(value)
            except (TypeError, ValueError):
                return fallback

        def _golden_entry_text(meta: Dict[str, object]) -> str:
            rsi = _meta_float(meta, "rsi_threshold", 26.0)
            vol = _meta_float(meta, "volume_multiplier", 3.0)
            bb_period = int(_meta_float(meta, "bb_period", 20))
            bb_std = _meta_float(meta, "bb_std", 2.0)
            return (
                f"GOLDEN: 1분봉 종가 ≤ 1분봉 BB하단({bb_period},{bb_std}), "
                f"RSI(14) < {rsi:.0f}, 1분봉 거래량 > SMA20(최근 20개 1분봉 거래량)×{vol:.1f} Vol multiplier, "
                "동일 캔들 중복 진입 방지"
            )

        def _zone_n_tp(meta: Dict[str, object]) -> str:
            tp = _meta_float(meta, "zone_n_profit_target", _meta_float(meta, "take_profit_pct", 1.5))
            return f"{tp:.2f}%"

        def _zone_w_sl(meta: Dict[str, object]) -> str:
            sl = _meta_float(meta, "zone_w_stop_loss", _meta_float(meta, "stop_loss_pct", 0.8))
            return f"-{abs(sl):.2f}%"

        snapshot_examples = snapshot_examples or {}

        def _snapshot_cell(kind: str, label: str) -> str:
            src = snapshot_examples.get(kind)
            if not src:
                return "<div class='snapshot-missing'>-</div>"
            escaped = html.escape(src)
            return (
                "<div class='snapshot-wrap'>"
                f"<img src='{escaped}' alt='{html.escape(label)}'/>"
                f"<span class='snapshot-icon'>{html.escape(label)}</span>"
                "</div>"
            )

        header = "<tr><th>ZONE</th><th>구분</th><th>예시</th>" + "".join(
            f"<th>{html.escape(asset['market'])}</th>" for asset in assets
        ) + "</tr>"
        zone_s_entry = "<tr><th>ZONE S</th><th>진입</th><th class='snapshot-cell'>" + _snapshot_cell("entry", "ENTRY") + "</th>" + "".join(
            f"<td>{html.escape(_golden_entry_text(asset['meta']))}</td>" for asset in assets
        ) + "</tr>"
        zone_s_exit = "<tr><th>ZONE S</th><th>청산</th><th class='snapshot-cell'>" + _snapshot_cell("exit", "EXIT") + "</th>" + "".join(
            "<td>고점 대비 -1% 트레일링(수익≥3%), 일봉 SMA5 이탈, -5% 글로벌 손절</td>"
            for _ in assets
        ) + "</tr>"
        zone_n_entry = "<tr><th>ZONE N</th><th>진입</th><th class='snapshot-cell'>" + _snapshot_cell("entry", "ENTRY") + "</th>" + "".join(
            f"<td>{html.escape(_golden_entry_text(asset['meta']))}</td>" for asset in assets
        ) + "</tr>"
        zone_n_exit = "<tr><th>ZONE N</th><th>청산</th><th class='snapshot-cell'>" + _snapshot_cell("exit", "EXIT") + "</th>" + "".join(
            f"<td>익절 {_zone_n_tp(asset['meta'])}</td>" for asset in assets
        ) + "</tr>"
        zone_w_entry = "<tr><th>ZONE W</th><th>진입</th><th class='snapshot-cell'>" + _snapshot_cell("zone", "NO ENTRY") + "</th>" + "".join(
            "<td>진입 금지</td>" for _ in assets
        ) + "</tr>"
        zone_w_exit = "<tr><th>ZONE W</th><th>청산</th><th class='snapshot-cell'>" + _snapshot_cell("exit", "EXIT") + "</th>" + "".join(
            f"<td>손절 {_zone_w_sl(asset['meta'])} / 익절 {_zone_n_tp(asset['meta'])}</td>" for asset in assets
        ) + "</tr>"

        return (
            "<table class='asset-table'>"
            + header
            + zone_s_entry
            + zone_s_exit
            + zone_n_entry
            + zone_n_exit
            + zone_w_entry
            + zone_w_exit
            + "</table>"
        )

    def _asset_summary_table(
        self,
        df: pd.DataFrame,
        extra_assets: List[Dict[str, object]],
        btc_lots: Iterable[Lot],
        btc_trades: List[dict],
        btc_signal: Dict[str, object],
        cash: float,
    ) -> str:
        assets: List[Dict[str, object]] = [
            {
                "market": "BTC",
                "candles": df,
                "lots": list(btc_lots),
                "trades": btc_trades,
                "signal": btc_signal,
            }
        ]
        for asset in extra_assets:
            market = str(asset.get("market", "") or "").replace("KRW-", "")
            asset_df = asset.get("candles")
            if isinstance(asset_df, pd.DataFrame) and not asset_df.empty:
                assets.append(
                    {
                        "market": market,
                        "candles": asset_df,
                        "lots": list(asset.get("lots") or []),
                        "trades": list(asset.get("trades") or []),
                        "signal": asset.get("signal") or {},
                    }
                )

        bb_period = self.strategy_meta.get("bb_period")
        bb_std = self.strategy_meta.get("bb_std")

        def _last_zone(asset_df: pd.DataFrame) -> str:
            close_val = float(asset_df['close'].iloc[-1])
            upper_val = None
            mid_val = None
            if {'daily_bb_upper', 'daily_bb_mid'}.issubset(asset_df.columns):
                upper_val = float(asset_df['daily_bb_upper'].iloc[-1])
                mid_val = float(asset_df['daily_bb_mid'].iloc[-1])
            elif isinstance(bb_period, (int, float)) and isinstance(bb_std, (int, float)):
                daily = asset_df['close'].resample('1D', label='left', closed='left').last().dropna()
                if not daily.empty:
                    upper, mid, _ = bollinger_bands(
                        daily,
                        period=int(bb_period),
                        std_mult=float(bb_std),
                    )
                    upper_val = float(upper.shift(1).iloc[-1])
                    mid_val = float(mid.shift(1).iloc[-1])
            if upper_val is None or mid_val is None:
                return "-"
            if close_val > upper_val:
                return "S(강세)"
            if close_val > mid_val:
                return "N(보합)"
            return "W(약세)"

        def _open_pnl_pct(asset_df: pd.DataFrame, lots: List[Lot]) -> str:
            if not lots:
                return "-"
            last_close = float(asset_df['close'].iloc[-1])
            entry_value = sum(lot.qty * lot.entry_price for lot in lots if lot.side == 'long')
            position_value = sum(lot.qty * last_close for lot in lots if lot.side == 'long')
            if entry_value <= 0:
                return "-"
            pnl_pct = (position_value - entry_value) / entry_value * 100.0
            return f"{pnl_pct:.2f}%"

        def _position_value(asset_df: pd.DataFrame, lots: List[Lot]) -> str:
            if not lots:
                return "-"
            last_close = float(asset_df['close'].iloc[-1])
            value = sum(lot.qty * last_close for lot in lots if lot.side == 'long')
            return f"{value:,.0f}"

        def _last_entry_time(trades: List[dict]) -> str:
            if not trades:
                return "-"
            df_trades = pd.DataFrame(trades)
            if df_trades.empty or "entry_time" not in df_trades:
                return "-"
            df_trades = df_trades.dropna(subset=["entry_time"]).sort_values("entry_time")
            if df_trades.empty:
                return "-"
            ts = pd.to_datetime(df_trades.iloc[-1]["entry_time"], utc=True, errors="coerce")
            if pd.isna(ts):
                return "-"
            return ts.tz_convert('Asia/Seoul').strftime('%Y-%m-%d %H:%M:%S')

        def _last_exit_time(trades: List[dict]) -> str:
            if not trades:
                return "-"
            df_trades = pd.DataFrame(trades)
            if df_trades.empty or "exit_time" not in df_trades:
                return "-"
            df_trades = df_trades.dropna(subset=["exit_time"]).sort_values("exit_time")
            if df_trades.empty:
                return "-"
            ts = pd.to_datetime(df_trades.iloc[-1]["exit_time"], utc=True, errors="coerce")
            if pd.isna(ts):
                return "-"
            return ts.tz_convert('Asia/Seoul').strftime('%Y-%m-%d %H:%M:%S')

        def _signal_flag(asset: Dict[str, object], key: str) -> str:
            signal = asset.get("signal") or {}
            value = bool(signal.get(key, False))
            if value:
                return "<span class='badge good'>●</span>"
            return "<span class='badge bad'>✖</span>"

        header = "<tr><th>항목</th>" + "".join(
            f"<th>{html.escape(asset['market'])}</th>" for asset in assets
        ) + "</tr>"
        price_row = "<tr><th>현재가</th>" + "".join(
            f"<td>{float(asset['candles']['close'].iloc[-1]):,.0f}</td>" for asset in assets
        ) + "</tr>"
        position_row = "<tr><th>포지션 벨류</th>" + "".join(
            f"<td>{_position_value(asset['candles'], asset['lots'])}</td>" for asset in assets
        ) + "</tr>"
        pnl_row = "<tr><th>오픈 PnL</th>" + "".join(
            f"<td>{_open_pnl_pct(asset['candles'], asset['lots'])}</td>" for asset in assets
        ) + "</tr>"
        cash_row = f"<tr><th>현금</th><td colspan='{len(assets)}'>{cash:,.0f}</td></tr>"
        zone_row = "<tr><th>현재 존</th>" + "".join(
            f"<td>{html.escape(_last_zone(asset['candles']))}</td>" for asset in assets
        ) + "</tr>"
        entry_signal_row = "<tr><th>진입신호</th>" + "".join(
            f"<td>{_signal_flag(asset, 'long_entry')}</td>" for asset in assets
        ) + "</tr>"
        exit_signal_row = "<tr><th>청산신호</th>" + "".join(
            f"<td>{_signal_flag(asset, 'long_exit')}</td>" for asset in assets
        ) + "</tr>"
        entry_row = "<tr><th>최근 진입 시각</th>" + "".join(
            f"<td>{html.escape(_last_entry_time(asset['trades']))}</td>" for asset in assets
        ) + "</tr>"
        exit_row = "<tr><th>최근 청산 시각</th>" + "".join(
            f"<td>{html.escape(_last_exit_time(asset['trades']))}</td>" for asset in assets
        ) + "</tr>"
        return (
            "<table class='asset-table'>"
            + header
            + price_row
            + position_row
            + pnl_row
            + cash_row
            + zone_row
            + entry_signal_row
            + exit_signal_row
            + entry_row
            + exit_row
            + "</table>"
        )
