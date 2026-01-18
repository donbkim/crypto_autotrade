# Bollinger Bands Backtest Starter (Python, CSV Outputs)

> 연구/백테스트/그래프는 **파이썬**, 체결/운영은 **기존 Node.js** 유지 가정. 결과는 **CSV 파일**로 저장.

---

## 프로젝트 구조

```
bb-backtest/
├─ README.md (이 문서)
├─ requirements.txt
├─ .gitignore
├─ config.example.yaml
├─ cache/                      # 다운로드한 OHLCV 캐시 (CSV)
├─ src/
│  ├─ run_backtest.py          # CLI 엔트리
│  ├─ build_cache.py           # 🔹 거래소에서 OHLCV 수집해 캐시 구축 (요청 추가)
│  ├─ data_loader.py           # 캐시 CSV 로더 (OHLCV)
│  ├─ indicators.py            # Bollinger Bands, MA 등
│  ├─ strategies/
│  │   └─ bbands.py            # Bollinger 기반 룰 프리셋(MeanReversion, Breakout)
│  ├─ backtester.py            # 이벤트 기반 단순 체결 시뮬레이터
│  ├─ metrics.py               # 성능 지표 계산
│  └─ plotter.py               # 밴드/MA 차트 저장 (PNG)
└─ outputs/                    # 실행 시 자동 생성 (결과 CSV/PNG)
```

---

## 설치

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

### requirements.txt

```txt
pandas>=2.2.0
numpy>=1.26.0
matplotlib>=3.7.0
mplfinance>=0.12.10b0   # 캔들 차트 (없어도 동작, 있으면 캔들)
PyYAML>=6.0.1
ccxt>=4.3.0             # 🔹 OHLCV 다운로드용
```

### .gitignore

```gitignore
.venv/
__pycache__/
outputs/
*.pyc
*.pyo
.DS_Store
```

### config.example.yaml

```yaml
run:
  data_path: "./cache/KRW-BTC_1h.csv"   # 기존 캐시 CSV 경로 (열: timestamp,open,high,low,close,volume)
  symbol: "KRW-BTC"
  timeframe: "1h"                       # 1m/5m/15m/1h/4h/1d 등 라벨용
  strategy: "mean_reversion"            # mean_reversion | breakout
  allow_short: false                     # true면 숏도 허용
  initial_cash: 10000                    # USD 등 기준
  risk_per_trade: 1.0                    # % of equity per 트레이드
  fee_bps: 10                            # 왕복 아님, 체결마다 부과(bps)
  slippage_bps: 5                        # 체결 슬리피지(bps)
  bb_period: 20
  bb_std: 2.0
  ma_period: 50                          # 중앙선 외에 별도 MA
  exit_at_mid: true                      # mean_reversion용: 중단선에서 익절
  take_profit_rr: 2.0                    # R-multiple TP (옵션)
  stop_at_band_break: true               # 밴드 붕괴 시 손절(옵션)
  plot: true                             # PNG 차트 저장
  out_dir: "./outputs"
```

---

## CSV 캐시 포맷 예시

- **필수 열**: `timestamp, open, high, low, close, volume`
- `timestamp`는 UNIX ms, UNIX s, 또는 ISO8601(예: `2024-01-01T00:00:00Z`) 모두 인식
- `timestamp`는 대한민국 표준시 기준

```csv
timestamp,open,high,low,close,volume
2024-01-01T00:00:00Z,42750,43000,42500,42810,123.45
2024-01-01T01:00:00Z,42810,42900,42100,42520,98.12
...
```

---

## 사용법

```bash
# 1) 설정파일로 실행
python -m src.run_backtest --config ./config.example.yaml

# 2) CLI 직접 파라미터로 실행
python -m src.run_backtest \
  --data ./cache/KRW-BTC_1h.csv --symbol KRW-BTC --timeframe 1h \
  --strategy mean_reversion --bb_period 20 --bb_std 2 --ma_period 50 \
  --fee_bps 10 --slippage_bps 5 --risk_per_trade 1.0 --initial_cash 10000 \
  --allow_short false --plot true --out_dir ./outputs
```

- 실행 결과(예): `outputs/KRW-BTC_1h_mean_reversion_2025-10-11_123045/`
  - `summary.csv` : 핵심 지표 한 줄
  - `trades.csv`  : 트레이드별 기록(입/출가격, PnL 등)
  - `equity_curve.csv` : 시뮬레이션 포트폴리오 가치 시계열
  - `chart.png`   : 볼린저 상/중/하단 + MA + 포지션 마커

---

## 코드

### src/build\_cache.py

```python
from __future__ import annotations
import argparse
import time
from pathlib import Path
from typing import Optional, List, Tuple
import pandas as pd

try:
    import ccxt  # type: ignore
except Exception as e:
    raise SystemExit("ccxt가 필요합니다. requirements.txt 설치를 확인하세요.")


TF_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}


def ts_to_ms(ts: pd.Timestamp) -> int:
    return int(ts.tz_convert("UTC").timestamp() * 1000)


def parse_iso(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def snap_to_tf(ms: int, tf_ms: int) -> int:
    return (ms // tf_ms) * tf_ms


def create_exchange(name: str):
    name = name.lower()
    if not hasattr(ccxt, name):
        raise SystemExit(f"지원하지 않는 거래소: {name}")
    cls = getattr(ccxt, name)
    ex = cls({"enableRateLimit": True})
    ex.load_markets()
    return ex


def fetch_ohlcv_range(ex, symbol: str, timeframe: str, since_ms: int, until_ms: int, limit: int = 1000) -> List[List]:
    tf_ms = TF_MS.get(timeframe)
    if tf_ms is None:
        raise SystemExit(f"지원하지 않는 timeframe: {timeframe}")

    since_ms = snap_to_tf(since_ms, tf_ms)
    data: List[List] = []
    max_retries = 5

    while since_ms < until_ms:
        for attempt in range(max_retries):
            try:
                batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
                break
            except Exception as e:
                wait = min(2 ** attempt, 10)
                time.sleep(wait)
        else:
            raise SystemExit("연속 오류로 중단")

        if not batch:
            break

        data.extend(batch)
        last_ts = batch[-1][0]
        next_since = last_ts + tf_ms
        if next_since <= since_ms:  # 안전장치
            next_since = since_ms + tf_ms
        since_ms = next_since
        # 속도 제한
        time.sleep(ex.rateLimit / 1000 if getattr(ex, 'rateLimit', 0) else 0.2)
        if since_ms >= until_ms:
            break
    return data


def ohlcv_to_df(rows: List[List]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["timestamp","open","high","low","close","volume"]).set_index("timestamp")
    df = pd.DataFrame(rows, columns=["timestamp","open","high","low","close","volume"])  # ccxt 표준
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()
    return df


def save_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


def build_single(ex_name: str, symbol: str, timeframe: str, start_iso: str, end_iso: Optional[str], out_path: Path):
    ex = create_exchange(ex_name)
    start = parse_iso(start_iso)
    if end_iso:
        end = parse_iso(end_iso)
    else:
        end = pd.Timestamp.utcnow().tz_localize("UTC")

    data = fetch_ohlcv_range(ex, symbol, timeframe, ts_to_ms(start), ts_to_ms(end))
    df = ohlcv_to_df(data)
    save_csv(df, out_path)
    print(f"Saved {len(df)} rows -> {out_path}")


def build_preset_three(ex_name: str, symbol: str, timeframe: str, out_dir: Path):
    # 2024 하반기: 2024-07-01 ~ 2024-12-31 23:59:59 (until = 2025-01-01)
    # 2025 상반기: 2025-01-01 ~ 2025-06-30 23:59:59 (until = 2025-07-01)
    # 2025 하반기~현재: 2025-07-01 ~ now
    ranges: List[Tuple[str, Optional[str], str]] = [
        ("2024-07-01T00:00:00Z", "2025-01-01T00:00:00Z", "2024H2"),
        ("2025-01-01T00:00:00Z", "2025-07-01T00:00:00Z", "2025H1"),
        ("2025-07-01T00:00:00Z", None, "2025H2_now"),
    ]
    for start_iso, end_iso, tag in ranges:
        fname = f"{symbol.replace('/', '')}_{timeframe}_{tag}.csv"
        build_single(ex_name, symbol, timeframe, start_iso, end_iso, out_dir / fname)

    # 옵션: 병합본 저장
    try:
        parts = []
        for _, _, tag in ranges:
            p = out_dir / f"{symbol.replace('/', '')}_{timeframe}_{tag}.csv"
            if p.exists():
                parts.append(pd.read_csv(p, parse_dates=["timestamp"]))
        if parts:
            df_all = pd.concat(parts, ignore_index=True)
            df_all["timestamp"] = pd.to_datetime(df_all["timestamp"], utc=True)
            df_all = df_all.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
            df_all.to_csv(out_dir / f"{symbol.replace('/', '')}_{timeframe}.csv", index=False)
            print("Merged ->", out_dir / f"{symbol.replace('/', '')}_{timeframe}.csv")
    except Exception as e:
        print("merge skipped:", e)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exchange', default='binance', help='예: binance, bybit, upbit 등 ccxt 지원 거래소')
    ap.add_argument('--symbol', default='BTC/USDT')
    ap.add_argument('--timeframe', default='1h', choices=list(TF_MS.keys()))
    ap.add_argument('--out_dir', default='./cache')
    # 개별 범위 다운로드
    ap.add_argument('--start', dest='start_iso', default=None, help='예: 2024-07-01T00:00:00Z')
    ap.add_argument('--end', dest='end_iso', default=None, help='없으면 now')
    ap.add_argument('--out', dest='out_path', default=None, help='단일 범위 저장 경로')
    # 프리셋(요청 사양)
    ap.add_argument('--preset_three', action='store_true', help='2024H2, 2025H1, 2025H2~now 자동 구축')
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)

    if args.preset_three:
        build_preset_three(args.exchange, args.symbol, args.timeframe, out_dir)
        return

    if not args.start_iso:
        raise SystemExit('--start is required without --preset_three')

    out_path = Path(args.out_path) if args.out_path else out_dir / f"{args.symbol.replace('/', '')}_{args.timeframe}_{args.start_iso[:10]}_{(args.end_iso or 'now')[:10]}.csv"
    build_single(args.exchange, args.symbol, args.timeframe, args.start_iso, args.end_iso, out_path)


if __name__ == '__main__':
    main()
```

---

### src/data\_loader.py

```python
from __future__ import annotations
import pandas as pd
from pathlib import Path
from typing import Union


def _parse_timestamp(ts: Union[int, float, str, pd.Timestamp]):
    """Flexible timestamp parser.
    Accepts unix ms/s or ISO8601.
    Returns pandas.Timestamp (UTC).
    """
    if isinstance(ts, pd.Timestamp):
        return ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
    s = str(ts)
    if s.isdigit():
        # unix seconds or ms
        iv = int(s)
        if iv > 10_000_000_000:  # ms
            return pd.to_datetime(iv, unit="ms", utc=True)
        return pd.to_datetime(iv, unit="s", utc=True)
    # try ISO8601
    return pd.to_datetime(s, utc=True)


def load_ohlcv_csv(path: Union[str, Path]) -> pd.DataFrame:
    """Load OHLCV CSV with columns: timestamp, open, high, low, close, volume.
    Ensures datetime index in UTC, sorted, and numeric dtype.
    """
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in {k.lower() for k in df.columns}]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Standardize names
    df = df.rename(columns={cols["timestamp"]: "timestamp",
                            cols["open"]: "open",
                            cols["high"]: "high",
                            cols["low"]: "low",
                            cols["close"]: "close",
                            cols["volume"]: "volume"})

    # Parse timestamp
    df["timestamp"] = df["timestamp"].apply(_parse_timestamp)
    df = df.sort_values("timestamp").set_index("timestamp")

    # Ensure numeric
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    return df
```

### src/indicators.py

```python
from __future__ import annotations
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def bollinger_bands(close: pd.Series, period: int = 20, std_mult: float = 2.0):
    mid = sma(close, period)
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return upper, mid, lower
```

### src/strategies/bbands.py

```python
from __future__ import annotations
import pandas as pd
from dataclasses import dataclass
from typing import Literal, Dict, Any
from .typing_alias import PositionSignal


@dataclass
class BBandsParams:
    bb_period: int = 20
    bb_std: float = 2.0
    ma_period: int = 50
    allow_short: bool = False
    exit_at_mid: bool = True  # for mean reversion


StrategyName = Literal["mean_reversion", "breakout"]


def generate_signals(df: pd.DataFrame, params: BBandsParams, strategy: StrategyName) -> pd.DataFrame:
    """Return signal DataFrame with columns: long_entry, long_exit, short_entry, short_exit.
    Signals are True at the *close* of the bar. Backtester will execute on next bar open.
    Requires columns: close, bb_upper, bb_mid, bb_lower, ma
    """
    close = df["close"]
    upper = df["bb_upper"]
    mid = df["bb_mid"]
    lower = df["bb_lower"]
    ma = df["ma"]

    long_entry = pd.Series(False, index=df.index)
    long_exit = pd.Series(False, index=df.index)
    short_entry = pd.Series(False, index=df.index)
    short_exit = pd.Series(False, index=df.index)

    if strategy == "mean_reversion":
        # Entry: price closes back above lower band after being below (
 to True)
        was_below = close.shift(1) < lower.shift(1)
        crossed_up = (close >= lower) & was_below
        long_entry = crossed_up
        # Exit: at middle band touch or cross down (if enabled)
        if params.exit_at_mid:
            long_exit = close >= mid
        else:
            long_exit = close.shift(1) < mid.shift(1)  # placeholder
        # Optional shorts (symmetric)
        if params.allow_short:
            was_above = close.shift(1) > upper.shift(1)
            crossed_down = (close <= upper) & was_above
            short_entry = crossed_down
            short_exit = close <= mid

    elif strategy == "breakout":
        # Entry: close breaks above upper band → trend follow
        long_entry = (close > upper) & (close.shift(1) <= upper.shift(1))
        # Exit: momentum fades below mid
        long_exit = close < mid
        if params.allow_short:
            short_entry = (close < lower) & (close.shift(1) >= lower.shift(1))
            short_exit = close > mid
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    signals = pd.DataFrame({
        "long_entry": long_entry,
        "long_exit": long_exit,
        "short_entry": short_entry,
        "short_exit": short_exit,
    }, index=df.index)
    return signals
```

### src/strategies/typing\_alias.py

```python
from __future__ import annotations
from typing import TypedDict

class PositionSignal(TypedDict):
    side: str  # "long" | "short"
    qty: float
```

### src/backtester.py

```python
from __future__ import annotations
import pandas as pd
from dataclasses import dataclass
from typing import Optional


@dataclass
class BrokerConfig:
    initial_cash: float = 10000.0
    fee_bps: float = 10.0        # per fill (enter/exit)
    slippage_bps: float = 5.0    # applied to price when filling
    risk_per_trade_pct: float = 1.0  # % of equity per trade
    allow_short: bool = False


@dataclass
class RunResult:
    equity: pd.Series
    trades: pd.DataFrame
    summary: dict


def _apply_slippage(price: float, bps: float, side: str, is_entry: bool) -> float:
    # For simplicity: worsen price by slippage bps in the direction of the trade
    # long entry: price * (1 + bps), long exit: price * (1 - bps)
    # short entry: price * (1 - bps), short exit: price * (1 + bps)
    m = bps / 10_000
    if side == "long":
        return price * (1 + m) if is_entry else price * (1 - m)
    else:
        return price * (1 - m) if is_entry else price * (1 + m)


def run_backtest(df: pd.DataFrame, signals: pd.DataFrame, cfg: BrokerConfig) -> RunResult:
    """Single-position backtester. One position at a time. Execute at next open.
    df requires columns: open, high, low, close
    signals columns: long_entry, long_exit, short_entry, short_exit (bool)
    """
    df = df.copy()
    entries = signals[["long_entry", "short_entry"]]
    exits = signals[["long_exit", "short_exit"]]

    cash = cfg.initial_cash
    pos_side: Optional[str] = None  # "long"/"short"
    pos_qty = 0.0
    pos_entry_price = 0.0

    equity_series = []
    trades = []  # dicts

    idx = df.index
    for i in range(len(df) - 1):
        t = idx[i]
        t_next = idx[i + 1]
        o_next = float(df.loc[t_next, "open"])  # execute at next open

        # mark-to-market equity at current close
        if pos_side:
            c = float(df.loc[t, "close"])
            if pos_side == "long":
                equity = cash + pos_qty * c
            else:  # short = cash + short proceeds + PnL
                equity = cash + pos_qty * (2 * pos_entry_price - c)
        else:
            equity = cash
        equity_series.append((t, equity))

        # Close logic first
        do_exit = False
        if pos_side == "long" and exits.loc[t, "long_exit"]:
            do_exit = True
        if pos_side == "short" and exits.loc[t, "short_exit"]:
            do_exit = True
        if do_exit and pos_side:
            fill_price = _apply_slippage(o_next, cfg.slippage_bps, pos_side, is_entry=False)
            fee = abs(fill_price * pos_qty) * (cfg.fee_bps / 10_000)
            if pos_side == "long":
                pnl = pos_qty * (fill_price - pos_entry_price) - fee
                cash += pos_qty * fill_price - fee
            else:
                # short: we sold at entry, buy back at exit
                pnl = pos_qty * (pos_entry_price - fill_price) - fee
                cash += pos_qty * (pos_entry_price - fill_price) - fee
            trades.append({
                "entry_time": t,  # close time of signal bar
                "exit_time": t_next,
                "side": pos_side,
                "entry_price": pos_entry_price,
                "exit_price": fill_price,
                "qty": pos_qty,
                "pnl": pnl,
            })
            pos_side = None
            pos_qty = 0.0
            pos_entry_price = 0.0

        # If flat, consider entry
        if pos_side is None:
            if entries.loc[t, "long_entry"]:
                # sizing: risk_per_trade_pct of cash / price
                fill_price = _apply_slippage(o_next, cfg.slippage_bps, "long", is_entry=True)
                qty = (cash * (cfg.risk_per_trade_pct / 100.0)) / fill_price
                fee = fill_price * qty * (cfg.fee_bps / 10_000)
                cash -= fill_price * qty + fee
                pos_side = "long"
                pos_qty = qty
                pos_entry_price = fill_price
            elif cfg.allow_short and entries.loc[t, "short_entry"]:
                fill_price = _apply_slippage(o_next, cfg.slippage_bps, "short", is_entry=True)
                qty = (cash * (cfg.risk_per_trade_pct / 100.0)) / fill_price
                fee = fill_price * qty * (cfg.fee_bps / 10_000)
                cash += fill_price * qty - fee  # receive proceeds
                pos_side = "short"
                pos_qty = qty
                pos_entry_price = fill_price

    # final equity at last bar close
    t_last = idx[-1]
    c_last = float(df.iloc[-1]["close"])
    if pos_side:
        if pos_side == "long":
            equity = cash + pos_qty * c_last
        else:
            equity = cash + pos_qty * (2 * pos_entry_price - c_last)
    else:
        equity = cash
    equity_series.append((t_last, equity))

    eq = pd.Series({t: v for t, v in equity_series})
    trades_df = pd.DataFrame(trades)
    return RunResult(eq, trades_df, summary={})
```

### src/metrics.py

```python
from __future__ import annotations
import pandas as pd
import numpy as np


def compute_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().fillna(0.0)


def max_drawdown(equity: pd.Series) -> float:
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    return float(dd.min())


def sharpe(returns: pd.Series, periods_per_year: int) -> float:
    ar = returns.mean() * periods_per_year
    vr = returns.var() * periods_per_year
    if vr <= 0:
        return 0.0
    return float(ar / np.sqrt(vr))


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    start = float(equity.iloc[0])
    end = float(equity.iloc[-1])
    if start <= 0:
        return 0.0
    # approximate years from timestamps
    dt_days = (equity.index[-1] - equity.index[0]).days + (equity.index[-1] - equity.index[0]).seconds / 86400
    years = max(dt_days / 365.25, 1e-9)
    return float((end / start) ** (1 / years) - 1)


def summarize(equity: pd.Series, trades: pd.DataFrame, timeframe: str) -> dict:
    # map timeframe -> periods_per_year (roughly)
    tf_map = {
        "1m": 365*24*60, "5m": 365*24*12, "15m": 365*24*4,
        "1h": 365*24, "4h": 365*6, "1d": 365,
    }
    ppy = tf_map.get(timeframe, 365*24)

    rets = compute_returns(equity)
    return {
        "start_equity": float(equity.iloc[0]),
        "end_equity": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "CAGR": cagr(equity),
        "Sharpe": sharpe(rets, ppy),
        "MaxDD": max_drawdown(equity),
        "num_trades": int(len(trades)),
        "win_rate": float((trades["pnl"] > 0).mean()) if len(trades) else 0.0,
        "profit_factor": float(trades.loc[trades["pnl"]>0, "pnl"].sum() / max(1e-12, -trades.loc[trades["pnl"]<0, "pnl"].sum())) if len(trades) else 0.0,
        "avg_trade": float(trades["pnl"].mean()) if len(trades) else 0.0,
    }
```

### src/plotter.py

```python
from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf
from typing import Optional


def plot_bbands(df: pd.DataFrame, out_path: str, title: Optional[str] = None):
    """Save a PNG showing candles (if mplfinance available), Bollinger bands and MA.
    Assumes columns: open,high,low,close, bb_upper, bb_mid, bb_lower, ma
    """
    try:
        mc = mpf.make_marketcolors(up='g', down='r', inherit=True)
        s  = mpf.make_mpf_style(marketcolors=mc)
        add_plots = [
            mpf.make_addplot(df['bb_upper']),
            mpf.make_addplot(df['bb_mid']),
            mpf.make_addplot(df['bb_lower']),
            mpf.make_addplot(df['ma']),
        ]
        mpf.plot(df, type='candle', addplot=add_plots, style=s, volume=False, savefig=out_path, title=title)
    except Exception:
        # Fallback to simple line plot
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12,6))
        df['close'].plot(label='Close')
        df['bb_upper'].plot(label='BB Upper')
        df['bb_mid'].plot(label='BB Mid')
        df['bb_lower'].plot(label='BB Lower')
        df['ma'].plot(label='MA')
        plt.legend()
        plt.title(title or 'Bollinger Bands')
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()
```

### src/run\_backtest.py

```python
from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import yaml
from .data_loader import load_ohlcv_csv
from .indicators import bollinger_bands, sma, ema
from .strategies.bbands import generate_signals, BBandsParams
from .backtester import run_backtest, BrokerConfig
from .metrics import summarize
from .plotter import plot_bbands


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, default=None)
    ap.add_argument('--data', type=str)
    ap.add_argument('--symbol', type=str, default='UNKNOWN')
    ap.add_argument('--timeframe', type=str, default='1h')
    ap.add_argument('--strategy', type=str, default='mean_reversion')
    ap.add_argument('--allow_short', type=str, default='false')
    ap.add_argument('--initial_cash', type=float, default=10000)
    ap.add_argument('--risk_per_trade', type=float, default=1.0)
    ap.add_argument('--fee_bps', type=float, default=10)
    ap.add_argument('--slippage_bps', type=float, default=5)
    ap.add_argument('--bb_period', type=int, default=20)
    ap.add_argument('--bb_std', type=float, default=2.0)
    ap.add_argument('--ma_period', type=int, default=50)
    ap.add_argument('--ma_type', type=str, default='sma', choices=['sma','ema'])
    ap.add_argument('--exit_at_mid', type=str, default='true')
    ap.add_argument('--plot', type=str, default='true')
    ap.add_argument('--out_dir', type=str, default='./outputs')
    return ap.parse_args()


def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def str2bool(s: str) -> bool:
    return str(s).lower() in {"1","true","yes","y"}


def main():
    args = parse_args()

    if args.config:
        cfg = load_config(args.config)
        run_cfg = cfg.get('run', {})
        # override CLI if present
        data_path = run_cfg.get('data_path', args.data)
        symbol = run_cfg.get('symbol', args.symbol)
        timeframe = run_cfg.get('timeframe', args.timeframe)
        strategy = run_cfg.get('strategy', args.strategy)
        allow_short = run_cfg.get('allow_short', args.allow_short)
        initial_cash = run_cfg.get('initial_cash', args.initial_cash)
        risk_per_trade = run_cfg.get('risk_per_trade', args.risk_per_trade)
        fee_bps = run_cfg.get('fee_bps', args.fee_bps)
        slippage_bps = run_cfg.get('slippage_bps', args.slippage_bps)
        bb_period = run_cfg.get('bb_period', args.bb_period)
        bb_std = run_cfg.get('bb_std', args.bb_std)
        ma_period = run_cfg.get('ma_period', args.ma_period)
        ma_type = run_cfg.get('ma_type', 'sma')
        exit_at_mid = run_cfg.get('exit_at_mid', True)
        plot = run_cfg.get('plot', True)
        out_dir = run_cfg.get('out_dir', args.out_dir)
    else:
        data_path = args.data
        symbol = args.symbol
        timeframe = args.timeframe
        strategy = args.strategy
        allow_short = str2bool(args.allow_short)
        initial_cash = args.initial_cash
        risk_per_trade = args.risk_per_trade
        fee_bps = args.fee_bps
        slippage_bps = args.slippage_bps
        bb_period = args.bb_period
        bb_std = args.bb_std
        ma_period = args.ma_period
        ma_type = args.ma_type
        exit_at_mid = str2bool(args.exit_at_mid)
        plot = str2bool(args.plot)
        out_dir = args.out_dir

    if not data_path:
        raise SystemExit("--data or config.run.data_path is required")

    df = load_ohlcv_csv(data_path)

    # Indicators
    from .indicators import bollinger_bands, sma, ema
    upper, mid, lower = bollinger_bands(df['close'], period=bb_period, std_mult=bb_std)
    if ma_type == 'ema':
        ma = ema(df['close'], ma_period)
    else:
        ma = sma(df['close'], ma_period)
    df_ind = df.copy()
    df_ind['bb_upper'] = upper
    df_ind['bb_mid'] = mid
    df_ind['bb_lower'] = lower
    df_ind['ma'] = ma
    df_ind = df_ind.dropna().copy()

    # Signals
    params = BBandsParams(bb_period=bb_period, bb_std=bb_std, ma_period=ma_period, allow_short=allow_short, exit_at_mid=exit_at_mid)
    signals = generate_signals(df_ind, params, strategy)

    # Run backtest
    broker = BrokerConfig(initial_cash=initial_cash, fee_bps=fee_bps, slippage_bps=slippage_bps, risk_per_trade_pct=risk_per_trade, allow_short=allow_short)
    result = run_backtest(df_ind, signals, broker)

    # Summaries
    summary = summarize(result.equity, result.trades, timeframe)

    # Outputs
    out_root = Path(out_dir)
    stamp = pd.Timestamp.utcnow().strftime('%Y-%m-%d_%H%M%S')
    run_name = f"{symbol}_{timeframe}_{strategy}_{stamp}"
    run_dir = out_root / run_name
    _ensure_dir(run_dir)

    # CSVs
    pd.DataFrame([summary]).to_csv(run_dir / 'summary.csv', index=False)
    result.trades.to_csv(run_dir / 'trades.csv', index=False)
    result.equity.rename('equity').to_frame().to_csv(run_dir / 'equity_curve.csv')
    df_ind.to_csv(run_dir / 'data_with_indicators.csv')

    # Chart
    if plot:
        plot_bbands(df_ind, str(run_dir / 'chart.png'), title=f"{symbol} {timeframe} ({strategy})")

    print("=== Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"
Saved to: {run_dir}")


if __name__ == '__main__':
    main()
```

---

## 캐시 구축 (다운로더 사용법)

### 프리셋(요청 사양: 2024H2 / 2025H1 / 2025H2\~현재)

```bash
# 예) 바이낸스 스팟 BTC/USDT, 1시간봉
python -m src.build_cache --exchange binance --symbol BTC/USDT --timeframe 1h \
  --out_dir ./cache --preset_three
```

- 생성 파일 예시
  - `cache/KRW-BTC_1h_2024H2.csv`
  - `cache/KRW-BTC_1h_2025H1.csv`
  - `cache/KRW-BTC_1h_2025H2_now.csv`
  - `cache/KRW-BTC_1h.csv` (세 파일 병합본)

### 커스텀 기간으로 단일 범위 수집

```bash
python -m src.build_cache --exchange binance --symbol ETH/USDT --timeframe 1h \
  --start 2024-07-01T00:00:00Z --end 2025-01-01T00:00:00Z \
  --out ./cache/ETHUSDT_1h_2024H2.csv
```

> 참고: ccxt는 공용 OHLCV를 API키 없이도 내려주지만, 거래소쪽 제한에 따라 속도/호출량 제한을 받습니다. 오류 발생 시 자동으로 짧게 재시도합니다.

---

## 전략 룰 요약 (초기 프리셋)

- **mean\_reversion**: 하단선 아래로 하락했다가 *하단선 위로 재진입* 시 롱. (옵션) 중단선 도달 시 익절.
- **breakout**: 상단선 돌파 시 롱, 중단선 하회 시 청산. (옵션) 숏 대칭 룰 허용.

> 룰은 `src/strategies/bbands.py`에서 간단히 커스터마이즈 가능.

---

## 다음 확장 아이디어

- TP/SL을 ATR 기반으로 추가, 포지션 동시 보유(피라미딩) 옵션, 파라미터 그리드 탐색, 보고서 HTML 생성.
- Node.js 체결 봇 브릿지: `outputs/*/signals.json`을 실시간 감시해 주문 실행(필요 시 템플릿 추가 가능).

