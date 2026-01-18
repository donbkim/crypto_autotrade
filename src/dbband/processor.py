from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import json

import numpy as np
import pandas as pd


@dataclass
class ScenarioData:
    start: pd.Timestamp
    end: pd.Timestamp
    df: pd.DataFrame


class DataProcessor:
    def __init__(
        self,
        csv_path: str | None = None,
        symbol: str | None = None,
        cache_dir: str = ".cache",
        data_dir: str = "data",
        fallback_dir: str = "cache",
    ) -> None:
        self.symbol = symbol.upper() if symbol else None
        self.data_dir = Path(data_dir)
        self.fallback_dir = Path(fallback_dir)
        self.csv_path = Path(csv_path) if csv_path else self._resolve_csv_path()
        self.cache_dir = Path(cache_dir) / (self.symbol.lower() if self.symbol else "default")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_csv_path(self) -> Path:
        if not self.symbol:
            raise ValueError("csv_path 또는 symbol 중 하나는 필요합니다.")
        patterns = [
            f"KRW{self.symbol}_1m_*.csv",
            f"KRW-{self.symbol}_1m_*.csv",
        ]
        candidates: list[Path] = []
        for pattern in patterns:
            candidates.extend(self.data_dir.glob(pattern))
        if not candidates:
            for pattern in patterns:
                candidates.extend(self.fallback_dir.glob(pattern))
        if not candidates:
            raise FileNotFoundError(f"{self.symbol} CSV를 찾을 수 없습니다: {self.data_dir} 또는 {self.fallback_dir}")
        return max(candidates, key=lambda path: path.stat().st_mtime)

    @staticmethod
    def _bollinger_bands(series: pd.Series, window: int, num_std: float) -> pd.DataFrame:
        ma = series.rolling(window=window, min_periods=window).mean()
        std = series.rolling(window=window, min_periods=window).std()
        upper = ma + num_std * std
        lower = ma - num_std * std
        return pd.DataFrame({"bb_mid": ma, "bb_upper": upper, "bb_lower": lower})

    @staticmethod
    def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.rolling(window=window, min_periods=window).mean()
        avg_loss = loss.rolling(window=window, min_periods=window).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        return 100.0 - (100.0 / (1.0 + rs))

    def load_minute_data(self) -> pd.DataFrame:
        cache_path = self.cache_dir / "minute_cache.pkl"
        meta_path = self.cache_dir / "minute_cache_meta.json"
        source_path = str(self.csv_path)
        source_mtime = self.csv_path.stat().st_mtime if self.csv_path.exists() else None
        if cache_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("source_path") == source_path and meta.get("source_mtime") == source_mtime:
                    return pd.read_pickle(cache_path)
            except (json.JSONDecodeError, OSError):
                pass
        df = pd.read_csv(self.csv_path, parse_dates=["timestamp"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").set_index("timestamp")
        df.to_pickle(cache_path)
        meta_path.write_text(
            json.dumps({"source_path": source_path, "source_mtime": source_mtime}),
            encoding="utf-8",
        )
        return df

    def build_daily_regime(self, minute_df: pd.DataFrame) -> pd.DataFrame:
        cache_path = self.cache_dir / "daily_regime.pkl"
        meta_path = self.cache_dir / "daily_regime_meta.json"
        source_path = str(self.csv_path)
        source_mtime = self.csv_path.stat().st_mtime if self.csv_path.exists() else None
        if cache_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("source_path") == source_path and meta.get("source_mtime") == source_mtime:
                    cached = pd.read_pickle(cache_path)
                    zone_values = set(cached.get("zone", pd.Series(dtype="object")).dropna().unique())
                    if zone_values.issubset({"S", "N", "W"}) and {"sma_5", "sma_20"}.issubset(
                        cached.columns
                    ):
                        return cached
            except (json.JSONDecodeError, OSError):
                pass
        daily = minute_df.resample("1D").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        )
        bb = self._bollinger_bands(daily["close"], window=20, num_std=2)
        daily["bb_mid"] = bb["bb_mid"]
        daily["bb_upper"] = bb["bb_upper"]
        daily["bb_lower"] = bb["bb_lower"]
        daily["sma_5"] = daily["close"].rolling(window=5, min_periods=5).mean()
        daily["sma_20"] = daily["close"].rolling(window=20, min_periods=20).mean()

        zones = []
        for _, row in daily.iterrows():
            if pd.isna(row["bb_mid"]) or pd.isna(row["bb_upper"]):
                zones.append(np.nan)
            elif row["close"] > row["bb_upper"]:
                zones.append("S")
            elif row["close"] > row["bb_mid"]:
                zones.append("N")
            else:
                zones.append("W")
        daily["zone"] = zones

        daily = daily.shift(1)
        daily.to_pickle(cache_path)
        meta_path.write_text(
            json.dumps({"source_path": source_path, "source_mtime": source_mtime}),
            encoding="utf-8",
        )
        return daily

    @staticmethod
    def _best_window(
        zone_series: pd.Series, target_zone: str, min_days: int = 5, max_days: int = 7
    ) -> Tuple[pd.Timestamp, pd.Timestamp]:
        best_score = -1
        best_window = None
        for window in range(min_days, max_days + 1):
            for start_idx in range(0, len(zone_series) - window + 1):
                window_slice = zone_series.iloc[start_idx : start_idx + window]
                score = int((window_slice == target_zone).sum())
                if score > best_score:
                    best_score = score
                    best_window = (window_slice.index[0], window_slice.index[-1])
        if best_window is None:
            raise ValueError(f"시나리오 구간을 찾지 못했습니다: {target_zone}")
        return best_window

    def select_scenarios(self, daily_df: pd.DataFrame) -> Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]:
        cache_path = self.cache_dir / "scenario_indices.pkl"
        if cache_path.exists():
            data = pd.read_pickle(cache_path)
            if set(data.keys()) == {"S", "N", "W"}:
                return {zone: (info["start"], info["end"]) for zone, info in data.items()}

        daily_valid = daily_df.dropna(subset=["zone"])
        scenarios: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {}
        for zone in ["S", "N", "W"]:
            start, end = self._best_window(daily_valid["zone"], zone)
            scenarios[zone] = (start, end)

        pd.to_pickle(
            {zone: {"start": start, "end": end} for zone, (start, end) in scenarios.items()},
            cache_path,
        )
        return scenarios

    def build_scenarios(self) -> Dict[str, ScenarioData]:
        minute_df = self.load_minute_data()
        daily_df = self.build_daily_regime(minute_df)
        scenario_ranges = self.select_scenarios(daily_df)

        daily_indicators = (
            daily_df[["zone", "sma_5", "sma_20"]]
            .rename(
                columns={
                    "zone": "daily_zone",
                    "sma_5": "daily_sma_5",
                    "sma_20": "daily_sma_20",
                }
            )
            .reset_index()
        )

        scenarios: Dict[str, ScenarioData] = {}
        for zone, (start, end) in scenario_ranges.items():
            start_ts = pd.Timestamp(start)
            end_ts = pd.Timestamp(end)
            if start_ts.tzinfo is None:
                start_ts = start_ts.tz_localize("UTC")
            if end_ts.tzinfo is None:
                end_ts = end_ts.tz_localize("UTC")
            end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)

            scenario_df = minute_df.loc[start_ts:end_ts].copy()
            scenario_df = scenario_df.reset_index()
            scenario_df = pd.merge_asof(
                scenario_df, daily_indicators, on="timestamp", direction="backward"
            )
            scenario_df = scenario_df.set_index("timestamp")

            bb = self._bollinger_bands(scenario_df["close"], window=20, num_std=2)
            scenario_df["bb_lower"] = bb["bb_lower"]
            scenario_df["bb_upper"] = bb["bb_upper"]
            scenario_df["rsi_14"] = self._rsi(scenario_df["close"], window=14)
            scenario_df["vol_sma_20"] = scenario_df["volume"].rolling(window=20, min_periods=20).mean()

            scenarios[zone] = ScenarioData(start=start_ts, end=end_ts, df=scenario_df)
        return scenarios
