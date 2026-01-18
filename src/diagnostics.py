from __future__ import annotations

import argparse
import glob
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .telegram_bot import send_message, send_photo


def _find_latest_trades_csv(outputs_dir: str, *, exclude_live: bool = True) -> Optional[str]:
    patterns = [
        os.path.join(outputs_dir, "**", "*_trades.csv"),
        os.path.join(outputs_dir, "**", "trades.csv"),
    ]
    candidates: list[str] = []
    for pattern in patterns:
        candidates.extend(glob.glob(pattern, recursive=True))
    if exclude_live:
        live_marker = f"{os.sep}live{os.sep}"
        candidates = [path for path in candidates if live_marker not in path]
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def _pick_pnl_column(df: pd.DataFrame) -> Optional[str]:
    for col in ["pnl", "profit", "pnl_value", "pnl_pct", "return"]:
        if col in df.columns:
            return col
    return None


def _pick_time_column(df: pd.DataFrame) -> Optional[str]:
    for col in ["entry_time", "entry_signal_time", "exit_time"]:
        if col in df.columns:
            return col
    return None


def _pick_atr_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        if col.lower() == "atr" or col.lower().startswith("atr"):
            return col
    return None


def _pick_ma_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        lowered = col.lower()
        if lowered == "ma" or lowered.startswith("ma_") or lowered.endswith("_ma"):
            return col
    return None


def _format_hour_block(hours: list[int]) -> str:
    if not hours:
        return "특정 시간대에 손실 집중 패턴은 뚜렷하지 않음."
    hours = sorted(set(hours))
    ranges = []
    start = prev = hours[0]
    for h in hours[1:]:
        if h == prev + 1:
            prev = h
            continue
        ranges.append((start, prev))
        start = prev = h
    ranges.append((start, prev))
    blocks = []
    for s, e in ranges:
        if s == e:
            blocks.append(f"{s:02d}시")
        else:
            blocks.append(f"{s:02d}~{e:02d}시")
    return ", ".join(blocks)


def _max_loss_streak(pnl: pd.Series) -> tuple[int, float]:
    max_len = 0
    max_avg_loss = 0.0
    current_losses = []
    for value in pnl:
        if value < 0:
            current_losses.append(value)
        else:
            if current_losses:
                streak_len = len(current_losses)
                avg_loss = float(np.mean(current_losses))
                if streak_len > max_len:
                    max_len = streak_len
                    max_avg_loss = avg_loss
                current_losses = []
    if current_losses:
        streak_len = len(current_losses)
        avg_loss = float(np.mean(current_losses))
        if streak_len > max_len:
            max_len = streak_len
            max_avg_loss = avg_loss
    return max_len, max_avg_loss


def _volatility_winrate_summary(df: pd.DataFrame, pnl_col: str) -> Optional[str]:
    atr_col = _pick_atr_column(df)
    if atr_col:
        vol = df[atr_col]
        label = f"ATR({atr_col})"
    else:
        ma_col = _pick_ma_column(df)
        price_col = "entry_price" if "entry_price" in df.columns else None
        if not (ma_col and price_col):
            return None
        try:
            vol = (df[price_col] - df[ma_col]).abs() / df[ma_col].replace(0, np.nan)
        except Exception:
            return None
        label = f"MA 편차({ma_col})"

    try:
        median = float(np.nanmedian(vol))
    except Exception:
        return None
    if np.isnan(median):
        return None

    high_mask = vol >= median
    low_mask = vol < median
    pnl = df[pnl_col]

    def winrate(mask: pd.Series) -> Optional[float]:
        subset = pnl[mask]
        if subset.empty:
            return None
        return float((subset > 0).mean())

    high_wr = winrate(high_mask)
    low_wr = winrate(low_mask)
    if high_wr is None or low_wr is None:
        return None

    diff = high_wr - low_wr
    direction = "높은 구간" if diff < 0 else "낮은 구간"
    return (
        f"{label} 기준 변동성 {direction}에서 승률이 더 낮음 "
        f"(높음 {high_wr:.1%} vs 낮음 {low_wr:.1%})."
    )


def _build_chart(df: pd.DataFrame, pnl_col: str, out_path: str) -> bool:
    pnl = pd.to_numeric(df[pnl_col], errors="coerce").fillna(0.0)
    if pnl.empty:
        return False
    cum_pnl = pnl.cumsum()

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    x = np.arange(len(cum_pnl))
    cum_pos = cum_pnl.where(cum_pnl >= 0)
    cum_neg = cum_pnl.where(cum_pnl < 0)
    axes[0].plot(x, cum_pos.values, color="#2b6cb0", label="Cumulative PnL (>=0)")
    axes[0].plot(x, cum_neg.values, color="#c53030", label="Cumulative PnL (<0)")
    axes[0].set_title("Cumulative PnL")
    axes[0].set_ylabel("PnL")
    axes[0].legend(loc="upper left")

    bar_colors = ["#2f855a" if v >= 0 else "#c53030" for v in pnl.values]
    axes[1].bar(x, pnl.values, color=bar_colors)
    axes[1].set_title("PnL per Trade")
    axes[1].set_ylabel("PnL")
    axes[1].set_xlabel("Trade Index")

    fig.tight_layout()
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        return True
    finally:
        plt.close(fig)


def _load_equity_curve(trades_path: str) -> Optional[pd.DataFrame]:
    base_dir = os.path.dirname(trades_path)
    equity_path = os.path.join(base_dir, "equity_curve.csv")
    if not os.path.exists(equity_path):
        return None
    df = pd.read_csv(equity_path)
    if "equity" not in df.columns:
        return None
    ts_col = "timestamp"
    if ts_col not in df.columns:
        ts_col = df.columns[0]
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    return df[[ts_col, "equity"]].dropna()


def _compute_mdd(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def _compute_total_return(equity: pd.Series) -> Optional[float]:
    if equity.empty:
        return None
    start = float(equity.iloc[0])
    end = float(equity.iloc[-1])
    if start == 0:
        return None
    return (end - start) / start


def _average_loss_pct(df: pd.DataFrame) -> Optional[float]:
    if not {"entry_price", "exit_price", "side"}.issubset(df.columns):
        return None
    entry = pd.to_numeric(df["entry_price"], errors="coerce")
    exit_ = pd.to_numeric(df["exit_price"], errors="coerce")
    side = df["side"].astype(str).str.lower()
    long_mask = side == "long"
    short_mask = side == "short"
    returns = pd.Series(0.0, index=df.index)
    returns[long_mask] = (exit_[long_mask] - entry[long_mask]) / entry[long_mask]
    returns[short_mask] = (entry[short_mask] - exit_[short_mask]) / entry[short_mask]
    losses = returns[returns < 0]
    if losses.empty:
        return None
    return float(losses.mean() * 100.0)


def _build_equity_chart(equity_df: pd.DataFrame, out_path: str) -> bool:
    if equity_df is None or equity_df.empty:
        return False
    ts_col = equity_df.columns[0]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(equity_df[ts_col], equity_df["equity"], color="#1f77b4")
    ax.set_title("Equity Curve")
    ax.set_ylabel("Equity")
    fig.tight_layout()
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        return True
    finally:
        plt.close(fig)

def generate_report(df: pd.DataFrame, trades_path: Optional[str] = None) -> str:
    pnl_col = _pick_pnl_column(df)
    time_col = _pick_time_column(df)
    if not pnl_col:
        raise SystemExit("pnl column not found in trades csv.")
    if not time_col:
        raise SystemExit("entry/exit time column not found in trades csv.")

    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    df = df.dropna(subset=[time_col, pnl_col])
    df = df.sort_values(time_col)
    if df.empty:
        raise SystemExit("trades csv has no usable rows.")

    pnl = pd.to_numeric(df[pnl_col], errors="coerce").fillna(0.0)
    trade_count = int(len(pnl))
    win_rate = float((pnl > 0).mean()) if trade_count else 0.0

    # Hourly performance
    df["hour"] = df[time_col].dt.hour
    hourly = df.groupby("hour")[pnl_col].agg(["count", "sum"])
    hourly["win_rate"] = df.groupby("hour")[pnl_col].apply(lambda s: (s > 0).mean())
    weak_hours = hourly[(hourly["win_rate"] < 0.4) & (hourly["sum"] < 0)].index.tolist()
    weak_block = _format_hour_block(weak_hours)

    # Daily PnL
    df["date"] = df[time_col].dt.date
    daily = df.groupby("date")[pnl_col].sum().sort_values()
    if daily.empty:
        worst_days_text = "일별 손익 데이터를 계산할 수 없음."
    else:
        worst_days = daily.head(3)
        worst_days_text = ", ".join(
            f"{day} ({pnl_value:,.2f})" for day, pnl_value in worst_days.items()
        )

    # Loss streak
    max_streak, avg_loss = _max_loss_streak(pnl)
    if max_streak == 0:
        streak_text = "연속 손실은 뚜렷하지 않음."
    else:
        streak_text = f"최대 연속 손실 {max_streak}회, 해당 구간 평균 손실 {avg_loss:,.2f}."

    # Risk/Reward
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    if wins.empty or losses.empty:
        rr_text = "승/패 표본이 부족하여 평균 손익비 산출이 어려움."
        rr_value = None
    else:
        avg_win = float(wins.mean())
        avg_loss = float(losses.mean())
        rr = avg_win / abs(avg_loss) if avg_loss != 0 else np.nan
        rr_text = (
            f"평균 익절 {avg_win:,.2f}, 평균 손절 {avg_loss:,.2f}로 "
            f"손익비 약 {rr:.2f}."
        )
        rr_value = rr if np.isfinite(rr) else None

    avg_loss_pct = _average_loss_pct(df)
    if avg_loss_pct is None:
        avg_loss_text = "평균 손실률 산출 불가."
    else:
        avg_loss_text = f"평균 손실률 {avg_loss_pct:.2f}%."

    mdd_text = "MDD 계산 불가."
    total_return_text = "총 수익률 계산 불가."
    total_return_value = None
    if trades_path:
        equity_df = _load_equity_curve(trades_path)
        if equity_df is not None:
            mdd = _compute_mdd(equity_df["equity"])
            mdd_text = f"MDD {mdd:.2%}."
            total_return = _compute_total_return(equity_df["equity"])
            if total_return is not None:
                total_return_text = f"총 수익률 {total_return:.2%}."
                total_return_value = total_return

    # Volatility context
    vol_text = _volatility_winrate_summary(df, pnl_col)
    if not vol_text:
        vol_text = "ATR/MA 기반 변동성 비교는 사용할 수 있는 컬럼이 없어 생략됨."

    # Goal checks for V7 tuning
    trade_goal_min = 50
    trade_goal_met = trade_count >= trade_goal_min
    trade_goal_text = (
        f"거래 횟수 {trade_count}회 "
        f"(목표 {trade_goal_min}회 이상) -> "
        f"{'충족' if trade_goal_met else '미달'}."
    )
    winrate_text = f"승률 {win_rate:.1%}."
    rr_goal_text = "손익비 판단 불가."
    if rr_value is not None:
        rr_goal_text = (
            f"손익비 {rr_value:.2f} "
            f"({'OK' if rr_value >= 1.0 else '주의'})."
        )
    total_return_goal_text = "총 수익률 비교 불가."
    if total_return_value is not None:
        total_return_goal_text = (
            f"총 수익률 {total_return_value:.2%} "
            f"({'양수' if total_return_value > 0 else '음수/0'})."
        )

    report = (
        "[진단 결과]\n"
        f"0. 핵심 목표: {trade_goal_text} {total_return_goal_text} "
        f"가짜 신호 체크 -> {winrate_text} {rr_goal_text}\n"
        f"1. 시간대 약점: {weak_block}\n"
        f"2. Worst 3 Days: {worst_days_text}\n"
        f"3. 연속 손실: {streak_text}\n"
        f"4. 손익비 문제: {rr_text}\n"
        f"5. 평균 손실률: {avg_loss_text}\n"
        f"6. 총 수익률: {total_return_text}\n"
        f"7. MDD: {mdd_text}\n"
        f"8. 변동성/시장 상황: {vol_text}\n"
    )
    return report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=str, default=None, help="분석할 trades.csv 경로")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    outputs_dir = os.path.join(os.getcwd(), "outputs")
    target = args.file
    if not target:
        target = _find_latest_trades_csv(outputs_dir, exclude_live=True)
    if not target:
        raise SystemExit("No trades csv found under outputs/ (excluding /live/).")
    if not os.path.exists(target):
        raise SystemExit(f"File not found: {target}")
    try:
        df = pd.read_csv(target)
    except pd.errors.EmptyDataError:
        equity_df = _load_equity_curve(target)
        mdd_text = "MDD 계산 불가."
        if equity_df is not None:
            mdd = _compute_mdd(equity_df["equity"])
            mdd_text = f"MDD {mdd:.2%}."
        msg = "[진단 결과]\n거래 기록이 없어 리포트를 생성할 수 없음.\n" + mdd_text
        print(f"Target file: {target}")
        print(msg)
        send_message(msg)
        equity_chart = os.path.join(os.getcwd(), "outputs", "latest_equity_curve.png")
        if equity_df is not None and _build_equity_chart(equity_df, equity_chart):
            send_photo(equity_chart, caption="📉 [진단 시각화] Equity Curve")
        return

    report = generate_report(df, trades_path=target)
    print(f"Target file: {target}")
    print(report)
    send_message(report)
    pnl_col = _pick_pnl_column(df)
    if not pnl_col:
        print("chart: pnl column not found, skip")
        return
    chart_path = os.path.join(os.getcwd(), "outputs", "latest_diagnosis.png")
    if _build_chart(df, pnl_col=pnl_col, out_path=chart_path):
        send_photo(chart_path, caption="📈 [진단 시각화] 누적 수익 곡선")

    equity_df = _load_equity_curve(target)
    equity_chart = os.path.join(os.getcwd(), "outputs", "latest_equity_curve.png")
    if equity_df is not None and _build_equity_chart(equity_df, equity_chart):
        send_photo(equity_chart, caption="📉 [진단 시각화] Equity Curve")


if __name__ == "__main__":
    main()
