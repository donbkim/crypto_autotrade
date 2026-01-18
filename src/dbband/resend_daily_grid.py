from __future__ import annotations

from pathlib import Path

from .telegram_bot import TelegramBot


def latest_run_dir(root: Path) -> Path | None:
    if not root.exists():
        return None
    candidates = [p for p in root.iterdir() if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main() -> None:
    output_root = Path("outputs") / "dbband_V1" / "daily_opt"
    bot = TelegramBot(backtest_mode=False)
    for symbol in ["BTC", "ETH", "XRP"]:
        symbol_root = output_root / symbol
        run_dir = latest_run_dir(symbol_root)
        if not run_dir:
            print(f"[WARN] {symbol} 최신 결과 없음")
            continue
        summary_path = run_dir / "summary.txt"
        if summary_path.exists():
            bot.send_summary_report(summary_path.read_text(encoding="utf-8"))
        chart_dir = run_dir / "chart_gallery"
        overview = next(chart_dir.glob("daily30_overview_*.png"), None)
        equity = next(chart_dir.glob("daily30_equity_*.png"), None)
        if overview:
            bot.send_photo(str(overview), caption=f"{symbol} 최근 30일 듀얼 타임프레임")
        if equity:
            bot.send_photo(str(equity), caption=f"{symbol} 최근 30일 자산곡선")
        for path in sorted(chart_dir.glob("equity_zone_*.png")):
            bot.send_photo(str(path), caption=f"{symbol} Zone 누적 수익")
        for path in sorted(chart_dir.glob("trade_snapshot_zone_*_best.png")):
            bot.send_photo(str(path), caption=f"{symbol} Best 스냅샷")
        for path in sorted(chart_dir.glob("trade_snapshot_zone_*_worst.png")):
            bot.send_photo(str(path), caption=f"{symbol} Worst 스냅샷")
        print(f"✅ {symbol} 텔레그램 재전송 완료: {run_dir}")


if __name__ == "__main__":
    main()
