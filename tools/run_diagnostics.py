import sys, json
from pathlib import Path
from src.data_loader import load_ohlcv_csv
from src.diagnostics import run_diagnostics

# ?몄옄: run_backtest媛 留뚮뱺 ?ㅽ뻾 ?대뜑
out_base = Path(sys.argv[1]).resolve()
out_dir  = out_base / "diagnostics"

# ?ㅽ뻾 ?대뜑??data_with_indicators.csv ?ъ슜
data_path = out_base / "data_with_indicators.csv"
data = load_ohlcv_csv(data_path)

# params.json ?덉쑝硫??ъ슜, ?놁쑝硫?湲곕낯
try:
    params = json.loads((out_base / "params.json").read_text(encoding="utf-8"))
except Exception:
    params = {
        "z_up": 0.7, "z_down": -0.7, "width_z_window": 300,
        "freq_window": 192, "freq_high": 0.25,
        "bb_period": 40, "bb_std": 2.0
    }

run_diagnostics(data, params, out_dir, timeframe="15m", tz="Asia/Seoul")
print("Diagnostics saved to:", out_dir)
