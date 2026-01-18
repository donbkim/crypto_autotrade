# 0) 루트로 이동 + 모듈 경로
Set-Location "K:\VScode\auto trading app"
$env:PYTHONPATH = "$PWD"

# 1) 진단 대상 실행 폴더(당신 폴더로 유지)
$OUT = ".\outputs\KRW-BTC_15m_bbands_regime_2025-10-12_035755"

# 2) 파이썬 스크립트 내용을 here-string으로 저장
$py = @'
import sys, json
from pathlib import Path
from src.data_loader import load_ohlcv_csv
from src.diagnostics import run_diagnostics

# 인자: run_backtest가 만든 실행 폴더
out_base = Path(sys.argv[1]).resolve()
out_dir  = out_base / "diagnostics"

# 실행 폴더의 data_with_indicators.csv 사용
data_path = out_base / "data_with_indicators.csv"
data = load_ohlcv_csv(data_path)

# params.json 있으면 사용, 없으면 기본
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
'@

New-Item -ItemType Directory -Force -Path .\tools | Out-Null
Set-Content -Path .\tools\run_diagnostics.py -Value $py -Encoding UTF8

# 3) 실행
python .\tools\run_diagnostics.py "$OUT"
