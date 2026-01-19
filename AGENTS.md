## 1. Project Identity
- Name: DBB Strategy V1 (Golden Phase2)
- Golden Params: RSI 26 / Vol 3.0 / ZoneN TP 1.5% / ZoneW SL -1.5%
- Live Target Assets: BTC / ETH / XRP

## 2. Critical Path Configuration
- Data Source (backtest): ./cache/KRWBTC_1m_2025-06-11_2026-01-11.csv
- Source Code: ./src/dbband/
- Output: ./outputs/dbband_V1/
- Live Trader Entry: ./src/run_live.py
- Live Dashboard: ./outputs/live/index.html (경로/파일명 유지)
- Live Snapshots: ./outputs/live/snapshots/
- Live Trade Logs:
  - BTC: ./outputs/live/trades.csv
  - ETH: ./outputs/live/trades_ETH.csv
  - XRP: ./outputs/live/trades_XRP.csv
- Live Open Lots:
  - BTC: ./outputs/live/open_lots.csv
  - ETH: ./outputs/live/open_lots_ETH.csv
  - XRP: ./outputs/live/open_lots_XRP.csv
- Live 실행 스크립트:
  - 백그라운드: ./run_live_background.bat (venv 자동 활성화)
  - 포그라운드: ./run_live_foreground.bat (venv 자동 활성화)
  - 백그라운드 종료: ./kill_background_run.bat
  - 백그라운드 재시작: ./rerun_background.bat (venv 자동 활성화, kill+run)
  - 로그 확인: ./log_view.bat
  - 백그라운드 로그: ./outputs/live/live.log

## 3. Execution Rules
1. Load Data: cache 경로에서만 로드한다.
2. Data Integrity: UTC 인덱스 정렬을 유지한다.
3. Live: 멀티 자산(BTC/ETH/XRP)을 동일 루프에서 갱신한다.
4. Live 주기: config.yaml `timeframe=1m` 사용.
5. 최적화 로직과 라이브 로직을 반드시 일치시킨 뒤 실거래 검증을 수행한다.
6. 캐시 갱신: 최근 30일만 유지하고, 현재 시점과의 차이만 업비트에서 보강한다. 30일 경과 데이터는 자동 삭제.

## 4. Rollback (Golden Snapshot)
- 기본 복구 지점: outputs/restore_points/GOLDEN_WITH_BEST_PARAMETER/
- Rollback Steps:
  1) `rm -rf src/dbband`
  2) `cp -a outputs/restore_points/GOLDEN_WITH_BEST_PARAMETER/. src/dbband/`
  3) `python -m src.dbband.run_full_test`

## 5. Rollback (GOLDEN_PHASE2_RSI26_VOL3_TP1p5_SL1p5)
- Snapshot Path: outputs/restore_points/GOLDEN_PHASE2_RSI26_VOL3_TP1p5_SL1p5/
- Rollback Steps:
  1) `rm -rf src/dbband`
  2) `cp -a outputs/restore_points/GOLDEN_PHASE2_RSI26_VOL3_TP1p5_SL1p5/. src/dbband/`
  3) `python -m src.dbband.run_full_test`

## 6. Strategy Logic (Restored)
- Zone Definitions: Fixed (S=Upper, N=Mid~Upper, W=Mid 이하).
- Zone W Rule: 신규 진입 금지.
- Circuit Breaker: 활성화 (-4% MDD / 3연패).

## 7. Live Trading (GOLDEN 적용)
- 마켓별 고정 TP/SL 적용:
  - BTC: TP 1.5% / SL -0.8%
  - ETH: TP 2.5% / SL -1.3%
  - XRP: TP 2.0% / SL -1.3%
- 실거래 진입/청산은 `src/run_live.py`에서 매핑 후 `src/live_trader.py`에서 TP/SL 로직으로 반영한다.
- 전체 자산/현금 계산 기준:
  - 현금: BTC 트레이더 latest_cash 기준 (중복 합산 금지)
  - 전체 자산: BTC 현금 + 모든 포지션 밸류 합산
- GOLDEN 기준과의 정합성 검증을 진행한 뒤에만 라이브를 승인한다. (진입조건/밴드/Zone/TP/SL/스케일인)
- 자동 진입 사유 표기: `사유: 자동 진입(Zone X)` 형식.
- ZONE 표기는 영문 `ZONE`으로 고정한다.

## 8. Live Dashboard Rules
- 차트: BTC → ETH → XRP 순서로 세로 배치.
- 자산 요약 표(멀티 컬럼, 순서 고정): 현재가 → 포지션 벨류 → 오픈 PnL → 현금(열병합) → 현재존 → 진입신호 → 청산신호 → 최근진입시각 → 최근청산시각.
- 전략 요약 표: RSI(상대강도지수), Vol. multiplier, TP, SL, BB(기간/표준편차) + Zone S/N/W TP/SL 확장 행.
- Open Positions: 멀티 자산 표시 (Asset 컬럼 포함).
- 최근 거래: BTC 표 아래에 ETH → XRP 순서로 추가.
- 오래된 과거 매매 시점은 30일 경과 시 차트 마커에서 제외.
- 볼린저 밴드는 전략 계산 결과(bb_upper/bb_mid/bb_lower)를 우선 사용해 시각화한다.
- 존 음영: S(녹색), N(주황), W(빨강).
- 볼린저 하단 밴드 색상: 파란색 (#1e90ff)으로 통일(대시보드/텔레그램 동일).
- Y축: 현재 표시 구간 기준 자동 스케일.
- 보조지표 섹션은 멀티 컬럼이 불가능하므로 제거.
- 대시보드 자동 새로고침: 60초.
- 가로축 기본 범위: 최근 6시간.
- Plotly는 로컬 `outputs/live/plotly.min.js`로 로드한다(네트워크 불필요).

## 9. Telegram Rules (Live)
- 스냅샷은 `sendPhoto`로 전송하고, 전송 실패 시 캡션 텍스트로 대체한다.
- ZONE 변경은 단독 텍스트를 보내지 않고 스냅샷 캡션에만 포함한다.
- 명령 수신 시 안내 메시지에 명령 예시를 포함한다.
- 명령 예시:
  - `BTC매수30`, `BTC청산`, `BTC매도10`, `BTC매도10%`, `BTC매도10퍼센트`
  - `전체청산`, `전체거래중지`, `전체거래재개`
- 수동 명령 결과는 성공/실패 메시지로 회신한다.
- 스냅샷 캡션에는 포지션 밸류(%) / 전체 자산 / 현금 표시를 포함한다.
- 스냅샷 제목/라벨은 영문으로 표기해 폰트 깨짐을 회피한다.
- 현재 ZONE 현황 메시지: `현재 ZONE 현황: BTC N / ETH N / XRP N` 형식.

## 10. Visualization Rules (V1.5 Style - Backtest)
- Overview: Dual-Timeframe 차트 1장 (일봉 밴드 + 분봉)
- Zone Equity: S/N/W 누적 수익 3장
- Snapshots: Zone별 Best/Worst 2장씩 (총 6장)
- HTML/Telegram 요약에 적용 파라미터를 포함한다.

## 11. Git Versioning
- 저장소 초기화 완료: `git init` 후 기본 브랜치 `golden`
- 사용자 정보:
  - user.name: `donbkim`
  - user.email: `donbkim@yahoo.com`
- 원격 저장소:
  - `origin`: `https://github.com/donbkim/crypto_autotrade.git`
- 최초 커밋: `Initialize repository`
- `golden` 브랜치 원격 푸시 완료 및 트래킹 설정됨.

## 12. 추가 안전장치 고려 (단기 급락 회피)
- 목적: 일봉 ZONE이 N/S라 진입이 허용되더라도, 1~5분 급락 구간에서 “떨어지는 칼날” 진입을 방지한다.
- 오늘 사례: UTC 2026-01-19 00:01~00:09 구간 급락 시 XRP는 ZONE W로 진입 금지였으나 BTC/ETH는 N 영역으로 자동 매수 2회 발생, BTC는 손실 발생. 수동 `전체거래중지`로 차단.
- 후보 옵션(보류, 미적용):
  - 단기 급락 필터: 1분/5분 급락 임계치 초과 시 해당 캔들 진입 금지
  - 쇼크 쿨다운: 급락 이벤트 발생 시 N분 동안 신규 진입 금지
  - BTC 급락 시 전체 중지: BTC 급락이 감지되면 ETH/XRP 포함 신규 진입 전면 중지

## 13. 일일 파라미터 최적화 → 라이브 적용 정책
- 목적: 매일 30일 확장 그리드 결과를 기록하고, 급격한 파라미터 변경을 피하면서 라이브에 단계적으로 반영한다.
- 실행 시간: 매일 20:00 KST (systemd timer `dbband_daily_grid.timer`).
- 기준 시간대: 확장 백테스트는 UTC 일봉 기준(`DAILY_TZ=UTC`)으로 고정.
- 적용 대상: BTC/ETH/XRP 각각 독립적으로 평가.

### 13-1. 기록/추적 규칙
- 결과 저장: `outputs/dbband_V1/daily_opt/{SYMBOL}/{timestamp}/`
- 요약 파일: `summary.txt`, `summary_latest.txt` 생성
- 라이브 적용 이력: `outputs/dbband_V1/daily_opt/param_history.csv`에 누적 기록
  - 필드: `date, symbol, current_params, candidate_params, chosen_params, reason, top3_summary`

### 13-2. 후보 선택 규칙 (리스크 제한)
- Top3 후보(수익률 기준) 중에서 현재 파라미터와 변화폭이 가장 작은 후보를 선택
- 변화폭 정의(가중치 예시):
  - RSI 임계 변화: |ΔRSI| * 1.0
  - Vol multiplier 변화: |ΔVol| * 1.5
  - Zone N TP 변화: |ΔTP| * 2.0
  - Zone W SL 변화: |ΔSL| * 2.0
- 임계치 초과 시 적용 보류(예: 점수 > 3.0이면 반영하지 않음)

### 13-3. 라이브 반영 및 리포트
- 반영 방식: 선택된 파라미터를 `resolve_golden_params` 매핑에 반영
- 반영 후 `param_history.csv`에 변경 사항 기록
- 텔레그램 요약에 포함:
  - 현재 파라미터 vs 선택 파라미터
  - Top3 요약(수익률/파라미터)
  - 파라미터 변화 추이(최근 N일)
