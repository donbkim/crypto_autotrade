from __future__ import annotations

import argparse
import logging
from os import getenv
from pathlib import Path
from textwrap import dedent
from typing import Dict, List, Optional

import pandas as pd
import requests

from .gemini_client import GeminiConfig, GeminiError, call_gemini
from .run_live import candles_to_dataframe, load_config
from .run_backtest import _load_env_file
from .exchanges.upbit import UpbitClient
from .indicators import bollinger_bands, ema, bb_width, atr


logger = logging.getLogger(__name__)


def _fetch_candles_public(market: str, minutes: int, count: int) -> list[dict]:
    url = f"https://api.upbit.com/v1/candles/minutes/{minutes}"
    params = {"market": market, "count": count}
    try:
        response = requests.get(url, params=params, timeout=10)
    except requests.RequestException as exc:
        raise RuntimeError(f"Upbit 캔들 조회 실패: {exc}") from exc
    if response.status_code >= 400:
        raise RuntimeError(f"Upbit 캔들 조회 오류: HTTP {response.status_code} - {response.text[:200]}")
    return response.json()


def _df_preview(df: pd.DataFrame, *, max_rows: int = 10, float_cols: Optional[List[str]] = None) -> str:
    if df.empty:
        return "(데이터가 없습니다.)"
    preview = df.copy()
    if float_cols:
        for col in float_cols:
            if col in preview.columns:
                preview[col] = preview[col].astype(float)
    preview = preview.head(max_rows)
    with pd.option_context('display.max_columns', None, 'display.width', 120):
        return preview.to_string(index=False)


def _load_csv(path: Path, *, parse_dates: Optional[List[str]] = None) -> pd.DataFrame:
    if not path.exists():
        logger.info("파일이 없어 건너뜀: %s", path)
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=parse_dates)


def _build_context(
    *,
    candles: pd.DataFrame,
    open_lots: pd.DataFrame,
    trades: pd.DataFrame,
    cash: Optional[float],
    question: str,
    symbol: str,
    timeframe: str,
    settings_text: str,
    optuna_text: str,
    verify_text: str,
    entry_summary: str,
) -> str:
    if not candles.empty:
        candles = candles.tail(100)
        last_close = float(candles['close'].iloc[-1])
        first_close = float(candles['close'].iloc[0])
        change_pct = ((last_close / first_close) - 1) * 100 if first_close else 0.0
        candle_summary = dedent(
            f"""
            - 최근 {len(candles)}개 봉 ({timeframe})을 사용했습니다.
            - 마지막 종가: {last_close:,.0f}
            - 같은 구간 수익률(종가 기준): {change_pct:+.2f}%
            """
        ).strip()
    else:
        candle_summary = "- 캔들 데이터를 불러오지 못했습니다."

    lots_text = _df_preview(open_lots, max_rows=12, float_cols=['qty', 'entry_price', 'gate_price', 'fast_stop_price'])
    trades_sorted = trades.sort_values('exit_time', ascending=False) if 'exit_time' in trades.columns else trades
    trades_text = _df_preview(trades_sorted, max_rows=10, float_cols=['qty', 'entry_price', 'exit_price', 'pnl'])
    cash_line = f"현재 추정 현금: {cash:,.0f}" if cash is not None else "현재 현금 정보를 가져오지 못했습니다."

    context = dedent(
        f"""
        당신은 라이브 볼린저 대시보드를 설명하는 트레이딩 코치입니다. 아래 정보를 바탕으로 질문에 답하세요.

        [시장 정보]
        - 심볼: {symbol}
        - 타임프레임: {timeframe}
        {candle_summary}
        {cash_line}

        [전략/밴드 설정]
        {settings_text}

        [오픈 포지션]
        {lots_text}

        [최근 거래]
        {trades_text}

        [Optuna 최적화 결과]
        {optuna_text}

        [검증 결과]
        {verify_text}

        [진입 조건 체크]
        {entry_summary}

        질문: {question}

        답변은 한국어로, 핵심만 간결하게 작성하세요.
        """
    ).strip()
    return context


def _summarise_settings(run_cfg: dict) -> str:
    period = run_cfg.get('bb_period')
    std = run_cfg.get('bb_std')
    ma_period = run_cfg.get('ma_period')
    ma_type = run_cfg.get('ma_type', 'sma')
    require_ma = run_cfg.get('require_ma_trending_up', True)
    fast_stop_pct = run_cfg.get('fast_stop_pct')
    pyramid_max = run_cfg.get('pyramid_max')
    pieces: List[str] = []
    if period is not None and std is not None:
        pieces.append(f"볼린저 기간={period}, 표준편차={std}")
    if ma_period is not None:
        pieces.append(f"이동평균({ma_type})={ma_period}")
        pieces.append(f"EMA 기울기 게이트={'ON' if bool(require_ma) else 'OFF'}")
    if fast_stop_pct is not None:
        try:
            pct_val = float(fast_stop_pct)
            pieces.append(f"패스트 스탑={pct_val:.3f}")
        except (TypeError, ValueError):
            pieces.append(f"패스트 스탑={fast_stop_pct}")
    if pyramid_max is not None:
        pieces.append(f"피라미딩 최대={pyramid_max}")
    if not pieces:
        return "설정 정보를 불러오지 못했습니다."
    return ", ".join(pieces)


def _fetch_cash_balance(client: Optional[UpbitClient], quote_currency: str) -> Optional[float]:
    if client is None:
        return None
    try:
        return float(client.get_balance(quote_currency))
    except Exception as exc:  # noqa: BLE001
        logger.debug('현금 잔고 조회 실패: %s', exc)
        return None


def _format_metric_line(record: Dict[str, Any], max_items: int = 6) -> str:
    pieces: List[str] = []
    for key, value in record.items():
        if len(pieces) >= max_items:
            break
        if isinstance(value, (int, float)):
            pieces.append(f"{key}={value:.4f}" if abs(value) >= 1 else f"{key}={value:.4f}")
        else:
            pieces.append(f"{key}={value}")
    return ", ".join(pieces)


def _summarise_optuna(optuna_dir: Path) -> str:
    if not optuna_dir.exists():
        return "Optuna 결과 디렉터리를 찾을 수 없습니다."

    parts: List[str] = []
    best_path = optuna_dir / 'best_params.json'
    if best_path.exists():
        try:
            best_params = json.loads(best_path.read_text(encoding='utf-8'))
            param_line = ', '.join(f"{k}={v}" for k, v in best_params.items())
            parts.append(f"최적 파라미터: {param_line}")
        except (OSError, json.JSONDecodeError) as exc:
            parts.append(f"최적 파라미터를 읽지 못했습니다 ({exc}).")
    else:
        parts.append('최적 파라미터 파일이 없습니다.')

    holdout_path = optuna_dir / 'holdout_summary.csv'
    if holdout_path.exists():
        try:
            holdout_df = pd.read_csv(holdout_path)
            if not holdout_df.empty:
                record = holdout_df.iloc[0].to_dict()
                parts.append('홀드아웃 성과: ' + _format_metric_line(record))
        except Exception as exc:  # noqa: BLE001
            parts.append(f"홀드아웃 요약을 읽지 못했습니다 ({exc}).")
    else:
        parts.append('홀드아웃 요약이 없습니다.')

    trials_path = optuna_dir / 'optuna_trials.csv'
    if trials_path.exists():
        try:
            trials_df = pd.read_csv(trials_path)
            completed = len(trials_df)
            best_score = trials_df['value'].max() if 'value' in trials_df else None
            parts.append(f"총 시험 {completed}회, 최고 점수 {best_score:.4f}" if best_score is not None else f"총 시험 {completed}회")
        except Exception as exc:  # noqa: BLE001
            parts.append(f"시험 기록을 읽지 못했습니다 ({exc}).")

    return '\n'.join(parts)


def _mid_gate_threshold(run_cfg: dict) -> float:
    try:
        return float(run_cfg.get('mid_slope_gate', -0.25))
    except (TypeError, ValueError):
        return -0.25


def _find_latest_verify_dir(base_dir: Path) -> Optional[Path]:
    if not base_dir.exists():
        return None
    candidates = [path for path in base_dir.iterdir() if path.is_dir() and path.name.startswith('trial_')]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _summarise_verify(verify_dir: Path) -> str:
    latest = _find_latest_verify_dir(verify_dir)
    if latest is None:
        return '검증 결과를 찾을 수 없습니다.'

    parts: List[str] = [f"최근 검증: {latest.name}"]
    holdout_path = latest / 'holdout_summary.csv'
    if holdout_path.exists():
        try:
            holdout_df = pd.read_csv(holdout_path)
            if not holdout_df.empty:
                record = holdout_df.iloc[0].to_dict()
                parts.append('홀드아웃: ' + _format_metric_line(record))
        except Exception as exc:  # noqa: BLE001
            parts.append(f"홀드아웃 요약을 읽지 못했습니다 ({exc}).")
    else:
        parts.append('홀드아웃 요약 파일이 없습니다.')

    train_path = latest / 'train_summary.csv'
    if train_path.exists():
        try:
            train_df = pd.read_csv(train_path)
            if not train_df.empty:
                record = train_df.iloc[0].to_dict()
                parts.append('학습 구간: ' + _format_metric_line(record))
        except Exception as exc:  # noqa: BLE001
            parts.append(f"학습 요약을 읽지 못했습니다 ({exc}).")

    trades_path = latest / 'holdout_trades.csv'
    if trades_path.exists():
        try:
            trades_df = pd.read_csv(trades_path)
            parts.append(f"홀드아웃 거래 {len(trades_df)}건")
        except Exception:
            parts.append("홀드아웃 거래 파일을 읽지 못했습니다.")

    return '\n'.join(parts)


def _enrich_indicators(candles: pd.DataFrame, run_cfg: dict) -> pd.DataFrame:
    if candles.empty:
        return candles
    df = candles.copy()
    period = int(run_cfg.get('bb_period', 20))
    std_mult = float(run_cfg.get('bb_std', 2.0))
    ma_period = int(run_cfg.get('ma_period', 50))
    ma_type = str(run_cfg.get('ma_type', 'sma')).lower()
    atr_period = int(run_cfg.get('atr_period', 14))

    upper, mid, lower = bollinger_bands(df['close'], period=period, std_mult=std_mult)
    df['bb_upper'] = upper
    df['bb_mid'] = mid
    df['bb_lower'] = lower
    if ma_type == 'ema':
        df['ma'] = ema(df['close'], ma_period)
    else:
        df['ma'] = df['close'].rolling(ma_period, min_periods=ma_period).mean()
    df.attrs['ma_period'] = ma_period
    df['bb_width'] = bb_width(df['bb_upper'], df['bb_lower'], df['close'])
    df['bb_width_slope'] = df['bb_width'].diff()
    df['mid_slope'] = df['bb_mid'].diff()
    df['ma_slope'] = df['ma'].diff()
    df['atr'] = atr(df['high'], df['low'], df['close'], period=atr_period)

    df['crossed_lower'] = (df['close'] >= df['bb_lower']) & (df['close'].shift(1) < df['bb_lower'].shift(1))
    df['below_mid'] = df['close'] <= df['bb_mid']
    df['bullish_reversal'] = (df['close'] > df['close'].shift(1)) & (df['close'] > df['open'])
    df['ma_trending_up'] = df['ma_slope'] > 0
    gate_threshold = float(run_cfg.get('mid_slope_gate', -0.25))
    df['mid_slope_gate_ok'] = df['mid_slope'] > gate_threshold
    df['long_entry_signal'] = (df['below_mid'] & df['bullish_reversal'] & df['ma_trending_up'] & df['mid_slope_gate_ok']).fillna(False)
    return df


def _summarise_entry_row(df: pd.DataFrame, *, gate_threshold: float) -> str:
    if df.empty:
        return '캔들/지표 데이터를 불러오지 못했습니다.'
    row = df.iloc[-1]

    def _fmt_bool(val: object) -> str:
        return '✅' if bool(val) else '❌'

    checks = [
        f"중심선 하단({_fmt_bool(row.get('below_mid'))})",
        f"상승 반전({_fmt_bool(row.get('bullish_reversal'))})",
        f"EMA 기울기 양수({_fmt_bool(row.get('ma_trending_up'))})",
        f"중심선 기울기 게이트({_fmt_bool(row.get('mid_slope_gate_ok'))})",
        f"하단 돌파(참고용)({_fmt_bool(row.get('crossed_lower'))})",
    ]

    long_signal = bool(row.get('long_entry_signal'))

    mid_slope = row.get('mid_slope')
    ma_slope = row.get('ma_slope')
    bw_slope = row.get('bb_width_slope')

    def _fmt_float(val: object) -> str:
        try:
            return f"{float(val):.4f}"
        except (TypeError, ValueError):  # noqa: BLE001
            return "NaN"

    parts = [
        "・ 조건 통과 현황: " + ', '.join(checks),
        f"・ 최종 진입 신호: {'발생' if long_signal else '미발생'}",
        f"・ 중심선 기울기 { _fmt_float(mid_slope) } / 게이트 {gate_threshold:.4f}",
        f"・ EMA 기울기 Δ{ _fmt_float(ma_slope) }",
    ]
    mid_value = row.get('bb_mid')
    lower_value = row.get('bb_lower')
    if pd.notna(mid_value) and pd.notna(lower_value):
        parts.append(f"・ 밴드중앙 {mid_value:.2f}, 하단 {lower_value:.2f}, 종가 {row.get('close'):.2f}")
    if pd.notna(bw_slope):
        parts.append(f"・ 폭기울기 Δ{_fmt_float(bw_slope)}")
    return '\n'.join(parts)


def _answer_question(
    question: str,
    *,
    symbol: str,
    display_timeframe: str,
    market: str,
    minutes: int,
    candles_count: int,
    cfg: GeminiConfig,
    open_lots_path: Path,
    trade_log_path: Path,
    settings_text: str,
    private_client: Optional[UpbitClient],
    quote_currency: str,
    optuna_dir: Path,
    verify_dir: Path,
    run_cfg: dict,
) -> None:
    open_lots_df = _load_csv(open_lots_path, parse_dates=['entry_signal_time', 'entry_fill_time'])
    trades_df = _load_csv(trade_log_path, parse_dates=['entry_time', 'exit_time'])

    try:
        raw_candles = _fetch_candles_public(market, minutes=minutes, count=candles_count)
    except RuntimeError as exc:
        logger.warning('캔들 데이터를 가져오지 못했습니다: %s', exc)
        candles_df = pd.DataFrame()
    else:
        candles_df = candles_to_dataframe(raw_candles)

    enriched_df = _enrich_indicators(candles_df, run_cfg)
    gate_threshold = _mid_gate_threshold(run_cfg)
    entry_summary = _summarise_entry_row(enriched_df, gate_threshold=gate_threshold)

    cash_value = _fetch_cash_balance(private_client, quote_currency)
    optuna_text = _summarise_optuna(optuna_dir)
    verify_text = _summarise_verify(verify_dir)

    context = _build_context(
        candles=enriched_df,
        open_lots=open_lots_df,
        trades=trades_df,
        cash=cash_value,
        question=question,
        symbol=symbol,
        timeframe=display_timeframe,
        settings_text=settings_text,
        optuna_text=optuna_text,
        verify_text=verify_text,
        entry_summary=entry_summary,
    )

    logger.info('Gemini 모델 %s 에 질문을 전달합니다...', cfg.model)
    try:
        answer = call_gemini(context, cfg)
    except GeminiError as exc:
        print(f'Gemini 호출 실패: {exc}')
        return

    print('\n=== Gemini 응답 ===\n')
    print(answer)
    print()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="라이브 대시보드 Q&A (Gemini)")
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--candles', type=int, default=120, help='불러올 최신 캔들 수 (최대 500)')
    parser.add_argument('--model', type=str, default=None, help='Gemini 모델 이름 override')
    parser.add_argument('--temperature', type=float, default=None, help='생성 온도 override')
    parser.add_argument('--max-output', type=int, default=None, help='최대 토큰 수')
    parser.add_argument('--question', nargs='+', dest='question_option', help='시작하자마자 물어볼 질문')
    parser.add_argument('question_pos', nargs='*', help='시작하자마자 물어볼 질문 (위치 인수)')
    parser.add_argument('--once', action='store_true', help='초기 질문만 처리하고 종료합니다')
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s %(name)s: %(message)s')

    _load_env_file()

    config = load_config(Path(args.config))
    run_cfg = config['run']

    symbol = str(run_cfg.get('symbol', 'KRW-BTC'))
    timeframe_label = str(run_cfg.get('timeframe', '15m'))
    market = symbol

    timeframe_norm = timeframe_label.lower().strip()
    if timeframe_norm.endswith('m'):
        minutes = int(timeframe_norm.rstrip('m'))
    elif timeframe_norm.endswith('h'):
        minutes = int(timeframe_norm.rstrip('h')) * 60
    else:
        raise SystemExit(f'지원하지 않는 timeframe 형식입니다: {timeframe_label}')
    if minutes <= 0:
        raise SystemExit(f'잘못된 timeframe 값입니다: {timeframe_label}')

    open_lots_path = Path(run_cfg.get('open_lots_path', 'outputs/live/open_lots.csv'))
    trade_log_path = Path(run_cfg.get('trade_log_path', 'outputs/live/trades.csv'))
    quote_currency = market.split('-')[0]

    api_key = run_cfg.get('gemini_api_key') or getenv('GEMINI_API_KEY')
    if not api_key:
        raise SystemExit('GEMINI_API_KEY 환경 변수가 필요합니다.')

    gemini_model = args.model or run_cfg.get('gemini_model', 'gemini-2.0-flash')
    temperature = args.temperature if args.temperature is not None else run_cfg.get('gemini_temperature', 0.2)
    max_output = args.max_output if args.max_output is not None else run_cfg.get('gemini_max_output_tokens')
    max_trades = int(run_cfg.get('gemini_max_trades', 5))

    candles_count = max(10, min(500, int(args.candles)))

    cfg = GeminiConfig(
        api_key=api_key,
        model=gemini_model,
        temperature=float(temperature),
        max_output_tokens=None if max_output is None else int(max_output),
        max_trades=max_trades,
        language='ko',
    )

    settings_text = _summarise_settings(run_cfg)
    optuna_dir = Path(run_cfg.get('optuna_output_dir', 'outputs/optuna'))
    verify_dir = Path(run_cfg.get('verify_output_dir', 'outputs/verify_trial'))

    try:
        private_client = UpbitClient()
    except RuntimeError:
        private_client = None

    tokens: List[str] = []
    if args.question_option:
        tokens.extend(args.question_option)
    if args.question_pos:
        tokens.extend(args.question_pos)
    initial_question = ' '.join(tokens) if tokens else None

    if args.once:
        if not initial_question:
            parser.error('--once 사용 시 질문을 입력해 주세요.')
        _answer_question(
            initial_question,
            symbol=symbol,
            display_timeframe=timeframe_label,
            market=market,
            minutes=minutes,
            candles_count=candles_count,
            cfg=cfg,
            open_lots_path=open_lots_path,
            trade_log_path=trade_log_path,
            settings_text=settings_text,
            private_client=private_client,
            quote_currency=quote_currency,
            optuna_dir=optuna_dir,
            verify_dir=verify_dir,
            run_cfg=run_cfg,
        )
        return 0

    if initial_question:
        _answer_question(
            initial_question,
            symbol=symbol,
            display_timeframe=timeframe_label,
            market=market,
            minutes=minutes,
            candles_count=candles_count,
            cfg=cfg,
            open_lots_path=open_lots_path,
            trade_log_path=trade_log_path,
            settings_text=settings_text,
            private_client=private_client,
            quote_currency=quote_currency,
            optuna_dir=optuna_dir,
            verify_dir=verify_dir,
            run_cfg=run_cfg,
        )

    print('\n대화형 모드입니다. 질문을 입력하고 Enter를 누르세요. 종료하려면 exit/quit 또는 Ctrl+C.\n')

    while True:
        try:
            user_input = input('질문> ').strip()
        except (KeyboardInterrupt, EOFError):
            print('\n종료합니다.')
            break
        if not user_input:
            continue
        if user_input.lower() in {'exit', 'quit', '종료'}:
            break
        _answer_question(
            user_input,
            symbol=symbol,
            display_timeframe=timeframe_label,
            market=market,
            minutes=minutes,
            candles_count=candles_count,
            cfg=cfg,
            open_lots_path=open_lots_path,
            trade_log_path=trade_log_path,
            settings_text=settings_text,
            private_client=private_client,
            quote_currency=quote_currency,
            optuna_dir=optuna_dir,
            verify_dir=verify_dir,
            run_cfg=run_cfg,
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
