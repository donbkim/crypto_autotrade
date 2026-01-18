from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd
import requests


GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiError(RuntimeError):
    """Raised when the Gemini API call fails or returns an unusable response."""


@dataclass
class GeminiConfig:
    api_key: str
    model: str = "gemini-2.0-flash"
    temperature: float = 0.2
    max_output_tokens: Optional[int] = None
    max_trades: int = 5
    language: str = "ko"


def _normalise_timestamp(value: object) -> str:
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return "NaT"
        if value.tzinfo is not None:
            return value.tz_convert("UTC").isoformat()
        return value.tz_localize("UTC").isoformat()
    if value is None:
        return "None"
    return str(value)


def _format_trade_rows(trades: pd.DataFrame, max_rows: int) -> str:
    if trades.empty:
        return "(거래가 실행되지 않았습니다.)"
    working = trades.copy()
    if "pnl" in working.columns:
        working["abs_pnl"] = working["pnl"].abs()
        working = working.sort_values("abs_pnl", ascending=False)
    else:
        working = working.sort_index()
    rows: List[str] = []
    for _, row in working.head(max_rows).iterrows():
        pnl = row.get("pnl")
        pnl_fmt = f"{pnl:.2f}" if isinstance(pnl, (int, float)) else str(pnl)
        rows.append(
            "- "
            + ", ".join(
                [
                    f"진입: {_normalise_timestamp(row.get('entry_time'))}",
                    f"청산: {_normalise_timestamp(row.get('exit_time'))}",
                    f"포지션: {row.get('side')}",
                    f"수익: {pnl_fmt}",
                ]
            )
        )
    return "\n".join(rows)


def build_prompt(summary: Dict[str, object], trades: pd.DataFrame, *, symbol: str, timeframe: str, strategy: str, cfg: GeminiConfig) -> str:
    trades_block = _format_trade_rows(trades, cfg.max_trades)
    metrics_lines = [f"- {k}: {v}" for k, v in summary.items()]
    metrics_text = "\n".join(metrics_lines) if metrics_lines else "(요약 지표 없음)"
    language_hint = "한국어" if cfg.language.lower().startswith("ko") else "English"
    return (
        f"You are a quantitative trading coach. Review the following backtest and provide a concise assessment in {language_hint}.\n\n"
        f"자산: {symbol}\n타임프레임: {timeframe}\n전략: {strategy}\n\n핵심 지표:\n{metrics_text}\n\n대표 거래:\n{trades_block}\n\n"
        "답변 형식:\n1) 총평 한 문단\n2) 긍정적인 포인트 2~3개 불릿\n3) 개선 또는 주의사항 2~3개 불릿\n4) 추가 실험 아이디어 한 문장."
    )


def call_gemini(prompt: str, cfg: GeminiConfig) -> str:
    url = GEMINI_API_URL.format(model=cfg.model)
    params = {"key": cfg.api_key}
    gen_config: Dict[str, object] = {"temperature": cfg.temperature}
    if cfg.max_output_tokens is not None:
        gen_config["maxOutputTokens"] = cfg.max_output_tokens
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": gen_config,
    }
    try:
        response = requests.post(url, params=params, json=payload, timeout=30)
    except requests.RequestException as exc:
        raise GeminiError(f"Gemini API 요청 실패: {exc}") from exc
    if response.status_code >= 400:
        raise GeminiError(f"Gemini API 오류: HTTP {response.status_code} - {response.text[:200]}")
    data = response.json()
    candidates = data.get("candidates") or []
    for cand in candidates:
        content = cand.get("content") or {}
        parts = content.get("parts") or []
        for part in parts:
            text = part.get("text")
            if text:
                return text.strip()
    raise GeminiError("Gemini 응답에서 텍스트를 찾을 수 없습니다.")


def review_backtest(summary: Dict[str, object], trades: pd.DataFrame, *, symbol: str, timeframe: str, strategy: str, cfg: GeminiConfig) -> str:
    prompt = build_prompt(summary, trades, symbol=symbol, timeframe=timeframe, strategy=strategy, cfg=cfg)
    return call_gemini(prompt, cfg)
