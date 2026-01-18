from __future__ import annotations

import logging
import os
from typing import Optional

import requests
from dotenv import load_dotenv


load_dotenv()
logger = logging.getLogger("telegram")


def _get_telegram_config() -> Optional[tuple[str, str]]:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        logger.warning("telegram: 설정 안 됨 (TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID)")
        return None
    return token, chat_id


def get_telegram_config() -> Optional[tuple[str, str]]:
    return _get_telegram_config()


def fetch_updates(offset: int | None = None, timeout: int = 0) -> list[dict]:
    config = _get_telegram_config()
    if not config:
        return []
    token, _ = config
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    params: dict[str, object] = {"timeout": timeout}
    if offset is not None:
        params["offset"] = offset
    try:
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
    except requests.RequestException as exc:
        logger.warning("telegram: 업데이트 조회 실패 (%s)", exc)
        return []
    if not isinstance(data, dict) or not data.get("ok"):
        return []
    result = data.get("result", [])
    return result if isinstance(result, list) else []


def send_message(text: str) -> None:
    if not text:
        return
    config = _get_telegram_config()
    if not config:
        return
    token, chat_id = config
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunk_size = 4000
    for start in range(0, len(text), chunk_size):
        chunk = text[start:start + chunk_size]
        try:
            requests.post(url, data={"chat_id": chat_id, "text": chunk}, timeout=10)
            logger.info("telegram: 메시지 전송 완료 (len=%d)", len(chunk))
        except requests.RequestException as exc:
            logger.warning("telegram: 전송 실패 (%s)", exc)


def send_photo(image_path: str, caption: str | None = None, timeout_sec: int = 8) -> bool:
    config = _get_telegram_config()
    if not config:
        return False
    if not os.path.exists(image_path):
        logger.warning("telegram: 이미지 파일 없음 (%s)", image_path)
        return False
    token, chat_id = config
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    data = {"chat_id": chat_id}
    if caption:
        data["caption"] = caption
    try:
        with open(image_path, "rb") as handle:
            resp = requests.post(url, data=data, files={"photo": handle}, timeout=timeout_sec)
        if not resp.ok:
            logger.warning("telegram: 이미지 전송 실패 (status=%s)", resp.status_code)
            if caption:
                send_message(caption)
            return False
        logger.info("telegram: 이미지 전송 완료 (path=%s)", image_path)
        return True
    except requests.RequestException as exc:
        logger.warning("telegram: 이미지 전송 실패 (%s)", exc)
        if caption:
            send_message(caption)
        return False
