from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from datetime import datetime, timezone

import requests

BACKTEST_MODE = True


def _load_env_file(env_path: str = ".env") -> None:
    path = Path(env_path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")  # 간단한 env 파서
        if key and key not in os.environ:
            os.environ[key] = value


_load_env_file()


@dataclass
class TelegramBot:
    token: str = os.environ.get("TELEGRAM_BOT_TOKEN", "") or os.environ.get("TELEGRAM_TOKEN", "")
    chat_id: str = os.environ.get("TELEGRAM_CHAT_ID", "")
    backtest_mode: bool = BACKTEST_MODE

    def send_message(self, msg: str) -> None:
        if self.backtest_mode:
            print(f"[TELEGRAM MOCK] {msg}")
            return
        if not self.token or not self.chat_id:
            print(
                "[TELEGRAM ERROR] 환경변수 TELEGRAM_BOT_TOKEN(또는 TELEGRAM_TOKEN) 또는 "
                "TELEGRAM_CHAT_ID가 비어있습니다."
            )
            return
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        payload = {"chat_id": self.chat_id, "text": msg}
        try:
            requests.post(url, data=payload, timeout=10)
        except requests.RequestException as exc:
            print(f"[TELEGRAM ERROR] {exc}")

    def send_photo(self, image_path: str, caption: str = "") -> None:
        if self.backtest_mode:
            preview_path = Path("outputs") / "dbband_V1" / "debug_chart_preview.png"
            try:
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, preview_path)
            except OSError as exc:
                print(f"[TELEGRAM ERROR] 미리보기 저장 실패: {exc}")
            print(f"[TELEGRAM PREVIEW] {caption}")
            return
        if not self.token or not self.chat_id:
            print(
                "[TELEGRAM ERROR] 환경변수 TELEGRAM_BOT_TOKEN(또는 TELEGRAM_TOKEN) 또는 "
                "TELEGRAM_CHAT_ID가 비어있습니다."
            )
            return
        url = f"https://api.telegram.org/bot{self.token}/sendPhoto"
        try:
            with open(image_path, "rb") as handle:
                files = {"photo": handle}
                data = {"chat_id": self.chat_id, "caption": caption}
                requests.post(url, data=data, files=files, timeout=30)
        except (OSError, requests.RequestException) as exc:
            print(f"[TELEGRAM ERROR] 사진 전송 실패: {exc}")

    def send_chart(self, image_path: str, title: str, stats: dict) -> None:
        lines = [title]
        if "return" in stats:
            lines.append(f"수익률: {stats['return']}")
        if "win_rate" in stats:
            lines.append(f"승률: {stats['win_rate']}")
        if "mdd" in stats:
            lines.append(f"MDD: {stats['mdd']}")
        caption = "\n".join(lines)
        self.send_photo(image_path, caption=caption)

    def send_summary_report(self, text: str) -> None:
        if self.backtest_mode:
            print(f"[TELEGRAM PREVIEW] {text}")
            return
        self.send_message(text)

    def send_chart_gallery(self, images: list[tuple[str, str]]) -> None:
        for image_path, title in images:
            self.send_photo(image_path, caption=title)
