from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.telegram_sender import send_message, send_photo  # noqa: E402


def _collect_images(run_dir: Path) -> list[Path]:
    preferred = [
        run_dir / "latest_diagnosis.png",
        run_dir / "latest_equity_curve.png",
    ]
    images = [path for path in preferred if path.exists()]
    other_png = sorted(path for path in run_dir.glob("*.png") if path not in images)
    other_jpeg = sorted(path for path in run_dir.glob("*.jpeg") if path not in images)
    other_jpg = sorted(path for path in run_dir.glob("*.jpg") if path not in images)
    others = other_png + other_jpeg + other_jpg
    return images + others


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python src/tools/send_manual_report.py <run_dir>")
        return 2

    run_dir = Path(sys.argv[1]).expanduser().resolve()
    msg_path = run_dir / "telegram_msg.txt"
    if not msg_path.exists():
        print(f"telegram_msg.txt not found: {msg_path}")
        return 1

    message = msg_path.read_text(encoding="utf-8").strip()
    if not message:
        print(f"telegram_msg.txt is empty: {msg_path}")
        return 1

    send_message(message)
    for image_path in _collect_images(run_dir):
        send_photo(str(image_path))

    print(f"Sent telegram report for {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
