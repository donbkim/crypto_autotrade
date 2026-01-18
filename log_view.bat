#!/usr/bin/env bash
set -euo pipefail
LOG_FILE="outputs/live/live.log"
if [ ! -f "$LOG_FILE" ]; then
  echo "log not found: $LOG_FILE"
  exit 1
fi
tail -f "$LOG_FILE"
