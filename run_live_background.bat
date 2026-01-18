#!/usr/bin/env bash
set -euo pipefail
LOG_DIR="outputs/live"
mkdir -p "$LOG_DIR"
if [ -f ".venv/bin/activate" ]; then
  source ".venv/bin/activate"
fi
nohup python -m src.run_live > "$LOG_DIR/live.log" 2>&1 &
echo "started: tail -f $LOG_DIR/live.log"
