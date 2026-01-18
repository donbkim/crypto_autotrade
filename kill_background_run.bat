#!/usr/bin/env bash
set -euo pipefail
pkill -f "python.*src.run_live" || true
echo "stopped"
