#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_SYSTEMD_DIR="${HOME}/.config/systemd/user"

mkdir -p "${USER_SYSTEMD_DIR}"
cp "${SRC_DIR}/systemd/dbband_daily_grid.service" "${USER_SYSTEMD_DIR}/"
cp "${SRC_DIR}/systemd/dbband_daily_grid.timer" "${USER_SYSTEMD_DIR}/"

systemctl --user daemon-reload
systemctl --user enable --now dbband_daily_grid.timer
systemctl --user list-timers | rg dbband_daily_grid || systemctl --user list-timers
