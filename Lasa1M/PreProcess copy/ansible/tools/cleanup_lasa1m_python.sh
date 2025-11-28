#!/usr/bin/env bash
set -euo pipefail

echo "=== Before cleanup (LASA1M env python) ==="
pgrep -af "/envs/LASA1M/bin/python" || true

mapfile -t PIDS < <(pgrep -f "/envs/LASA1M/bin/python" || true)
if [ "${#PIDS[@]}" -gt 0 ]; then
  echo "Sending SIGTERM to: ${PIDS[*]}"
  kill "${PIDS[@]}" || true
  sleep 2
  for p in "${PIDS[@]}"; do
    pkill -P "$p" || true
  done
fi

mapfile -t REM < <(pgrep -f "/envs/LASA1M/bin/python" || true)
if [ "${#REM[@]}" -gt 0 ]; then
  echo "Sending SIGKILL to: ${REM[*]}"
  kill -9 "${REM[@]}" || true
fi

echo "=== After cleanup (LASA1M env python) ==="
pgrep -af "/envs/LASA1M/bin/python" || true

