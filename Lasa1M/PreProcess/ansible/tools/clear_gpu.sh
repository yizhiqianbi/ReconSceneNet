#!/usr/bin/env bash
set -euo pipefail

# Clear GPU memory on all targets by killing processes using GPUs.
# Usage:
#   bash tools/clear_gpu.sh [limit] [forks]
# Example:
#   bash tools/clear_gpu.sh           # all targets, -f 10
#   bash tools/clear_gpu.sh 4090-01 4 # single host, -f 4

LIMIT="${1:-}"
FORKS="${2:-10}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANSIBLE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
INVENTORY="${ANSIBLE_DIR}/inventory/hosts.ini"

CMD=(ansible -i "$INVENTORY" targets -f "$FORKS" -vv -m shell -a '
set -euo pipefail
# kill all pids reported by nvidia-smi (compute apps)
PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d " ") || true
for p in $PIDS; do kill -9 "$p" 2>/dev/null || true; done
# also try common offenders by name
pkill -f "Base/envs/LASA1M/bin/python" 2>/dev/null || true
pkill -f "python" 2>/dev/null || true
pkill -f "blender" 2>/dev/null || true
sleep 1
nvidia-smi || true')

if [[ -n "$LIMIT" ]]; then
  CMD+=(-l "$LIMIT")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"

