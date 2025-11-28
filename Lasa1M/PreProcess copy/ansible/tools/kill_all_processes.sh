#!/usr/bin/env bash
set -euo pipefail

# Kill all related processes locally and on all targets:
# - ansible-playbook (controller + remote if any)
# - pipeline.py
# - LASA1M env python processes (Base/envs/LASA1M/bin/python)
# - GPU compute apps (via nvidia-smi)
# - blender (if present)
# Usage:
#   bash tools/kill_all_processes.sh [limit] [forks]

LIMIT="${1:-}"
FORKS="${2:-10}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANSIBLE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
INVENTORY="${ANSIBLE_DIR}/inventory/hosts.ini"

echo "== Local: stop ansible-playbook & pipeline =="
pkill -f 'ansible-playbook' 2>/dev/null || true
pkill -f 'Lasa1M/PreProcess/ansible/pipeline.py' 2>/dev/null || true
pkill -f 'pipeline.py' 2>/dev/null || true
pkill -f '/Base/envs/LASA1M/bin/python' 2>/dev/null || true
sleep 1
pgrep -af 'ansible-playbook|pipeline.py|Base/envs/LASA1M/bin/python' || echo "[local] no matching processes"

echo "== Remote: kill processes on targets =="
KILL_CMD='\
set -euo pipefail; \
# Kill pipeline and common runners\
pkill -f "Lasa1M/PreProcess/ansible/pipeline.py" 2>/dev/null || true; \
pkill -f "pipeline.py" 2>/dev/null || true; \
pkill -f "ansible-playbook" 2>/dev/null || true; \
# Kill LASA1M env python and common offenders\
pkill -f "/Base/envs/LASA1M/bin/python" 2>/dev/null || true; \
pkill -f "blender" 2>/dev/null || true; \
# Kill GPU compute apps by pid\
PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d " ") || true; \
for p in $PIDS; do kill -9 "$p" 2>/dev/null || true; done; \
sleep 1; \
nvidia-smi || true; \
pgrep -af "pipeline.py|Base/envs/LASA1M/bin/python|ansible-playbook|blender" 2>/dev/null || true'

CMD=(ansible -i "$INVENTORY" targets -f "$FORKS" -vv -m shell -a "$KILL_CMD")
if [[ -n "$LIMIT" ]]; then
  CMD+=(-l "$LIMIT")
fi
echo "Running: ${CMD[*]}"
"${CMD[@]}"

echo "Done."

