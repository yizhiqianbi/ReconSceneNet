#!/usr/bin/env bash
set -euo pipefail

# Stop local/remote ansible & pipeline, then clean recent VLM outputs under train_scenes.
# Usage:
#   bash tools/stop_and_clean_vlm.sh [scenes_root]
# Default scenes_root:
#   /root/csz/public-data/CA-1M/by_obj_id/train_scenes

SCENES_ROOT="${1:-/root/csz/public-data/CA-1M/by_obj_id/train_scenes}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANSIBLE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "== Local: stop ansible-playbook for site_vlm =="
if [[ -f "/root/csz/code/ans_run_vlm_sam_mask.pid" ]]; then
  echo "Killing pid $(cat /root/csz/code/ans_run_vlm_sam_mask.pid)" || true
  kill "$(cat /root/csz/code/ans_run_vlm_sam_mask.pid)" 2>/dev/null || true
fi
pkill -f 'ansible-playbook.*site_vlm.yml' 2>/dev/null || true
sleep 1
pgrep -af 'ansible-playbook.*site_vlm.yml' >/dev/null && echo "[warn] local ansible still running" || echo "local ansible cleared"

echo "== Remote: stop pipeline.py on targets =="
INVENTORY="${ANSIBLE_DIR}/inventory/hosts.ini"
pushd "${ANSIBLE_DIR}" >/dev/null
ansible -i "$INVENTORY" targets -f 10 -vv -m shell -a 'pkill -f "pipeline.py" || true; sleep 1; pgrep -af pipeline.py || true' || true
popd >/dev/null

echo "== Clean outputs under: ${SCENES_ROOT} =="
if [[ -d "$SCENES_ROOT" ]]; then
  echo "Before counts:"
  echo -n "  vlm_eval_sam_mask: "; find "$SCENES_ROOT" -type d -name 'vlm_eval_sam_mask' | wc -l
  echo -n "  vlm_eval_sam2:    "; find "$SCENES_ROOT" -type d -name 'vlm_eval_sam2' | wc -l
  # Remove
  find "$SCENES_ROOT" -type d -name 'vlm_eval_sam_mask' -print0 | xargs -0 -r rm -rf
  find "$SCENES_ROOT" -type d -name 'vlm_eval_sam2' -print0 | xargs -0 -r rm -rf
  echo "After counts:"
  echo -n "  vlm_eval_sam_mask: "; find "$SCENES_ROOT" -type d -name 'vlm_eval_sam_mask' | wc -l
  echo -n "  vlm_eval_sam2:    "; find "$SCENES_ROOT" -type d -name 'vlm_eval_sam2' | wc -l
else
  echo "[warn] scenes_root not found: ${SCENES_ROOT}"
fi

echo "Done."

