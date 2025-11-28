#!/usr/bin/env bash
set -euo pipefail

# Periodically report VLM progress across all targets (via ansible).
# Usage:
#   bash tools/report_vlm_progress.sh [out_dir_name] [interval_sec] [scenes_dir]
# Defaults:
#   out_dir_name   = vlm_eval_sam2
#   interval_sec   = 120
#   scenes_dir     = ~/public-data/CA-1M/by_obj_id/train_scenes

OUT_DIR_NAME="${1:-vlm_eval_sam2}"
INTERVAL="${2:-120}"
SCENES_DIR="${3:-~/public-data/CA-1M/by_obj_id/train_scenes}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
INV="${ANS_DIR}/inventory/hosts.ini"
LOG="${ANS_DIR}/../../../../ans_vlm_progress_${OUT_DIR_NAME}.log"

echo "[report] out_dir=${OUT_DIR_NAME} interval=${INTERVAL}s scenes_dir=${SCENES_DIR}" | tee -a "$LOG"

# Build remote scenes path expression (handle leading ~)
REMOTE_SCENES="${SCENES_DIR}"
if [[ "${SCENES_DIR}" == ~/* ]]; then
  REMOTE_SCENES="\$HOME/${SCENES_DIR#~/}"
fi

while true; do
  TS=$(date -Iseconds)
  {
    echo "\n=== ${TS} ==="
    echo "Counts per host (json files):"
    ansible -i "$INV" targets -f 10 -m shell -a \
      "bash -lc 'echo \$(hostname) \$(find ${REMOTE_SCENES} -type f -path \"*/${OUT_DIR_NAME}/masked_image_score/*.json\" | wc -l)'" 2>&1
    echo "Running vlm pipelines (per host):"
    ansible -i "$INV" targets -f 10 -m shell -a \
      "bash -lc 'pgrep -af \"pipeline.py.*--stages[ =,]*vlm\" || true'" 2>&1
  } | tee -a "$LOG"
  sleep "$INTERVAL"
done
