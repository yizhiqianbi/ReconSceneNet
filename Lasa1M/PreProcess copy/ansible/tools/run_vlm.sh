#!/usr/bin/env bash
set -euo pipefail

# Minimal wrapper to run VLM with selectable mask source on all targets.
# Usage:
#   bash tools/run_vlm.sh <mask_source> [limit] [forks]
# Examples:
#   bash tools/run_vlm.sh sam_mask                    # all hosts, -f 10
#   bash tools/run_vlm.sh sam_mask_sam2 4090-01 4     # limit to one host, -f 4

MASK_SRC="${1:-}"
LIMIT="${2:-}"           # optional ansible -l limit
FORKS="${3:-10}"         # ansible -f concurrency (default 10)

if [[ -z "$MASK_SRC" ]]; then
  echo "Usage: bash tools/run_vlm.sh <mask_source> [limit] [forks]" >&2
  exit 1
fi

# Derive output directory name for clarity
case "$MASK_SRC" in
  sam_mask) OUT_DIR="vlm_eval_sam_mask" ;;
  sam_mask_sam2) OUT_DIR="vlm_eval_sam2" ;;
  *) OUT_DIR="vlm_eval_${MASK_SRC}" ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANSIBLE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Try activate env (best-effort, mirrors role tasks)
if [[ -f "/root/csz/code/Base/bin/conda" ]]; then
  eval "$('/root/csz/code/Base/bin/conda' shell.bash hook 2>/dev/null)" || true
elif [[ -f "/root/csz/code/Base/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "/root/csz/code/Base/etc/profile.d/conda.sh" || true
fi
conda env list >/dev/null 2>&1 && conda activate LASA1M 2>/dev/null || true

INVENTORY="${ANSIBLE_DIR}/inventory/hosts.ini"
PLAYBOOK="${ANSIBLE_DIR}/site_vlm.yml"
SCENES_DIR="~/public-data/CA-1M/by_obj_id/train_scenes"

CMD=(ansible-playbook -i "$INVENTORY" "$PLAYBOOK" -f "$FORKS" -vv \
  -e "vlm_scenes_dir=${SCENES_DIR} vlm_mask_source=${MASK_SRC} vlm_out_dir_name=${OUT_DIR}")

if [[ -n "$LIMIT" ]]; then
  CMD+=(-l "$LIMIT")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"

