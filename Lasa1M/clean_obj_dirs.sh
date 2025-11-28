#!/usr/bin/env bash

# Removes specific subdirectories for every object under each train scene.
# Edit ROOT_DIR if you need to target a different dataset root.
# Uses parallel deletion via xargs; override JOBS env var to tune concurrency.

set -euo pipefail

ROOT_DIR="/root/csz/public-data/CA-1M/by_obj_id/train_scenes"
TARGET_DIRS=(
  "center_crop"
  "center_crop_sr"
  "output_sr"
  "sam_mask"
  "vlm_eval_sam_mask"
  "wide"
)

if command -v nproc >/dev/null 2>&1; then
  DEFAULT_JOBS="$(nproc)"
else
  DEFAULT_JOBS=4
fi
JOBS="${JOBS:-${DEFAULT_JOBS}}"

FIND_EXPR=()
for dir in "${TARGET_DIRS[@]}"; do
  FIND_EXPR+=( -name "${dir}" -o )
done
# Remove trailing -o inserted by loop.
unset 'FIND_EXPR[${#FIND_EXPR[@]}-1]'

find "${ROOT_DIR}" -mindepth 4 -maxdepth 4 -type d \( "${FIND_EXPR[@]}" \) -print0 |
  xargs -0 -r -n 1 -P "${JOBS}" bash -c 'for path in "$@"; do echo "Removing ${path}"; rm -rf -- "${path}"; done' _

echo "Done."
