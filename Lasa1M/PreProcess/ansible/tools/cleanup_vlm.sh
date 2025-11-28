#!/usr/bin/env bash
set -euo pipefail

echo "=== Before cleanup:"
pgrep -af "pipeline.py.*--stages.*vlm" || true
pgrep -af "pipeline.py.*--stages.*vlm_fixture" || true
pgrep -af "stage_vlm\.py" || true
pgrep -af "stage_vlm_fixture\.py" || true

pkill -f "pipeline.py.*--stages.*vlm" || true
pkill -f "pipeline.py.*--stages.*vlm_fixture" || true
pkill -f "stage_vlm\.py" || true
pkill -f "stage_vlm_fixture\.py" || true

for p in $(pgrep -f "pipeline.py.*--stages.*vlm" || true); do pkill -P "$p" || true; done
for p in $(pgrep -f "pipeline.py.*--stages.*vlm_fixture" || true); do pkill -P "$p" || true; done

echo "=== After cleanup:"
pgrep -af "pipeline.py.*--stages.*vlm" || true
pgrep -af "pipeline.py.*--stages.*vlm_fixture" || true
pgrep -af "stage_vlm\.py" || true
pgrep -af "stage_vlm_fixture\.py" || true

