#!/usr/bin/env bash
set -euo pipefail

# Config
ENV_NAME="${ENV_NAME:-LASA1M}"
CONDA_ROOT="${CONDA_ROOT:-/root/csz/code/Base}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LASA_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TP_DIR="$LASA_ROOT/ThirdParty"
REPO_DIR="$TP_DIR/FLUX-Controlnet-Inpainting"

echo "[setup] Target conda env: $ENV_NAME"
echo "[setup] Conda root: $CONDA_ROOT"

# Install Python deps into LASA1M conda env if possible
if [ -x "$CONDA_ROOT/bin/conda" ]; then
  echo "[setup] Installing dependencies into conda env '$ENV_NAME'"
  PIP_NO_USER=1 "$CONDA_ROOT/bin/conda" run -n "$ENV_NAME" python -m pip install --no-user -r "$LASA_ROOT/requirements_flux_inpaint.txt"
else
  echo "[warn] conda not found at $CONDA_ROOT; installing with current python"
  python -m pip install -r "$LASA_ROOT/requirements_flux_inpaint.txt"
fi

# Clone FLUX repo into ThirdParty if missing
if [ ! -d "$REPO_DIR/.git" ]; then
  echo "[setup] Cloning FLUX-Controlnet-Inpainting into $REPO_DIR"
  mkdir -p "$TP_DIR"
  git clone https://github.com/alimama-creative/FLUX-Controlnet-Inpainting.git "$REPO_DIR"
else
  echo "[setup] FLUX-Controlnet-Inpainting already present at $REPO_DIR"
fi

cat << NOTE

Done.

Next steps:
- Ensure you have access to Hugging Face model black-forest-labs/FLUX.1-dev (accept license).
- Optionally run (inside LASA1M env):
  conda run -n $ENV_NAME huggingface-cli login
- Run the test script with ModelScope (inside LASA1M env):
  USE_MODELSCOPE=1 conda run -n $ENV_NAME python Lasa1M/ForTest/script/test_multiagent_amodel2.py --image /path/to/your.png --size 1024

NOTE
