#!/usr/bin/env bash
set -euo pipefail

# 可通过环境变量覆盖默认值
CONDA_ROOT="${CONDA_ROOT:-/root/csz/code/Base}"
SHELL_NAME="${SHELL_NAME:-bash}"
ENV_YML="${ENV_YML:-/root/csz/code/Lasa1M/PreProcess/ansible/environment.yml}"
ENV_NAME="${ENV_NAME:-LASA1M}"

echo "[+] CONDA_ROOT=${CONDA_ROOT}"

# 0) 校验安装路径
if [ ! -x "${CONDA_ROOT}/bin/conda" ]; then
  echo "[!] 未找到 ${CONDA_ROOT}/bin/conda，请检查 CONDA_ROOT" >&2
  exit 1
fi

# 1) 清理历史残留并修正路径
if [ -f "${HOME}/.bashrc" ]; then
  sed -i '/# >>> conda initialize >>>/,/# <<< conda initialize <<</d' "${HOME}/.bashrc" || true
  sed -i 's#/root/csz/code/Base#/root/csz/code/Anaconda3#g' "${HOME}/.bashrc" || true
fi

# 2) 注入当前会话（优先 hook，退回 conda.sh）
if ! command -v conda >/dev/null 2>&1; then
  eval "$("${CONDA_ROOT}/bin/conda" shell.${SHELL_NAME} hook 2>/dev/null)" || \
  { [ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ] && source "${CONDA_ROOT}/etc/profile.d/conda.sh"; } || true
fi

# 确保脚本中也能直接调用 conda 可执行
export PATH="${CONDA_ROOT}/bin:${PATH}"

# 3) 写入持久化 init（幂等）
"${CONDA_ROOT}/bin/conda" init "${SHELL_NAME}" >/dev/null 2>&1 || true

# 4) 基础配置
conda config --set auto_activate_base true || true
conda config --add channels conda-forge || true
conda config --set channel_priority flexible || true

# 5) 激活 base 验证
set +u
conda activate base || true
set -u

conda --version || true
which conda || true

# 6) 可选：创建/更新并激活项目环境
if [ -f "${ENV_YML}" ]; then
  if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    conda activate "${ENV_NAME}"
    conda env update -f "${ENV_YML}" --prune
  else
    conda env create -f "${ENV_YML}" -n "${ENV_NAME}"
    conda activate "${ENV_NAME}"
  fi
fi

conda info --envs || true
echo "[✓] Conda 批量配置完成。"


