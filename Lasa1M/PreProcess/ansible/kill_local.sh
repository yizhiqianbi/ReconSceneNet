#!/bin/bash
# 快速杀死本机所有 LASA1M 相关进程

set -e

CONDA_ROOT="/root/csz/code/Base"
ENV_NAME="LASA1M"
PYTHON_PATH="${CONDA_ROOT}/envs/${ENV_NAME}/bin/python"

echo "🔫 Killing all LASA1M processes..."
echo "=" * 60

# 1. 先温和地杀主进程
echo "📍 Step 1: Gracefully killing pipeline.py..."
pkill -f "pipeline.py" || true

# 2. 杀所有 LASA1M Python 进程
echo "📍 Step 2: Killing all LASA1M Python processes..."
pkill -f "${PYTHON_PATH}" || true

# 3. 等待进程退出
echo "⏳ Waiting 2 seconds for processes to exit..."
sleep 2

# 4. 强制杀死所有残留的 multiprocessing spawn 子进程
echo "📍 Step 3: Force killing multiprocessing children..."
pkill -9 -f "multiprocessing.spawn" || true
pkill -9 -f "${PYTHON_PATH}" || true

# 5. 再次等待
sleep 1

# 6. 最终确认：杀死所有相关进程
echo "📍 Step 4: Final cleanup..."
ps aux | grep "${PYTHON_PATH}" | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true

echo ""
echo "=" * 60
echo "✅ Kill commands executed"
echo ""

# 验证
REMAINING=$(ps aux | grep "${PYTHON_PATH}" | grep -v grep | wc -l)
if [ $REMAINING -gt 0 ]; then
    echo "⚠️  Warning: $REMAINING processes still running:"
    ps aux | grep "${PYTHON_PATH}" | grep -v grep | head -20
    echo ""
    echo "Run again if needed: bash $0"
else
    echo "✨ All LASA1M processes successfully killed!"
fi

echo "=" * 60


