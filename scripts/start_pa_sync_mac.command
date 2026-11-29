#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

if [ -x "$REPO_DIR/.venv/bin/python" ]; then
  PY="$REPO_DIR/.venv/bin/python"
elif [ -x "$REPO_DIR/venv/bin/python" ]; then
  PY="$REPO_DIR/venv/bin/python"
else
  PY="$(command -v python3)"
fi

echo "正在启动 PA_Agent 本地同步助手..."
echo "Python 路径: $PY"
"$PY" "$REPO_DIR/scripts/local_txt_sync_helper.py" "$@"
