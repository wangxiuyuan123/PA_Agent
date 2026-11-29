#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "========================================================"
echo "  PA_Agent V9.0-FROZEN 一键安装脚本 (macOS)"
echo "========================================================"

# 自动尝试常见 PyCharm 目录，找不到则让用户拖入项目文件夹
TARGET=""
for cand in "$HOME/PycharmProjects/PA_Agent" "$HOME/Projects/PA_Agent" "$HOME/Desktop/PA_Agent"; do
  if [ -d "$cand/pa_agent" ]; then
    TARGET="$cand"
    break
  fi
done

if [ -z "$TARGET" ]; then
  echo "请把你的本地 PA_Agent 项目文件夹拖入此窗口，然后按回车："
  read -r TARGET
  TARGET="${TARGET//\ / }"
  TARGET="${TARGET#'}"
  TARGET="${TARGET%'}"
  TARGET="${TARGET#"}"
  TARGET="${TARGET%"}"
  TARGET="$(echo "$TARGET" | sed 's/[[:space:]]*$//')"
fi

if [ ! -d "$TARGET/pa_agent" ]; then
  echo "[错误] 未在 $TARGET 找到 pa_agent 目录，已取消安装。"
  read -n 1 -s -r -p "按任意键关闭..."
  exit 1
fi

echo "目标项目路径: $TARGET"
BACKUP_DIR="$TARGET/.v9_frozen_backup_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR/pa_agent/ai" "$BACKUP_DIR/tests" "$TARGET/pa_agent/ai" "$TARGET/tests"

for rel in \
  "pa_agent/ai/brooks_cycle_engine.py" \
  "pa_agent/ai/trend_context.py" \
  "pa_agent/ai/signal_bar_prefilter.py" \
  "pa_agent/ai/local_cycle_forecast.py" \
  "tests/test_brooks_cycle_engine.py"; do
  if [ -f "$TARGET/$rel" ]; then
    cp "$TARGET/$rel" "$BACKUP_DIR/$rel"
  fi
  cp "$SCRIPT_DIR/$rel" "$TARGET/$rel"
  echo "  [已写入] $rel"
done

echo ""
echo "旧文件已备份至: $BACKUP_DIR"
echo "正在运行 10 项封板单元测试..."
cd "$TARGET"
PYTHONPATH=. python3 -m unittest tests/test_brooks_cycle_engine.py -v
echo ""
echo "========================================================"
echo "  安装与 10/10 封板单测全部通过！"
echo "  如需打 Git 标签，可在项目根目录运行："
echo "    git add pa_agent/ai/ tests/test_brooks_cycle_engine.py"
echo "    git commit -m 'release(v9.0-frozen): V9.0-FROZEN h2l2_pure baseline'"
echo "    git tag v9.0-h2l2-pure-frozen"
echo "========================================================"
read -n 1 -s -r -p "按任意键关闭..."
