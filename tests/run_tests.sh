#!/bin/bash
# G1 单元测试运行脚本
# 每次修改代码后运行:  ./tests/run_tests.sh

set -e
echo "=============================="
echo "  运行 G1 单元测试..."
echo "=============================="

cd "$(dirname "$0")/.."

conda run -n unitree-rl-PY38 python tests/test_g1.py

echo ""
echo "完成 (exit code: $?)"
