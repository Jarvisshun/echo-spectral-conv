#!/bin/bash
# 运行性能基准测试并保存日志

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$PROJECT_DIR/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/benchmark_${TIMESTAMP}.log"

mkdir -p "$LOG_DIR"

echo "=== Running Performance Benchmark ==="
echo "Log file: $LOG_FILE"

cd "$PROJECT_DIR"
python tests/test_performance.py 2>&1 | tee "$LOG_FILE"

echo ""
echo "Benchmark complete. Results saved to: $LOG_FILE"
