#!/bin/bash
# 编译 SUPA kernel 并安装 torch.extension

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=== Building Spectral Convolution SUPA Kernel ==="
echo "Project: $PROJECT_DIR"

# TODO: 添加 SUPA 编译命令
# 示例:
# cd "$PROJECT_DIR/src/kernels"
# supa-compile spectral_conv.supa -o spectral_conv.supa.o

# 编译 torch.extension
# cd "$PROJECT_DIR"
# python setup.py install

echo "Build complete."
