"""
一键运行流程: QM9 GNN (进阶题 B)

流程:
  1. 构建 C++ scatter extension (如有编译器)
  2. 数据预处理 (首次): 解析 SDF -> 缓存 npz
  3. 训练
  4. 评估 + 可视化
  5. 性能基准

用法 (BIREN GPU):
  source /usr/local/birensupa/sdk/1.11.0.0.rc2/scripts/brsw_set_env.sh
  export LD_LIBRARY_PATH=/usr/local/birensupa/sdk/1.11.0.0.rc2/supti/lib:$LD_LIBRARY_PATH
  bash run_all.sh [--epochs 3]
"""

set -euo pipefail

EPOCHS="${1:-3}"
echo "=============================================="
echo " QM9 GNN 分子性质预测 (进阶题 B) - 一键运行"
echo "=============================================="

# 1. 构建 C++ extension
echo ""
echo "[1/5] 构建 C++ scatter extension..."
if bash build.sh; then
    echo "✅ C++ extension 构建成功"
else
    echo "⚠️  C++ extension 构建失败, 自动回退 PyTorch 原生 scatter_add_"
fi

# 2. 数据预处理 (首次运行自动解析 SDF 并缓存)
echo ""
echo "[2/5] 数据准备 (QM9 真实数据)..."
if [ ! -d "data" ] || [ ! -f "data/qm9_processed.npz" ]; then
    echo "  首次运行: 解析 gdb9.sdf (13万分子) 并生成缓存..."
    python3 preprocess.py
else
    echo "  数据缓存已存在, 跳过"
fi

# 3. 训练
echo ""
echo "[3/5] 训练 MPNN..."
python3 train.py --epochs ${EPOCHS} --cache_file data/qm9_processed.npz "$@"

# 4. 评估 + 可视化
echo ""
echo "[4/5] 评估与可视化..."
python3 evaluate.py --cache_file data/qm9_processed.npz

# 5. 性能基准
echo ""
echo "[5/5] 性能基准..."
python3 benchmark.py --cache_file data/qm9_processed.npz

echo ""
echo "=============================================="
echo " 全部完成! 输出目录: output/"
echo "=============================================="