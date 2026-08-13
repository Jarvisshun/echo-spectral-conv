# Skill: QM9 GNN 分子性质预测 (BIREN GPU 优化版)

## 概述

本 Skill 记录在壁仞 BIREN GPU 上实现 MPNN 分子性质预测（QM9 数据集）的完整开发流程，包括 SDF 数据解析、C++ scatter extension、BIREN kernel JIT 编译优化（核心）、训练调优与性能基准。适用于国产 GPU 平台上构建图神经网络模型。

## 触发条件

- 需要实现 GNN/MPNN/SchNet 分子性质预测模型
- 需要在 BIREN GPU（SUPA 设备）上运行图数据训练
- 遇到"训练极慢"问题（疑似 kernel 编译风暴）

## 技术栈

- **硬件**: 壁仞 BIREN GPU（device='supa'，非 cuda）
- **框架**: PyTorch 2.9.0 / torch_br (SUPA 注册 privateuseone 后端)
- **算子实现**: C++ extension（自定义 autograd Function）
- **数据**: QM9 真实数据集（gdb9.sdf + gdb9.sdf.csv，纯 Python 解析）

## 核心流程

### 1. 数据解析（纯 Python，无需 rdkit）

- SDF 格式: 第 4 行 counts line → n_atoms, n_bonds；原子行取坐标+元素（列 0-30, 31-34）；键行取 a1,a2,type
- 节点特征 [11]: 元素 one-hot(10 元素) + 原子度数
- 边特征 [5]: 键型 one-hot(4) + 键长(Å)
- 性质: gdb9.sdf.csv 按 mol_id 对齐（gap = lumo - homo）
- 划分: 110k/10k/13885，固定种子
- 变长数组缓存用 pickle（np.savez 广播会失败）

### 2. C++ scatter extension（复用必选题模式）

```cpp
// scatter_ext.cpp 关键点
class ScatterAddFunction : public torch::autograd::Function<ScatterAddFunction> {
  forward:  out.scatter_add_(0, index.unsqueeze(1).expand_as(src), src)
  backward: grad_src = grad_out.index_select(0, index)  // gather
};
// 设备检查: is_cpu() || is_cuda() || is_privateuseone()  ← BIREN
```

构建脚本复用 `python3-config --extension-suffix` + `torch.utils.cpp_extension include_paths/library_paths` + `-DTORCH_EXTENSION_NAME`。

### 3. ★ BIREN kernel JIT 编译优化（最重要坑位）

**现象**: QM9 训练极慢，首个 epoch 20+ 分钟未完成。

**根因**: BIREN(SUPA) 对**每个张量 shape 组合**做 kernel JIT 编译（单次 5~8s），
数据 shape 多样 → 数千次编译。kernel 缓存位于 /tmp/kernel_cache/。

**验证方法**:
- `ls /tmp/kernel_cache/*.json | wc -l` 文件数增长 = 编译风暴
- 单 batch 首次 vs 二次耗时对比（5-8s vs 20ms）

**解法: 统一 shape padding**:
- 全数据集 padding 到固定图结构（本任务: 30 节点 + 56 边）
- 关键: 预留**永久虚拟节点**（真实分子最多 29 原子，padding 边自环到第 30 节点，绝不触碰真实原子）
- readout 用 mask 过滤 padding 节点（h * mask 后 scatter）
- 效果: 全数据集唯一 shape → 编译 1 次（12s）→ 29.7ms/step，epoch 提速 12x

补充经验:
- **bucketing 版不够**（shape 从数千降到 33 种仍触发编译）；padding 到唯一 shape 才是最终解
- DataLoader + sampler: PyTorch 在 batch_size>1 时会把 sampler.len 再除以 batch_size，sampler `__len__` 需返回索引总数

### 4. 训练与调优

- 双向化边（每键两条），残差连接（e+Δe, h+Δh）
- Adam 1e-3 + CosineAnnealing，3 epochs ≈ 10k steps 达推荐档
- 每 epoch 验证 10k，保存 best

### 5. 性能基准（评测标准对齐）

- 纯 forward: warmup≥10, 统计≥50, 固定 batch 在设备上
- 端到端: 含 DataLoader + H2D
- 指标: atoms/s, molecules/s, ms/batch

## 实测结果（BIREN GPU）

| 指标 | 数值 |
|:-----|:-----|
| Test MAE (gap) | 0.0218 eV |
| 纯 forward | 83,147 atoms/s (6.6ms/batch) |
| 端到端 | 56,290 atoms/s (10.2ms/batch) |
| 训练吞吐 | ~17k atoms/s (含 backward) |

## 环境准备（每终端一次）

```bash
source /usr/local/birensupa/sdk/1.11.0.0.rc2/scripts/brsw_set_env.sh
export LD_LIBRARY_PATH=/usr/local/birensupa/sdk/1.11.0.0.rc2/supti/lib:$LD_LIBRARY_PATH
# 代码中: import torch_br 后 device='supa' 可用
```

## 文件清单

| 文件 | 说明 |
|:-----|:-----|
| `dataset.py` | QM9 解析 + 图构建 + padding collate |
| `model.py` | MPNN + scatter extension 封装 |
| `scatter_ext.cpp` / `build.sh` | C++ scatter_add + 构建 |
| `train.py` | 训练（SUPA 自动检测） |
| `evaluate.py` | 评估 + 可视化 |
| `benchmark.py` | 性能基准 |

## Agent 使用记录

详见 `agent_log.md`（8 条交互记录，覆盖架构选型/数据工程/kernel开发/平台适配/性能瓶颈/训练调优/可视化/交付）。