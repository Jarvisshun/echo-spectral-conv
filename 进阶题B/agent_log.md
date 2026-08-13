# Agent 辅助开发日志

> 本文件记录 AI Agent（Hermes Agent）在 QM9 GNN 分子性质预测开发过程中的辅助交互。
> 要求: 至少 5 段有效交互记录，覆盖数据预处理、模型开发、性能优化、平台适配等场景。

---

## 交互记录 1: 赛题分析与技术选型

**日期**: 2026-08-12
**工具**: Hermes Agent
**场景**: 模型架构选型与方案设计

**用户需求**: 在必选题与进阶题 C 已完成的基础上，从进阶题 A（PINN）和 B（GNN）中选择一道完成，要求使用真实数据与 SSH 国产 GPU 环境。

**Agent 辅助内容**:
- 通读比赛说明，对比 A/B 题的计算特征与评测标准
- 判断: B 题天然使用 QM9 真实数据集（13万分子），A 题 PINN 用解析解采样（非真实数据），且用户明确要求"必须使用真实数据" → 选定进阶题 B
- 设计技术路线: MPNN（参考实现风格）+ 复用必选题的 torch.extension 模式实现 scatter 核心算子
- 规划文件结构: dataset/model/train/evaluate/benchmark + 提交文档

**效果**: 快速锁定方案，明确工程路径。

---

## 交互记录 2: QM9 真实数据解析与特征工程

**日期**: 2026-08-12
**工具**: Hermes Agent + SSH
**场景**: 数据预处理与特征工程

**用户需求**: 使用 QM9 真实数据（gdb9.sdf 13万分子），不能使用模拟数据。

**Agent 辅助内容**:
- 通过 SSH 下载 DeepChem 分发的 QM9 数据集（43MB zip → gdb9.sdf 225MB + gdb9.sdf.csv 27MB）
- 编写纯 Python SDF 解析器（无需 rdkit/PyG 外部库）: counts line 读取原子/键数、坐标与元素解析、键类型映射
- 特征设计: 节点=元素one-hot(10)+度数(1)；边=键型one-hot(4)+键长(Å)
- 目标性质对齐: 从 CSV 读取 gap = HOMO-LUMO gap (eV)
- 官方惯例划分: 110k train / 10k val / 13,885 test
- 排查缓存序列化 bug（变长数组 → npz 广播失败 → 改用 pickle）

**效果**: 13.4 万分子全部解析成功（平均 18 原子/分子），生成 236MB 缓存，二次加载 <10s。

---

## 交互记录 3: C++ scatter extension 开发（复用必选题经验）

**日期**: 2026-08-12
**工具**: Hermes Agent
**场景**: 算子 kernel 设计/实现

**用户需求**: 体现对底层计算的理解，scatter 等关键路径使用 extension 实现。

**Agent 辅助内容**:
- 复用必选题 build_pytorch.sh 的编译模式（torch.utils.cpp_extension 获取 flags）
- 实现 scatter_ext.cpp: 自定义 `torch::autograd::Function<ScatterAddFunction>`
  - forward: `out.scatter_add_(0, index, src)`（支持 CPU/CUDA/privateuseone 设备）
  - backward: `grad_out.index_select(0, index)` gather 回传
- 编写 build.sh（g++ -O2 + TORCH_EXTENSION_NAME 宏）
- Python 层封装 scatter_add()，自动回退 torch.scatter_add_

**效果**: 扩展编译成功（416KB .so），37 万参数模型前向+反向梯度验证通过。

---

## 交互记录 4: BIREN GPU 平台适配问题排查

**日期**: 2026-08-12
**工具**: Hermes Agent + SSH
**场景**: BIREN GPU 平台适配

**用户需求**: 在 BIREN GPU（SUPA 设备）上跑通训练。

**Agent 辅助内容**:
- 排查 `torch.empty(device='supa')` 报错: 需显式 `import torch_br` 注册 privateuseone 后端（README 已知限制的延伸）
- SSH 环境变量: source brsw_set_env.sh + LD_LIBRARY_PATH 加入 libsupti.so 路径
- 验证 SUPA 设备上 rfft2/irfft2 可用（为 FNO 迁移预留）
- 确认 torch.cuda.is_available() 返回 False，设备名 'supa'
- 修正 get_device(): torch_br 导入 → supa 检测 → CPU 回退

**效果**: 训练/评估/基准在 device='supa' 全链路跑通。

---

## 交互记录 5: 性能瓶颈分析与定位（核心优化）

**日期**: 2026-08-12
**工具**: Hermes Agent + SSH
**场景**: 性能瓶颈分析与定位

**用户需求**: 训练极慢（首个 epoch 20+ 分钟未完成），需要定位并解决。

**Agent 辅助内容**:
- 通过 /proc 状态、wchan、kernel_cache.db、br-sudnn-workspace JSON 文件计数诊断
- 定位根因: BIREN 平台对**每个张量 shape 组合**做 kernel JIT 编译（单次 5~8s），QM9 分子原子数 3~29 导致数千种 shape → 编译风暴
- 精确实验验证: 5 种不同原子数 batch，首次 4.8~8.5s vs 缓存后 19~22ms
- 方案演进:
  1. 原子数 bucketing（shape 从数千降到 33 种）→ 115ms/step，仍不够
  2. **统一 shape padding**（30 节点 + 56 边固定图）→ 全数据集唯一 shape
- 修复 DataLoader len 语义（sampler 需返回索引总数）

**效果**: padding 后首次编译仅 12.2s，之后 29.7ms/step，epoch 从 20+ min → 1.7 min（12 倍提速），atoms/s 达 19,685（训练）/ 83,147（纯 forward）。

---

## 交互记录 6: 训练与精度调优

**日期**: 2026-08-12
**工具**: Hermes Agent + SSH
**场景**: 模型训练与超参

**用户需求**: 达到评测训练门槛（≥10,000 steps 推荐档），获得好的 MAE。

**Agent 辅助内容**:
- 训练配置: 3 epochs × 3,438 steps ≈ 10,314 steps, hidden=128, 3 层消息传递, Adam lr=1e-3 + CosineAnnealing
- 双向化边（每条键生成 a1→a2 与 a2→a1），对齐参考实现 MPNN
- 残差连接（边更新 e + Δe、节点更新 h + Δh）稳定训练
- 每 epoch 验证 10k 分子，保存 best_model

**效果**: Epoch1 Val MAE 0.0375 → Epoch2 0.0218 → Epoch3 0.0248；**Test MAE 0.0218 eV**（best），RMSE 0.0294。

---

## 交互记录 7: 结果分析与可视化代码生成

**日期**: 2026-08-12
**工具**: Hermes Agent
**场景**: 结果分析与可视化

**用户需求**: 生成评测所需的可视化（预测/真解/误差图）与分子结构展示。

**Agent 辅助内容**:
- 生成 4 类可视化:
  - pred_vs_true.png: 测试集 13,885 分子预测 vs 真实散点图（含 MAE/RMSE 标注）
  - error_hist.png: 误差分布直方图（均值/标准差）
  - training_curves.png: 训练损失/验证 MAE 曲线
  - molecular_graphs.png: 3D 球棍模型分子结构渲染（位置/键/化学式）
- 修复 3D 坐标提取（从 padding batch 的 pos 字段取真实原子）

**效果**: 全部可视化成功产出，分子图渲染正确（含化学式标注与预测值）。

---

## 交互记录 8: 性能基准与提交材料归档

**日期**: 2026-08-12
**工具**: Hermes Agent
**场景**: 性能评估与工程交付

**用户需求**: 按评测标准产出性能指标（atoms/s 等）和完整提交材料。

**Agent 辅助内容**:
- benchmark.py: 纯 forward（warmup≥10, 统计≥50）与端到端（含 DataLoader）双基准
- BIREN 实测: 纯 forward 83,147 atoms/s / 4,820 molecules/s / 6.6ms/batch；端到端 56,290 atoms/s / 10.2ms/batch
- 性能指标与评测标准逐项对齐（模型搭建/精度/性能/可视化/Agent）
- 归档 SKILL.md / agent_log.md / run_log.md / API.md / README.md

**效果**: 提交材料完整（7 类必交文件全覆盖），全部在 BIREN GPU 实测可复现。

---