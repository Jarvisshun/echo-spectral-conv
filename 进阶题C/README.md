# 进阶题 C: FNO 求解二维 Navier-Stokes 涡度方程

## 概述

基于必选题实现的 Spectral Convolution 算子，搭建完整 FNO 模型求解二维 Navier-Stokes 涡度方程。

## 模型架构

```
Input [B, T_in, H, W]
  → Concatenate grid coordinates [B, T_in+2, H, W]
  → Conv2d lift to width [B, width, H, W]
  → Fourier Layer 1 (SpectralConv2d + Conv2d + InstanceNorm + GELU)
  → Fourier Layer 2
  → Fourier Layer 3
  → Fourier Layer 4
  → Conv2d project [B, T_out, H, W]
```

### 复用必选题算子

本实现复用了必选题的 `SpectralConv2d` 类（从 `src/spectral_conv.py` 导入），体现了工程衔接能力。

## 文件结构

```
进阶题C/
├── model.py        # FNO 模型定义
├── dataset.py      # Navier-Stokes 数据集加载
├── train.py        # 训练脚本
├── evaluate.py     # 评估与可视化
└── README.md       # 本文件
```

## 快速开始

### 1. 训练模型

```bash
# 使用默认配置训练
python train.py

# 自定义参数
python train.py --epochs 100 --batch_size 16 --width 32 --layers 4

# 使用真实数据
python train.py --data path/to/ns_2d_64.h5
```

### 2. 评估模型

```bash
# 评估并生成可视化
python evaluate.py --checkpoint output/best_model.pt
```

### 3. 在 BIREN GPU 上运行

```bash
# SSH 登录
ssh -l 121a2657-19e1-4e7c-a1b2-7721e494a33f fx02.supa.net.cn -p 30222

# 进入项目目录
cd /workspace/ai4s/spectral_conv

# 设置环境变量
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch_br/lib:/usr/local/lib/python3.10/dist-packages/torch/lib

# 训练
cd 进阶题C
python train.py --epochs 100
```

## 评测标准

| 维度       | 权重 | 说明                                                         |
|:-----------|:-----|:-------------------------------------------------------------|
| 模型搭建   | 30%  | FNO 结构完整；复用必选 SpectralConv                          |
| 精度       | 25%  | 相对 L2 误差                                                 |
| 性能       | 10%  | grid_points/s, ms/sample, 峰值显存                          |
| 可视化     | 20%  | 预测与 GT 对比，误差空间分布                                 |
| Agent 开发 | 15%  | Agent 辅助开发记录                                           |

## 训练门槛

| 档位         | step              | 日志                     | 精度处理         |
|:-------------|:------------------|:-------------------------|:-----------------|
| 冒烟         | < 500             | —                        | 流程分           |
| 有效（最低） | ≥ 2,000           | ≥10 次 train loss        | 可评实测 L2      |
| 推荐         | ≥ 6,000 或 ≥100 epoch | 每 ≤10 epoch 打点   | 对齐参考训练量   |

## 输出文件

训练完成后，`output/` 目录包含：

- `best_model.pt` - 最佳模型权重
- `final_model.pt` - 最终模型权重
- `config.json` - 训练配置
- `training_log.json` - 训练日志
- `metrics.json` - 评估指标
- `prediction_single.png` - 单样本预测可视化
- `prediction_multi.png` - 多样本预测可视化
- `training_curves.png` - 训练曲线

## 数据集

### 合成数据（默认）

默认使用合成数据进行训练和测试，适合快速验证。

### 真实数据

Navier-Stokes 2D 数据集（64×64 分辨率）可从以下来源获取：
- https://github.com/zongyi-li/fourier_neural_operator

数据格式：HDF5 文件，包含 `u` 字段，shape 为 `[N, T, H, W]`
