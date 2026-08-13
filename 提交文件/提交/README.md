# 回响Echo - Spectral Convolution + FNO Navier-Stokes

> BIREN GPU 黑客松 · AI4S 赛道

## 项目概述

**必选题**：实现 FNO 核心算子 Spectral Convolution
**进阶题 C**：基于 Spectral Convolution 搭建完整 FNO 模型，求解二维 Navier-Stokes 涡度方程

### 计算流程（必选题）

```
输入 x [B, C_in, H, W]
  → rfft2 (FFT到频域)
  → 频域复数矩阵乘 (可学习权重, 截断低频模态)
  → irfft2 (IFFT回空间域)
输出 y [B, C_out, H, W]
```

### FNO 模型架构（进阶题 C）

```
Input [B, T_in, H, W]
  → Concatenate grid coordinates [B, T_in+2, H, W]
  → Conv2d lift [B, width, H, W]
  → 4× Fourier Layer (SpectralConv2d + Conv2d + InstanceNorm + GELU)
  → Conv2d project [B, T_out, H, W]
```

**复用必选题 SpectralConv2d**，体现工程衔接能力。

## 目录结构

```
├── spectral_conv.py            # 必选题：SpectralConv2d / SpectralConv3d
├── spectral_conv_final.cpp     # 必选题：C++ 扩展（autograd）
├── build_pytorch.sh            # 必选题：构建脚本
├── test_final.py               # 必选题：测试套件
├── 进阶题C/
│   ├── model.py                # FNO 模型（复用 SpectralConv2d）
│   ├── dataset.py              # Navier-Stokes 数据集
│   ├── train.py                # 训练脚本
│   ├── evaluate.py             # 评估与可视化
│   ├── generate_ns_data.py     # NS 数据生成器
│   ├── data_fixed2/            # 训练数据
│   └── output_gpu/             # 训练结果（模型权重、可视化）
├── README.md
├── SKILL.md
├── agent_log.md
├── run_log.md
└── API.md
```

## 测试结果

### 必选题：Spectral Convolution

| 分辨率 | 前向时间 | 反向时间 |
|:-------|:---------|:---------|
| 64×64  | 67.9 ms  | 112.0 ms |
| 128×128| 100.2 ms | 132.0 ms |
| 256×256| 211.9 ms | 433.8 ms |

正确性：相对误差 0.00e+00（阈值 1e-4）

### 进阶题 C：FNO Navier-Stokes

| 指标 | 值 |
|:-----|:---|
| Mean L2 Error | 7.25% |
| MSE | 0.000000 |
| MAE | 0.000208 |
| 训练设备 | A100 GPU |
| Epochs | 300 |
| 训练时间 | ~3 分钟 |

## 运行方法

### 必选题

```bash
cd /workspace/ai4s/spectral_conv/torch_extension
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch_br/lib:/usr/local/lib/python3.10/dist-packages/torch/lib
./build_pytorch.sh
python3 test_final.py
```

### 进阶题 C

```bash
cd /workspace/ai4s/spectral_conv/进阶题C
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch_br/lib:/usr/local/lib/python3.10/dist-packages/torch/lib

# 生成数据
python3 generate_ns_data.py --n_train 200 --n_test 50 --output_dir data_fixed2

# 训练
python3 train.py --data data_fixed2/ns_train.npy --epochs 300 --batch_size 32 --output_dir output_gpu

# 评估
python3 evaluate.py --checkpoint output_gpu/best_model.pt --output_dir output_gpu --data data_fixed2/ns_test.npy --n_test 50
```

## 技术亮点

1. **复用必选题算子**：FNO 模型直接使用必选题的 SpectralConv2d，体现工程衔接
2. **C++ 扩展 + autograd**：支持端到端训练
3. **内存优化**：使用 narrow() 减少中间张量分配
4. **数据生成器**：基于伪谱法的 NS 数据生成，数值稳定性优化
5. **A100 GPU 训练**：比 CPU 快 50-100 倍

## 远程环境

- **BIREN GPU**: `ssh -p 30222 121a2657-19e1-4e7c-a1b2-7721e494a33f@fx02.supa.net.cn`
- **A100 训练**: 科学发现平台开发机
- **SUPA SDK**: `/usr/local/birensupa/sdk/1.11.0.0.rc2`
- **项目目录**: `/workspace/ai4s/spectral_conv`
