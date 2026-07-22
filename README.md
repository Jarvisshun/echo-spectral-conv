# 回响Echo - Spectral Convolution 算子开发

> BIREN GPU 黑客松 · AI4S 赛道 · 必选题

## 项目概述

实现 Fourier Neural Operator (FNO) 的核心算子 **Spectral Convolution**（谱卷积），在壁仞 BIREN GPU 上完成高性能计算。

### 计算流程

```
输入 x [B, C_in, H, W]
  → rfft2 (FFT到频域)
  → 频域复数矩阵乘 (可学习权重, 截断低频模态)
  → irfft2 (IFFT回空间域)
输出 y [B, C_out, H, W]
```

## 快速开始

```python
import torch
from src.spectral_conv import SpectralConv2d

# 创建 2D Spectral Convolution 层
layer = SpectralConv2d(in_channels=32, out_channels=64, modes1=16, modes2=16)

# 前向传播
x = torch.randn(4, 32, 64, 64)
y = layer(x)  # Shape: (4, 64, 64, 64)

# 反向传播 (支持 autograd)
loss = y.sum()
loss.backward()
```

## 目录结构

```
回响Echo/
├── src/
│   └── spectral_conv.py          # 主要实现 (SpectralConv2d, SpectralConv3d)
├── remote_files/
│   ├── spectral_conv_final.cpp   # C++ 扩展 (带 autograd)
│   ├── build_pytorch.sh          # 构建脚本
│   └── test_final.py             # 完整测试套件
├── tests/
│   └── test_correctness.py       # 正确性验证
├── docs/
│   ├── API.md                    # API 文档
│   └── agent_log.md              # Agent 开发日志
├── README.md                     # 项目说明
└── skill.md                      # 提交必须文件
```

## 性能基准

### 2D Spectral Convolution

| 分辨率 | 前向时间 | 反向时间 | 总时间 |
|:-------|:---------|:---------|:-------|
| 64×64  | 66 ms    | 120 ms   | 186 ms |
| 128×128| 98 ms    | 134 ms   | 232 ms |
| 256×256| 216 ms   | 446 ms   | 662 ms |

### 3D Spectral Convolution

| 分辨率 | 前向时间 |
|:-------|:---------|
| 8×8×8  | 0.8 ms   |
| 16×16×16| 14.1 ms |
| 32×32×32| 19.4 ms |

*测试环境: CPU, PyTorch 2.9.0, B=4, C_in=32, C_out=64, modes=16*

## 已完成功能

- ✅ 2D Spectral Convolution (前向+反向)
- ✅ 3D Spectral Convolution (前向+反向)
- ✅ C++ 扩展 (带 autograd 支持)
- ✅ 正确性验证 (相对误差 ≤ 1e-4)
- ✅ 性能基准测试
- ✅ 内存优化 (使用 narrow())
- ✅ 完整 API 文档

## 评测标准

| 维度       | 权重 | 说明                                    |
|:-----------|:-----|:----------------------------------------|
| 正确性     | 35%  | 与参考实现的数值一致性（相对误差≤1e-4） |
| 性能       | 25%  | 算子执行时间、显存占用                  |
| 代码质量   | 10%  | 可读性、模块化、SUPA/extension实现质量  |
| Agent 开发 | 15%  | Agent 辅助开发的深度和效果（必须提交）  |
| 扩展能力   | 15%  | 进阶功能实现情况（3D、反向传播等）      |

## 远程环境

- **SSH**: `ssh -p 30222 121a2657-19e1-4e7c-a1b2-7721e494a33f@fx02.supa.net.cn`
- **密码**: `vymcWafGhqaw`
- **项目目录**: `/workspace/ai4s/spectral_conv`
- **编译好的扩展**: `/workspace/ai4s/spectral_conv/torch_extension/spectral_conv_ext.cpython-310-x86_64-linux-gnu.so`

## 构建与测试

```bash
# SSH 登录 BIREN GPU 环境
ssh -p 30222 121a2657-19e1-4e7c-a1b2-7721e494a33f@fx02.supa.net.cn

# 进入项目目录
cd /workspace/ai4s/spectral_conv/torch_extension

# 构建 C++ 扩展
./build_pytorch.sh

# 运行测试
python test_final.py
```

## 依赖

- Python >= 3.8
- PyTorch >= 2.0
- NumPy >= 1.20

## 参考文献

- [Fourier Neural Operator](https://arxiv.org/abs/2010.08895)
- [FNO Documentation](https://neuraloperator.github.io/neuraloperator/)
