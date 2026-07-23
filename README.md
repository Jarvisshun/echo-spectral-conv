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

### 开发路线

采用 **PyTorch Extension（方式二）** 开发路线：
- 核心计算通过 C++ 扩展（`spectral_conv_final.cpp`）封装自定义 autograd Function 实现
- 包含完整的前向传播、反向传播和输入验证
- 编译为 `.so` 后在 Python 层通过 `nn.Module` 组装调用
- 扩展不可用时自动回退到 PyTorch 原生实现（CPU 调试）

## 快速开始

```python
import torch
from spectral_conv import SpectralConv2d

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
├── spectral_conv.py                  # Python 封装 (SpectralConv2d, SpectralConv3d)
├── spectral_conv_final.cpp           # C++ 扩展 (带 autograd)
├── build_pytorch.sh                  # 构建脚本
├── test_final.py                     # 完整测试套件
├── README.md                         # 项目说明
├── run_log.md                        # BIREN GPU 运行日志
├── agent_log.md                      # Agent 开发日志
├── API.md                            # API 文档
└── SKILL.md                          # Skill 文件
```

## 性能基准（BIREN GPU 实测）

### 2D Spectral Convolution

| 分辨率 | 前向时间 | 反向时间 | 总时间 |
|:-------|:---------|:---------|:-------|
| 64×64  | 67.9 ms  | 112.0 ms | 179.9 ms |
| 128×128| 100.2 ms | 132.0 ms | 232.2 ms |
| 256×256| 211.9 ms | 433.8 ms | 645.7 ms |

### 3D Spectral Convolution

| 分辨率 | 前向时间 |
|:-------|:---------|
| 8×8×8  | 0.8 ms   |
| 16×16×16| 10.6 ms  |
| 32×32×32| 10.4 ms  |

*测试环境: BIREN GPU, PyTorch 2.9.0+cu128, B=4(2D)/2(3D), C_in=32(2D)/8(3D), C_out=64(2D)/16(3D), modes=16(2D)/4(3D)*

## 已完成功能

- ✅ 2D Spectral Convolution (前向+反向)
- ✅ 3D Spectral Convolution (前向+反向)
- ✅ C++ 扩展 (带 autograd 支持，自定义 autograd Function)
- ✅ 正确性验证 (相对误差 0.00e+00 ≤ 1e-4)
- ✅ 性能基准测试 (3 种分辨率)
- ✅ 内存优化 (使用 narrow())
- ✅ 完整 API 文档
- ✅ Agent 开发日志 (10 条交互记录)

## 评测标准

| 维度       | 权重 | 说明                                    |
|:-----------|:-----|:----------------------------------------|
| 正确性     | 35%  | 与参考实现的数值一致性（相对误差≤1e-4） |
| 性能       | 25%  | 算子执行时间、显存占用                  |
| 代码质量   | 10%  | 可读性、模块化、SUPA/extension实现质量  |
| Agent 开发 | 15%  | Agent 辅助开发的深度和效果（必须提交）  |
| 扩展能力   | 15%  | 进阶功能实现情况（3D、反向传播等）      |

## 编译与运行

### 环境准备

```bash
# SSH 登录 BIREN GPU 环境
ssh -p 30222 121a2657-19e1-4e7c-a1b2-7721e494a33f@fx02.supa.net.cn

# SUPA SDK 密码: vymcWafGhqaw

# 加载 BIREN 环境（每新终端需执行一次）
source /usr/local/birensupa/sdk/1.11.0.0.rc2/scripts/brsw_set_env.sh

# 进入项目目录
cd /workspace/ai4s/spectral_conv/torch_extension
```

### 构建 C++ 扩展

```bash
./build_pytorch.sh
```

### 运行测试

```bash
# 运行完整测试套件
python3 test_final.py
```

### 预期输出

```
Custom spectral_conv_ext loaded successfully
============================================================
Final Spectral Convolution Test Suite
============================================================

=== 2D Correctness Test ===
  Forward max diff: 0.00e+00
  x grad max diff: 0.00e+00
  ...
  All tests passed!
```

## 远程环境

- **SSH**: `ssh -p 30222 121a2657-19e1-4e7c-a1b2-7721e494a33f@fx02.supa.net.cn`
- **密码**: `vymcWafGhqaw`
- **项目目录**: `/workspace/ai4s/spectral_conv/torch_extension`
- **编译好的扩展**: `spectral_conv_ext.cpython-310-x86_64-linux-gnu.so`
- **SUPA SDK**: `/usr/local/birensupa/sdk/1.11.0.0.rc2`

## 核心算子说明

### SpectralConv2d

实现 2D Fourier Neural Operator 的核心谱卷积计算：

1. **实数 FFT（rfft2）**：将输入从空间域变换到频域
2. **低频模态截断**：仅保留前 `modes1 × modes2` 个低频分量
3. **频域复数矩阵乘**：两组可学习权重分别处理正频率和负频率区域
4. **逆 FFT（irfft2）**：变换回空间域

### C++ Extension 实现

`spectral_conv_final.cpp` 包含：
- 输入验证（维度、dtype、contiguity、mode bounds）
- `SpectralConvFunction`（自定义 autograd Function）
- 使用 `narrow()` 进行内存高效切片
- 反向传播梯度缩放 `scale = 1/(H*W)` 匹配 PyTorch FFT 约定

### 支持 3D 扩展

`SpectralConv3d` 使用 `rfftn/irfftn` 处理三维 FFT，覆盖 8 个频域区域。

## 依赖

- Python >= 3.8
- PyTorch >= 2.0
- NumPy >= 1.20
- SUPA SDK 1.11.0.0.rc2（BIREN GPU）

## 参考文献

- [Fourier Neural Operator](https://arxiv.org/abs/2010.08895)
- [FNO Documentation](https://neuraloperator.github.io/neuraloperator/)

## 已知限制

- SUPA kernel 实现在 BIREN GPU 上存在内存可见性问题（kernel 输出全零），当前版本使用 PyTorch Extension（C++ 扩展）替代
- `torch.cuda.is_available()` 在 BIREN 环境中返回 False，需使用 `torch_br` 检测 SUPA 设备