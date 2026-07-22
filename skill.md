# Skill: Spectral Convolution 算子开发

## 概述

本 Skill 记录在壁仞 BIREN GPU 上实现 FNO 核心算子 Spectral Convolution 的完整开发流程，涵盖算子设计、SUPA kernel 实现、性能优化和验证。

## 技术栈

- **硬件**: 壁仞 BIREN GPU
- **框架**: br_pytorch / PyTorch 兼容接口
- **算子实现**: SUPA 源码 / torch.extension
- **开发工具**: Claude Code (AI Agent)

## 开发流程

### 1. 算子分析
- Spectral Convolution = FFT + 频域复数矩阵乘 + IFFT
- 核心计算: `torch.fft.rfft2` → `torch.einsum("bixy,ioxy->boxy")` → `torch.fft.irfft2`
- 关键特性: 分辨率无关性、全局感受野、低频模态截断

### 2. 实现路径
- 参考实现: PyTorch 原生 (算法逻辑验证)
- 正式实现: SUPA kernel (核心计算) + torch.extension (PyTorch 封装)
- 反向传播: 自定义 autograd Function

### 3. 性能优化方向
- FFT 计算优化: 利用 BIREN GPU 的并行计算能力
- 内存优化: 避免不必要的中间张量分配
- Kernel 融合: 合并 FFT + 矩阵乘 + IFFT 的计算步骤

### 4. 验证方法
- 正确性: 与 PyTorch 参考实现对比，相对误差 ≤ 1e-4
- 性能: 多分辨率 (64×64, 128×128, 256×256) 基准测试
- 反向传播: 梯度数值验证

## 当前状态

- **2D Spectral Convolution**: ✅ 前向+反向, 正确性验证通过, 使用 narrow() 优化
- **3D Spectral Convolution**: ✅ 前向+反向, 支持 [B, C, D, H, W]
- **torch.extension 封装**: ✅ Python 可直接调用
- **性能优化**: ✅ 使用 narrow() 减少内存分配
- **性能基准**: 2D: 64x64 (56ms), 128x128 (96ms), 256x256 (208ms); 3D: 8x8x8 (0.8ms), 16x16x16 (14ms), 32x32x32 (19ms)

## Agent 使用记录

详见 `docs/agent_log.md`

## 文件清单

| 文件 | 说明 |
|:-----|:-----|
| `src/python/spectral_conv.py` | PyTorch 参考实现 |
| `src/python/spectral_conv_ext.py` | torch.extension 封装 |
| `remote_files/spectral_conv_ext_pytorch.cpp` | PyTorch-only C++ 封装 (已验证) |
| `remote_files/spectral_conv.su` | SUPA kernel (需调试) |
| `remote_files/build_pytorch.sh` | PyTorch-only 构建脚本 |
| `tests/test_correctness.py` | 正确性验证 |
| `tests/test_performance.py` | 性能基准测试 |
| `docs/agent_log.md` | Agent 交互日志 |

## 远程环境信息

- **SSH**: `ssh -l 121a2657-19e1-4e7c-a1b2-7721e494a33f fx02.supa.net.cn -p 30222`
- **密码**: `vymcWafGhqaw`
- **SUPA SDK**: `/usr/local/birensupa/sdk/1.11.0.0.rc2`
- **项目目录**: `/workspace/ai4s/spectral_conv`
