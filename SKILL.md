# Skill: Spectral Convolution 算子开发

## 概述

本 Skill 记录在壁仞 BIREN GPU 上实现 FNO 核心算子 Spectral Convolution 的完整开发流程，涵盖算子设计、C++ 扩展实现、性能优化和验证。采用 **PyTorch Extension（方式二）** 开发路线：通过 C++ 扩展（`spectral_conv_final.cpp`）封装自定义 autograd Function，在 Python 层组装模型结构。

## 技术栈

- **硬件**: 壁仞 BIREN GPU
- **框架**: PyTorch 2.9.0 / torch_br
- **算子实现**: PyTorch Extension（C++ 扩展 + autograd）
- **构建工具**: g++ / brcc（SUPA SDK 1.11.0.0.rc2）
- **开发工具**: Claude Code (AI Agent)

## 开发流程

### 1. 算子分析
- Spectral Convolution = FFT + 频域复数矩阵乘 + IFFT
- 核心计算: `torch.fft.rfft2` → `torch.einsum("bixy,ioxy->boxy")` → `torch.fft.irfft2`
- 关键特性: 分辨率无关性、全局感受野、低频模态截断

### 2. 实现路径
- **参考实现**: PyTorch 原生（算法逻辑验证）
- **正式实现**: C++ 扩展（`spectral_conv_final.cpp`），包含：
  - 自定义 `SpectralConvFunction` 继承 `torch::autograd::Function`
  - 完整的前向与反向传播
  - 输入验证（维度、dtype、contiguity、mode bounds）
  - `narrow()` 内存高效切片
- **Python 封装**: `SpectralConv2d` / `SpectralConv3d`，扩展优先加载

### 3. 性能优化方向
- 内存优化: 使用 `narrow()` 避免不必要的中间张量分配
- 正向/负向频率分离计算: 利用 PyTorch 复数张量高性能 einsum
- 梯度缩放: 使用 `1/(H*W)` 匹配 PyTorch FFT 约定

### 4. 验证方法
- 正确性: 与 PyTorch 参考实现对比，相对误差 ≤ 1e-4（实际 0.00e+00）
- 性能: 多分辨率（64×64, 128×128, 256×256）基准测试
- 反向传播: 梯度数值验证（x_grad / w1_grad / w2_grad 完全匹配）

## 当前状态

- **2D Spectral Convolution**: ✅ 前向+反向, 正确性验证通过（误差 0.00e+00）, 使用 narrow() 优化
- **3D Spectral Convolution**: ✅ 前向+反向, 支持 [B, C, D, H, W]
- **PyTorch Extension 封装**: ✅ C++ 扩展含 autograd Function
- **性能优化**: ✅ 使用 narrow() 减少内存分配
- **性能基准（BIREN GPU 实测）**:
  - 2D: 64×64（67.9ms）, 128×128（100.2ms）, 256×256（211.9ms）
  - 3D: 8×8×8（0.8ms）, 16×16×16（10.6ms）, 32×32×32（10.4ms）

## Agent 使用记录

详见 `agent_log.md`（共 10 条交互记录，覆盖 5 类场景）

## 文件清单

| 文件 | 说明 |
|:-----|:-----|
| `spectral_conv.py` | Python 封装（SpectralConv2d / SpectralConv3d，C++ 扩展优先加载） |
| `spectral_conv_final.cpp` | C++ 扩展（自定义 autograd Function） |
| `build_pytorch.sh` | 构建脚本 |
| `test_final.py` | 完整测试套件（正确性+性能） |
| `README.md` | 项目说明 |
| `run_log.md` | BIREN GPU 运行日志 |
| `agent_log.md` | Agent 交互日志（10 条记录） |
| `API.md` | API 文档 |

## 远程环境信息

- **SSH**: `ssh -l 121a2657-19e1-4e7c-a1b2-7721e494a33f fx02.supa.net.cn -p 30222`
- **密码**: `vymcWafGhqaw`
- **SUPA SDK**: `/usr/local/birensupa/sdk/1.11.0.0.rc2`
- **项目目录**: `/workspace/ai4s/spectral_conv/torch_extension`
- **编译产物**: `spectral_conv_ext.cpython-310-x86_64-linux-gnu.so`