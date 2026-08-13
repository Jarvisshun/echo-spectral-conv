# Skill: Spectral Convolution 算子开发 + FNO 求解 Navier-Stokes

## 概述

本 Skill 记录在壁仞 BIREN GPU 上实现 FNO 核心算子 Spectral Convolution 及完整 FNO 模型求解 Navier-Stokes 方程的开发流程。

**必选题**：实现 Spectral Convolution 算子（C++ 扩展 + autograd）
**进阶题 C**：基于必选题算子搭建完整 FNO 模型，求解二维 Navier-Stokes 涡度方程

## 技术栈

- **硬件**: 壁仞 BIREN GPU + Nvidia A100（训练加速）
- **框架**: PyTorch 2.9.0 / torch_br
- **算子实现**: PyTorch Extension（C++ 扩展 + autograd）
- **构建工具**: g++ / brcc（SUPA SDK 1.11.0.0.rc2）
- **开发工具**: Claude Code (AI Agent)

## 必选题：Spectral Convolution 算子

### 实现路径
- **C++ 扩展**: `spectral_conv_final.cpp`，自定义 `SpectralConvFunction`
- **Python 封装**: `SpectralConv2d` / `SpectralConv3d`
- **优化**: `narrow()` 内存高效切片

### 验证结果
- 正确性: 相对误差 0.00e+00（阈值 1e-4）
- 2D 性能: 64×64（67.9ms）, 128×128（100.2ms）, 256×256（211.9ms）
- 3D 性能: 8×8×8（0.8ms）, 16×16×16（10.6ms）, 32×32×32（10.4ms）

## 进阶题 C：FNO 求解 Navier-Stokes

### 模型架构
```
Input [B, T_in, H, W]
  → Concatenate grid coordinates [B, T_in+2, H, W]
  → Conv2d lift [B, width, H, W]
  → 4× Fourier Layer (SpectralConv2d + Conv2d + InstanceNorm + GELU)
  → Conv2d project [B, T_out, H, W]
```

**复用必选题 SpectralConv2d**，体现工程衔接能力。

### 数据生成
- 基于伪谱法的 Navier-Stokes 2D 涡度场生成器
- 参数: dt=0.1, viscosity=0.05, forcing_freq=4
- 数据归一化到 [-1, 1] 范围

### 训练结果
- **训练设备**: A100 GPU
- **训练轮次**: 300 epochs
- **Mean L2 Error**: 7.25%
- **MSE**: 0.000000
- **MAE**: 0.000208

### 可视化
- 单样本预测 vs Ground Truth 对比
- 多样本预测对比
- 训练曲线（Loss / L2 Error）

## Agent 使用记录

详见 `agent_log.md`（共 12 条交互记录）

## 文件清单

### 必选题文件
| 文件 | 说明 |
|:-----|:-----|
| `spectral_conv.py` | Python 封装（SpectralConv2d / SpectralConv3d） |
| `spectral_conv_final.cpp` | C++ 扩展（自定义 autograd Function） |
| `build_pytorch.sh` | 构建脚本 |
| `test_final.py` | 完整测试套件 |

### 进阶题 C 文件
| 文件 | 说明 |
|:-----|:-----|
| `进阶题C/model.py` | FNO 模型（复用 SpectralConv2d） |
| `进阶题C/dataset.py` | Navier-Stokes 数据集加载 |
| `进阶题C/train.py` | 训练脚本 |
| `进阶题C/evaluate.py` | 评估与可视化 |
| `进阶题C/generate_ns_data.py` | NS 数据生成器 |
| `进阶题C/output_gpu/` | 训练结果（模型权重、可视化、日志） |

### 公共文件
| 文件 | 说明 |
|:-----|:-----|
| `README.md` | 项目说明 |
| `run_log.md` | BIREN GPU 运行日志 |
| `agent_log.md` | Agent 交互日志 |
| `API.md` | API 文档 |

## 远程环境信息

- **BIREN GPU**: `ssh -l 121a2657-19e1-4e7c-a1b2-7721e494a33f fx02.supa.net.cn -p 30222`
- **A100 训练**: 科学发现平台开发机
- **SUPA SDK**: `/usr/local/birensupa/sdk/1.11.0.0.rc2`
- **项目目录**: `/workspace/ai4s/spectral_conv`
