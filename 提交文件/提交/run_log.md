# Spectral Convolution + FNO Navier-Stokes - 运行日志

## 运行环境

- **运行时间**: 2026-07-24 ~ 2026-08-13
- **BIREN GPU**: fx02.supa.net.cn（必选题测试）
- **A100 GPU**: 科学发现平台开发机（进阶题 C 训练）
- **Python**: 3.10.12（BIREN）/ 3.11（A100）
- **PyTorch**: 2.9.0+cu128（BIREN）/ 2.4.0+cu126（A100）

---

## 必选题：Spectral Convolution

### 测试结果

```
Custom spectral_conv_ext loaded successfully
============================================================
Final Spectral Convolution Test Suite
============================================================

=== 2D Correctness Test ===
  Forward max diff: 0.00e+00
  x grad max diff: 0.00e+00
  w1 grad max diff: 0.00e+00
  w2 grad max diff: 0.00e+00
  [PASS] Threshold: 1e-04

=== 3D Correctness Test ===
  Input shape: torch.Size([2, 4, 8, 8, 8])
  Output shape: torch.Size([2, 8, 8, 8, 8])
  [PASS] 3D forward and backward working

=== 2D Performance Benchmark ===
  64x64: fwd=67.9ms, bwd=112.0ms
  128x128: fwd=100.2ms, bwd=132.0ms
  256x256: fwd=211.9ms, bwd=433.8ms

=== 3D Performance Benchmark ===
  8x8x8: fwd=0.8ms
  16x16x16: fwd=10.6ms
  32x32x32: fwd=10.4ms

All tests passed!
```

### 性能基准

| 分辨率 | 前向时间 | 反向时间 |
|:-------|:---------|:---------|
| 64×64  | 67.9 ms  | 112.0 ms |
| 128×128| 100.2 ms | 132.0 ms |
| 256×256| 211.9 ms | 433.8 ms |

---

## 进阶题 C：FNO Navier-Stokes

### 训练结果（A100 GPU）

```
Device: cuda
Model parameters: 1,188,641
Loading data from ns_train.npy
  Raw data shape: torch.Size([200, 21, 64, 64])
  Raw data range: [-1.0000, 1.0000]

Starting training for 300 epochs...
======================================================================
Epoch    1/300: Train Loss=12.463270, Test Loss=3.839957, Mean L2=3.872472
Epoch   50/300: Train Loss=0.592339, Test Loss=0.775264, Mean L2=0.781472
Epoch  100/300: Train Loss=0.375203, Test Loss=0.524525, Mean L2=0.528021
Epoch  150/300: Train Loss=0.282949, Test Loss=0.256062, Mean L2=0.257049
Epoch  200/300: Train Loss=0.154360, Test Loss=0.139518, Mean L2=0.136303
Epoch  250/300: Train Loss=0.084352, Test Loss=0.085584, Mean L2=0.064605
Epoch  300/300: Train Loss=0.081507, Test Loss=0.082868, Mean L2=0.062149
======================================================================
Training complete!
Best test loss: 0.082867
Final mean L2: 0.062149
```

### 评估结果

```
Evaluation Metrics:
  Mean Relative L2 Error: 0.072510 (7.25%)
  Std L2 Error:           0.066480
  Max L2 Error:           0.317827
  Min L2 Error:           0.036362
  MSE:                    0.000000
  MAE:                    0.000208
```

### 训练配置

| 参数 | 值 |
|:-----|:---|
| 训练样本 | 200 |
| 测试样本 | 50 |
| 分辨率 | 64×64 |
| T_in | 10 |
| T_out | 1 |
| Batch Size | 32 |
| Epochs | 300 |
| 学习率 | 1e-3 (CosineAnnealing) |
| 模型参数 | 1,188,641 |
| 训练设备 | A100 GPU |
| 训练时间 | ~3 分钟 |

---

## 结论

### 必选题
- ✅ 正确性: 相对误差 0.00e+00（≤ 1e-4）
- ✅ 性能: 多分辨率基准测试完成
- ✅ 扩展: 2D/3D + 反向传播支持

### 进阶题 C
- ✅ 模型: 4 层 Fourier Layer，复用 SpectralConv2d
- ✅ 数据: 伪谱法生成 Navier-Stokes 2D 数据
- ✅ 训练: A100 GPU 300 epochs
- ✅ 精度: L2 误差 7.25%
- ✅ 可视化: 预测 vs Ground Truth 对比
