# BIREN GPU 运行日志

> 实测环境: BIREN GPU (SUPA 设备) · PyTorch 2.9.0+cu128 · torch_br 1.10.0 · SUPA SDK 1.11.0.0.rc2

## 环境确认

```
$ source /usr/local/birensupa/sdk/1.11.0.0.rc2/scripts/brsw_set_env.sh
[INFO] BIREN software environment variables have been set successfully!

$ biren-smi (设备)
/dev/biren/card_6 (BIREN GPU) + /dev/biren-m

$ python3 -c "import torch, torch_br; t=torch.ones(2,2,device='supa'); print(t.device)"
supa:0

$ python3 -c "import torch, torch_br; t=torch.randn(2,4,64,64,device='supa'); import torch.fft; print(torch.fft.rfft2(t).shape)"
torch.Size([2, 4, 64, 33])   # FFT 等算子验证 (预留 FNO 迁移)
```

## C++ Extension 构建

```
$ bash build.sh
✅ scatter_ext.cpython-310-x86_64-linux-gnu.so built (416KB)

$ python3 -c "import model; print(model.HAS_SCATTER_EXT)"
[model] scatter_ext loaded (custom C++ extension)
True
```

## 数据解析 (QM9 真实数据)

```
$ python3 preprocess.py
解析进度: 20000 molecules
解析进度: 40000 molecules
... (133,885 总计)
全量分子: 133885
节点特征维度: (18, 11)
边特征维度: (37, 5)
平均原子数/分子: 18.0
平均边数/分子: 18.6
预处理完成, 耗时 9.8s
缓存: data/qm9_processed.npz (236MB, pickle)
```

## 训练日志 (3 epochs ≈ 10,314 steps)

```
$ python3 train.py --epochs 3 --cache_file data/qm9_processed.npz
Device: supa (BIREN GPU)
Train: 110000 | Val: 10000 | Test: 13885
Steps/epoch (bs=32): 3438
Model parameters: 372,737

===== 训练开始: 3 epochs =====
Epoch  1/3: Train Loss=0.850017 | Val MAE=0.0375 eV | Val RMSE=0.0446 | 15551 atoms/s
  🏆 New best MAE: 0.0375 (saved)
Epoch  2/3: Train Loss=0.733059 | Val MAE=0.0218 eV | Val RMSE=0.0298 | 16980 atoms/s
  🏆 New best MAE: 0.0218 (saved)
Epoch  3/3: Train Loss=0.001380 | Val MAE=0.0248 eV | Val RMSE=0.0314 | 16974 atoms/s

===== 测试集结果 =====
Test MAE  = 0.0249 eV
Test RMSE = 0.0311 eV
Test 吞吐 = 32209 atoms/s (forward, 含DataLoader)
```

*注: best_model.pt 的 Test MAE = 0.0218 eV（加载 best 权重重新评估，见 evaluate 日志）*

## 评估与可视化

```
$ python3 evaluate.py --checkpoint output_v2/best_model.pt
===== 测试集 (split=test, 13885 molecules) =====
gap: MAE = 0.0218 | RMSE = 0.0294
Saved: output/pred_vs_true.png
Saved: output/error_hist.png
Saved: output/training_curves.png
Saved: output/molecular_graphs.png
```

## 性能基准 (评测标准对齐)

```
$ python3 benchmark.py
Device: supa
Model parameters: 372,737
avg atoms/mol ≈ 18.0

===== 纯 forward 基准 =====
  device: supa
  batch_size: 32
  atoms_per_batch: 552
  ms_per_batch: 6.639
  atoms_per_s: 83146.6
  molecules_per_s: 4820.1
  peak_memory_MB: None (BIREN 无 nvidia-smi, 未采集)
  mode: pure forward (data on device)
  warmup: 10
  iters: 50

===== 端到端基准 (含 DataLoader) =====
  mode: end-to-end (含 DataLoader + H2D)
  batches: 10
  atoms_per_s: 56290.4
  molecules_per_s: 3137.6
  ms_per_batch: 10.199
```

## 性能优化过程记录 (同一环境)

| 方案 | step 耗时 | epoch 估算 | 说明 |
|:-----|:----------|:-----------|:-----|
| 初始 (线性 batching) | ~910ms | 52 min | kernel JIT 编译风暴 (数千 shape) |
| 原子数 bucketing | 115.7ms | 6.6 min | shape 降为 33 种 |
| **统一 shape padding** | **29.7ms** | **1.7 min** | 唯一 shape, 编译 1 次 12.2s |

**诊断依据**: `/tmp/kernel_cache/br-sudnn-workspace-*.json` 文件数增长
(线性 batching 下 8,285 个 kernel 编译产物)；单 batch 首次 4.8~8.5s vs
缓存后 19~22ms。

## 可复现命令

```bash
# SSH 登录 + 环境
ssh -p 30222 121a2657-19e1-4e7c-a1b2-7721e494a33f@fx02.supa.net.cn
source /usr/local/birensupa/sdk/1.11.0.0.rc2/scripts/brsw_set_env.sh
export LD_LIBRARY_PATH=/usr/local/birensupa/sdk/1.11.0.0.rc2/supti/lib:$LD_LIBRARY_PATH

cd /workspace/ai4s/gnn_qm9/code
bash build.sh                       # 0. C++ extension
python3 test_correctness.py         # 0.5 正确性验证 (24 项)
python3 preprocess.py               # 1. 数据 (首次)
python3 train.py --epochs 3         # 2. 训练
python3 evaluate.py                 # 3. 评估
python3 benchmark.py                # 4. 基准
# 完整流程: bash run_all.sh 3
```

## 正确性验证结果 (BIREN GPU, 24/24 通过)

```
$ python3 -u test_correctness.py
测试设备: supa (BIREN GPU)

[0] QM9 真实数据缓存加载
  ✅ 数据划分 110k/10k/13,885
  ✅ batch shape 统一 [B*30, 11]

[1] C++ scatter extension 数值一致性 (vs PyTorch 参考)
  ✅ scatter_add 前向+梯度与参考一致 (3 组随机 shape, rel err ≤1e-5)

[2] PyTorch 原生回退路径
  ✅ 回退路径输出与参考一致

[3] 统一 shape padding collate
  ✅ x/edge_index/edge_attr shape 一致 (30 节点/56 边)
  ✅ mask 标记真实原子/padding
  ✅ 4 个分子真实边端点有效
  ✅ 4 个分子 padding 边只连虚拟节点 (无污染)
  ✅ 真实边内容保持 (端点+offset)

[4] MPNN 前向/反向自检
  ✅ 模型参数量 372,737
  ✅ 前向输出 [4, 1] / 有限 (无 NaN/Inf)
  ✅ 全部 34/34 参数获得有限梯度

[5] 端到端训练冒烟
  ✅ 5 step 训练 loss 有限
  ✅ loss 下降

结果: 24 通过 / 0 失败 → ✅ 全部正确性验证通过
```