# API 文档

## QM9Dataset

QM9 真实数据集（gdb9.sdf + gdb9.sdf.csv）加载与图构建。

```python
from dataset import QM9Dataset

ds = QM9Dataset(data_path='data', cache_file='data/qm9_processed.npz',
                split='train', property_name='gap', seed=42)
len(ds)        # 110000 (train), 10000 (val), 13885 (test)
item = ds[0]   # {'x': [N,11], 'edge_index': [2,2E], 'edge_attr': [2E,5],
               #  'y': scalar, 'n_atoms': int, 'pos': [N,3]}
```

### 参数

| 参数 | 类型 | 说明 |
|:-----|:-----|:-----|
| data_path | str | SDF/CSV 所在目录 |
| data_type | str | 'raw'（解析 SDF）/ 'processed'（缓存） |
| cache_file | str | pickle 缓存路径 |
| split | str | 'train' / 'val' / 'test'（110k/10k/13885） |
| property_name | str | 'gap' (HOMO-LUMO) / 'mu' (偶极矩) |
| seed | int | 划分随机种子（默认 42） |

### 特征说明

- 节点 [N, 11]: 元素 one-hot (H,C,N,O,F,P,S,Cl,Br,I) + 原子度数
- 边 [2E, 5]: 双向化键型 one-hot (单/双/三/芳香) + 键长 (Å)
- 目标: gap = lumo - homo (eV)

## create_dataloaders

返回统一 shape padding 的 train/val/test DataLoader。

```python
from dataset import create_dataloaders
train_loader, val_loader, test_loader = create_dataloaders({
    'data_dir': 'data',
    'cache_file': 'data/qm9_processed.npz',
    'batch_size': 32,
    'property_name': 'gap',
})
batch = next(iter(train_loader))
# x [B*30, 11], edge_index [2, B*56], edge_attr [B*56, 5],
# batch_idx [B*30], mask [B*30], n_atoms [B], y [B]
```

> 关键设计: 全数据集 padding 到固定 shape（30 节点/56 边），规避 BIREN kernel JIT 编译风暴。padding 节点 mask=0，readout 自动过滤。

## MPNN

```python
from model import MPNN, create_model

model = create_model({
    'node_input_dim': 11, 'edge_input_dim': 5,
    'hidden_dim': 128, 'output_dim': 1, 'n_layers': 3, 'readout': 'sum',
})
y = model(x, edge_index, edge_attr, batch_idx, n_atoms, mask)
# x [N,11] edge_index [2,E] edge_attr [E,5] batch_idx [N] n_atoms [B] mask [N]
# -> y [B, 1]
```

### 训练指标

- 参数量: 372,737
- hidden: 128，消息传递层: 3（EdgeModel + NodeModel），残差连接
- 消息聚合: 自定义 C++ scatter extension（scatter_ext，autograd）

## scatter_ext (C++)

```python
import scatter_ext
out = scatter_ext.scatter_add(src, index, dim_size)
# src [E,D] index [E] int64 dim_size int -> out [dim_size, D]
# 自动微分: 反向为 gather
```

## 命令行工具

| 命令 | 说明 |
|:-----|:-----|
| `python3 preprocess.py` | 解析 SDF → data/qm9_processed.npz 缓存 |
| `python3 train.py --epochs 3` | 训练（--property mu 切换性质） |
| `python3 evaluate.py --checkpoint output/best_model.pt` | 评估 + 可视化 |
| `python3 benchmark.py` | 性能基准（atoms/s 等） |
| `bash build.sh` | 构建 C++ scatter extension |
| `bash run_all.sh 3` | 一键全流程（构建→数据→训练→评估→基准） |

## 输出文件

| 文件 | 说明 |
|:-----|:-----|
| output/best_model.pt | 最佳验证 MAE 模型 |
| output/final_model.pt | 最终模型 |
| output/config.json | 训练配置 |
| output/training_log.json | 每 epoch 训练日志 |
| output/test_metrics.json | 测试集指标 |
| output/benchmark.json | 性能基准结果 |
| output/pred_vs_true.png | 预测 vs 真实散点图 |
| output/error_hist.png | 误差分布 |
| output/training_curves.png | 训练曲线 |
| output/molecular_graphs.png | 3D 分子结构可视化 |