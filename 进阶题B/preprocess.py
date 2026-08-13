"""
数据预处理: 解析 QM9 原始 SDF -> 图特征缓存 npz (首次运行, 约几分钟)

产出: data/qm9_processed.npz
"""

import os
import time

from dataset import QM9Dataset

if __name__ == '__main__':
    t0 = time.time()
    print("===== QM9 数据预处理 =====")
    ds = QM9Dataset(data_path='data', data_type='raw', split='train')
    print(f"\n全量分子: {len(ds.ys)}")
    print(f"节点特征维度: {ds.xs[0].shape}")
    print(f"边特征维度: {ds.edge_attrs[0].shape if ds.edge_attrs[0].shape[0] > 0 else 'N/A'}")
    print(f"平均原子数/分子: {ds.node_counts.mean():.1f}")
    print(f"平均边数/分子: {sum(e.shape[1] for e in ds.edges) / len(ds.edges):.1f}")

    os.makedirs('data', exist_ok=True)
    ds.save_cache('data/qm9_processed.npz')
    print(f"\n预处理完成, 耗时 {time.time() - t0:.1f}s")
    print("缓存: data/qm9_processed.npz")