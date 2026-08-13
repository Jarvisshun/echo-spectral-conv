"""
性能基准测试: QM9 / BIREN GPU (进阶题 B)

评测标准对齐 (性能 10%):
  - 主指标: atoms/s = Σn_atoms / t_wall  (warmup≥10, 统计≥50)
  - 辅指标: molecules/s, ms/batch, 峰值显存 MB
  - 声明: 纯 forward / 含 DataLoader

用法:
    python benchmark.py [--batch_size 32] [--n_batches 50]
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from model import create_model, DEFAULT_CONFIG
from dataset import create_dataloaders
from train import get_device


def benchmark(model, loader, device, n_warmup=10, n_iters=50):
    """纯 forward 基准 (数据已在 GPU 上, 重复前向)

    Returns:
        dict: atoms/s, molecules/s, ms/batch, 峰值显存 MB
    """
    # 取一个 batch 固定在设备上
    batch = next(iter(loader))
    x = batch['x'].to(device)
    edge_index = batch['edge_index'].to(device)
    edge_attr = batch['edge_attr'].to(device)
    batch_idx = batch['batch_idx'].to(device)
    n_atoms = batch['n_atoms'].to(device)
    mask = batch.get('mask')
    if mask is not None:
        mask = mask.to(device)
    n_mols = batch['y'].shape[0]
    n_atoms_total = n_atoms.sum().item()

    model.eval()
    with torch.no_grad():
        # warmup
        for _ in range(max(n_warmup, 1)):
            _ = model(x, edge_index, edge_attr, batch_idx, n_atoms, mask)
        # 同步 (SUPA)
        if str(device) in ('cuda', 'supa'):
            torch.cuda.synchronize() if str(device) == 'cuda' else None

        # 计时
        times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = model(x, edge_index, edge_attr, batch_idx, n_atoms, mask)
            t1 = time.perf_counter()
            times.append(t1 - t0)
        if str(device) == 'cuda':
            torch.cuda.synchronize()

    times = np.array(times)
    avg_s = times.mean()
    ms_per_batch = avg_s * 1000
    atoms_per_s = n_atoms_total / avg_s
    molecules_per_s = n_mols / avg_s

    # 峰值显存
    peak_mb = None
    if str(device) == 'cuda':
        peak_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
    else:
        try:
            import subprocess
            # BIREN: 从 biren-smi 读取显存 (存在则使用)
            r = subprocess.run(['biren-smi', '--query-gpu=memory.used', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                peak_mb = float(r.stdout.strip().split()[0])
        except Exception:
            pass

    result = {
        'device': str(device),
        'batch_size': n_mols,
        'atoms_per_batch': n_atoms_total,
        'ms_per_batch': round(ms_per_batch, 3),
        'atoms_per_s': round(atoms_per_s, 1),
        'molecules_per_s': round(molecules_per_s, 1),
        'peak_memory_MB': round(peak_mb, 1) if peak_mb else None,
        'mode': 'pure forward (data on device)',
        'warmup': n_warmup,
        'iters': n_iters,
    }
    return result


def benchmark_end2end(model, loader, device, n_batches=10):
    """端到端基准 (含 DataLoader + 设备拷贝)"""
    model.eval()
    total_atoms, total_mols, n_b = 0, 0, 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            x = batch['x'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_attr = batch['edge_attr'].to(device)
            batch_idx = batch['batch_idx'].to(device)
            n_atoms = batch['n_atoms'].to(device)
            mask = batch.get('mask')
            if mask is not None:
                mask = mask.to(device)
            _ = model(x, edge_index, edge_attr, batch_idx, n_atoms, mask)
            total_atoms += n_atoms.sum().item()
            total_mols += batch['y'].shape[0]
            n_b += 1
            if n_b >= n_batches:
                break
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return {
        'mode': 'end-to-end (含 DataLoader + H2D)',
        'batches': n_b,
        'atoms_per_s': round(total_atoms / elapsed, 1),
        'molecules_per_s': round(total_mols / elapsed, 1),
        'ms_per_batch': round(elapsed / n_b * 1000, 3),
    }


def main():
    parser = argparse.ArgumentParser(description='QM9 GNN 性能基准 (BIREN)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--n_batches', type=int, default=50, help='纯forward统计批次')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--cache_file', type=str, default=None)
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    config = {
        **DEFAULT_CONFIG,
        'batch_size': args.batch_size,
        'hidden_dim': args.hidden_dim,
        'n_layers': args.layers,
        'data_dir': args.data_dir,
        'cache_file': args.cache_file,
    }
    model = create_model(config).to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    train_loader, val_loader, test_loader = create_dataloaders(config)
    # 统计平均原子数
    total_atoms = 0
    n_mols = 0
    for b in val_loader:
        total_atoms += b['n_atoms'].sum().item()
        n_mols += b['y'].shape[0]
        if n_mols >= 500:
            break
    print(f"avg atoms/mol ≈ {total_atoms / n_mols:.1f}")

    print("\n===== 纯 forward 基准 =====")
    r1 = benchmark(model, val_loader, device,
                   n_warmup=10, n_iters=args.n_batches)
    for k, v in r1.items():
        print(f"  {k}: {v}")

    print("\n===== 端到端基准 (含 DataLoader) =====")
    r2 = benchmark_end2end(model, val_loader, device, n_batches=10)
    for k, v in r2.items():
        print(f"  {k}: {v}")

    os.makedirs('output', exist_ok=True)
    with open('output/benchmark.json', 'w') as f:
        json.dump({'pure_forward': r1, 'end_to_end': r2}, f, indent=2)
    print("\nbenchmark.json 已保存")


if __name__ == '__main__':
    main()