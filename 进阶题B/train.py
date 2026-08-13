"""
训练脚本: MPNN 在 QM9 数据集上预测 HOMO-LUMO gap (进阶题 B)

用法:
    python train.py                          # 默认配置训练 (3 epochs)
    python train.py --epochs 1               # 1 个完整 epoch (≈3430 step)
    python train.py --property mu            # 切换性质
    python train.py --hidden_dim 256         # 调参

评测门槛对齐: bs=32 ≈ 3430 step/epoch; 推荐 ≥1 完整 epoch
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import MPNN, create_model, DEFAULT_CONFIG
from dataset import create_dataloaders


def get_device():
    """检测 BIREN SUPA GPU / CUDA / CPU"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    # BIREN 平台: 需显式 import torch_br 注册 supa 设备
    try:
        import torch_br  # noqa: F401  (注册 privateuseone backend)
    except Exception as e:
        print(f"[device] torch_br import failed: {e}")
    try:
        t = torch.empty((1,), device='supa')
        return torch.device('supa')
    except Exception:
        return torch.device('cpu')


def train_epoch(model, loader, optimizer, device):
    """训练一个 epoch, 返回 (avg_loss, throughput_atoms_per_s)"""
    model.train()
    total_loss = 0.0
    total_atoms = 0
    n_batches = 0
    t0 = time.time()

    for batch in loader:
        x = batch['x'].to(device)
        edge_index = batch['edge_index'].to(device)
        edge_attr = batch['edge_attr'].to(device)
        y = batch['y'].to(device)
        batch_idx = batch['batch_idx'].to(device)
        n_atoms = batch['n_atoms'].to(device)
        mask = batch.get('mask')
        if mask is not None:
            mask = mask.to(device)

        optimizer.zero_grad()
        pred = model(x, edge_index, edge_attr, batch_idx, n_atoms, mask).squeeze(-1)
        loss = F.mse_loss(pred, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        total_atoms += n_atoms.sum().item()
        n_batches += 1

    elapsed = max(time.time() - t0, 1e-9)
    return total_loss / max(len(loader.dataset), 1), total_atoms / elapsed, n_batches


@torch.no_grad()
def evaluate(model, loader, device):
    """评估 MAE + RMSE, 返回 (mae, rmse)"""
    model.eval()
    all_pred, all_y, total_atoms = [], [], 0
    t0 = time.time()
    for batch in loader:
        x = batch['x'].to(device)
        edge_index = batch['edge_index'].to(device)
        edge_attr = batch['edge_attr'].to(device)
        y = batch['y'].to(device)
        batch_idx = batch['batch_idx'].to(device)
        n_atoms = batch['n_atoms'].to(device)
        mask = batch.get('mask')
        if mask is not None:
            mask = mask.to(device)

        pred = model(x, edge_index, edge_attr, batch_idx, n_atoms, mask).squeeze(-1)
        all_pred.append(pred.cpu())
        all_y.append(y.cpu())
        total_atoms += n_atoms.sum().item()
    elapsed = max(time.time() - t0, 1e-9)

    pred = torch.cat(all_pred)
    y = torch.cat(all_y)
    mae = torch.abs(pred - y).mean().item()
    rmse = torch.sqrt(torch.mean((pred - y) ** 2)).item()
    return mae, rmse, total_atoms / elapsed


def save_checkpoint(model, optimizer, epoch, mae, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_mae': mae,
    }, path)


def train(config: dict):
    """主训练流程"""
    device = get_device()
    print(f"Device: {device}  ({torch.cuda.get_device_name() if torch.cuda.is_available() else 'BIREN SUPA'})")
    if str(device) == 'supa':
        print("检测到 BIREN GPU (SUPA device)")

    seed = config.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    output_dir = config.get('output_dir', 'output')
    os.makedirs(output_dir, exist_ok=True)

    # 数据
    train_loader, val_loader, test_loader = create_dataloaders(config)
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | "
          f"Test: {len(test_loader.dataset)}")
    print(f"Steps/epoch (bs={config.get('batch_size', 32)}): "
          f"{len(train_loader)}")

    # 模型
    model = create_model(config).to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.get('learning_rate', 1e-3),
        weight_decay=config.get('weight_decay', 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.get('n_epochs', 3) * len(train_loader))

    n_epochs = config.get('n_epochs', 3)
    best_mae = float('inf')
    train_log = []

    print(f"\n===== 训练开始: {n_epochs} epochs =====")
    for epoch in range(1, n_epochs + 1):
        train_loss, train_atoms_s, n_batches = train_epoch(
            model, train_loader, optimizer, device)
        val_mae, val_rmse, _ = evaluate(model, val_loader, device)

        scheduler.step()

        entry = {
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'val_mae': round(val_mae, 6),
            'val_rmse': round(val_rmse, 6),
            'train_atoms_per_s': round(train_atoms_s, 1),
            'lr': optimizer.param_groups[0]['lr'],
        }
        train_log.append(entry)
        print(f"Epoch {epoch:2d}/{n_epochs}: "
              f"Train Loss={train_loss:.6f} | Val MAE={val_mae:.4f} eV | "
              f"Val RMSE={val_rmse:.4f} | {train_atoms_s:.0f} atoms/s")

        if val_mae < best_mae:
            best_mae = val_mae
            save_checkpoint(model, optimizer, epoch, val_mae,
                            os.path.join(output_dir, 'best_model.pt'))
            print(f"  🏆 New best MAE: {best_mae:.4f} (saved)")

    # 最终评估
    test_mae, test_rmse, test_atoms_s = evaluate(model, test_loader, device)
    print(f"\n===== 测试集结果 =====")
    print(f"Test MAE  = {test_mae:.4f} eV")
    print(f"Test RMSE = {test_rmse:.4f} eV")
    print(f"Test 吞吐 = {test_atoms_s:.0f} atoms/s (forward, 含DataLoader)")

    save_checkpoint(model, optimizer, n_epochs, test_mae,
                    os.path.join(output_dir, 'final_model.pt'))

    # 保存日志
    with open(os.path.join(output_dir, 'training_log.json'), 'w') as f:
        json.dump(train_log, f, indent=2)
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump({k: v for k, v in config.items() if not isinstance(v, (bytes,))},
                  f, indent=2)
    with open(os.path.join(output_dir, 'test_metrics.json'), 'w') as f:
        json.dump({'test_mae': test_mae, 'test_rmse': test_rmse,
                   'property': config.get('property_name', 'gap'),
                   'device': str(device)}, f, indent=2)

    print(f"\n输出保存至: {output_dir}/")
    return model, train_log


def main():
    parser = argparse.ArgumentParser(description='Train MPNN on QM9 (进阶题B)')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--property', type=str, default='gap',
                        choices=['gap', 'mu'])
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--cache_file', type=str, default=None,
                        help='预处理缓存 npz 路径 (二次加载加速)')
    parser.add_argument('--output_dir', type=str, default='output')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    config = {
        'n_epochs': args.epochs,
        'batch_size': args.batch_size,
        'hidden_dim': args.hidden_dim,
        'n_layers': args.layers,
        'learning_rate': args.lr,
        'weight_decay': 1e-4,
        'property_name': args.property,
        'data_dir': args.data_dir,
        'cache_file': args.cache_file,
        'output_dir': args.output_dir,
        'seed': args.seed,
    }
    model, log = train(config)


if __name__ == '__main__':
    main()