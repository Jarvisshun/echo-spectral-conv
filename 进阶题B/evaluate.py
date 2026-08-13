"""
评估与可视化: QM9 GNN (进阶题 B)

产出:
  - output/metrics.json   测试集 MAE/RMSE
  - output/pred_vs_true.png  预测 vs 真实散点图
  - output/error_hist.png    误差分布直方图
  - output/training_curves.png 训练曲线 (如有训练日志)
  - output/molecular_graphs.png 分子图结构与预测展示
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import create_model, DEFAULT_CONFIG
from dataset import create_dataloaders
from train import get_device


@torch.no_grad()
def predict(model, loader, device):
    """返回 (preds, targets, atom_counts)"""
    model.eval()
    preds, targets, atoms = [], [], []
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

        p = model(x, edge_index, edge_attr, batch_idx, n_atoms, mask).squeeze(-1)
        preds.append(p.cpu())
        targets.append(y.cpu())
        atoms.append(n_atoms.cpu())
    return (torch.cat(preds), torch.cat(targets), torch.cat(atoms))


def plot_pred_vs_true(pred, y, prop_name, save_path):
    plt.figure(figsize=(7, 7))
    plt.scatter(y, pred, s=4, alpha=0.3, color='#2b6cb0')
    lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
    plt.plot(lims, lims, 'r--', lw=1.5, label='y = x')
    plt.xlabel(f'True {prop_name} (eV)')
    plt.ylabel(f'Predicted {prop_name} (eV)')
    plt.title(f'QM9 {prop_name} Prediction\nMAE={torch.abs(pred-y).mean():.4f} eV, '
              f'RMSE={torch.sqrt(((pred-y)**2).mean()):.4f} eV')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_error_hist(pred, y, save_path):
    err = (pred - y).numpy()
    plt.figure(figsize=(7, 4.5))
    plt.hist(err, bins=80, color='#3182ce', alpha=0.8)
    plt.axvline(0, color='red', ls='--', lw=1.2)
    plt.xlabel('Prediction error (eV)')
    plt.ylabel('Count')
    plt.title(f'Error Distribution (mean={err.mean():+.4f}, '
              f'std={err.std():.4f})')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_training_curves(log_path, save_path):
    """从 training_log.json 绘制训练曲线 (如存在)"""
    if not os.path.exists(log_path):
        print("No training log, skip training curves")
        return
    with open(log_path) as f:
        log = json.load(f)
    epochs = [e['epoch'] for e in log]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [e['train_loss'] for e in log], 'o-', color='#2b6cb0')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Train MSE Loss')
    axes[0].set_title('Training Loss')
    axes[1].plot(epochs, [e['val_mae'] for e in log], 'o-', color='#c53030')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Val MAE (eV)')
    axes[1].set_title('Validation MAE')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def get_molecule_stats(data_loader, k=5):
    """从 batch 中提取几个分子用于 3D 图可视化"""
    stats = []
    for batch in data_loader:
        pos_all = batch['pos']          # [N_total, 3]
        ys = batch['y']
        batch_idx = batch['batch_idx']
        xs_feat = batch['x']
        for g in range(min(k, ys.shape[0])):
            mask = batch_idx == g
            pos = pos_all[mask].numpy()              # 3D 坐标
            z_idx = xs_feat[mask, :10].argmax(dim=1).numpy()  # 元素
            node_global = mask.nonzero().squeeze(1)
            edge_mask = torch.isin(batch['edge_index'][0], node_global) & torch.isin(batch['edge_index'][1], node_global)
            e = batch['edge_index'][:, edge_mask].numpy()
            # 映射回局部索引
            local = {int(gid): i for i, gid in enumerate(node_global.tolist())}
            e_local = np.array([[local[int(a)], local[int(b)]] for a, b in e.T]).T
            stats.append({'pos': pos, 'edges': e_local, 'y': float(ys[g]),
                          'z_idx': z_idx, 'formula': _formula(z_idx)})
        break
    return stats


def _formula(z_idx):
    """由元素索引生成化学式"""
    from dataset import ELEMENTS
    from collections import Counter
    c = Counter(ELEMENTS[i] for i in z_idx if i < len(ELEMENTS))
    return ''.join(f"{el}{n if n > 1 else ''}" for el, n in sorted(c.items()))


def plot_molecular_graphs(stats, save_path):
    """3D 旋转展示分子结构 (球棍模型)"""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from dataset import ELEMENTS
    colors = {'H': '#aaaaaa', 'C': '#303030', 'N': '#3030ff',
              'O': '#ff3030', 'F': '#30ff30'}
    fig = plt.figure(figsize=(16, 3.2 * len(stats)))
    for i, s in enumerate(stats):
        ax = fig.add_subplot(len(stats), 1, i + 1, projection='3d')
        pos = s['pos']
        for a, b in s['edges'].T:
            ax.plot([pos[a, 0], pos[b, 0]], [pos[a, 1], pos[b, 1]],
                    [pos[a, 2], pos[b, 2]], 'k-', lw=1, alpha=0.7)
        for j, p in enumerate(pos):
            el = ELEMENTS[s['z_idx'][j]] if s['z_idx'][j] < len(ELEMENTS) else 'C'
            ax.scatter(*p, s=120, color=colors.get(el, '#303030'),
                       edgecolors='black', linewidths=0.5)
        ax.set_title(f"{s['formula']}  |  True { 'gap' } = {s['y']:.4f} eV")
        ax.set_axis_off()
        # 视角旋转
        ax.view_init(elev=20, azim=45 + 30 * i)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate QM9 GNN (进阶题B)')
    parser.add_argument('--checkpoint', type=str, default='output/best_model.pt')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--cache_file', type=str, default=None)
    parser.add_argument('--property', type=str, default='gap', choices=['gap', 'mu'])
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--output_dir', type=str, default='output')
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    config = {
        **DEFAULT_CONFIG,
        'property_name': args.property,
        'data_dir': args.data_dir,
        'cache_file': args.cache_file,
        'hidden_dim': args.hidden_dim,
        'n_layers': args.layers,
        'output_dir': args.output_dir,
    }

    model = create_model(config).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Loaded checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch')}, "
          f"val_mae {ckpt.get('val_mae', 'n/a')})")

    _, _, test_loader = create_dataloaders(config)
    pred, y, atoms = predict(model, test_loader, device)

    mae = torch.abs(pred - y).mean().item()
    rmse = torch.sqrt(((pred - y) ** 2).mean()).item()
    print(f"\n===== 测试集 (split=test, {len(y)} molecules) =====")
    print(f"{args.property}: MAE = {mae:.4f} | RMSE = {rmse:.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump({'property': args.property, 'mae': mae, 'rmse': rmse,
                   'n_test': len(y)}, f, indent=2)

    plot_pred_vs_true(pred, y, args.property,
                      os.path.join(args.output_dir, 'pred_vs_true.png'))
    plot_error_hist(pred, y,
                    os.path.join(args.output_dir, 'error_hist.png'))
    plot_training_curves(os.path.join(args.output_dir, 'training_log.json'),
                         os.path.join(args.output_dir, 'training_curves.png'))

    stats = get_molecule_stats(test_loader, k=3)
    plot_molecular_graphs(stats, os.path.join(args.output_dir, 'molecular_graphs.png'))

    print("\n评估完成!")


if __name__ == '__main__':
    main()