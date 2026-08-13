"""
Evaluation and Visualization for FNO on Navier-Stokes 2D

Generates:
- Prediction vs Ground Truth comparison plots
- Error distribution visualization
- Performance metrics report
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import json
import argparse

from model import FNO2d, create_model, DEFAULT_CONFIG
from dataset import create_dataloaders


def load_model(checkpoint_path: str, config: dict, device: torch.device) -> FNO2d:
    """Load trained model from checkpoint

    Args:
        checkpoint_path: Path to model checkpoint
        config: Model configuration
        device: torch device

    Returns:
        Loaded model
    """
    model = create_model(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


@torch.no_grad()
def predict(model, x, device):
    """Run prediction

    Args:
        model: FNO model
        x: Input tensor [B, T_in, H, W]
        device: torch device

    Returns:
        Prediction tensor [B, T_out, H, W]
    """
    x = x.to(device)
    return model(x)


def visualize_prediction(pred, target, sample_idx=0, save_path=None):
    """Visualize prediction vs ground truth

    Args:
        pred: [B, T_out, H, W] prediction
        target: [B, T_out, H, W] ground truth
        sample_idx: Which sample to visualize
        save_path: Path to save figure
    """
    pred_np = pred[sample_idx, 0].cpu().numpy()
    target_np = target[sample_idx, 0].cpu().numpy()
    error_np = np.abs(pred_np - target_np)

    fig = plt.figure(figsize=(15, 4))
    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 0.05])

    # Ground Truth
    ax0 = fig.add_subplot(gs[0])
    im0 = ax0.imshow(target_np, cmap='RdBu_r', origin='lower')
    ax0.set_title('Ground Truth', fontsize=12)
    ax0.set_xlabel('x')
    ax0.set_ylabel('y')

    # Prediction
    ax1 = fig.add_subplot(gs[1])
    im1 = ax1.imshow(pred_np, cmap='RdBu_r', origin='lower',
                     vmin=target_np.min(), vmax=target_np.max())
    ax1.set_title('FNO Prediction', fontsize=12)
    ax1.set_xlabel('x')

    # Error
    ax2 = fig.add_subplot(gs[2])
    im2 = ax2.imshow(error_np, cmap='hot', origin='lower')
    ax2.set_title('Absolute Error', fontsize=12)
    ax2.set_xlabel('x')

    # Colorbar
    cax = fig.add_subplot(gs[3])
    plt.colorbar(im2, cax=cax)

    plt.suptitle('FNO Navier-Stokes Prediction', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")

    plt.close()


def visualize_multiple_samples(pred, target, n_samples=4, save_path=None):
    """Visualize multiple samples

    Args:
        pred: [B, T_out, H, W] prediction
        target: [B, T_out, H, W] ground truth
        n_samples: Number of samples to show
        save_path: Path to save figure
    """
    n = min(n_samples, pred.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(12, 3 * n))

    if n == 1:
        axes = axes.reshape(1, -1)

    for i in range(n):
        pred_np = pred[i, 0].cpu().numpy()
        target_np = target[i, 0].cpu().numpy()
        error_np = np.abs(pred_np - target_np)

        # Ground Truth
        im0 = axes[i, 0].imshow(target_np, cmap='RdBu_r', origin='lower')
        axes[i, 0].set_title(f'Sample {i+1}: Ground Truth')
        axes[i, 0].set_ylabel('y' if i == 0 else '')

        # Prediction
        im1 = axes[i, 1].imshow(pred_np, cmap='RdBu_r', origin='lower',
                                vmin=target_np.min(), vmax=target_np.max())
        axes[i, 1].set_title(f'Sample {i+1}: Prediction')

        # Error
        im2 = axes[i, 2].imshow(error_np, cmap='hot', origin='lower')
        axes[i, 2].set_title(f'Sample {i+1}: Error')

    plt.suptitle('FNO Navier-Stokes - Multiple Samples', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved multi-sample visualization to {save_path}")

    plt.close()


def plot_training_log(log_path, save_path=None):
    """Plot training curves

    Args:
        log_path: Path to training_log.json
        save_path: Path to save figure
    """
    with open(log_path, 'r') as f:
        log = json.load(f)

    epochs = [entry['epoch'] for entry in log]
    train_losses = [entry['train_loss'] for entry in log]
    test_losses = [entry['test_loss'] for entry in log]
    l2_errors = [entry['mean_l2'] for entry in log]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss curves
    ax1.plot(epochs, train_losses, label='Train Loss', alpha=0.8)
    ax1.plot(epochs, test_losses, label='Test Loss', alpha=0.8)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # L2 error
    ax2.plot(epochs, l2_errors, label='Mean L2 Error', color='green')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('L2 Error')
    ax2.set_title('Mean Relative L2 Error')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")

    plt.close()


def compute_metrics(pred, target):
    """Compute evaluation metrics

    Args:
        pred: [B, T_out, H, W]
        target: [B, T_out, H, W]

    Returns:
        Dictionary of metrics
    """
    # Per-sample L2 error
    l2_errors = torch.norm(pred - target, dim=(-2, -1)) / torch.norm(target, dim=(-2, -1))

    # MSE
    mse = torch.mean((pred - target) ** 2)

    # MAE
    mae = torch.mean(torch.abs(pred - target))

    return {
        'mean_l2': l2_errors.mean().item(),
        'std_l2': l2_errors.std().item(),
        'max_l2': l2_errors.max().item(),
        'min_l2': l2_errors.min().item(),
        'mse': mse.item(),
        'mae': mae.item(),
    }


def evaluate_model(model, test_loader, device, output_dir='output'):
    """Full evaluation pipeline

    Args:
        model: Trained FNO model
        test_loader: Test data loader
        device: torch device
        output_dir: Directory to save outputs
    """
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("Evaluating FNO Model")
    print("=" * 60)

    # Collect predictions
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            all_preds.append(pred.cpu())
            all_targets.append(y.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Compute metrics
    metrics = compute_metrics(all_preds, all_targets)

    print(f"\nEvaluation Metrics:")
    print(f"  Mean Relative L2 Error: {metrics['mean_l2']:.6f}")
    print(f"  Std L2 Error:           {metrics['std_l2']:.6f}")
    print(f"  Max L2 Error:           {metrics['max_l2']:.6f}")
    print(f"  Min L2 Error:           {metrics['min_l2']:.6f}")
    print(f"  MSE:                    {metrics['mse']:.6f}")
    print(f"  MAE:                    {metrics['mae']:.6f}")

    # Save metrics
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    # Generate visualizations
    print("\nGenerating visualizations...")

    # Single sample visualization
    visualize_prediction(
        all_preds, all_targets, sample_idx=0,
        save_path=os.path.join(output_dir, 'prediction_single.png')
    )

    # Multiple samples
    visualize_multiple_samples(
        all_preds, all_targets, n_samples=4,
        save_path=os.path.join(output_dir, 'prediction_multi.png')
    )

    # Training curves (if available)
    log_path = os.path.join(output_dir, 'training_log.json')
    if os.path.exists(log_path):
        plot_training_log(
            log_path,
            save_path=os.path.join(output_dir, 'training_curves.png')
        )

    print(f"\nAll outputs saved to {output_dir}/")
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate FNO on Navier-Stokes 2D')
    parser.add_argument('--checkpoint', type=str, default='output/best_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='output/config.json',
                       help='Path to config file')
    parser.add_argument('--data', type=str, default=None,
                       help='Path to test data (overrides config)')
    parser.add_argument('--output_dir', type=str, default='output',
                       help='Output directory')
    parser.add_argument('--n_test', type=int, default=200,
                       help='Number of test samples')

    args = parser.parse_args()

    # Load config
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = DEFAULT_CONFIG.copy()
        config['n_test'] = args.n_test

    if args.data:
        config['test_data_path'] = args.data
    config['n_test'] = args.n_test

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    model = load_model(args.checkpoint, config, device)
    print(f"Model loaded from {args.checkpoint}")

    # Create test dataloader
    _, test_loader = create_dataloaders(config)

    # Evaluate
    metrics = evaluate_model(model, test_loader, device, args.output_dir)


if __name__ == "__main__":
    main()
