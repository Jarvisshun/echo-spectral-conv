"""
Training script for FNO on Navier-Stokes 2D dataset

Usage:
    python train.py                    # Train with default config
    python train.py --epochs 100       # Train for 100 epochs
    python train.py --data path/to/ns.h5  # Use real data
"""

import torch
import torch.nn as nn
import argparse
import time
import os
import json
from datetime import datetime

from model import FNO2d, FNO2dLoss, create_model, DEFAULT_CONFIG
from dataset import create_dataloaders


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch

    Returns:
        avg_loss, throughput (samples/s)
    """
    model.train()
    total_loss = 0
    n_samples = 0
    start_time = time.time()

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.shape[0]
        n_samples += x.shape[0]

    elapsed = time.time() - start_time
    avg_loss = total_loss / n_samples
    throughput = n_samples / elapsed

    return avg_loss, throughput


@torch.no_grad()
def evaluate(model, test_loader, criterion, device):
    """Evaluate on test set

    Returns:
        avg_loss, per_sample_l2_errors
    """
    model.eval()
    total_loss = 0
    n_samples = 0
    l2_errors = []

    for x, y in test_loader:
        x, y = x.to(device), y.to(device)

        pred = model(x)
        loss = criterion(pred, y)

        # Per-sample L2 error
        per_sample_l2 = torch.norm(pred - y, dim=(-2, -1)) / torch.norm(y, dim=(-2, -1))
        l2_errors.append(per_sample_l2.cpu())

        total_loss += loss.item() * x.shape[0]
        n_samples += x.shape[0]

    avg_loss = total_loss / n_samples
    return avg_loss, l2_errors


def save_checkpoint(model, optimizer, scheduler, epoch, loss, path):
    """Save training checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
    }, path)


def train(config: dict):
    """Main training function

    Args:
        config: Training configuration dictionary
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Create output directory
    output_dir = config.get('output_dir', 'output')
    os.makedirs(output_dir, exist_ok=True)

    # Create model
    model = create_model(config).to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    # Create dataloaders
    train_loader, test_loader = create_dataloaders(config)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # Loss and optimizer
    criterion = FNO2dLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.get('learning_rate', 1e-3),
        weight_decay=config.get('weight_decay', 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.get('n_epochs', 100),
    )

    # Training loop
    n_epochs = config.get('n_epochs', 100)
    log_interval = config.get('log_interval', 10)
    best_loss = float('inf')

    print(f"\nStarting training for {n_epochs} epochs...")
    print("=" * 70)

    training_log = []

    for epoch in range(1, n_epochs + 1):
        # Train
        train_loss, throughput = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Evaluate
        test_loss, l2_errors = evaluate(
            model, test_loader, criterion, device
        )

        # Update scheduler
        scheduler.step()

        # Log
        all_l2 = torch.cat(l2_errors).mean().item() if l2_errors else 0.0
        log_entry = {
            'epoch': epoch,
            'train_loss': train_loss,
            'test_loss': test_loss,
            'mean_l2': all_l2,
            'lr': optimizer.param_groups[0]['lr'],
            'throughput': throughput,
        }
        training_log.append(log_entry)

        if epoch % log_interval == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{n_epochs}: "
                  f"Train Loss={train_loss:.6f}, "
                  f"Test Loss={test_loss:.6f}, "
                  f"Mean L2={log_entry['mean_l2']:.6f}, "
                  f"LR={log_entry['lr']:.2e}, "
                  f"Throughput={throughput:.1f} samples/s")

        # Save best model
        if test_loss < best_loss:
            best_loss = test_loss
            save_checkpoint(model, optimizer, scheduler, epoch, test_loss,
                          os.path.join(output_dir, 'best_model.pt'))

    # Save final model
    save_checkpoint(model, optimizer, scheduler, n_epochs, test_loss,
                    os.path.join(output_dir, 'final_model.pt'))

    # Save training log
    with open(os.path.join(output_dir, 'training_log.json'), 'w') as f:
        json.dump(training_log, f, indent=2)

    # Save config
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    print("=" * 70)
    print(f"Training complete!")
    print(f"Best test loss: {best_loss:.6f}")
    print(f"Final mean L2: {training_log[-1]['mean_l2']:.6f}")
    print(f"Models saved to: {output_dir}/")

    return model, training_log


def main():
    parser = argparse.ArgumentParser(description='Train FNO on Navier-Stokes 2D')
    parser.add_argument('--modes', type=int, default=12, help='Number of Fourier modes')
    parser.add_argument('--width', type=int, default=32, help='Channel width')
    parser.add_argument('--layers', type=int, default=4, help='Number of Fourier layers')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--n_train', type=int, default=1000, help='Number of training samples')
    parser.add_argument('--n_test', type=int, default=200, help='Number of test samples')
    parser.add_argument('--T_in', type=int, default=10, help='Number of input time steps')
    parser.add_argument('--T_out', type=int, default=1, help='Number of output time steps')
    parser.add_argument('--resolution', type=int, default=64, help='Spatial resolution')
    parser.add_argument('--data', type=str, default=None, help='Path to HDF5 data file')
    parser.add_argument('--output_dir', type=str, default='output', help='Output directory')
    parser.add_argument('--log_interval', type=int, default=10, help='Log interval')

    args = parser.parse_args()

    # Build config
    config = {
        'modes': args.modes,
        'width': args.width,
        'n_layers': args.layers,
        'n_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'weight_decay': 1e-4,
        'n_train': args.n_train,
        'n_test': args.n_test,
        'T_in': args.T_in,
        'T_out': args.T_out,
        'resolution': args.resolution,
        'train_data_path': args.data,
        'test_data_path': args.data,
        'output_dir': args.output_dir,
        'log_interval': args.log_interval,
        'seed': 42,
    }

    # Train
    model, log = train(config)


if __name__ == "__main__":
    main()
