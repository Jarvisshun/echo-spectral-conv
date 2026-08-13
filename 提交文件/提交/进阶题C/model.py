"""
FNO Model for 2D Navier-Stokes equation
Reuses SpectralConv2d from the required problem
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# Import SpectralConv2d from the required problem
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
try:
    from spectral_conv import SpectralConv2d
except ImportError:
    # Fallback: define locally if import fails
    import torch.fft as fft

    class SpectralConv2d(nn.Module):
        """2D Spectral Convolution - local fallback"""
        def __init__(self, in_channels, out_channels, modes1, modes2):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.modes1 = modes1
            self.modes2 = modes2
            scale = 1.0 / (in_channels * out_channels)
            self.weights1 = nn.Parameter(
                scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))
            self.weights2 = nn.Parameter(
                scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))

        def forward(self, x):
            B, C_in, H, W = x.shape
            x_ft = fft.rfft2(x)
            out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1,
                                 dtype=torch.cfloat, device=x.device)
            out_ft[:, :, :self.modes1, :self.modes2] = \
                torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
            out_ft[:, :, -self.modes1:, :self.modes2] = \
                torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)
            return fft.irfft2(out_ft, s=(H, W))


class FourierLayer(nn.Module):
    """Single Fourier Layer: spectral conv + skip connection + activation

    Args:
        width: Channel width
        modes1: Number of Fourier modes in first dimension
        modes2: Number of Fourier modes in second dimension
    """
    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral_conv = SpectralConv2d(width, width, modes1, modes2)
        self.conv = nn.Conv2d(width, width, 1)  # 1x1 skip connection
        self.norm = nn.InstanceNorm2d(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass

        Args:
            x: [B, width, H, W]

        Returns:
            [B, width, H, W]
        """
        return F.gelu(self.norm(self.spectral_conv(x) + self.conv(x)))


class FNO2d(nn.Module):
    """Fourier Neural Operator for 2D Navier-Stokes

    Predicts vorticity field at t=T given vorticity fields at t=0..T_in-1

    Args:
        modes1: Number of Fourier modes in first dimension
        modes2: Number of Fourier modes in second dimension
        width: Channel width for Fourier layers
        n_layers: Number of Fourier layers (≥ 4 required)
        in_channels: Number of input time steps (T_in)
        out_channels: Number of output time steps (T_out)
    """
    def __init__(self, modes1: int = 12, modes2: int = 12, width: int = 32,
                 n_layers: int = 4, in_channels: int = 10, out_channels: int = 1):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.n_layers = n_layers

        # Input lifting: +2 for grid coordinates
        self.lift = nn.Conv2d(in_channels + 2, width, 1)

        # Fourier layers
        self.fourier_layers = nn.ModuleList([
            FourierLayer(width, modes1, modes2) for _ in range(n_layers)
        ])

        # Output projection
        self.project = nn.Sequential(
            nn.Conv2d(width, 128, 1),
            nn.GELU(),
            nn.Conv2d(128, out_channels, 1)
        )

    def get_grid(self, shape, device):
        """Generate grid coordinates

        Args:
            shape: [B, C, H, W]
            device: torch device

        Returns:
            [B, 2, H, W] grid coordinates
        """
        B, C, H, W = shape
        gridx = torch.linspace(0, 1, H, device=device).reshape(1, 1, H, 1).expand(B, 1, H, W)
        gridy = torch.linspace(0, 1, W, device=device).reshape(1, 1, 1, W).expand(B, 1, H, W)
        return torch.cat([gridx, gridy], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass

        Args:
            x: [B, T_in, H, W] input vorticity fields

        Returns:
            [B, T_out, H, W] predicted vorticity fields
        """
        # Concatenate grid coordinates
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat([x, grid], dim=1)  # [B, T_in+2, H, W]

        # Lift to higher dimension
        x = self.lift(x)  # [B, width, H, W]

        # Fourier layers
        for layer in self.fourier_layers:
            x = layer(x)

        # Project to output
        x = self.project(x)  # [B, T_out, H, W]
        return x

    def count_parameters(self) -> int:
        """Count total number of parameters"""
        return sum(p.numel() for p in self.parameters())


class FNO2dLoss(nn.Module):
    """Relative L2 loss for FNO

    L = ||pred - target|| / ||target||
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute relative L2 loss

        Args:
            pred: [B, T_out, H, W]
            target: [B, T_out, H, W]

        Returns:
            Scalar loss
        """
        return torch.norm(pred - target) / torch.norm(target)


def create_model(config: dict) -> FNO2d:
    """Create FNO model from config

    Args:
        config: Dictionary with model configuration

    Returns:
        FNO2d model
    """
    return FNO2d(
        modes1=config.get('modes', 12),
        modes2=config.get('modes', 12),
        width=config.get('width', 32),
        n_layers=config.get('n_layers', 4),
        in_channels=config.get('T_in', 10),
        out_channels=config.get('T_out', 1),
    )


# Default configuration
DEFAULT_CONFIG = {
    'modes': 12,
    'width': 32,
    'n_layers': 4,
    'T_in': 10,
    'T_out': 1,
    'resolution': 64,
    'batch_size': 16,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'n_epochs': 100,
    'n_train': 1000,
    'n_test': 200,
}


if __name__ == "__main__":
    # Test model creation
    model = create_model(DEFAULT_CONFIG)
    print(f"Model parameters: {model.count_parameters():,}")

    # Test forward pass
    x = torch.randn(2, 10, 64, 64)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
