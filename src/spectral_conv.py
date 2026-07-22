"""
Spectral Convolution - FNO Core Operator

This module implements the Spectral Convolution operator for Fourier Neural Operators.
"""

import torch
import torch.nn as nn
import torch.fft

try:
    import spectral_conv_ext
    HAS_CUDA_EXT = True
except ImportError:
    HAS_CUDA_EXT = False


class SpectralConv2d(nn.Module):
    """2D Spectral Convolution for FNO

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        modes1: Number of Fourier modes in first spatial dimension
        modes2: Number of Fourier modes in second spatial dimension

    Shape:
        - Input: (B, C_in, H, W)
        - Output: (B, C_out, H, W)

    Examples:
        >>> layer = SpectralConv2d(32, 64, 16, 16)
        >>> x = torch.randn(4, 32, 64, 64)
        >>> y = layer(x)
    """
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if HAS_CUDA_EXT:
            return spectral_conv_ext.forward(x, self.weights1, self.weights2, self.modes1, self.modes2)
        else:
            return self._forward_pytorch(x)

    def _forward_pytorch(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        # Positive frequencies
        out_ft[:, :, :self.modes1, :self.modes2] = \
            torch.einsum("bixy,ioxy->boxy",
                        x_ft[:, :, :self.modes1, :self.modes2], self.weights1)

        # Negative frequencies
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            torch.einsum("bixy,ioxy->boxy",
                        x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        return torch.fft.irfft2(out_ft, s=(H, W))


class SpectralConv3d(nn.Module):
    """3D Spectral Convolution for FNO

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        modes1: Number of Fourier modes in first spatial dimension
        modes2: Number of Fourier modes in second spatial dimension
        modes3: Number of Fourier modes in third spatial dimension

    Shape:
        - Input: (B, C, D, H, W)
        - Output: (B, C_out, D, H, W)
    """
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int, modes3: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])
        out_ft = torch.zeros(B, self.out_channels, D, H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        # 8 frequency regions
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            torch.einsum("bixyz,ioxyz->boxyz",
                        x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            torch.einsum("bixyz,ioxyz->boxyz",
                        x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            torch.einsum("bixyz,ioxyz->boxyz",
                        x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            torch.einsum("bixyz,ioxyz->boxyz",
                        x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)

        return torch.fft.irfftn(out_ft, s=(D, H, W))


# Export public API
__all__ = ['SpectralConv2d', 'SpectralConv3d']
