"""
Spectral Convolution - FNO Core Operator

壁仞 BIREN GPU 上的傅里叶神经算子核心算子 —— Spectral Convolution。

计算流程:
    input x [B, C_in, H, W]
    → rfft2 (FFT 到频域)
    → 频域复数矩阵乘 (可学习权重, 截断低频模态)
    → irfft2 (IFFT 回空间域)
    output y [B, C_out, H, W]
"""

import logging
import torch
import torch.nn as nn
import torch.fft

logger = logging.getLogger(__name__)

# 优先加载 C++ 扩展 (torch.extension / SUPA 封装)，若不可用则回退到纯 PyTorch
try:
    import spectral_conv_ext  # type: ignore
    HAS_CPP_EXT = True
    logger.info("C++ 扩展 (spectral_conv_ext) 已加载，将使用编译的扩展执行")
except ImportError:
    HAS_CPP_EXT = False
    logger.warning("C++ 扩展 (spectral_conv_ext) 未找到，回退到 PyTorch 原生实现")


class SpectralConv2d(nn.Module):
    """2D Spectral Convolution 算子

    在频域执行可学习的复数矩阵乘，截断至指定的低频模态数，
    实现分辨率无关的全局卷积核学习。

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        modes1: 第一空间维保留的傅里叶模态数
        modes2: 第二空间维保留的傅里叶模态数

    Shape:
        - Input:  (B, C_in,  H, W)
        - Output: (B, C_out, H, W)

    Examples:
        >>> layer = SpectralConv2d(32, 64, 16, 16)
        >>> x = torch.randn(4, 32, 64, 64)
        >>> y = layer(x)          # (4, 64, 64, 64)
        >>> loss = y.sum()
        >>> loss.backward()       # autograd 支持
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
        """前向传播

        优先走 C++ 扩展路径 (编译后的 .so)，不可用时回退到纯 PyTorch。
        """
        if HAS_CPP_EXT:
            return spectral_conv_ext.forward(
                x, self.weights1, self.weights2, self.modes1, self.modes2
            )
        return self._forward_pytorch(x)

    def _forward_pytorch(self, x: torch.Tensor) -> torch.Tensor:
        """纯 PyTorch 回退实现 (算法参考 / CPU 调试用)

        使用 narrow() 进行内存高效切片，与 C++ 扩展路径的行为保持一致。
        """
        B, C_in, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        # 正频率区域 [:modes1, :modes2] — 使用 narrow() 减少内存分配
        x_ft_pos = x_ft.narrow(2, 0, self.modes1).narrow(3, 0, self.modes2)
        out_pos = torch.einsum("bixy,ioxy->boxy", x_ft_pos, self.weights1)
        out_ft.narrow(2, 0, self.modes1).narrow(3, 0, self.modes2).copy_(out_pos)

        # 负频率区域 [-modes1:, :modes2]
        x_ft_neg = x_ft.narrow(2, H - self.modes1, self.modes1).narrow(3, 0, self.modes2)
        out_neg = torch.einsum("bixy,ioxy->boxy", x_ft_neg, self.weights2)
        out_ft.narrow(2, H - self.modes1, self.modes1).narrow(3, 0, self.modes2).copy_(out_neg)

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