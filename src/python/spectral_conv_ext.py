"""Spectral Convolution — torch.extension 封装层

封装编译后的 C++ 扩展 (spectral_conv_ext)，注册为 PyTorch 可调用的
autograd Function 与 nn.Module，在 BIREN GPU 上执行高性能谱卷积。

架构说明:
    本文件是 Python ↔ C++ 之间的胶水层。
    C++ 扩展 (spectral_conv_final.cpp) 实现了:
      - 自定义 autograd Function (SpectralConvFunction)
      - 频域复数矩阵乘 + FFT / IFFT
      - 完整的前向 / 反向传播 (梯度缩放符合 PyTorch 约定)
    Python 层仅负责参数管理与接口暴露，核心计算全部委托给编译扩展。

使用方式:
    from spectral_conv_ext import SpectralConv2d
    layer = SpectralConv2d(32, 64, 16, 16)
    y = layer(torch.randn(4, 32, 64, 64))
"""

import torch
import torch.nn as nn


try:
    import spectral_conv_ext as _cpp_ext
    HAS_CPP_EXT = True
except ImportError:
    HAS_CPP_EXT = False


class SpectralConv2dFunction(torch.autograd.Function):
    """自定义 autograd Function，前向 / 反向委托给 C++ 扩展

    若 C++ 扩展不可用 (未编译 .so)，回退到 PyTorch 原生实现以满足开发调试需求。
    """

    @staticmethod
    def forward(ctx, x, weights1, weights2, modes1, modes2):
        """
        Args:
            x:        [B, C_in,  H, W]            输入特征 (float32)
            weights1: [C_in, C_out, modes1, modes2] 正频率权重 (cfloat)
            weights2: [C_in, C_out, modes1, modes2] 负频率权重 (cfloat)
            modes1, modes2: 频率截断模态数

        Returns:
            [B, C_out, H, W] 输出特征 (float32)
        """
        if HAS_CPP_EXT:
            # 委托给编译后的 C++ 扩展 (含 autograd 支持)
            output = _cpp_ext.forward(x, weights1, weights2, modes1, modes2)
        else:
            # 回退: 纯 PyTorch 实现 (供 CPU 调试 / 无扩展环境使用)
            output = _forward_fallback(x, weights1, weights2, modes1, modes2)
            ctx.save_for_backward(x, weights1, weights2)
            ctx.modes1 = modes1
            ctx.modes2 = modes2
        return output

    @staticmethod
    def backward(ctx, grad_output):
        if HAS_CPP_EXT:
            # C++ 扩展内部已注册 autograd Function，不会走到这里
            raise RuntimeError(
                "C++ 扩展已包含 autograd 支持，不应进入 Python backward. "
                "请直接调用 _cpp_ext.forward 而非 SpectralConv2dFunction."
            )

        # 回退路径的梯度计算
        x, weights1, weights2 = ctx.saved_tensors
        modes1, modes2 = ctx.modes1, ctx.modes2
        B, C_in, H, W = x.shape
        C_out = weights1.shape[1]

        grad_ft = torch.fft.rfft2(grad_output)

        # grad_x
        grad_x_ft = torch.zeros(B, C_in, H, W // 2 + 1,
                                dtype=torch.cfloat, device=x.device)
        grad_x_ft[:, :, :modes1, :modes2] = torch.einsum(
            "boxy,ioxy->bixy",
            grad_ft[:, :, :modes1, :modes2], weights1.conj()
        )
        grad_x_ft[:, :, -modes1:, :modes2] = torch.einsum(
            "boxy,ioxy->bixy",
            grad_ft[:, :, -modes1:, :modes2], weights2.conj()
        )
        grad_x = torch.fft.irfft2(grad_x_ft, s=(H, W))

        # grad_weights
        x_ft = torch.fft.rfft2(x)
        scale = 1.0 / (H * W)
        grad_w1 = scale * torch.einsum(
            "bixy,boxy->ioxy",
            x_ft[:, :, :modes1, :modes2].conj(),
            grad_ft[:, :, :modes1, :modes2],
        )
        grad_w2 = scale * torch.einsum(
            "bixy,boxy->ioxy",
            x_ft[:, :, -modes1:, :modes2].conj(),
            grad_ft[:, :, -modes1:, :modes2],
        )

        return grad_x, grad_w1, grad_w2, None, None


def _forward_fallback(x, weights1, weights2, modes1, modes2):
    """纯 PyTorch 回退实现 (C++ 扩展不可用时的备用路径)

    使用 narrow() 进行内存高效切片，与 C++ 扩展行为保持一致。
    """
    B, C_in, H, W = x.shape
    C_out = weights1.shape[1]

    x_ft = torch.fft.rfft2(x)
    out_ft = torch.zeros(B, C_out, H, W // 2 + 1,
                         dtype=torch.cfloat, device=x.device)

    x_pos = x_ft.narrow(2, 0, modes1).narrow(3, 0, modes2)
    out_pos = torch.einsum("bixy,ioxy->boxy", x_pos, weights1)
    out_ft.narrow(2, 0, modes1).narrow(3, 0, modes2).copy_(out_pos)

    x_neg = x_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2)
    out_neg = torch.einsum("bixy,ioxy->boxy", x_neg, weights2)
    out_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2).copy_(out_neg)

    return torch.fft.irfft2(out_ft, s=(H, W))


class SpectralConv2dExt(nn.Module):
    """基于 C++ 扩展的 SpectralConv2d 封装 (nn.Module)

    使用方式:
        >>> layer = SpectralConv2dExt(32, 64, 16, 16)
        >>> y = layer(torch.randn(4, 32, 64, 64))

    生产环境 (BIREN GPU):
        优先保证 spectral_conv_ext 编译后的 .so 在 Python 路径中,
        核心计算将全量委托给 C++ 扩展，获得最佳性能。

    开发调试:
        无 .so 时自动回退到 PyTorch 原生实现, 不影响开发流程。
    """

    def __init__(self, in_channels, out_channels, modes1, modes2):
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

    def forward(self, x):
        return SpectralConv2dFunction.apply(
            x, self.weights1, self.weights2, self.modes1, self.modes2
        )


# 公开 API
__all__ = ["SpectralConv2dFunction", "SpectralConv2dExt", "HAS_CPP_EXT"]