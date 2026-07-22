"""Spectral Convolution torch.extension 封装

通过 torch.extension 封装 SUPA 自定义算子，注册为 PyTorch 可调用的 Function/Module。
"""

import torch
import torch.nn as nn
from torch.autograd import Function


class SpectralConv2dFunction(Function):
    """自定义 autograd Function，前向/反向调用 SUPA kernel"""

    @staticmethod
    def forward(ctx, x, weights1, weights2, modes1, modes2):
        """
        Args:
            x: [B, C_in, H, W] 输入特征
            weights1: [C_in, C_out, modes1, modes2] 正频率权重 (cfloat)
            weights2: [C_in, C_out, modes1, modes2] 负频率权重 (cfloat)
            modes1, modes2: 频率截断模态数
        Returns:
            [B, C_out, H, W] 输出特征
        """
        # TODO: 调用 SUPA kernel 实现前向计算
        # 原型验证: 使用 PyTorch 原生实现
        B, C_in, H, W = x.shape
        C_out = weights1.shape[1]

        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(B, C_out, H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        out_ft[:, :, :modes1, :modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, :modes1, :modes2], weights1
        )
        out_ft[:, :, -modes1:, :modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, -modes1:, :modes2], weights2
        )

        result = torch.fft.irfft2(out_ft, s=(H, W))

        # 保存反向传播所需张量
        ctx.save_for_backward(x, weights1, weights2)
        ctx.modes1 = modes1
        ctx.modes2 = modes2

        return result

    @staticmethod
    def backward(ctx, grad_output):
        """反向传播"""
        # TODO: 调用 SUPA kernel 实现反向计算
        x, weights1, weights2 = ctx.saved_tensors
        modes1 = ctx.modes1
        modes2 = ctx.modes2

        B, C_in, H, W = x.shape
        C_out = weights1.shape[1]

        # grad_output FFT
        grad_ft = torch.fft.rfft2(grad_output)

        # 计算 grad_x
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

        # 计算 grad_weights
        x_ft = torch.fft.rfft2(x)
        grad_w1 = torch.einsum(
            "bixy,boxy->ioxy",
            x_ft[:, :, :modes1, :modes2].conj(),
            grad_ft[:, :, :modes1, :modes2]
        ) / B
        grad_w2 = torch.einsum(
            "bixy,boxy->ioxy",
            x_ft[:, :, -modes1:, :modes2].conj(),
            grad_ft[:, :, -modes1:, :modes2]
        ) / B

        return grad_x, grad_w1, grad_w2, None, None


class SpectralConv2dExt(nn.Module):
    """基于 torch.extension 的 SpectralConv2d 封装"""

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
