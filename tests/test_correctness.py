"""正确性验证: 对比自定义实现与参考实现的数值一致性

目标: 相对误差 ≤ 1e-4
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

import torch
import numpy as np
from spectral_conv import SpectralConv2d


def test_forward_shape():
    """验证前向输出 shape 正确"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, C_in, C_out = 4, 32, 64
    H, W = 128, 128
    modes1, modes2 = 16, 16

    model = SpectralConv2d(C_in, C_out, modes1, modes2).to(device)
    x = torch.randn(B, C_in, H, W, device=device)

    with torch.no_grad():
        y = model(x)

    assert y.shape == (B, C_out, H, W), f"Expected shape {(B, C_out, H, W)}, got {y.shape}"
    print(f"[PASS] Forward shape: {y.shape}")


def test_backward_shape():
    """验证反向梯度 shape 正确"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, C_in, C_out = 4, 32, 64
    H, W = 128, 128
    modes1, modes2 = 16, 16

    model = SpectralConv2d(C_in, C_out, modes1, modes2).to(device)
    x = torch.randn(B, C_in, H, W, device=device, requires_grad=True)

    y = model(x)
    loss = y.sum()
    loss.backward()

    assert x.grad.shape == x.shape, f"Expected grad shape {x.shape}, got {x.grad.shape}"
    print(f"[PASS] Backward grad shape: {x.grad.shape}")


def test_numerical_accuracy():
    """数值精度验证: 自定义实现 vs PyTorch 参考实现"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, C_in, C_out = 4, 32, 64
    H, W = 128, 128
    modes1, modes2 = 16, 16

    # 固定随机种子保证可复现
    torch.manual_seed(42)

    model = SpectralConv2d(C_in, C_out, modes1, modes2).to(device)
    x = torch.randn(B, C_in, H, W, device=device)

    # 参考实现 (PyTorch 原生)
    with torch.no_grad():
        x_ft = torch.fft.rfft2(x)
        out_ft_ref = torch.zeros(B, C_out, H, W // 2 + 1,
                                 dtype=torch.cfloat, device=device)
        out_ft_ref[:, :, :modes1, :modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, :modes1, :modes2], model.weights1
        )
        out_ft_ref[:, :, -modes1:, :modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, -modes1:, :modes2], model.weights2
        )
        y_ref = torch.fft.irfft2(out_ft_ref, s=(H, W))

        # 自定义实现
        y_custom = model(x)

        # 计算相对误差
        abs_diff = torch.abs(y_custom - y_ref)
        rel_error = abs_diff / (torch.abs(y_ref) + 1e-8)
        max_rel_error = rel_error.max().item()
        mean_rel_error = rel_error.mean().item()

    threshold = 1e-4
    print(f"  Max relative error:  {max_rel_error:.2e}")
    print(f"  Mean relative error: {mean_rel_error:.2e}")

    assert max_rel_error <= threshold, \
        f"Max relative error {max_rel_error:.2e} exceeds threshold {threshold:.0e}"
    print(f"[PASS] Numerical accuracy (max rel error ≤ {threshold:.0e})")


def test_output_range():
    """验证输出数值范围合理 (非 NaN/Inf)"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, C_in, C_out = 4, 32, 64
    H, W = 128, 128
    modes1, modes2 = 16, 16

    model = SpectralConv2d(C_in, C_out, modes1, modes2).to(device)
    x = torch.randn(B, C_in, H, W, device=device)

    with torch.no_grad():
        y = model(x)

    assert not torch.isnan(y).any(), "Output contains NaN"
    assert not torch.isinf(y).any(), "Output contains Inf"
    print(f"[PASS] Output range: [{y.min().item():.6f}, {y.max().item():.6f}]")


if __name__ == "__main__":
    print("=" * 50)
    print("Spectral Convolution 正确性验证")
    print("=" * 50)

    test_forward_shape()
    test_backward_shape()
    test_numerical_accuracy()
    test_output_range()

    print("\n" + "=" * 50)
    print("All tests passed!")
    print("=" * 50)
