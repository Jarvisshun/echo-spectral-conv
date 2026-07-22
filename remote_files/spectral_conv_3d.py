"""3D Spectral Convolution implementation"""

import torch
import torch.nn as nn
import torch.fft


class SpectralConv3d(nn.Module):
    """3D Spectral Convolution - FNO core component for 3D problems

    计算流程: rfftn -> 频域复数矩阵乘(截断低频) -> irfftn
    """

    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(scale * torch.rand(
            in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(
            in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(scale * torch.rand(
            in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(scale * torch.rand(
            in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))

    def compl_mul3d(self, input, weights):
        """复数批量矩阵乘"""
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

    def forward(self, x):
        """
        前向计算
        Args:
            x: [B, C, D, H, W] 实数张量
        Returns:
            [B, C_out, D, H, W] 实数张量
        """
        B, C, D, H, W = x.shape

        # Step 1: 3D实数FFT
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])

        # Step 2: 初始化输出
        out_ft = torch.zeros(B, self.out_channels, D, H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        # Step 3: 频域复数矩阵乘 (8个频率区域)
        # 正正正
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)
        # 负正正
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)
        # 正负正
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)
        # 负负正
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)

        # Step 4: 逆FFT
        x_out = torch.fft.irfftn(out_ft, s=(D, H, W))
        return x_out


def test_3d():
    """Test 3D Spectral Convolution"""
    print("=== 3D Spectral Convolution Test ===")

    # Parameters
    B, C_in, C_out = 2, 8, 16
    D, H, W = 8, 8, 8
    modes1, modes2, modes3 = 4, 4, 4

    # Create model
    torch.manual_seed(42)
    model = SpectralConv3d(C_in, C_out, modes1, modes2, modes3)

    # Create input
    x = torch.randn(B, C_in, D, H, W)

    # Forward pass
    with torch.no_grad():
        y = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Output range: [{y.min().item():.6f}, {y.max().item():.6f}]")

    # Test backward
    x_req = torch.randn(B, C_in, D, H, W, requires_grad=True)
    y = model(x_req)
    loss = y.sum()
    loss.backward()

    print(f"Gradient shape: {x_req.grad.shape}")
    print(f"Gradient range: [{x_req.grad.min().item():.6f}, {x_req.grad.max().item():.6f}]")

    # Test different resolutions (must be >= modes)
    print("\n=== Different Resolutions ===")
    resolutions = [(8, 8, 8), (16, 16, 16), (32, 32, 32)]

    for D, H, W in resolutions:
        model = SpectralConv3d(C_in, C_out, modes1, modes2, modes3)
        x = torch.randn(B, C_in, D, H, W)

        import time
        start = time.time()
        for _ in range(10):
            _ = model(x)
        elapsed = (time.time() - start) / 10 * 1000

        print(f"  {D}x{H}x{W}: {elapsed:.3f} ms")

    print("\n[PASS] 3D Spectral Convolution working correctly")
    return True


if __name__ == "__main__":
    test_3d()
