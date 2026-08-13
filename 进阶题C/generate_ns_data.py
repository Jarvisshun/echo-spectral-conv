"""
Generate Navier-Stokes 2D vorticity dataset using pseudo-spectral method

This generates physically accurate NS data using:
- Vorticity-streamfunction formulation
- Pseudo-spectral method for spatial derivatives
- RK4 time integration

Reference: Li et al. "Fourier Neural Operator for Parametric PDEs"
"""

import torch
import numpy as np
import os


def navier_stokes_2d_solver(
    n_samples: int = 1000,
    resolution: int = 64,
    n_steps: int = 20,
    dt: float = 0.1,
    viscosity: float = 0.05,
    forcing_freq: int = 4,
    seed: int = 42,
):
    """Generate 2D Navier-Stokes vorticity data

    Solves: ∂ω/∂t + u·∇ω = ν∇²ω + f
    where ω is vorticity, u is velocity, f is forcing

    Args:
        n_samples: Number of trajectories
        resolution: Spatial resolution (64x64)
        n_steps: Number of time steps
        dt: Time step size
        viscosity: Viscosity coefficient
        forcing_freq: Forcing frequency (k_f)
        seed: Random seed

    Returns:
        data: [n_samples, n_steps+1, resolution, resolution] vorticity field
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    N = resolution
    L = 2 * np.pi
    dx = L / N

    # Wavenumbers
    kx = torch.fft.fftfreq(N, d=dx) * 2 * np.pi
    ky = torch.fft.rfftfreq(N, d=dx) * 2 * np.pi
    KX, KY = torch.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2[0, 0] = 1  # Avoid division by zero

    # Forcing term: f = 0.1 * (sin(k_f * x) + cos(k_f * y))
    x = torch.linspace(0, L, N)
    y = torch.linspace(0, L, N)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    forcing = 0.1 * (torch.sin(forcing_freq * X) + torch.cos(forcing_freq * Y))
    forcing_hat = torch.fft.rfft2(forcing)

    # Dealiasing mask (2/3 rule)
    dealias = torch.ones(N, N // 2 + 1)
    dealias[N//3:2*N//3, :] = 0
    dealias[:, N//3:2*N//3] = 0

    data = torch.zeros(n_samples, n_steps + 1, N, N)

    for sample in range(n_samples):
        # Random initial condition with small controlled amplitude
        w0 = torch.randn(N, N) * 0.01
        w0_hat = torch.fft.rfft2(w0)

        # Apply strong low-pass filter to initial condition
        cutoff = N // 8  # Only keep very low frequencies
        for i in range(N):
            for j in range(N // 2 + 1):
                ki = i if i < N//2 else i - N
                kj = j
                if abs(ki) > cutoff or kj > cutoff:
                    w0_hat[i, j] = 0

        w_hat = w0_hat.clone()
        data[sample, 0] = torch.fft.irfft2(w_hat)

        # Time integration (RK4)
        for step in range(n_steps):
            def rhs(w_hat):
                # Compute velocity from vorticity (streamfunction formulation)
                # ∇²ψ = -ω, u = ∂ψ/∂y, v = -∂ψ/∂x
                psi_hat = -w_hat / K2
                u_hat = 1j * KY * psi_hat
                v_hat = -1j * KX * psi_hat

                # Convert to physical space
                w = torch.fft.irfft2(w_hat)
                u = torch.fft.irfft2(u_hat)
                v = torch.fft.irfft2(v_hat)

                # Advection: u·∇ω
                dw_dx = torch.fft.irfft2(1j * KX * w_hat)
                dw_dy = torch.fft.irfft2(1j * KY * w_hat)
                advection = u * dw_dx + v * dw_dy

                # Diffusion: ν∇²ω
                diffusion = viscosity * torch.fft.irfft2(-K2 * w_hat)

                # Total RHS in physical space
                rhs_phys = -advection + diffusion + forcing

                # Transform back to frequency space
                rhs_hat = torch.fft.rfft2(rhs_phys)

                # Apply dealiasing
                rhs_hat = rhs_hat * dealias

                return rhs_hat

            # RK4 integration with stability check
            k1 = rhs(w_hat)
            k2 = rhs(w_hat + 0.5 * dt * k1)
            k3 = rhs(w_hat + 0.5 * dt * k2)
            k4 = rhs(w_hat + dt * k3)

            w_hat_new = w_hat + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

            # Stability check: if NaN or too large, reset
            if torch.isnan(w_hat_new).any() or torch.abs(w_hat_new).max() > 1e6:
                print(f"  Warning: Instability at sample {sample}, step {step}, resetting...")
                w_hat = w0_hat.clone()
                data[sample, step + 1] = torch.fft.irfft2(w_hat)
            else:
                w_hat = w_hat_new
                data[sample, step + 1] = torch.fft.irfft2(w_hat)

        if (sample + 1) % 100 == 0:
            print(f"Generated {sample + 1}/{n_samples} samples")

    # Clip extreme values and normalize per-sample
    for i in range(n_samples):
        sample_data = data[i]
        # Clip to reasonable range
        sample_data = torch.clamp(sample_data, -10, 10)
        # Normalize to [-1, 1] range
        max_val = sample_data.abs().max()
        if max_val > 0:
            sample_data = sample_data / max_val
        data[i] = sample_data

    return data


def save_dataset(data, filepath):
    """Save dataset to numpy file

    Args:
        data: [N, T, H, W] tensor
        filepath: Output file path
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Save as numpy array
    np.save(filepath, data.numpy())

    print(f"Saved dataset to {filepath}")
    print(f"  Shape: {data.shape}")
    print(f"  Size: {os.path.getsize(filepath) / 1024 / 1024:.1f} MB")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Generate NS 2D dataset')
    parser.add_argument('--n_train', type=int, default=1000, help='Training samples')
    parser.add_argument('--n_test', type=int, default=200, help='Test samples')
    parser.add_argument('--resolution', type=int, default=64, help='Resolution')
    parser.add_argument('--n_steps', type=int, default=20, help='Time steps')
    parser.add_argument('--output_dir', type=str, default='data', help='Output directory')

    args = parser.parse_args()

    print("=" * 60)
    print("Generating Navier-Stokes 2D Dataset")
    print("=" * 60)
    print(f"  Train samples: {args.n_train}")
    print(f"  Test samples: {args.n_test}")
    print(f"  Resolution: {args.resolution}x{args.resolution}")
    print(f"  Time steps: {args.n_steps}")
    print()

    # Generate training data
    print("Generating training data...")
    train_data = navier_stokes_2d_solver(
        n_samples=args.n_train,
        resolution=args.resolution,
        n_steps=args.n_steps,
        seed=42,
    )
    save_dataset(train_data, os.path.join(args.output_dir, 'ns_train.npy'))

    # Generate test data
    print("\nGenerating test data...")
    test_data = navier_stokes_2d_solver(
        n_samples=args.n_test,
        resolution=args.resolution,
        n_steps=args.n_steps,
        seed=123,
    )
    save_dataset(test_data, os.path.join(args.output_dir, 'ns_test.npy'))

    print("\nDataset generation complete!")


if __name__ == "__main__":
    main()
