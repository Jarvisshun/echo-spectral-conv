"""
Navier-Stokes 2D Dataset Loader

Supports:
- Synthetic data generation for testing
- Real data loading from HDF5 files
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os


class NavierStokesDataset(Dataset):
    """Navier-Stokes 2D vorticity dataset

    Data format: [N, T, H, W]
    - N: number of samples
    - T: number of time steps
    - H, W: spatial resolution (64x64)

    Each sample: x = data[i, :T_in], y = data[i, -T_out:]
    """
    def __init__(self, data_path: str = None, n_samples: int = 1000,
                 T_in: int = 10, T_out: int = 1, resolution: int = 64,
                 mode: str = 'train', seed: int = 42):
        """
        Args:
            data_path: Path to HDF5 file (None for synthetic data)
            n_samples: Number of samples to generate (for synthetic)
            T_in: Number of input time steps
            T_out: Number of output time steps
            resolution: Spatial resolution
            mode: 'train' or 'test'
            seed: Random seed
        """
        self.T_in = T_in
        self.T_out = T_out
        self.resolution = resolution
        self.mode = mode

        if data_path and os.path.exists(data_path):
            self.data = self._load_real_data(data_path)
        else:
            print(f"Generating synthetic {mode} data...")
            self.data = self._generate_synthetic_data(n_samples, seed)

        print(f"Dataset: {len(self.data)} samples, "
              f"T_in={T_in}, T_out={T_out}, "
              f"resolution={resolution}x{resolution}")

    def _load_real_data(self, data_path: str) -> torch.Tensor:
        """Load real data from numpy or HDF5 file

        Supported formats:
        - .npy: [N, T, H, W] numpy array
        - .h5/.hdf5: HDF5 with 'u' key [N, T, H, W]
        """
        print(f"Loading data from {data_path}")

        if data_path.endswith('.npy'):
            # Load numpy file
            data_np = np.load(data_path)
            data = torch.tensor(data_np, dtype=torch.float32)
        elif data_path.endswith(('.h5', '.hdf5')):
            # Load HDF5 file
            import h5py
            with h5py.File(data_path, 'r') as f:
                for key in ['u', 'vorticity', 'data']:
                    if key in f:
                        data = torch.tensor(f[key][:], dtype=torch.float32)
                        break
                else:
                    raise ValueError(f"Cannot find data in {data_path}. "
                                   f"Available keys: {list(f.keys())}")
        else:
            raise ValueError(f"Unsupported file format: {data_path}")

        print(f"  Raw data shape: {data.shape}")
        print(f"  Raw data range: [{data.min():.4f}, {data.max():.4f}]")

        # Normalize to [-1, 1] range
        self.data_min = data.min()
        self.data_max = data.max()
        data = 2 * (data - self.data_min) / (self.data_max - self.data_min + 1e-8) - 1

        print(f"  Normalized range: [{data.min():.4f}, {data.max():.4f}]")

        return data

    def _generate_synthetic_data(self, n_samples: int, seed: int) -> torch.Tensor:
        """Generate synthetic vorticity data using random Fourier modes

        This creates physically-plausible vorticity fields that evolve over time.
        """
        torch.manual_seed(seed)
        np.random.seed(seed)

        H, W = self.resolution, self.resolution
        T = self.T_in + self.T_out

        # Generate random initial conditions using Fourier modes
        data = torch.zeros(n_samples, T, H, W)

        for i in range(n_samples):
            # Random initial vorticity field
            n_modes = np.random.randint(3, 8)
            field = torch.zeros(H, W)

            for _ in range(n_modes):
                kx = np.random.randint(1, 8)
                ky = np.random.randint(1, 8)
                phase = np.random.uniform(0, 2 * np.pi)
                amplitude = np.random.uniform(0.5, 2.0)

                x = torch.linspace(0, 2 * np.pi, H)
                y = torch.linspace(0, 2 * np.pi, W)
                X, Y = torch.meshgrid(x, y, indexing='ij')
                field += amplitude * torch.sin(kx * X + ky * Y + phase)

            # Evolve over time (simple diffusion + advection approximation)
            data[i, 0] = field
            for t in range(1, T):
                # Simple diffusion using roll for periodic boundary
                padded = torch.zeros(H+2, W+2)
                padded[1:-1, 1:-1] = data[i, t-1]
                padded[0, 1:-1] = data[i, t-1, -1, :]  # top
                padded[-1, 1:-1] = data[i, t-1, 0, :]   # bottom
                padded[1:-1, 0] = data[i, t-1, :, -1]   # left
                padded[1:-1, -1] = data[i, t-1, :, 0]    # right

                laplacian = (
                    padded[:-2, 1:-1] + padded[2:, 1:-1] +
                    padded[1:-1, :-2] + padded[1:-1, 2:] -
                    4 * data[i, t-1]
                )

                # Approximate advection with shift
                shifted_x = torch.roll(data[i, t-1], 1, dims=0)
                shifted_y = torch.roll(data[i, t-1], 1, dims=1)

                data[i, t] = (data[i, t-1]
                             + 0.01 * laplacian
                             + 0.005 * (shifted_x - data[i, t-1])
                             + 0.005 * (shifted_y - data[i, t-1]))

        # Normalize
        self.data_mean = data.mean()
        self.data_std = data.std()
        data = (data - self.data_mean) / (self.data_std + 1e-8)

        return data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        x = self.data[idx, :self.T_in]    # [T_in, H, W]
        y = self.data[idx, -self.T_out:]   # [T_out, H, W]
        return x, y


def create_dataloaders(config: dict):
    """Create train and test dataloaders

    Args:
        config: Dictionary with data configuration

    Returns:
        train_loader, test_loader
    """
    train_dataset = NavierStokesDataset(
        data_path=config.get('train_data_path'),
        n_samples=config.get('n_train', 1000),
        T_in=config.get('T_in', 10),
        T_out=config.get('T_out', 1),
        resolution=config.get('resolution', 64),
        mode='train',
        seed=config.get('seed', 42),
    )

    test_dataset = NavierStokesDataset(
        data_path=config.get('test_data_path'),
        n_samples=config.get('n_test', 200),
        T_in=config.get('T_in', 10),
        T_out=config.get('T_out', 1),
        resolution=config.get('resolution', 64),
        mode='test',
        seed=config.get('seed', 42) + 1000,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get('batch_size', 16),
        shuffle=True,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.get('batch_size', 16),
        shuffle=False,
        num_workers=0,
    )

    return train_loader, test_loader


if __name__ == "__main__":
    # Test dataset
    config = {
        'n_train': 100,
        'n_test': 20,
        'T_in': 10,
        'T_out': 1,
        'resolution': 64,
        'batch_size': 16,
    }

    train_loader, test_loader = create_dataloaders(config)

    for x, y in train_loader:
        print(f"Batch x shape: {x.shape}")
        print(f"Batch y shape: {y.shape}")
        break
