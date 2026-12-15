"""PyTorch datasets over the prepared uint8 arrays, and augmentation regimes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T


class AddGaussianNoise(torch.nn.Module):
    def __init__(self, max_sigma=0.05, p=0.3):
        super().__init__()
        self.max_sigma, self.p = max_sigma, p

    def forward(self, x):  # x float in [0,1]
        if torch.rand(()) < self.p:
            x = (x + torch.randn_like(x) * torch.rand(()) * self.max_sigma).clamp(0, 1)
        return x


_RGB2HED = torch.tensor([[1.88, -0.07, -0.60], [-1.02, 1.13, -0.48], [-0.55, -0.13, 1.57]])
_HED2RGB = torch.linalg.inv(_RGB2HED)


class HEDJitter(torch.nn.Module):
    """Stain augmentation in HED colour space (Tellez et al. style)."""
    def __init__(self, sigma=0.05, p=0.5):
        super().__init__()
        self.sigma, self.p = sigma, p

    def forward(self, x):  # x float (3,H,W) in [0,1]
        if torch.rand(()) >= self.p:
            return x
        od = -torch.log(x.clamp(1e-6, 1))
        hed = torch.einsum("chw,cd->dhw", od, _RGB2HED)
        a = 1 + (torch.rand(3) * 2 - 1) * self.sigma
        b = (torch.rand(3) * 2 - 1) * self.sigma
        hed = hed * a[:, None, None] + b[:, None, None]
        od2 = torch.einsum("dhw,dc->chw", hed, _HED2RGB)
        return torch.exp(-od2).clamp(0, 1)


def build_transform(modality: str, regime: str, train: bool, input_size: int, store_size: int):
    """Returns a transform from a uint8 (H,W,3) numpy array to float (3,H,W) in [0,1].
    Normalisation and any resize to input_size for histology happen in model_input()."""
    ops = [T.ToImage()]
    if train:
        if modality == "derm":
            ops += [T.RandomResizedCrop(input_size, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True),
                    T.RandomHorizontalFlip(), T.RandomVerticalFlip()]
        else:
            ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                    T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)])]
        if regime == "standard":
            ops += [T.ColorJitter(0.1, 0.1, 0.1, 0.0)]
        elif regime == "strong":
            ops += [T.ColorJitter(0.4, 0.4, 0.4, 0.1),
                    T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.0))], p=0.3)]
        else:
            raise ValueError(regime)
    else:
        if modality == "derm" and input_size != store_size:
            ops += [T.Resize(input_size, antialias=True)]
    ops += [T.ToDtype(torch.float32, scale=True)]
    if train and regime == "strong":
        ops += [AddGaussianNoise(0.05, 0.3)]
        if modality == "histo":
            ops += [HEDJitter(0.05, 0.5)]
    return T.Compose(ops)


class ArrayDataset(Dataset):
    def __init__(self, array_path: str | Path, indices: np.ndarray, labels: np.ndarray | None, transform):
        self.array_path = str(array_path)
        self.indices = np.asarray(indices)
        self.labels = None if labels is None else np.asarray(labels)
        self.transform = transform
        self._arr = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self._arr is None:
            self._arr = np.load(self.array_path, mmap_mode="r")
        img = np.array(self._arr[self.indices[i]])
        x = self.transform(img)
        y = -1 if self.labels is None else int(self.labels[i])
        return x, y, int(self.indices[i])


def load_source(data_dir: str | Path):
    data_dir = Path(data_dir)
    man = pd.read_csv(data_dir / "manifests/source.csv")
    return man, data_dir / "arrays/source.u8.npy"


def load_external(data_dir: str | Path, site: str):
    data_dir = Path(data_dir)
    man = pd.read_csv(data_dir / f"manifests/ext_{site}.csv")
    if "label" in man.columns:
        raise RuntimeError("external manifest unexpectedly contains labels")
    return man, data_dir / f"arrays/ext_{site}.u8.npy"


def external_sites(data_dir: str | Path) -> list[str]:
    return sorted(p.name[len("ext_"):-len(".csv")] for p in (Path(data_dir) / "manifests").glob("ext_*.csv"))
