from __future__ import annotations

from typing import Callable

import torch
from torch.utils.data import Dataset

from DICE.dataloader.h5_reader import H5Reader


class IceCubeH5Dataset(Dataset):
    def __init__(self, h5_path: str, dataset_key: str, transform: Callable | None = None) -> None:
        self.reader = H5Reader(h5_path)
        self.dataset_key = dataset_key
        self.transform = transform
        self.data = self.reader.read_dataset(dataset_key)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int):
        x = torch.as_tensor(self.data[idx], dtype=torch.float32)
        if self.transform is None:
            return x
        return self.transform(x)
