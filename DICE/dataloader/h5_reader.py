from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np


@dataclass
class H5Reader:
    path: str | Path

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if not self.path.exists():
            raise FileNotFoundError(f"HDF5 file not found: {self.path}")

    def list_keys(self) -> list[str]:
        with h5py.File(self.path, "r") as f:
            return list(f.keys())

    def read_dataset(self, key: str) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            if key not in f:
                raise KeyError(f"Key '{key}' not found. Available keys: {list(f.keys())}")
            return f[key][:]

    def read_many(self, keys: Iterable[str]) -> dict[str, np.ndarray]:
        with h5py.File(self.path, "r") as f:
            result: dict[str, np.ndarray] = {}
            for key in keys:
                if key not in f:
                    raise KeyError(f"Key '{key}' not found. Available keys: {list(f.keys())}")
                result[key] = f[key][:]
            return result
