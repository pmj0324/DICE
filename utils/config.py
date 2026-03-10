from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    h5_path: str
    dataset_key: str
    epochs: int = 5
    batch_size: int = 128
    lr: float = 1e-3
    seed: int = 42
