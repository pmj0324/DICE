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
    noise_std: float = 0.01
    dropout_p: float = 0.05
