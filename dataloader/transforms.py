from __future__ import annotations

import torch


class DinoTwoViewTransform:
    """Create two weakly augmented views from a single tensor."""

    def __init__(self, noise_std: float = 0.01, dropout_p: float = 0.05) -> None:
        self.noise_std = noise_std
        self.dropout_p = dropout_p

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x) * self.noise_std
        mask = (torch.rand_like(x) > self.dropout_p).float()
        return (x + noise) * mask

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._augment(x), self._augment(x)
