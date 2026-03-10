from __future__ import annotations

import torch


def dino_collate_fn(batch):
    """Stack two-view samples into two batched tensors."""
    view1, view2 = zip(*batch)
    return torch.stack(view1, dim=0), torch.stack(view2, dim=0)
