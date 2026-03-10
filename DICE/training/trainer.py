from __future__ import annotations

from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from DICE.training.ema import update_teacher
from DICE.training.losses import dino_loss


def train_one_epoch(
    model,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
    teacher_momentum: float = 0.996,
) -> float:
    model.train()
    running_loss = 0.0

    for view1, view2 in tqdm(loader, desc="train", leave=False):
        view1 = view1.to(device)
        view2 = view2.to(device)

        student_out = model.student_forward(view1)
        with torch.no_grad():
            teacher_out = model.teacher_forward(view2)

        loss = dino_loss(student_out, teacher_out)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        update_teacher(model.student_backbone, model.teacher_backbone, momentum=teacher_momentum)
        update_teacher(model.student_head, model.teacher_head, momentum=teacher_momentum)

        running_loss += loss.item()

    return running_loss / max(len(loader), 1)
