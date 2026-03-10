from __future__ import annotations

import torch
import torch.nn.functional as F


def dino_loss(
    student_out: torch.Tensor,
    teacher_out: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.04,
) -> torch.Tensor:
    s_log_probs = F.log_softmax(student_out / student_temp, dim=-1)
    t_probs = F.softmax(teacher_out / teacher_temp, dim=-1)
    return -(t_probs * s_log_probs).sum(dim=-1).mean()
