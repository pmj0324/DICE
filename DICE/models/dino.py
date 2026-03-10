from __future__ import annotations

import copy

import torch
import torch.nn as nn

from DICE.models.backbone import MLPBackbone
from DICE.models.projection_head import DinoProjectionHead


class DinoModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        backbone_dim: int = 256,
        projection_dim: int = 256,
    ) -> None:
        super().__init__()
        self.student_backbone = MLPBackbone(input_dim=input_dim, out_dim=backbone_dim)
        self.student_head = DinoProjectionHead(in_dim=backbone_dim, out_dim=projection_dim)

        self.teacher_backbone = copy.deepcopy(self.student_backbone)
        self.teacher_head = copy.deepcopy(self.student_head)

        for p in self.teacher_backbone.parameters():
            p.requires_grad = False
        for p in self.teacher_head.parameters():
            p.requires_grad = False

    def student_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.student_head(self.student_backbone(x))

    @torch.no_grad()
    def teacher_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.teacher_head(self.teacher_backbone(x))
