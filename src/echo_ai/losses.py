"""Ошибка сегментации с малым весом фона и Dice только для камер."""
import torch
from torch import nn
from torch.nn import functional as F


class ForegroundSegmentationLoss(nn.Module):
    def __init__(self, background_weight=0.1):
        super().__init__()
        if not 0 < background_weight <= 1:
            raise ValueError("Вес фона должен быть в (0, 1]")
        self.register_buffer("class_weights", torch.tensor([background_weight, 1., 1., 1., 1.]))

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.class_weights)
        probabilities = logits.softmax(dim=1)[:, 1:]
        truth = F.one_hot(target, num_classes=5).permute(0, 3, 1, 2)[:, 1:].to(logits.dtype)
        dims = (0, 2, 3)
        intersection = (probabilities * truth).sum(dims)
        denominator = probabilities.sum(dims) + truth.sum(dims)
        dice = (2 * intersection + 1e-6) / (denominator + 1e-6)
        # Лишние области на фоне увеличивают denominator и ухудшают Dice.
        return 0.5 * ce + 0.5 * (1 - dice.mean())
