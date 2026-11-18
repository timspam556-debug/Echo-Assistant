"""Ошибка сегментации с малым весом фона и Dice только для камер."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def foreground_classification_loss(logits, target, class_weights, multiplier=1.0):
    """CE = heart/background CE + conditional chamber CE.

    Scale only the conditional chamber component at foreground target pixels.
    The background-logit gradient is unchanged; there is no argmax-based escape.
    """
    ce = F.cross_entropy(logits, target, weight=class_weights)
    if multiplier == 1:
        return ce
    conditional = F.cross_entropy(logits[:, 1:], (target - 1).clamp_min(0), reduction='none')
    pixel_weights = class_weights[target]
    extra = (conditional * (target > 0) * pixel_weights).sum() / pixel_weights.sum()
    return ce + (multiplier - 1) * extra


class ForegroundSegmentationLoss(nn.Module):
    def __init__(self, background_weight=0.1, perimeter_weight=0.0, connectivity_weight=0.0, class_confusion_multiplier=1.0):
        super().__init__()
        if not math.isfinite(class_confusion_multiplier) or class_confusion_multiplier < 1:
            raise ValueError("class-confusion-multiplier must be finite and >= 1")
        self.class_confusion_multiplier = class_confusion_multiplier
        if perimeter_weight < 0 or connectivity_weight < 0:
            raise ValueError("Regularization weights must be nonnegative")
        self.perimeter_weight = perimeter_weight
        self.connectivity_weight = connectivity_weight
        if not 0 < background_weight <= 1:
            raise ValueError("Вес фона должен быть в (0, 1]")
        self.register_buffer("class_weights", torch.tensor([background_weight, 1., 1., 1., 1.]))

    def forward(self, logits, target):
        ce = foreground_classification_loss(logits, target, self.class_weights, self.class_confusion_multiplier)
        probabilities = logits.softmax(dim=1)[:, 1:]
        truth = F.one_hot(target, num_classes=5).permute(0, 3, 1, 2)[:, 1:].to(logits.dtype)
        dims = (0, 2, 3)
        intersection = (probabilities * truth).sum(dims)
        denominator = probabilities.sum(dims) + truth.sum(dims)
        dice = (2 * intersection + 1e-6) / (denominator + 1e-6)
        # Лишние области на фоне увеличивают denominator и ухудшают Dice.
        loss = 0.5 * ce + 0.5 * (1 - dice.mean())
        if self.perimeter_weight:
            def perimeter(x):
                return (x[..., 1:, :] - x[..., :-1, :]).abs().sum((-2,-1)) + (x[..., :, 1:] - x[..., :, :-1]).abs().sum((-2,-1))
            # Penalize excess relative to annotation, rather than shrinking every contour.
            excess = (perimeter(probabilities) - perimeter(truth)).clamp_min(0)
            loss = loss + self.perimeter_weight * (excess / perimeter(truth).clamp_min(16)).mean()
        if self.connectivity_weight:
            import cv2
            import numpy as np
            # Detached component selection; gradients act on the selected probabilities.
            # This is an island surrogate, not a differentiable count of components.
            hard = logits.detach().argmax(1).cpu().numpy()
            islands = np.zeros(tuple(probabilities.shape), dtype=np.float32)
            for b in range(len(hard)):
                for k in range(1,5):
                    n, labels, stats, _ = cv2.connectedComponentsWithStats((hard[b] == k).astype(np.uint8), 8)
                    if n > 2:
                        largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
                        islands[b,k-1] = (labels != 0) & (labels != largest)
            selected = torch.as_tensor(islands, device=logits.device)
            # Do not suppress islands that belong to the annotated target.
            selected = selected * (1-truth)
            # When a single annotated component is split, restore missing target
            # pixels instead of deleting a legitimate fragment. Selection is detached.
            missing = np.zeros_like(islands)
            target_np = target.detach().cpu().numpy()
            for b in range(len(hard)):
                for k in range(1,5):
                    nt, regions = cv2.connectedComponents((target_np[b] == k).astype(np.uint8), 8)
                    for region in range(1, nt):
                        inside = regions == region
                        npred, _ = cv2.connectedComponents(((hard[b] == k) & inside).astype(np.uint8), 8)
                        if npred > 2:
                            missing[b,k-1] = np.maximum(missing[b,k-1], ((hard[b] != k) & inside).astype(np.uint8))
            restore = torch.as_tensor(missing, device=logits.device)
            loss = loss + self.connectivity_weight * (-probabilities.clamp_min(1e-7).log()*restore).sum() / restore.sum().clamp_min(1)
            loss = loss + self.connectivity_weight * (probabilities*selected).sum() / selected.sum().clamp_min(1)
        return loss
