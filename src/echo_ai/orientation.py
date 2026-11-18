"""Image-only 0/180 orientation normalization and optional chamber-centre supervision."""
import torch
from torch import nn
from torch.nn import functional as F


class OrientationNet(nn.Module):
    """Class 0: reference acquisition orientation; class 1: rotate by 180 degrees."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)))
        self.classifier = nn.Linear(32 * 4 * 4, 2)
        # Initial prediction is identity. Before learning, normalization changes nothing.
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        x = F.interpolate(x, size=(64, 64), mode='bilinear', align_corners=False)
        return self.classifier(self.features(x).flatten(1))


def canonical_logits(segmenter, x, orienter=None):
    """Only images enter this decision; return scores in the input coordinate system."""
    decisions = torch.zeros(len(x), dtype=torch.long, device=x.device)
    if orienter is not None:
        scores = orienter(x)
        if not torch.isfinite(scores).all():
            raise ValueError('Nonfinite orientation scores')
        decisions = scores.argmax(1)
    rotate = decisions[:, None, None, None].bool()
    normalized = torch.where(rotate, x.flip((-2, -1)), x)
    logits = segmenter(normalized)
    return torch.where(rotate, logits.flip((-2, -1)), logits), decisions


def chamber_centres_loss(logits, masks):
    """Soft centres and pairwise displacements; not a valve or topology annotation."""
    p = logits.softmax(1)[:, 1:]
    truth = F.one_hot(masks, 5).permute(0, 3, 1, 2)[:, 1:].to(p.dtype)
    h, w = masks.shape[-2:]
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h, device=p.device),
                            torch.linspace(0, 1, w, device=p.device), indexing='ij')
    def centres(a):
        mass = a.sum((-2, -1)).clamp_min(1e-7)
        return torch.stack(((a * xx).sum((-2, -1)) / mass,
                            (a * yy).sum((-2, -1)) / mass), -1)
    predicted, actual = centres(p), centres(truth)
    present = truth.sum((-2, -1)) > 0
    absolute = F.smooth_l1_loss(predicted, actual, reduction='none').mean(-1)
    loss = (absolute * present).sum() / present.sum().clamp_min(1)
    pairs = present[:, :, None] & present[:, None, :]
    pairs &= ~torch.eye(4, dtype=torch.bool, device=p.device)[None]
    distance = F.smooth_l1_loss(predicted[:, :, None] - predicted[:, None, :],
                                actual[:, :, None] - actual[:, None, :], reduction='none').mean(-1)
    return loss + (distance * pairs).sum() / pairs.sum().clamp_min(1)
