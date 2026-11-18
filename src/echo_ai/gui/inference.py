"""Inference adapter for this project's binary and multiclass U-Net checkpoints."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from echo_ai.models import UNet
from .media import gray


class Segmenter:
    def __init__(self, path):
        torch.set_num_threads(2)
        self.path = str(Path(path).resolve())
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get('config',{}).get('architecture') == 'unet_convlstm_v1':
            raise ValueError('ConvLSTM требует последовательность кадров. Используйте train_temporal.py --eval-only --export-dir для просмотра.')
        state = saved["model_state_dict"]
        cfg = saved.get("config", {})
        channels = int(state["out.weight"].shape[0])
        if channels not in (1, 5):
            raise ValueError("Поддерживаются U-Net проекта: 1 или 5 выходов")
        self.size = int(cfg.get("image_size", 256))
        if not 16 <= self.size <= 1024:
            raise ValueError("Недопустимый image_size в checkpoint")
        self.model = UNet(out_channels=channels, base_channels=int(state["inc.layers.0.weight"].shape[0]))
        self.model.load_state_dict(state)
        self.model.eval()
        self.orienter = None
        normalization = cfg.get('orientation_normalization')
        if normalization is not None or 'orientation_state_dict' in saved:
            if normalization != 'image180_v1' or 'orientation_state_dict' not in saved or channels != 5:
                raise ValueError('Несовместимый checkpoint ориентации')
            from echo_ai.orientation import OrientationNet
            self.orienter = OrientationNet()
            self.orienter.load_state_dict(saved['orientation_state_dict'], strict=True)
            self.orienter.eval()
        self.threshold = float(cfg.get("threshold", .5))
        if not np.isfinite(self.threshold) or not .01 <= self.threshold <= .99:
            raise ValueError("Некорректный порог в checkpoint")
        self.info = {"checkpoint": self.path, "outputs": channels,
                     "image_size": self.size, "threshold": self.threshold, "orientation": normalization or "none", "diagnostic_only": bool(saved.get("diagnostic_only", False))}

    def predict(self, image, return_probabilities=False):
        a = gray(image)
        a = (a-a.min()) / max(float(a.max()-a.min()), 1e-8)
        h, w = a.shape
        ratio = self.size / max(h, w)
        nh, nw = max(1, round(h*ratio)), max(1, round(w*ratio))
        x = torch.from_numpy(a.copy())[None, None]
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        dh, dw = self.size-nh, self.size-nw
        x = F.pad(x, (dw//2, dw-dw//2, dh//2, dh-dh//2))
        with torch.inference_mode():
            if getattr(self, 'orienter', None) is not None:
                from echo_ai.orientation import canonical_logits
                logits, _ = canonical_logits(self.model, x, self.orienter)
            else:
                logits = self.model(x)
            if not torch.isfinite(logits).all():
                raise ValueError("Модель вернула NaN/Inf")
            binary = logits.shape[1] == 1
            # Resize continuous class scores before discretization, not integer labels.
            scores = logits[:, :, dh//2:dh//2+nh, dw//2:dw//2+nw]
            scores = F.interpolate(scores, size=(h, w), mode="bilinear", align_corners=False)
            values = scores[:, 0].sigmoid()[0].numpy() if binary else scores.argmax(1)[0].numpy()
        mask = (values > self.threshold).astype(np.uint8) if binary else values.astype(np.uint8)
        if return_probabilities:
            return {"mask": mask, "probabilities": values if binary else None}
        return mask
