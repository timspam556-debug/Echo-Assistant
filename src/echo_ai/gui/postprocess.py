"""Optional per-class cosmetics using the shared mask normalization pipeline."""
from .measurement import Normalization, normalize_mask


def clean_mask(mask, min_area=20, radius=1, largest=False, fill_holes=True):
    return normalize_mask(mask, Normalization(True, largest, radius, min_area, fill_holes))
