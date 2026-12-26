"""CardiacUDC prepared/filled NPZ adapter. Never modifies source arrays."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image


def collect_cardiac(root):
    manifest = root / 'manifest.csv'
    if not manifest.is_file():
        return None, {}
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'sample_path' not in reader.fieldnames:
            return None, {}
        rows = list(reader)
    if not any(row.get('sample_path') for row in rows):
        return None, {}
    pairs, metadata = [], {}
    for row in rows:
        key = row.get('sample_path', '').replace('\\', '/')
        if not key:
            continue
        path = (root / key).resolve()
        if not path.is_relative_to(root.resolve()) or Path(key).is_absolute():
            raise ValueError(f'Путь вне набора: {key}')
        if path.suffix.lower() != '.npz' or not path.is_file():
            raise ValueError(f'Не найден NPZ: {key}')
        if key in metadata:
            raise ValueError(f'Повтор кадра: {key}')
        pairs.append((key, path, path))
        metadata[key] = row
    return pairs, metadata


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    image, mask = arrays['image'], arrays['mask']
    if image.ndim != 2 or image.shape != mask.shape or not image.size:
        raise ValueError('NPZ: ожидаются image и mask одинакового размера Y,X')
    if not np.isfinite(image).all() or not np.isin(mask, range(5)).all():
        raise ValueError('NPZ: яркость должна быть конечной, маска — целые ID 0–4')
    return arrays


def display_image(image):
    # Display-only window; original intensity dtype and values survive export.
    values = image.astype(np.float64)
    low, high = values.min(), values.max()
    gray = np.zeros(image.shape, np.uint8) if high == low else np.clip((values-low)/(high-low)*255, 0, 255).astype(np.uint8)
    return Image.fromarray(gray).convert('RGBA')
