"""CAMUS: чтение ED/ES из распакованной папки или ZIP."""
from contextlib import nullcontext
import gzip
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


class EchoDataset(Dataset):
    def __init__(self, archive, split="training", image_size=256):
        self.archive = str(Path(archive).resolve())
        self.directory = Path(self.archive) if Path(self.archive).is_dir() else None
        self.image_size = image_size
        self._zip = None
        if image_size < 16:
            raise ValueError("image_size должен быть не меньше 16")
        with (nullcontext(None) if self.directory else zipfile.ZipFile(self.archive)) as z:
            names = ({"CAMUS_public/" + p.relative_to(self.directory).as_posix()
                      for p in self.directory.rglob("*") if p.is_file()}
                     if self.directory else set(z.namelist()))
            splits = {}
            for name in ("training", "validation", "testing"):
                path = f"CAMUS_public/database_split/subgroup_{name}.txt"
                raw = ((self.directory / path.removeprefix("CAMUS_public/")).read_bytes()
                       if self.directory else z.read(path))
                patients = raw.decode("utf-8-sig").split()
                if len(patients) != len(set(patients)):
                    raise ValueError(f"Повтор пациентов в {name}")
                splits[name] = set(patients)
            for a, b in (("training", "validation"), ("training", "testing"),
                         ("validation", "testing")):
                if splits[a] & splits[b]:
                    raise ValueError(f"Пересечение пациентов: {a}, {b}")
            self.patients = sorted(splits[split])
            self.samples = []
            for patient in self.patients:
                for view in ("2CH", "4CH"):
                    for phase in ("ED", "ES"):
                        stem = f"CAMUS_public/database_nifti/{patient}/{patient}_{view}_{phase}"
                        pair = (stem + ".nii.gz", stem + "_gt.nii.gz")
                        for path in pair:
                            if path not in names:
                                raise FileNotFoundError(path)
                        self.samples.append(pair)
        if not self.samples:
            raise ValueError("Выборка пуста")

    def __len__(self):
        return len(self.samples)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_zip"] = None  # Каждый Windows worker открывает свой архив.
        return state

    def close(self):
        if self._zip is not None:
            self._zip.close()
            self._zip = None

    def _read(self, name):
        if self.directory:
            return nib.load(self.directory / name.removeprefix("CAMUS_public/"))
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.archive)
        return nib.Nifti1Image.from_bytes(gzip.decompress(self._zip.read(name)))

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        image_nii, mask_nii = self._read(image_path), self._read(mask_path)
        image = np.asarray(image_nii.dataobj, dtype=np.float32).squeeze()
        mask = np.asarray(mask_nii.dataobj, dtype=np.float32).squeeze()
        if image.ndim != 2 or image.shape != mask.shape:
            raise ValueError(f"Несовпадение размеров: {image_path}")
        if not np.allclose(image_nii.affine, mask_nii.affine):
            raise ValueError(f"Несовпадение геометрии: {image_path}")
        if not np.isfinite(image).all() or not np.isfinite(mask).all():
            raise ValueError(f"Некорректные значения: {image_path}")
        if not np.isin(mask, [0, 1, 2, 3]).all():
            raise ValueError(f"Неизвестные классы: {mask_path}")
        # NIfTI (X, Y) -> тензор (H, W); одинаково для изображения и маски.
        image = image.T.copy()
        mask = (mask.T == 1).astype(np.float32)
        low, high = float(image.min()), float(image.max())
        image = (image - low) / max(high - low, 1e-8)
        image = torch.from_numpy(image)[None, None]
        mask = torch.from_numpy(mask)[None, None]
        h, w = image.shape[-2:]
        scale = self.image_size / max(h, w)
        size = (max(1, round(h * scale)), max(1, round(w * scale)))
        image = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
        mask = F.interpolate(mask, size=size, mode="nearest")
        dh, dw = self.image_size - size[0], self.image_size - size[1]
        pad = (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)
        return F.pad(image, pad)[0], F.pad(mask, pad)[0]
