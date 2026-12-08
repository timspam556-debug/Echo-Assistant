"""Read-only media adapters. Frames use original image coordinates (Y, X)."""
from pathlib import Path
import json
import cv2
import numpy as np
from echo_ai.temporal_context import causal_indices


def gray(image):
    a = np.asarray(image)
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3].astype(np.float32), cv2.COLOR_RGB2GRAY)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Нужен конечный двумерный кадр")
    return np.ascontiguousarray(a, dtype=np.float32)


def display_rgb(image):
    a = np.asarray(image)
    if a.ndim == 3 and a.dtype == np.uint8:
        return np.ascontiguousarray(a[..., :3])
    a = gray(a)
    a = ((a-a.min()) / max(float(a.max()-a.min()), 1e-8)*255).astype(np.uint8)
    return np.repeat(a[..., None], 3, axis=2)


class Media:
    def __init__(self, path, nifti_axis=2):
        self.path = Path(path)
        stat = self.path.stat()
        self.source_signature = [stat.st_size, stat.st_mtime_ns]
        self.cap = None
        self.array = self.nii = None
        self.count, self.fps = 1, 0.0
        self.spacing = None
        self.mask = None
        self.reference_mask = None
        self.metadata = {}
        self.note = "Масштаб неизвестен"
        suffix = self.path.suffix.lower()
        if suffix in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
            self.cap = cv2.VideoCapture(str(self.path))
            if not self.cap.isOpened():
                self.close()
                raise ValueError("Не удалось открыть видео; проверьте кодек")
            self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
            if self.count < 1:
                self.close()
                raise ValueError("Не удалось определить число кадров")
            if not np.isfinite(self.fps) or self.fps <= 0:
                self.fps = 0
            self.note = "Время приблизительное для видео с переменной частотой кадров"
        elif suffix == ".npz":
            with np.load(self.path, allow_pickle=False) as data:
                self.array = data["image"].copy()
                if "mask" in data:
                    m = data["mask"]
                    if m.shape != self.array.shape[:2] or not np.isin(m, range(5)).all():
                        raise ValueError("Маска NPZ должна иметь размер кадра и классы 0..4")
                    self.mask = m.astype(np.uint8)
                if "reference_mask" in data:
                    ref = data["reference_mask"]
                    if ref.shape != self.array.shape[:2] or not np.isin(ref, [0, 1]).all():
                        raise ValueError("Некорректная эталонная маска NPZ")
                    self.reference_mask = ref.astype(np.uint8)
                    self.reference_mask.setflags(write=False)
                if "metadata_json" in data:
                    self.metadata = json.loads(str(data["metadata_json"].item()))
                    spacing = self.metadata.get("spacing_mm")
                    if spacing and len(spacing) == 2 and all(np.isfinite(v) and v > 0 for v in spacing):
                        self.spacing = tuple(spacing)
                        self.note = "Масштаб восстановлен из экспорта Echo AI"
        elif suffix == ".nii" or self.path.name.lower().endswith(".nii.gz"):
            import nibabel as nib
            self.nii = nib.load(self.path)
            if len(self.nii.shape) not in (2, 3):
                raise ValueError("Поддерживается 2D NIfTI или 3D массив X/Y/кадры; 4D пока не поддерживается")
            if nifti_axis not in (0, 1, 2):
                raise ValueError("Некорректная ось NIfTI")
            self.axis = nifti_axis
            self.count = self.nii.shape[self.axis] if len(self.nii.shape) == 3 else 1
            self.note = "NIfTI: выбранная ось трактуется как кадры. Масштаб задайте вручную; это может быть 3D объём"
        elif suffix in (".dcm", ".dicom"):
            import pydicom
            ds = pydicom.dcmread(self.path)
            try:
                self.array = ds.pixel_array
            except Exception as exc:
                raise ValueError("Не удалось декодировать DICOM. Сжатому DICOM могут требоваться pylibjpeg и плагины") from exc
            self.count = int(getattr(ds, "NumberOfFrames", 1))
            self.multiframe = self.count > 1
            if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
                self.array = self.array.max() - self.array
            dt = float(getattr(ds, "FrameTime", 0) or 0)
            self.fps = 1000 / dt if dt > 0 else 0
            self.note = "DICOM: калибровка областей УЗИ пока вручную; персональные данные не обезличиваются автоматически"
        else:
            raw = np.fromfile(self.path, dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("Не удалось прочитать изображение")
            self.array = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        try:
            first = self.frame(0)
            if first.ndim not in (2, 3) or not first.size or (first.ndim == 3 and first.shape[2] not in (3, 4)) or not np.isfinite(first).all():
                raise ValueError("Некорректный исходный кадр")
            if not np.isfinite(self.fps) or self.fps <= 0:
                self.fps = 0.0
            if self.mask is not None and self.metadata:
                from .session import _state
                defaults = dict(lines=[], markers=[], phase="Не задана", view="Не задана", model=None, edited=False)
                defaults.update(self.metadata)
                _state(defaults, self.mask, first.shape[:2])
        except Exception:
            self.close()
            raise

    def frame(self, index):
        if not 0 <= index < self.count:
            raise IndexError("Номер кадра вне файла")
        if self.cap is not None:
            if int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) != index:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, bgr = self.cap.read()
            if not ok:
                raise ValueError(f"Не удалось декодировать кадр {index}")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.nii is not None:
            if len(self.nii.shape) == 2:
                return np.asarray(self.nii.dataobj).T.copy()
            sl = [slice(None)] * 3
            sl[self.axis] = index
            return np.asarray(self.nii.dataobj[tuple(sl)]).T.copy()
        if getattr(self, "multiframe", False):
            return self.array[index].copy()
        return self.array.copy()

    @property
    def is_sequence(self):
        return self.cap is not None or (self.nii is not None and len(self.nii.shape)==3) or getattr(self,'multiframe',False)

    def context(self,index,length,stride=1):
        if not 0<=index<self.count or length<1:raise ValueError('Invalid causal window')
        if not self.is_sequence and length>1:raise ValueError('Нужна последовательность, не отдельный снимок')
        indices=causal_indices(index,length,stride)
        frames={t:self.frame(t) for t in sorted(set(indices))}
        return [frames[t].copy() for t in indices]

    def label_frame(self,index):
        if index!=0 or self.mask is None or not self.mask.any():return None
        result=self.mask.copy();result.setflags(write=False);return result

    def close(self):
        if self.cap is not None:
            self.cap.release()


def distance(points, spacing=None):
    delta = np.asarray(points[1], dtype=float)-points[0]
    if spacing is not None:
        delta *= spacing  # x, y in mm per original pixel
    return float(np.linalg.norm(delta))
