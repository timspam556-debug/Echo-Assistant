"""Read EchoNet reference LV contours; never treat unlabelled frames as background."""
import csv
from pathlib import Path
import numpy as np
from skimage.draw import polygon


def load_tracings(video, shape, count, csv_path=None):
    video = Path(video)
    if csv_path is None:
        candidates = [video.parent / "VolumeTracings.csv", video.parent.parent / "VolumeTracings.csv"]
        csv_path = next((p for p in candidates if p.is_file()), None)
    if csv_path is None:
        return {}, None
    csv_path = Path(csv_path)
    # Native EchoNet coordinates are 112x112; do not guess transforms for resized/cropped videos.
    if tuple(shape) != (112, 112):
        raise ValueError("EchoNet: ожидается исходное видео 112×112. Для изменённого видео координаты ненадёжны.")
    groups = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"FileName", "X1", "Y1", "X2", "Y2", "Frame"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Некорректные столбцы VolumeTracings.csv")
        for row in reader:
            if Path(row["FileName"]).stem.casefold() != video.stem.casefold():
                continue
            index = int(row["Frame"])
            if not 0 <= index < count:
                raise ValueError(f"Разметка ссылается на отсутствующий кадр {index}")
            values = [float(row[k]) for k in ("X1", "Y1", "X2", "Y2")]
            if not np.isfinite(values).all():
                raise ValueError("Некорректные координаты разметки")
            groups.setdefault(index, []).append(values)
    masks = {}
    for index, rows in groups.items():
        if len(rows) < 3:
            raise ValueError(f"Недостаточно точек для кадра {index}")
        trace = np.asarray(rows)
        # First row describes the long axis, not the boundary. Preserve CSV row order.
        # Same construction and rasterizer as echonet/dynamic/echonet/datasets/echo.py.
        points = np.concatenate((trace[1:, :2], trace[1:, 2:][::-1]))
        if (points < -1).any() or (points > 112).any():
            raise ValueError(f"Координаты кадра {index} выходят за исходную сетку EchoNet")
        x, y = np.rint(points).astype(int).T
        rr, cc = polygon(y, x, shape)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[rr, cc] = 1
        if not mask.any():
            raise ValueError(f"Пустая разметка кадра {index}")
        mask.setflags(write=False)
        masks[index] = mask
    return masks, str(csv_path.resolve())
