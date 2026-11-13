"""Подготовка CardiacUDC. Запуск из IDE: python scripts/data/prepare_cardiacudc.py."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import struct
import zlib

import nibabel as nib
import numpy as np

DEFAULT_SOURCE = Path.home() / "Echo Ai" / "dataset" / "cardiacUDC"
DEFAULT_OUTPUT = Path.home() / "Echo Ai" / "dataset" / "cardiacUDC_prepared"


class SplitZip:
    """Чтение ZIP64 по томам; исходные файлы не переименовываются."""

    def __init__(self, folder):
        self.parts = sorted(folder.glob("cardiacUDC_dataset.z[0-9][0-9]"))
        tail = folder / "cardiacUDC_dataset.change2zip"
        if not tail.exists():
            tail = folder / "cardiacUDC_dataset.zip"
        if not self.parts or not tail.exists():
            raise FileNotFoundError("Нужны все .z01, .z02, ... и .change2zip (или .zip)")
        for i, path in enumerate(self.parts, 1):
            if path.suffix != f".z{i:02d}":
                raise ValueError("Пропущен том архива")
        self.parts.append(tail)
        self.sizes = [p.stat().st_size for p in self.parts]
        # ZIP64 locator расположен непосредственно перед обычным EOCD.
        with tail.open("rb") as f:
            f.seek(max(0, self.sizes[-1] - 65557))
            end = f.read()
        eocd = end.rfind(b"PK\x05\x06")
        if eocd < 20 or end[eocd-20:eocd-16] != b"PK\x06\x07":
            raise ValueError("Ожидался многотомный ZIP64")
        _, disk, offset, total_disks = struct.unpack_from("<4sIQI", end, eocd-20)
        if total_disks != len(self.parts):
            raise ValueError("Число томов не соответствует ZIP64")
        header = struct.unpack("<4sQ2H2I4Q", self.read_at(disk, offset, 56))
        if header[0] != b"PK\x06\x06":
            raise ValueError("Повреждён заголовок ZIP64")
        central = self.read_at(header[5], header[9], header[8])
        self.entries = {}
        pos = 0
        for _ in range(header[7]):
            h = struct.unpack_from("<4s6H3I5H2I", central, pos)
            if h[0] != b"PK\x01\x02":
                raise ValueError("Повреждён каталог ZIP")
            name = central[pos+46:pos+46+h[10]].decode("utf-8" if h[3] & 2048 else "cp437")
            if name in self.entries:
                raise ValueError(f"Повтор имени в архиве: {name}")
            if 0xffffffff in (h[8], h[9], h[16]) or h[13] == 65535:
                raise ValueError("ZIP64 extra у отдельного файла пока не поддержан")
            self.entries[name] = h
            pos += 46 + h[10] + h[11] + h[12]
        if pos != len(central):
            raise ValueError("Неверный размер каталога ZIP")

    def read_at(self, disk, offset, size):
        result = bytearray()
        while size:
            if disk >= len(self.parts):
                raise EOFError("Не хватает частей ZIP")
            if offset >= self.sizes[disk]:
                offset -= self.sizes[disk]
                disk += 1
                continue
            with self.parts[disk].open("rb") as f:
                f.seek(offset)
                chunk = f.read(min(size, self.sizes[disk] - offset))
            if not chunk:
                raise EOFError("Неожиданный конец тома")
            result.extend(chunk)
            size -= len(chunk)
            disk += 1
            offset = 0
        return bytes(result)

    def read(self, name):
        h = self.entries[name]
        if h[3] & 1:
            raise ValueError("Зашифрованный ZIP не поддержан")
        local = self.read_at(h[13], h[16], 30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError(f"Повреждён локальный заголовок: {name}")
        name_len, extra_len = struct.unpack_from("<HH", local, 26)
        data = self.read_at(h[13], h[16]+30+name_len+extra_len, h[8])
        if h[4] == 8:
            data = zlib.decompress(data, -15)
        elif h[4] != 0:
            raise ValueError(f"Неподдерживаемое сжатие: {h[4]}")
        if len(data) != h[9] or zlib.crc32(data) != h[7]:
            raise ValueError(f"Ошибка контрольной суммы: {name}")
        return data


class Source:
    def __init__(self, path):
        self.root = path
        self.archive = None
        if (path / "cardiacUDC_dataset").is_dir():
            self.root = path / "cardiacUDC_dataset"
        if any(self.root.glob("cardiacUDC_dataset.z[0-9][0-9]")):
            self.archive = SplitZip(self.root)
            self.names = sorted(n for n in self.archive.entries if n.endswith(".nii.gz"))
        else:
            self.names = sorted(p.relative_to(self.root).as_posix()
                                for p in self.root.rglob("*.nii.gz"))
        if not self.names:
            raise ValueError("Не найдены NIfTI-файлы или части архива")

    def load(self, name):
        if self.archive:
            return nib.Nifti1Image.from_bytes(gzip.decompress(self.archive.read(name)))
        return nib.load(self.root / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit-sequences", type=int, default=0,
                        help="0 — все последовательности; положительное число — пробный запуск")
    parser.add_argument("--min-pixels", type=int, default=100,
                        help="Минимальная площадь каждого класса для кандидата; это эвристика")
    args = parser.parse_args()
    if args.limit_sequences < 0 or args.min_pixels < 1:
        parser.error("Некорректный лимит или min-pixels")
    source = Source(args.source)
    images = [n for n in source.names if n.endswith("_image.nii.gz")]
    if not images:
        parser.error("Не найдены файлы *_image.nii.gz")
    selected = images[:args.limit_sequences] if args.limit_sequences else images
    output = args.output.resolve()
    # Только новая папка: повторный запуск не затрёт предыдущие результаты.
    output.mkdir(parents=True, exist_ok=False)
    (output / "samples").mkdir()
    (output / "review").mkdir()
    report = {"source": str(args.source.resolve()), "complete": False,
              "partial_run": bool(args.limit_sequences), "images_in_source": len(images),
              "selected_sequences": len(selected), "processed_sequences": 0,
              "counts": {}, "errors": [], "sequences": [],
              "label_mapping": "UNVERIFIED: preserve original values 0..4",
              "split": "UNASSIGNED: patient identity needs verification",
              "min_pixels_per_class": args.min_pixels,
              "orientation": "original NIfTI X,Y,T -> frame Y,X (transpose)",
              "normalization": "none; original numeric values and resolution preserved"}
    fields = ["sequence_id", "source_image", "source_label", "frame_index",
              "status", "sample_path", "pixels_1", "pixels_2", "pixels_3", "pixels_4",
              "split", "patient_id"]
    names = set(source.names)
    try:
        with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for number, name in enumerate(selected):
                label = name.replace("_image.nii.gz", "_label.nii.gz")
                sid = f"seq_{number:04d}"
                base = dict(sequence_id=sid, source_image=name, source_label=label,
                            split="unassigned", patient_id="")
                try:
                    if label not in names:
                        writer.writerow(dict(base, status="no_label"))
                        report["counts"]["sequences_without_labels"] = report["counts"].get("sequences_without_labels", 0)+1
                        continue
                    im, gt = source.load(name), source.load(label)
                    a, b = np.asarray(im.dataobj), np.asarray(gt.dataobj)
                    if a.ndim != 3 or a.shape != b.shape:
                        raise ValueError(f"Несовпадение размеров: {a.shape}, {b.shape}")
                    if not np.allclose(im.affine, gt.affine):
                        raise ValueError("Несовпадение геометрии")
                    if not np.isfinite(a).all() or not np.isfinite(b).all():
                        raise ValueError("NaN или Inf")
                    if not np.isin(b, [0, 1, 2, 3, 4]).all():
                        raise ValueError("Недопустимые классы маски")
                    report["sequences"].append({"id": sid, "source": name,
                        "shape": list(a.shape), "dtype": str(a.dtype),
                        "affine": im.affine.tolist(), "zooms": [float(v) for v in im.header.get_zooms()]})
                    for frame in range(a.shape[2]):
                        mask = b[:, :, frame].T.astype(np.uint8)
                        counts = [int(np.count_nonzero(mask == k)) for k in range(1, 5)]
                        status = "unannotated" if sum(counts) == 0 else (
                            "candidate" if min(counts) >= args.min_pixels else "review")
                        relative = ""
                        if status != "unannotated":
                            folder = "samples" if status == "candidate" else "review"
                            relative = f"{folder}/{sid}_frame_{frame:04d}.npz"
                            np.savez_compressed(output / relative,
                                image=a[:, :, frame].T.copy(), mask=mask)
                        row = dict(base, frame_index=frame, status=status, sample_path=relative)
                        row.update({f"pixels_{k}": counts[k-1] for k in range(1, 5)})
                        writer.writerow(row)
                        report["counts"][status] = report["counts"].get(status, 0)+1
                    report["processed_sequences"] += 1
                except Exception as exc:
                    report["errors"].append({"source": name, "error": str(exc)})
                    writer.writerow(dict(base, status="error"))
                finally:
                    f.flush()
                    print(f"{number+1}/{len(selected)}: {name}", flush=True)
                    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["complete"] = not report["errors"]
    finally:
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["counts"], ensure_ascii=False))
    print(f"Output: {output}")
    if report["errors"]:
        raise SystemExit("Есть ошибки: см. report.json")


if __name__ == "__main__":
    main()
