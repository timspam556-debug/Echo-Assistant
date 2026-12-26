"""Подготовка CardiacUDC. Запуск из IDE: python scripts/data/prepare_cardiacudc.py."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

DEFAULT_SOURCE = Path.home() / "Echo Ai" / "dataset" / "cardiacUDC"
DEFAULT_OUTPUT = Path.home() / "Echo Ai" / "dataset" / "cardiacUDC_prepared"


import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from echo_ai.cardiac_source import SplitZip, Source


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
