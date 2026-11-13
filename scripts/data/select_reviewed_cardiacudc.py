"""Собрать вручную одобренный набор CardiacUDC без запуска обучения."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import numpy as np

BASE = Path.home() / "Echo Ai" / "dataset"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE / "cardiacUDC_filled")
    parser.add_argument("--output", type=Path, default=BASE / "cardiacUDC_reviewed")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    with (source / "quality_reviews.csv").open(encoding="utf-8-sig", newline="") as f:
        reviews = list(csv.DictReader(f))
    if len({r["sample_path"] for r in reviews}) != len(reviews):
        raise ValueError("Повторные оценки одного файла")
    with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        manifest = {r["sample_path"]: r for r in reader if r["sample_path"]}
    selected = []
    for review in reviews:
        if review["decision"] != "good":
            continue
        row = manifest[review["sample_path"]].copy()
        if any(row[key] != review[key] for key in ("source_image", "frame_index")):
            raise ValueError("Оценка не соответствует manifest")
        # Подтверждён только выбранный пользователем набор одного источника.
        match = re.fullmatch(r"cardiacUDC_dataset/Site_G_100/(patient[0-9]+)-4_image.nii.gz", row["source_image"])
        if not match:
            raise ValueError("Новый источник: сначала подтвердите идентификаторы пациентов")
        row["patient_id"] = "Site_G_100/" + match[1]
        row["quality_decision"] = "good"
        row["reviewed_at"] = review["updated_at"]
        selected.append(row)
    patients = sorted({r["patient_id"] for r in selected})
    if len(patients) < 2:
        raise ValueError("Нужно минимум два пациента")
    random.Random(42).shuffle(patients)
    nval = max(1, round(len(patients) * 0.2))
    val = set(patients[:nval])
    hashes = {}
    for row in selected:
        row["split"] = "validation" if row["patient_id"] in val else "training"
        path = (source / row["sample_path"]).resolve()
        if not path.is_relative_to(source):
            raise ValueError("Путь вне исходной папки")
        with np.load(path, allow_pickle=False) as pair:
            image, mask = pair["image"], pair["mask"]
            if image.ndim != 2 or image.shape != mask.shape or not np.isfinite(image).all():
                raise ValueError(f"Некорректное изображение: {path}")
            if not np.isin(mask, range(5)).all():
                raise ValueError(f"Некорректные классы: {path}")
            digest = hashlib.sha256(image.tobytes()+str(image.shape).encode()+str(image.dtype).encode()).hexdigest()
        if digest in hashes and hashes[digest] != row["split"]:
            raise ValueError("Одинаковые изображения оказались в разных выборках")
        hashes[digest] = row["split"]
        row["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    (output / "samples").mkdir()
    fields = list(dict.fromkeys(fields + ["quality_decision", "reviewed_at", "file_sha256", "original_sample_path"]))
    for row in selected:
        old = row["sample_path"]
        row["original_sample_path"] = old
        row["sample_path"] = "samples/" + Path(old).name
        destination = output / row["sample_path"]
        if destination.exists():
            raise ValueError("Повтор имени выходного файла")
        shutil.copy2(source / old, destination)
        if hashlib.sha256(destination.read_bytes()).hexdigest() != row["file_sha256"]:
            raise ValueError("Ошибка копирования")
    for split in (None, "training", "validation"):
        name = "manifest.csv" if split is None else split + ".csv"
        with (output / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(r for r in selected if split is None or r["split"] == split)
    report = {"source": str(source), "total_good_frames": len(selected),
              "source_sequences": len({r["source_image"] for r in selected}),
              "seed": 42, "patient_id_basis": "Site_G_100 + patient number from source filename",
              "label_mapping": "UNVERIFIED: original values 0..4 preserved",
              "scope": "Only Site_G_100; no independent external test set",
              "selection": "Manual good decisions only; bad and unreviewed excluded",
              "splits": {s: {"frames": sum(r["split"] == s for r in selected),
                  "patients": sorted({r["patient_id"] for r in selected if r["split"] == s})}
                  for s in ("training", "validation")}}
    (output / "selection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print('TOTAL', len(selected))
    for split, data in report["splits"].items():
        print(split, 'frames:', data['frames'], 'patient IDs:', len(data['patients']))
    print('Output:', output)


if __name__ == "__main__":
    main()
