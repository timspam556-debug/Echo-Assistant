"""Создать отдельную копию подготовленного CardiacUDC с заливкой контуров."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_fill_holes

BASE = Path.home() / "Echo Ai" / "dataset"


def fill_contours(mask):
    """Заливает крупные замкнутые полости, не соединяя разрывы контура.

    Эвристика: площадь внутренней области >= половины исходной площади класса.
    Все изменения требуют визуальной проверки; конфликты отменяют весь кадр.
    """
    if mask.ndim != 2 or not np.isin(mask, range(5)).all():
        raise ValueError("Ожидается двумерная маска классов 0..4")
    proposals = []
    for k in range(1, 5):
        region = mask == k
        # 8-связный фон: диагональные разрывы также не закрываются.
        holes = binary_fill_holes(region, structure=np.ones((3, 3))) & ~region
        if holes.sum() >= max(100, region.sum() * 0.5):
            proposals.append((k, holes))
    if not proposals:
        return mask.copy(), "unchanged", {}
    occupied = np.zeros(mask.shape, dtype=bool)
    for k, holes in proposals:
        if np.any(holes & (mask != 0)) or np.any(holes & occupied):
            return mask.copy(), "conflict", {}
        occupied |= holes
    result = mask.copy()
    added = {}
    for k, holes in proposals:
        result[holes] = k
        added[str(k)] = int(holes.sum())
    return result, "filled", added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE / "cardiacUDC_prepared")
    parser.add_argument("--output", type=Path, default=BASE / "cardiacUDC_filled")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        rows = list(reader)
    if "fill_action" in fields:
        parser.error("Этот набор уже проходил обработку заливки")
    fields += ["original_status", "original_sample_path", "fill_action", "fill_added_pixels"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "samples").mkdir()
    (output / "review").mkdir()
    report = {"source": str(source), "complete": False, "counts": {}, "changes": [], "errors": [],
              "note": "Все filled/conflict направлены в review. Неизменённые маски также не гарантируют качество.",
              "rule": "8-connected background; enclosed area >= max(100, 0.5 * original class area)",
              "source_report": json.loads((source / "report.json").read_text(encoding="utf-8"))
                  if (source / "report.json").exists() else None}
    try:
        with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for i, row in enumerate(rows):
                old_path = row["sample_path"]
                row.update(original_status=row["status"], original_sample_path=old_path,
                           fill_action="not_processed", fill_added_pixels="")
                if old_path:
                    path = (source / old_path).resolve()
                    try:
                        if not path.is_relative_to(source):
                            raise ValueError("Путь выходит за папку источника")
                        with np.load(path, allow_pickle=False) as pair:
                            image, original = pair["image"], pair["mask"]
                        if image.shape != original.shape or not np.isfinite(image).all():
                            raise ValueError("Некорректное изображение")
                        mask, action, added = fill_contours(original)
                        if action in ("filled", "conflict"):
                            row["status"] = "review"
                        folder = "samples" if row["status"] == "candidate" else "review"
                        new_path = f"{folder}/{Path(old_path).name}"
                        dest = output / new_path
                        if dest.exists():
                            raise ValueError(f"Повтор выходного имени: {new_path}")
                        with dest.open("xb") as target:
                            np.savez_compressed(target, image=image, mask=mask, original_mask=original)
                        row.update(sample_path=new_path, fill_action=action,
                                   fill_added_pixels=json.dumps(added))
                        row.update({f"pixels_{k}": int((mask == k).sum()) for k in range(1, 5)})
                        report["counts"][action] = report["counts"].get(action, 0)+1
                        if action != "unchanged":
                            report["changes"].append({"sample": new_path, "action": action, "added": added})
                    except Exception as exc:
                        row.update(status="error", sample_path="", fill_action="error")
                        report["errors"].append({"sample": old_path, "error": str(exc)})
                writer.writerow(row)
                if (i+1) % 1000 == 0:
                    f.flush()
                    print(f"Manifest rows: {i+1}/{len(rows)}", flush=True)
        report["complete"] = not report["errors"]
    finally:
        (output / "fill_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["counts"], flush=True)
    print(f"Output: {output}")
    if report["errors"]:
        raise SystemExit("Есть ошибки: см. fill_report.json")


if __name__ == "__main__":
    main()
