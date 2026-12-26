"""Prepare 400 LV cavity frames, patient-disjoint splits, without training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
from collections import defaultdict, Counter
import cv2
import nibabel as nib
import numpy as np
from skimage.draw import polygon

QUOTAS = {"CAMUS": (140, 30, 30), "EchoNet": (140, 30, 30)}
SPLITS = ("training", "validation", "testing")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def choose(groups, count, rng):
    """Round-robin patients before taking extra frames from any patient."""
    ids = sorted(groups)
    rng.shuffle(ids)
    candidates = {}
    for pid in ids:
        rows = sorted(groups[pid], key=lambda r: str(r.get("frame_index", r.get("phase", ""))))
        # Spread up to five frames over the available sequence instead of taking neighbours.
        if len(rows) > 5:
            rows = [rows[i] for i in np.linspace(0, len(rows)-1, 5).round().astype(int)]
        rng.shuffle(rows)
        candidates[pid] = rows
    result = []
    for depth in range(5):
        for pid in ids:
            if depth < len(candidates[pid]):
                result.append(candidates[pid][depth])
                if len(result) == count:
                    return result
    raise ValueError(f"Недостаточно размеченных кадров: {len(result)} вместо {count}")


def camus_candidates(base, rng):
    root = base/"CAMUS_public"
    result = {}
    for split in SPLITS:
        ids = (root/"database_split"/f"subgroup_{split}.txt").read_text().split()
        result[split] = {}
        for patient in sorted(ids):
            rows = []
            for view in ("2CH", "4CH"):
                for phase in ("ED", "ES"):
                    stem = root/"database_nifti"/patient/f"{patient}_{view}_{phase}"
                    image, label = Path(str(stem)+".nii.gz"), Path(str(stem)+"_gt.nii.gz")
                    if image.is_file() and label.is_file():
                        rows.append(dict(source="CAMUS", patient_id="CAMUS/"+patient,
                            source_image=str(image), source_label=str(label), phase=phase,
                            view=view, frame_index=-1, original_split=split))
            if rows:
                # Keep two opposite phases from one view; views vary between patients.
                view = rng.choice(("2CH", "4CH"))
                selected = [r for r in rows if r["view"] == view]
                if len(selected) == 2:
                    result[split]["CAMUS/"+patient] = selected
    return result


def echo_candidates(base):
    root = base/"EchoNet-Dynamic"
    if not (root/"FileList.csv").is_file():
        root = root/"EchoNet-Dynamic"
    info = {Path(r["FileName"]).stem: r for r in read_csv(root/"FileList.csv")}
    traces = defaultdict(lambda: defaultdict(list))
    for r in read_csv(root/"VolumeTracings.csv"):
        name = Path(r["FileName"]).stem
        traces[name][int(r["Frame"])].append([float(r[k]) for k in ("X1", "Y1", "X2", "Y2")])
    result = {s: {} for s in SPLITS}
    names = {"TRAIN": "training", "VAL": "validation", "TEST": "testing"}
    for name in sorted(info):
        row = info[name]
        split = names.get(row["Split"].upper())
        if split is None or len(traces[name]) != 2:
            continue
        if (int(row["FrameHeight"]), int(row["FrameWidth"])) != (112, 112):
            continue
        video = root/"Videos"/(name+".avi")
        if not video.is_file():
            continue
        pid = "EchoNet/"+name
        result[split][pid] = [dict(source="EchoNet", patient_id=pid,
            source_image=str(video), source_label=str(root/"VolumeTracings.csv"),
            phase="annotated", view="4CH", frame_index=f, original_split=split,
            trace=points) for f, points in sorted(traces[name].items())]
    return result


def materialize(row):
    if row["source"] == "CAMUS":
        image_nii, label_nii = nib.load(row["source_image"]), nib.load(row["source_label"])
        if not np.allclose(image_nii.affine, label_nii.affine):
            raise ValueError("CAMUS image/label affine mismatch")
        image = np.asarray(image_nii.dataobj).squeeze().T
        raw = np.asarray(label_nii.dataobj).squeeze().T
        if not np.isin(raw, range(4)).all():
            raise ValueError("Неизвестные классы CAMUS")
        mask = raw == 1
    else:
        cap = cv2.VideoCapture(row["source_image"])
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, row["frame_index"])
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (112, 112):
                raise ValueError("Не удалось прочитать исходный кадр EchoNet")
            # Match GUI RGB->float32 grayscale, not uint8 rounding.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        finally:
            cap.release()
        trace = np.asarray(row["trace"])
        if len(trace) < 3 or not np.isfinite(trace).all():
            raise ValueError("Некорректные контуры EchoNet")
        points = np.concatenate((trace[1:, :2], trace[1:, 2:][::-1]))
        x, y = np.rint(points).astype(int).T
        rr, cc = polygon(y, x, image.shape)
        mask = np.zeros(image.shape, np.uint8)
        mask[rr, cc] = 1
    image, mask = np.ascontiguousarray(image, dtype=np.float32), np.ascontiguousarray(mask, dtype=np.uint8)
    if image.ndim != 2 or image.shape != mask.shape or not np.isfinite(image).all() or not mask.any():
        raise ValueError("Некорректная пара: "+row["source_image"])
    return image, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path.home()/"Echo Ai"/"dataset")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output or args.base/"mixed_lv_400_camus_echonet_v1"
    if output.exists():
        parser.error("Папка уже существует; выберите новую через --output. Исходники не перезаписываются.")
    rng = random.Random(args.seed)
    pools = {"CAMUS": camus_candidates(args.base, rng), "EchoNet": echo_candidates(args.base)}
    selected = []
    patients = {}
    for source, quotas in QUOTAS.items():
        for split, count in zip(SPLITS, quotas):
            rows = choose(pools[source][split], count, rng)
            for row in rows:
                row["lv_class"] = 1
                row["split"] = split
                pid = row["patient_id"]
                if pid in patients and patients[pid] != split:
                    raise ValueError("Пересечение пациентов: "+pid)
                patients[pid] = split
            selected.extend(rows)
    if max(Counter(r["patient_id"] for r in selected).values()) > 5:
        raise ValueError("Более пяти кадров на пациента")
    output.mkdir(parents=True, exist_ok=False)
    (output/"samples").mkdir()
    report = dict(complete=False, seed=args.seed, target="LV cavity", max_frames_per_patient=5,
        sources=list(QUOTAS), excluded_sources=["CardiacUDC"],
        limitations=[
            "EchoNet patient grouping follows public video IDs and official split; no additional patient identity table available.",
            "Source namespaces assume different cohorts; cross-source patient identity cannot be independently verified.",
            "Research datasets have use restrictions; this preparation does not grant commercial rights."])
    (output/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest, digests = [], {}
    for n, row in enumerate(selected):
        image, mask = materialize(row)
        normalized = (image-image.min())/max(float(image.max()-image.min()), 1e-8)
        digest = hashlib.sha256(str(image.shape).encode()+np.rint(normalized*255).astype(np.uint8).tobytes()).hexdigest()
        if digest in digests:
            raise ValueError("Повтор изображения; набор не завершён: "+row["source_image"])
        digests[digest] = row["split"]
        name = f"samples/{n:04d}_{row['source']}.npz"
        meta = {k: v for k, v in row.items() if k not in ("trace", "reviewed_sha256")}
        np.savez_compressed(output/name, image=image, mask=mask,
            metadata_json=np.array(json.dumps(meta, ensure_ascii=False)))
        meta.update(sample_path=name, image_sha256=digest,
                    file_sha256=hashlib.sha256((output/name).read_bytes()).hexdigest())
        manifest.append(meta)
        if (n+1) % 50 == 0:
            print(f"Prepared {n+1}/400", flush=True)
    for split in (None, *SPLITS):
        rows = manifest if split is None else [r for r in manifest if r["split"] == split]
        with (output/("manifest.csv" if split is None else split+".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
            writer.writeheader(); writer.writerows(rows)
    report.update(complete=True, total=len(manifest), total_patients=len(patients),
        splits={s: {source: {"frames": sum(r["split"]==s and r["source"]==source for r in manifest),
            "patients": len({r["patient_id"] for r in manifest if r["split"]==s and r["source"]==source})}
            for source in QUOTAS} for s in SPLITS})
    (output/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["splits"], indent=2), flush=True)
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
