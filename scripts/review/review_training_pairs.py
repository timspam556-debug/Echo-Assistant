"""Visual audit of training pairs; no model loading or training."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/training"))
from train_mixed_lv import prepare, augment, rows
import numpy as np
import torch
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home()/"Echo Ai/dataset/mixed_lv_400_camus_echonet_v1")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--rotation-degrees", type=float, default=25)
    args = parser.parse_args()
    if args.count < 1 or not 16 <= args.image_size <= 1024 or not 0 <= args.rotation_degrees <= 180:
        parser.error("Некорректное число кадров, размер или угол")
    torch.set_num_threads(2)
    candidates = [r for r in rows(args.data/"training.csv") if r["source"] == "CAMUS"]
    random.Random(args.seed).shuffle(candidates)
    selected, patients = [], set()
    for row in candidates:
        if row["patient_id"] not in patients:
            selected.append(row)
            patients.add(row["patient_id"])
        if len(selected) == args.count:
            break
    if len(selected) != args.count:
        parser.error("Недостаточно разных пациентов CAMUS")
    samples = []
    for row in selected:
        path = (args.data/row["sample_path"]).resolve()
        if not path.is_relative_to(args.data.resolve()):
            raise ValueError("Путь за пределами набора")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]:
            raise ValueError(f"Изменён файл: {path}")
        with np.load(path, allow_pickle=False) as data:
            image, mask = data["image"].copy(), data["mask"].copy()
        if image.ndim != 2 or mask.shape != image.shape or not np.isfinite(image).all() or not np.isin(mask, [0, 1]).all() or not mask.any():
            raise ValueError(f"Некорректная пара: {path}")
        # Independently compare the prepared pair with original CAMUS files.
        source = nib.load(row["source_image"])
        label = nib.load(row["source_label"])
        if not np.allclose(source.affine, label.affine):
            raise ValueError("Исходные image/label имеют разные affine")
        source_image = np.asarray(source.dataobj).squeeze().T.astype(np.float32)
        source_mask = (np.asarray(label.dataobj).squeeze().T == int(row["lv_class"])).astype(np.uint8)
        same_mask = np.array_equal(mask, source_mask)
        # Compare intensities after the same minmax normalisation.
        def normalize(x):
            return (x-x.min()) / max(float(x.max()-x.min()), 1e-8)
        same_image = image.shape == source_image.shape and np.allclose(normalize(image), normalize(source_image), atol=1e-5)
        samples.append((image, mask, same_image, same_mask))
    out = ROOT/"outputs/data_review"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    with (out/"selection.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    config = vars(args).copy()
    config["data"] = str(args.data)
    config.update(profile="robust", shift=.20, scale_min=.75, scale_max=1.25, half_turn=0,
                  trainer_sha256=hashlib.sha256((ROOT/"scripts/training/train_mixed_lv.py").read_bytes()).hexdigest())
    report = {"config": config, "frames": {}}
    for row, (_, _, same_image, same_mask) in zip(selected, samples):
        report["frames"][row["sample_path"]] = dict(status="unreviewed", source_image_matches=bool(same_image), source_mask_matches=bool(same_mask))
    def save_report():
        (out/"review.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save_report()
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.subplots_adjust(top=.84, bottom=.15, wspace=.04, hspace=.15)
    position, variants, visible = [0], [0]*len(selected), [True]
    def draw():
        i = position[0]
        image, mask, same_image, same_mask = samples[i]
        x, y, valid = prepare(image, mask, args.image_size)
        seed = (args.seed + i*100003 + variants[i]) % (2**32)
        random.seed(seed)
        np.random.seed(seed)
        ax, ay, av = augment(x.copy(), y.copy(), valid.copy(), args.rotation_degrees, 0, .20, .75, 1.25, "robust")
        columns = [(image, mask, np.ones_like(mask), "NPZ · исходный размер"),
                   (x, y, valid, "Вход модели · без аугментации"),
                   (ax, ay, av, f"Аугментация · вариант {variants[i]}")]
        for col, (im, target, region, title) in enumerate(columns):
            top, bottom = axes[0, col], axes[1, col]
            top.clear(); bottom.clear()
            top.imshow(im, cmap="gray", vmin=0, vmax=1 if col else None)
            if visible[0]:
                overlay = np.zeros((*target.shape, 4))
                overlay[target > .5] = (0, 1, .3, .25)
                top.imshow(overlay)
                if target.any() and not (target > .5).all():
                    top.contour(target, levels=[.5], colors=["lime"], linewidths=.7)
            top.set_title(title)
            bottom.imshow(target, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            excluded = np.zeros((*region.shape, 4))
            excluded[region < .5] = (.8, .2, .8, .5)
            bottom.imshow(excluded)
            bottom.set_title(f"Маска: {int(target.sum())} px; фиолетовый — вне loss")
            top.axis("off"); bottom.axis("off")
        row = selected[i]
        status = report["frames"][row["sample_path"]]["status"]
        fig.suptitle(f"{i+1}/{len(selected)} · {row['patient_id']} · {row['view']} · {row['phase']} · {status}\n"
                     f"{row['sample_path']} | Совпадение с NIfTI: снимок={same_image}, маска={same_mask}\n"
                     "Зелёный — эталон, не предсказание. Оцените все три столбца; M — скрыть наложение.")
        fig.canvas.draw_idle()
    def move(delta):
        position[0] = (position[0]+delta) % len(selected)
        draw()
    def variant(event=None):
        variants[position[0]] += 1
        draw()
    def mark(status):
        i = position[0]
        entry = report["frames"][selected[i]["sample_path"]]
        entry.update(status=status, variant=variants[i], augmentation_seed=(args.seed+i*100003+variants[i]) % (2**32))
        save_report()
        draw()
        fig.savefig(out/f"frame_{i:02d}_variant_{variants[i]:03d}.png", dpi=120)
        print(f"{selected[i]['sample_path']}: {status}", flush=True)
    def toggle(event=None):
        visible[0] = not visible[0]
        draw()
    buttons = []
    actions = [("Назад", lambda e: move(-1)), ("Далее", lambda e: move(1)),
               ("Новый вариант", variant), ("Маска вкл/выкл", toggle),
               ("Верно", lambda e: mark("good")), ("Проблема", lambda e: mark("problem")),
               ("Не уверен", lambda e: mark("unsure"))]
    for n, (title, callback) in enumerate(actions):
        button = Button(fig.add_axes([.015+n*.14, .035, .13, .05]), title)
        button.on_clicked(callback)
        buttons.append(button)
    def key(event):
        if event.key in ("left", "right"):
            move(-1 if event.key == "left" else 1)
        elif event.key == "a": variant()
        elif event.key == "m": toggle()
    fig.canvas.mpl_connect("key_press_event", key)
    print(f"Review output: {out}\nNo model loaded. Close window to finish.", flush=True)
    draw()
    plt.show()


if __name__ == "__main__":
    main()
