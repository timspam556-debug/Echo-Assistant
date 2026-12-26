"""Fresh binary U-Net on the frozen mixed LV dataset; never train on testing.csv."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from echo_ai.models import UNet


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare(image, mask, size):
    image = image.astype(np.float32)
    image = (image-image.min()) / max(float(image.max()-image.min()), 1e-8)
    h, w = image.shape
    ratio = size/max(h, w)
    nh, nw = max(1, round(h*ratio)), max(1, round(w*ratio))
    x = F.interpolate(torch.from_numpy(image.copy())[None, None], (nh, nw), mode="bilinear", align_corners=False)
    y = F.interpolate(torch.from_numpy(mask.astype(np.float32))[None, None], (nh, nw), mode="nearest")
    dh, dw = size-nh, size-nw
    pad = (dw//2, dw-dw//2, dh//2, dh-dh//2)
    return F.pad(x, pad)[0, 0].numpy(), F.pad(y, pad)[0, 0].numpy(), F.pad(torch.ones_like(y), pad)[0, 0].numpy()


def augment(image, mask, valid, degrees, half_turn, shift, scale_min, scale_max, profile="standard",
            blur_prob=None, blur_sigma_min=None, blur_sigma_max=None, downsample_prob=None):
    size = image.shape[0]
    # Try transforms only when all foreground pixel centres remain inside the canvas.
    yy, xx = np.nonzero(mask)
    corners = np.array([[xx.min(), yy.min(), 1], [xx.max(), yy.min(), 1],
                        [xx.min(), yy.max(), 1], [xx.max(), yy.max(), 1]])
    for _ in range(16):
        angle = random.uniform(-degrees, degrees) + (180 if random.random() < half_turn else 0)
        matrix = cv2.getRotationMatrix2D(((size-1)/2, (size-1)/2), angle, random.uniform(scale_min, scale_max))
        matrix[:, 2] += np.random.uniform(-shift, shift, 2)*size
        points = corners @ matrix.T
        if points.min() >= 1 and points.max() < size-2:
            image = cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR)
            mask = cv2.warpAffine(mask, matrix, (size, size), flags=cv2.INTER_NEAREST)
            valid = cv2.warpAffine(valid, matrix, (size, size), flags=cv2.INTER_NEAREST)
            break
    robust = profile == "robust"
    blur_prob = (.30 if robust else .20) if blur_prob is None else blur_prob
    downsample_prob = (.30 if robust else .25) if downsample_prob is None else downsample_prob
    blur_sigma_min = (.4 if robust else .6) if blur_sigma_min is None else blur_sigma_min
    blur_sigma_max = (1.0 if robust else .6) if blur_sigma_max is None else blur_sigma_max
    if random.random() < downsample_prob:
        n = random.randint(max(16, size//2), size)
        image = cv2.resize(cv2.resize(image, (n, n), interpolation=cv2.INTER_AREA), (size, size), interpolation=cv2.INTER_LINEAR)
    if random.random() < blur_prob:
        sigma = random.uniform(blur_sigma_min, blur_sigma_max) if blur_sigma_min != blur_sigma_max else blur_sigma_min
        image = cv2.GaussianBlur(image, (5, 5) if robust else (3, 3), sigma)
    gamma = random.uniform(.7, 1.4) if robust else random.uniform(.8, 1.2)
    contrast = random.uniform(.75, 1.25) if robust else random.uniform(.85, 1.15)
    offset = random.uniform(-.08, .08) if robust else random.uniform(-.05, .05)
    image = np.clip(image, 0, 1)**gamma
    image = image*contrast + offset
    if robust and random.random() < .4:
        # Smooth gain independent of the target mask: do not leak its shape.
        gains = np.random.uniform(.75, 1.25, (3, 3)).astype(np.float32)
        image *= cv2.resize(gains, (size, size), interpolation=cv2.INTER_LINEAR)
    if robust and random.random() < .25:
        image *= 1 + np.random.normal(0, random.uniform(.03, .08), image.shape).astype(np.float32)
    if random.random() < .3:
        image += np.random.normal(0, random.uniform(.005, .025), image.shape).astype(np.float32)
    return np.clip(image, 0, 1)*valid, mask, valid


class MixedDataset(Dataset):
    def __init__(self, root, split, args):
        self.rows = [r for r in rows(root/f"{split}.csv")
                     if args.source == "all" or r["source"] == args.source]
        if not self.rows:
            raise ValueError(f"Нет данных: source={args.source}, split={split}")
        self.split, self.args = split, args
        self.cache = []
        for row in self.rows:
            path = (root/row["sample_path"]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("Путь за пределами датасета")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]:
                raise ValueError("Изменён файл: "+str(path))
            with np.load(path, allow_pickle=False) as data:
                image, mask = data["image"], data["mask"]
                if image.ndim != 2 or image.shape != mask.shape or not np.isfinite(image).all() or not np.isin(mask, [0, 1]).all() or not mask.any():
                    raise ValueError("Некорректная бинарная пара")
                self.cache.append(prepare(image, mask, args.image_size))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        x, y, valid = [v.copy() for v in self.cache[index]]
        if self.split == "training" and not self.args.no_augment:
            x, y, valid = augment(x, y, valid, self.args.rotation_degrees, self.args.half_turn_prob,
                                  self.args.shift_fraction, self.args.scale_min, self.args.scale_max,
                                  self.args.augmentation_profile, self.args.blur_prob,
                                  self.args.blur_sigma_min, self.args.blur_sigma_max, self.args.downsample_prob)
        row = self.rows[index]
        return (torch.from_numpy(x)[None], torch.from_numpy(y)[None],
                torch.from_numpy(valid)[None], row["source"], row["patient_id"])


def loss_function(logits, target, valid, kind):
    p = logits.sigmoid()
    dims = (1, 2, 3)
    if kind == "reward":
        # Correct foreground +1; missed foreground -1; false foreground -0.1; correct background 0.
        score = target*(2*p-1) - .1*(1-target)*p
        return (-(score*valid).sum(dims)/valid.sum(dims).clamp_min(1)).mean()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = ((bce*valid).sum(dims)/valid.sum(dims).clamp_min(1)).mean()
    intersection = (p*target*valid).sum(dims)
    dice = (2*intersection+1e-6)/((p*valid).sum(dims)+(target*valid).sum(dims)+1e-6)
    base_loss = .5*bce+.5*(1-dice.mean())
    if kind != "dice_bce_contour":
        return base_loss
    # Differentiable morphological gradients compare predicted and true contours.
    # Exclude neighbourhoods touching padding, including the image border.
    interior = 1-F.max_pool2d(F.pad(1-valid, (1, 1, 1, 1), value=1), 3, stride=1)
    def contour(value):
        dilation = F.max_pool2d(value, 3, stride=1, padding=1)
        erosion = -F.max_pool2d(-value, 3, stride=1, padding=1)
        return (dilation-erosion)*interior
    predicted_edge, target_edge = contour(p), contour(target)
    edge_dice = (2*(predicted_edge*target_edge).sum(dims)+1e-6) / (
        predicted_edge.sum(dims)+target_edge.sum(dims)+1e-6)
    usable = target_edge.sum(dims) > 0
    edge_loss = ((1-edge_dice)*usable).sum()/usable.sum().clamp_min(1)
    return base_loss + .2*edge_loss


def epoch(model, loader, device, kind, optimizer=None, calibrate=True):
    model.train(optimizer is not None)
    totals = defaultdict(list)
    threshold_totals = defaultdict(list)
    thresholds = [round(v/100, 2) for v in range(10, 91, 5)] if calibrate else [.5]
    total_loss, count = 0., 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch, (x, y, valid, sources, patients) in enumerate(loader, 1):
            x, y, valid = x.to(device), y.to(device), valid.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_function(logits, y, valid, kind)
            if not torch.isfinite(loss):
                raise ValueError("Loss содержит NaN/Inf")
            if optimizer is not None:
                loss.backward(); optimizer.step()
            total_loss += float(loss.detach())*len(x); count += len(x)
            if optimizer is None:
                probabilities = logits.detach().sigmoid().cpu().numpy()
                targets = y.detach().cpu().numpy() > .5
                regions = valid.detach().cpu().numpy() > .5
                for i, (source, patient) in enumerate(zip(sources, patients)):
                    truth_np = targets[i] & regions[i]
                    for threshold in thresholds:
                        pred_np = (probabilities[i] > threshold) & regions[i]
                        tp_np = int((pred_np & truth_np).sum())
                        threshold_totals[(threshold, source, patient)].append(
                            2*tp_np/max(int(pred_np.sum()+truth_np.sum()), 1))
                pred = (logits > 0) & (valid > .5)
                truth = (y > .5) & (valid > .5)
                for i, (source, patient) in enumerate(zip(sources, patients)):
                    tp = int((pred[i]&truth[i]).sum())
                    a, b = int(pred[i].sum()), int(truth[i].sum())
                    totals[(source, patient)].append([2*tp/max(a+b, 1), tp/max(a, 1), tp/max(b, 1)])
            if batch % 25 == 0 or batch == len(loader):
                print(f"  {'train' if optimizer else 'val'} {batch}/{len(loader)}", flush=True)
    sources = defaultdict(list)
    for (source, patient), values in totals.items():
        sources[source].append(np.mean(values, axis=0))
    metrics = {s: dict(zip(("dice", "precision", "recall"), map(float, np.mean(v, axis=0)))) for s, v in sources.items()}
    threshold_sources = defaultdict(list)
    for (threshold, source, patient), values in threshold_totals.items():
        threshold_sources[(threshold, source)].append(float(np.mean(values)))
    curve = {}
    for threshold in thresholds:
        by_source = {source: float(np.mean(values)) for (t, source), values in threshold_sources.items() if t == threshold}
        if by_source:
            curve[threshold] = {"dice": float(np.mean(list(by_source.values()))), "sources": by_source}
    chosen = max(curve, key=lambda t: (curve[t]["dice"], -abs(t-.5))) if curve else .5
    method = "validation grid 0.10:0.05:0.90; patient/source macro Dice" if calibrate else "fixed threshold 0.50; no calibration"
    calibration = {"threshold": chosen, "method": method,
                   "dice": curve[chosen]["dice"] if curve else None, "curve": curve}
    return total_loss/max(count, 1), metrics, calibration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path.home()/"Echo Ai"/"dataset"/"mixed_lv_400_camus_echonet_v1")
    p.add_argument("--source", choices=("all", "CAMUS", "EchoNet"), default="all", help="Источник для train и validation; исходные splits сохраняются")
    p.add_argument("--no-augment", action="store_true", help="Отключить все случайные преобразования train")
    p.add_argument("--fixed-threshold", action="store_true", help="Порог 0.50 без подбора на validation")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--base-channels", type=int, default=16)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--loss", choices=("reward", "dice_bce", "dice_bce_contour"), default="reward")
    p.add_argument("--augmentation-profile", choices=("standard", "robust"), default="standard")
    p.add_argument("--rotation-degrees", type=float, default=15)
    p.add_argument("--shift-fraction", type=float, default=.20)
    p.add_argument("--scale-min", type=float, default=.65)
    p.add_argument("--scale-max", type=float, default=1.30)
    p.add_argument("--half-turn-prob", type=float, default=0., help="Вероятность поворота на 180°, отдельный эксперимент")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--blur-prob", type=float, default=None, help="Доля кадров с размытием; 0 отключает")
    p.add_argument("--blur-sigma-min", type=float, default=None)
    p.add_argument("--blur-sigma-max", type=float, default=None)
    p.add_argument("--downsample-prob", type=float, default=None, help="Доля кадров со снижением разрешения; 0 отключает")
    args = p.parse_args()
    robust = args.augmentation_profile == "robust"
    for key, default in (("blur_prob", .30 if robust else .20),
                         ("downsample_prob", .30 if robust else .25),
                         ("blur_sigma_min", .4 if robust else .6),
                         ("blur_sigma_max", 1.0 if robust else .6)):
        if getattr(args, key) is None:
            setattr(args, key, default)
    if not 0 <= args.blur_prob <= 1 or not 0 <= args.downsample_prob <= 1:
        p.error("Вероятности ухудшения качества должны быть от 0 до 1")
    if not 0 < args.blur_sigma_min <= args.blur_sigma_max <= 2:
        p.error("Нужно 0 < blur-sigma-min <= blur-sigma-max <= 2")
    if min(args.epochs, args.batch_size, args.threads, args.base_channels) < 1 or not 16 <= args.image_size <= 1024 or args.lr <= 0 or not 0 <= args.rotation_degrees <= 180 or not 0 <= args.half_turn_prob <= 1:
        p.error("Некорректные параметры")
    if not 0 <= args.shift_fraction <= .45 or not .25 <= args.scale_min <= args.scale_max <= 2:
        p.error("Неверные параметры масштаба/смещения")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA недоступна")
    report = json.loads((args.data/"report.json").read_text(encoding="utf-8"))
    if not report.get("complete") or report.get("target") != "LV cavity":
        p.error("Нужен завершённый набор полости ЛЖ")
    manifest = rows(args.data/"manifest.csv")
    if {r["source"] for r in manifest} != {"CAMUS", "EchoNet"}:
        raise ValueError("Этот эксперимент допускает только CAMUS и EchoNet; пересоберите датасет")
    groups = defaultdict(set)
    for r in manifest:
        groups[r["patient_id"]].add(r["split"])
    if any(len(v) != 1 for v in groups.values()) or max(Counter(r["patient_id"] for r in manifest).values()) > 5:
        raise ValueError("Нарушено разделение пациентов или максимум 5 кадров")
    if len({r["image_sha256"] for r in manifest}) != len(manifest):
        raise ValueError("Повторные изображения")
    for split in ("training", "validation", "testing"):
        actual = rows(args.data/f"{split}.csv")
        expected = [r for r in manifest if r["split"] == split]
        if actual != expected:
            raise ValueError("Split CSV отличается от manifest")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    train, val = MixedDataset(args.data, "training", args), MixedDataset(args.data, "validation", args)
    print(f"Train {len(train)} / val {len(val)}; test untouched. CPU threads={args.threads}", flush=True)
    print(f"Source={args.source}; augmentation={not args.no_augment}; threshold={'fixed 0.50' if args.fixed_threshold else 'validation calibration'}", flush=True)
    per_patient = Counter(r["patient_id"] for r in train.rows)
    per_source = {s: len({r["patient_id"] for r in train.rows if r["source"] == s}) for s in {r["source"] for r in train.rows}}
    weights = [1/(per_patient[r["patient_id"]]*per_source[r["source"]]) for r in train.rows]
    sampler = WeightedRandomSampler(weights, len(train), replacement=True, generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = UNet(out_channels=1, base_channels=args.base_channels).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    source_tag = "mixed" if args.source == "all" else args.source.lower()
    run = ROOT/"outputs/training/binary"/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_"+source_tag+"_"+args.loss)
    run.mkdir(parents=True, exist_ok=False)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update(augmentation_version=3, contour_weight=.2 if args.loss == "dice_bce_contour" else 0.,
               out_channels=1, target="LV cavity", initialization="random", preprocessing="per-image minmax; aspect-preserving resize; zero pad",
               manifest_sha256=hashlib.sha256((args.data/"manifest.csv").read_bytes()).hexdigest(),
               metric="source macro of patient mean Dice, threshold 0.5, padding excluded")
    (run/"config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    selection = [r for r in manifest if args.source == "all" or r["source"] == args.source]
    (run/"selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"Results: {run}", flush=True)
    best = -1.
    with (run/"history.jsonl").open("w", encoding="utf-8") as stream:
        for n in range(1, args.epochs+1):
            started = time.perf_counter()
            train_loss, _, _ = epoch(model, train_loader, args.device, args.loss, optimizer)
            val_loss, metrics, calibration = epoch(model, val_loader, args.device, args.loss, calibrate=not args.fixed_threshold)
            score = float(np.mean([v["dice"] for v in metrics.values()]))
            seconds = time.perf_counter()-started
            record = dict(epoch=n, train_loss=train_loss, val_loss=val_loss, val_dice=score, sources=metrics, seconds=seconds, calibration=calibration)
            stream.write(json.dumps(record)+"\n"); stream.flush()
            saved = dict(epoch=n, model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(), config={**cfg, "threshold": calibration["threshold"]}, val_dice=score, source_metrics=metrics, threshold_calibration=calibration)
            for name in (["last.pt", "best.pt"] if score > best else ["last.pt"]):
                temporary = run/(name+".tmp")
                torch.save(saved, temporary); temporary.replace(run/name)
            best = max(best, score)
            print(f"Epoch {n}/{args.epochs}: loss={train_loss:.4f}, val loss={val_loss:.4f}, val Dice={score:.4f}, {seconds:.0f}s", flush=True)
            if args.fixed_threshold:
                print("  Fixed threshold=0.50; no calibration", flush=True)
            else:
                print(f"  Calibrated threshold={calibration['threshold']:.2f}, val Dice={calibration['dice']:.4f}; checkpoint selection still uses Dice at 0.50", flush=True)
            for source, values in metrics.items():
                print(f"  {source}: Dice={values['dice']:.4f}, precision={values['precision']:.4f}, recall={values['recall']:.4f}", flush=True)


if __name__ == "__main__":
    main()
