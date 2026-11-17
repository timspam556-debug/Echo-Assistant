"""Дообучение U-Net: фон и четыре исходных класса CardiacUDC."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from echo_ai.models import UNet
from echo_ai.losses import ForegroundSegmentationLoss


class ReviewedDataset(Dataset):
    def __init__(self, root, split, size):
        self.root, self.size = root.resolve(), size
        with (root / f"{split}.csv").open(encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f))
        if not self.rows:
            raise ValueError(f"Пустая выборка {split}")
        for r in self.rows:
            if r["quality_decision"] != "good" or r["split"] != split or not r["patient_id"]:
                raise ValueError("Некорректная оценка, выборка или ID пациента")
            path = (self.root / r["sample_path"]).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("Путь за пределами датасета")
            if hashlib.sha256(path.read_bytes()).hexdigest() != r["file_sha256"]:
                raise ValueError(f"Файл изменился после отбора: {path}")
        self.patients = {r["patient_id"] for r in self.rows}
        if len({r["sample_path"] for r in self.rows}) != len(self.rows):
            raise ValueError("Повтор кадров в выборке")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with np.load(self.root / self.rows[index]["sample_path"], allow_pickle=False) as p:
            image, mask = p["image"].astype(np.float32), p["mask"]
        if image.ndim != 2 or image.shape != mask.shape or not np.isfinite(image).all():
            raise ValueError("Некорректные размеры/значения изображения")
        if not np.isin(mask, range(5)).all():
            raise ValueError("Ожидались классы 0..4")
        image = (image-image.min()) / max(float(image.max()-image.min()), 1e-8)
        x = torch.from_numpy(image.copy())[None, None]
        y = torch.from_numpy(mask.astype(np.float32))[None, None]
        h, w = image.shape
        scale = self.size / max(h, w)
        shape = (max(1, round(h*scale)), max(1, round(w*scale)))
        x = F.interpolate(x, size=shape, mode="bilinear", align_corners=False)
        y = F.interpolate(y, size=shape, mode="nearest")
        dh, dw = self.size-shape[0], self.size-shape[1]
        pad = (dw//2, dw-dw//2, dh//2, dh-dh//2)
        return F.pad(x, pad)[0], F.pad(y, pad)[0, 0].long()


def run_epoch(model, loader, device, optimizer=None, criterion=None):
    if criterion is None:
        criterion = ForegroundSegmentationLoss().to(device)
    model.train(optimizer is not None)
    total_loss = count = 0
    intersection = torch.zeros(4, device=device, dtype=torch.float64)
    denominator = torch.zeros_like(intersection)
    with torch.set_grad_enabled(optimizer is not None):
        for step, (images, masks) in enumerate(loader, 1):
            images, masks = images.to(device), masks.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            if not torch.isfinite(loss):
                raise RuntimeError("Loss стал NaN/Inf")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                prediction = logits.argmax(1)
                for k in range(1, 5):
                    pred, truth = prediction == k, masks == k
                    intersection[k-1] += (pred & truth).sum()
                    denominator[k-1] += pred.sum() + truth.sum()
                total_loss += loss.item() * images.size(0)
                count += images.size(0)
            if step % 10 == 0 or step == len(loader):
                print(f"  {'train' if optimizer is not None else 'val'}: {step}/{len(loader)} batches", flush=True)
    dice = (2*intersection / denominator.clamp_min(1)).cpu().tolist()
    return total_loss/count, dice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Новое дообучение из бинарных или 5-классовых весов")
    source.add_argument("--resume", type=Path, help="Продолжение из last.pt с состоянием Adam; epochs — итоговая эпоха")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--background-weight", type=float, default=None)
    parser.add_argument("--perimeter-weight", type=float, default=None)
    parser.add_argument("--connectivity-weight", type=float, default=None)
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    source_path = args.resume or args.checkpoint
    saved = torch.load(source_path, map_location="cpu", weights_only=True)
    old_config = saved.get("config", {})
    defaults = dict(batch_size=4, image_size=256, lr=1e-4, head_lr=1e-3, background_weight=0.1, perimeter_weight=0.0, connectivity_weight=0.0)
    for name, default in defaults.items():
        value = getattr(args, name)
        inherited = old_config.get(name, default) if args.resume else default
        if args.resume and value is not None and value != inherited:
            parser.error(f"--resume сохраняет {name}={inherited}; для новых настроек используйте --checkpoint")
        setattr(args, name, inherited if value is None else value)
    if args.data is None:
        args.data = Path(old_config['data']) if args.resume else Path.home()/"Echo Ai"/"dataset"/"cardiacUDC_reviewed"
    start_epoch = int(saved['epoch']) + 1 if args.resume else 1
    if args.resume and args.epochs < start_epoch and not args.check_data:
        parser.error("--epochs должен быть больше сохранённого номера эпохи")
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.image_size < 16 or min(args.lr,args.head_lr)<=0:
        parser.error("Некорректные параметры")
    if not 0 < args.background_weight <= 1:
        parser.error("background-weight должен быть в (0, 1]")
    torch.set_num_threads(args.threads)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    train = ReviewedDataset(args.data, "training", args.image_size)
    val = ReviewedDataset(args.data, "validation", args.image_size)
    if train.patients & val.patients:
        raise ValueError("Пересечение пациентов между train и validation")
    if {r["file_sha256"] for r in train.rows} & {r["file_sha256"] for r in val.rows}:
        raise ValueError("Дубликаты файлов между выборками")
    print(f"Train: {len(train)} frames / {len(train.patients)} IDs; validation: {len(val)} frames / {len(val.patients)} IDs",flush=True)
    weights = saved["model_state_dict"]
    channels = weights["out.weight"].shape[0]
    if channels not in (1, 5) or (args.resume and channels != 5):
        raise ValueError("Нужны 1 или 5 выходов; resume поддерживает только 5")
    base = int(old_config.get("base_channels", 32))
    model = UNet(out_channels=5, base_channels=base)
    if channels == 5:
        model.load_state_dict(weights, strict=True)
        print(f"Loaded all 5-class weights, source epoch {saved['epoch']}", flush=True)
    else:
        result = model.load_state_dict({k:v for k,v in weights.items() if not k.startswith("out.")}, strict=False)
        if set(result.missing_keys) != {"out.weight", "out.bias"} or result.unexpected_keys:
            raise ValueError("Несовместимая архитектура исходных весов")
        print(f"Transferred binary epoch {saved['epoch']}; new 5-class output layer",flush=True)
    selection = {"training": train.rows, "validation": val.rows}
    if args.resume:
        old_selection = saved.get("selection")
        if old_selection is None:
            old_selection = json.loads(source_path.with_name("selection.json").read_text(encoding="utf-8"))
        if selection != old_selection:
            raise ValueError("Выборки изменились. Для нового набора используйте --checkpoint, не --resume")
        if "optimizer_state_dict" not in saved:
            raise ValueError("Checkpoint не содержит состояние оптимизатора")
    if args.check_data:
        for dataset in (train,val):
            for i in range(len(dataset)):
                x,y=dataset[i]
                assert x.shape==(1,args.image_size,args.image_size) and y.dtype==torch.long
        model.eval()
        with torch.inference_mode():
            x,y=next(iter(DataLoader(val,batch_size=2)))
            output=model(x)
            assert output.shape==(len(x),5,args.image_size,args.image_size)
            assert torch.isfinite(ForegroundSegmentationLoss(args.background_weight, args.perimeter_weight, args.connectivity_weight)(output,y))
        print("Data and transferred model: OK. No training, no weights saved.")
        return
    device = args.device
    if device == "auto": device="cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available(): parser.error("CUDA недоступна")
    model.to(device)
    criterion = ForegroundSegmentationLoss(args.background_weight, args.perimeter_weight, args.connectivity_weight).to(device)
    optimizer=torch.optim.Adam([
        {"params": [p for n,p in model.named_parameters() if not n.startswith("out.")], "lr": args.lr},
        {"params": model.out.parameters(), "lr": args.head_lr}])
    generator = torch.Generator().manual_seed(42)
    if args.resume:
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        if "loader_rng_state" in saved:
            generator.set_state(saved["loader_rng_state"])
        else:
            # Legacy checkpoints did not save RNG. Replay only index generation.
            replay = DataLoader(range(len(train)), batch_size=args.batch_size, shuffle=True,
                                num_workers=0, generator=generator)
            for _ in range(start_epoch - 1):
                for _batch in replay:
                    pass
            print("Legacy checkpoint: restored shuffle by replay; exact global RNG unavailable", flush=True)
        if "torch_rng_state" in saved:
            torch.set_rng_state(saved["torch_rng_state"])
        if device == "cuda" and "cuda_rng_state" in saved:
            torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
        print(f"Resume at epoch {start_epoch}; optimizer restored", flush=True)
    train_loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0,
                            generator=generator)
    val_loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    run=ROOT/"outputs/training/multiclass"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True,exist_ok=False)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(loss="0.5 weighted CE + 0.5 foreground soft Dice", out_channels=5,base_channels=base,device=device,seed=42,
                  label_mapping="Original IDs 0..4; anatomy UNVERIFIED",
                  preprocessing="per-image minmax, aspect-preserving resize, zero pad; original NPZ orientation")
    (run/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    (run/"selection.json").write_text(json.dumps({"training":train.rows,"validation":val.rows},indent=2),encoding="utf-8")
    print(f"Device: {device}; results: {run}",flush=True)
    # New output directory: preserve the starting checkpoint as a baseline best.
    best=float(saved["val_mean_dice"]) if args.resume else -1
    if args.resume:
        torch.save(saved, run/"best.pt")
    with (run/"history.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["epoch","train_loss","val_loss","val_mean_dice","dice_1","dice_2","dice_3","dice_4","seconds"])
        for epoch in range(start_epoch,args.epochs+1):
            started=time.perf_counter()
            train_loss,_=run_epoch(model,train_loader,device,optimizer,criterion)
            val_loss,dice=run_epoch(model,val_loader,device,criterion=criterion)
            mean=float(np.mean(dice)); elapsed=time.perf_counter()-started
            writer.writerow([epoch,train_loss,val_loss,mean,*dice,elapsed]);f.flush()
            checkpoint={"epoch":epoch,"model_state_dict":model.state_dict(),
                        "optimizer_state_dict":optimizer.state_dict(),"config":config,
                        "val_mean_dice":mean,"val_class_dice":dice,
                        "selection":selection,"loader_rng_state":generator.get_state(),
                        "torch_rng_state":torch.get_rng_state()}
            if device == "cuda":
                checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            def save(name):
                temporary=run/(name+".tmp")
                torch.save(checkpoint,temporary)
                temporary.replace(run/name)
            save("last.pt")
            if mean>best:
                best=mean;save("best.pt")
            print(f"Epoch {epoch}/{args.epochs}: train loss={train_loss:.4f}, val loss={val_loss:.4f}, "
                  f"val mean Dice={mean:.4f}, class Dice={[round(v,4) for v in dice]}, {elapsed:.0f}s",flush=True)


if __name__ == "__main__":
    main()
