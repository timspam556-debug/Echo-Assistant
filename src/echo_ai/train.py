"""Обучение U-Net и оценка на отдельной валидационной выборке."""
import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import EchoDataset
from .models import UNet


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = total_dice = count = 0
    criterion = torch.nn.BCEWithLogitsLoss()
    with torch.set_grad_enabled(training):
        for step, (images, masks) in enumerate(loader, 1):
            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            if not torch.isfinite(loss):
                raise RuntimeError("Loss стал NaN или Inf")
            if training:
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                predictions = logits >= 0  # sigmoid(logits) >= 0.5
                dims = (1, 2, 3)
                intersection = (predictions * masks).sum(dims)
                denominator = predictions.sum(dims) + masks.sum(dims)
                dice = (2 * intersection + 1e-7) / (denominator + 1e-7)
                total_loss += loss.item() * images.size(0)
                total_dice += dice.sum().item()
                count += images.size(0)
            if step % 50 == 0:
                print(f"  {'train' if training else 'val'}: {step}/{len(loader)} batches", flush=True)
    return total_loss / count, total_dice / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path.home() / "Echo Ai" / "dataset" / "CAMUS_public")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[2] / "outputs" / "training" / "binary")
    parser.add_argument("--check-data", action="store_true",
                        help="Проверить все train/val пары без обучения")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.lr <= 0:
        parser.error("Некорректные параметры обучения")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = EchoDataset(args.data, "training", args.image_size)
    val = EchoDataset(args.data, "validation", args.image_size)
    print(f"Train: {len(train.patients)} patients / {len(train)} pairs; "
          f"validation: {len(val.patients)} patients / {len(val)} pairs", flush=True)
    if args.check_data:
        try:
            for name, dataset in (("train", train), ("validation", val)):
                for i in range(len(dataset)):
                    image, mask = dataset[i]
                    if (i + 1) % 200 == 0:
                        print(f"{name}: {i + 1}/{len(dataset)} checked", flush=True)
                print(f"{name}: OK, shape={tuple(image.shape)}, mask=0/1", flush=True)
        finally:
            train.close()
            val.close()
        return
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA недоступна; выберите --device cpu")
    print(f"Device: {device}", flush=True)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, generator=generator)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers)
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    run = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update(device=device, target_label=1, base_channels=32,
                  preprocessing="per-image min-max; aspect-preserving resize; zero pad")
    (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run / "patients.json").write_text(json.dumps({"train": train.patients,
        "validation": val.patients}, indent=2), encoding="utf-8")
    best_dice = -1.0
    print(f"Results: {run}", flush=True)
    try:
        with (run / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_dice", "val_loss", "val_dice"])
            for epoch in range(1, args.epochs + 1):
                train_loss, train_dice = run_epoch(model, train_loader, device, optimizer)
                val_loss, val_dice = run_epoch(model, val_loader, device)
                writer.writerow([epoch, train_loss, train_dice, val_loss, val_dice])
                f.flush()
                checkpoint = {"epoch": epoch, "model_state_dict": model.state_dict(),
                              "optimizer_state_dict": optimizer.state_dict(),
                              "val_dice": val_dice, "config": config}
                torch.save(checkpoint, run / "last.pt")
                if val_dice > best_dice:
                    best_dice = val_dice
                    torch.save(checkpoint, run / "best.pt")
                print(f"Epoch {epoch}/{args.epochs}: train loss={train_loss:.4f}, "
                      f"val loss={val_loss:.4f}, val Dice={val_dice:.4f}", flush=True)
    finally:
        train.close()
        val.close()


if __name__ == "__main__":
    main()
