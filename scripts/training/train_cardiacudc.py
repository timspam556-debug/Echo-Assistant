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
from evaluation import evaluate_native, selection_score, eligible


class ReviewedDataset(Dataset):
    def __init__(self, root, split, size, rotate180_prob=0.0):
        self.root, self.size = root.resolve(), size
        if not 0 <= rotate180_prob <= 1:raise ValueError('rotate180 probability must be in [0,1]')
        if split != 'training' and rotate180_prob:raise ValueError('Augmentation is training only')
        self.rotate180_prob = rotate180_prob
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
        if self.rotate180_prob and torch.rand(()).item() < self.rotate180_prob:
            image = np.rot90(image, 2).copy()
            mask = np.rot90(mask, 2).copy()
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


def run_epoch(model, loader, device, optimizer=None, criterion=None, detailed=False):
    if criterion is None:
        criterion = ForegroundSegmentationLoss().to(device)
    model.train(optimizer is not None)
    total_loss = count = 0
    empty_count = empty_fp_frames = empty_fp_pixels = empty_pixels = 0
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
                empty = (masks == 0).flatten(1).all(1)
                if empty.any():
                    fp = (prediction[empty] != 0).flatten(1)
                    empty_count += int(empty.sum())
                    empty_fp_frames += int(fp.any(1).sum())
                    empty_fp_pixels += int(fp.sum())
                    empty_pixels += fp.numel()
                for k in range(1, 5):
                    pred, truth = prediction == k, masks == k
                    intersection[k-1] += (pred & truth).sum()
                    denominator[k-1] += pred.sum() + truth.sum()
                total_loss += loss.item() * images.size(0)
                count += images.size(0)
            if step % 10 == 0 or step == len(loader):
                print(f"  {'train' if optimizer is not None else 'val'}: {step}/{len(loader)} batches", flush=True)
    dice = torch.where(denominator > 0, 2*intersection / denominator.clamp_min(1), torch.ones_like(denominator)).cpu().tolist()
    if detailed:
        return dict(loss=total_loss/count, dice=dice, mean_dice=float(np.mean(dice)),
                    empty_frames=empty_count, fp_frame_rate=empty_fp_frames/max(empty_count,1),
                    fp_pixel_rate=empty_fp_pixels/max(empty_pixels,1))
    return total_loss/count, dice


def format_epoch_summary(epoch, epochs, loss, metrics, seconds, improved=False, best_epoch=0):
    title='До обучения' if loss is None else f'Эпоха {epoch}/{epochs}'
    parts=[title]
    if loss is not None:parts.append(f'ошибка обучения={loss:.4f}')
    parts.append(f'Dice={metrics["validation"]["mean_dice"]:.4f}')
    if 'background_validation' in metrics:
        bg=metrics['background_validation']
        parts.append(f'лишние пиксели на фоне={bg["fp_pixel_rate"]:.2%}')
    if loss is not None:
        parts.append(f'{seconds:.0f} с')
        parts.append('сохранена лучшая модель' if improved else f'лучшая: эпоха {best_epoch}')
    return ' | '.join(parts)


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
    parser.add_argument("--rotate180-prob", type=float, default=None)
    parser.add_argument("--background-fp-limit", type=float, default=None)
    parser.add_argument("--class-confusion-multiplier", type=float, default=None)
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    source_path = args.resume or args.checkpoint
    saved = torch.load(source_path, map_location="cpu", weights_only=True)
    old_config = saved.get("config", {})
    if old_config.get('architecture') == 'unet_convlstm_v1':
        parser.error('Temporal weights require scripts/training/train_temporal.py')
    defaults = dict(batch_size=4, image_size=256, lr=1e-4, head_lr=1e-3, background_weight=0.1, perimeter_weight=0.0, connectivity_weight=0.0, rotate180_prob=0.0, background_fp_limit=1.0, class_confusion_multiplier=1.0)
    for name, default in defaults.items():
        value = getattr(args, name)
        inherited = old_config.get(name, default) if args.resume else default
        if args.resume and value is not None and value != inherited:
            parser.error(f"--resume сохраняет {name}={inherited}; для новых настроек используйте --checkpoint")
        setattr(args, name, inherited if value is None else value)
    if args.data is None:
        args.data = Path(old_config['data']) if args.resume else Path.home()/"Echo Ai"/"dataset"/"cardiacUDC_reviewed"
    if args.resume and old_config.get('loss_version', 1) < 2 and args.connectivity_weight:
        parser.error('Connectivity loss changed: use --checkpoint for a new experiment, not --resume')
    if args.resume and old_config.get('evaluation_version',0)!=3:
        parser.error('Evaluation changed: use --checkpoint to start a new experiment')
    start_epoch = int(saved['epoch']) + 1 if args.resume else 1
    if args.resume and args.epochs < start_epoch and not args.check_data:
        parser.error("--epochs должен быть больше сохранённого номера эпохи")
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.image_size < 16 or min(args.lr,args.head_lr)<=0:
        parser.error("Некорректные параметры")
    if not 0 < args.background_weight <= 1:
        parser.error("background-weight должен быть в (0, 1]")
    if not 0<=args.rotate180_prob<=1 or not 0<=args.background_fp_limit<=1:
        parser.error('rotate180-prob and background-fp-limit must be in [0,1]')
    if not np.isfinite(args.class_confusion_multiplier) or args.class_confusion_multiplier<1:
        parser.error('class-confusion-multiplier must be finite and >= 1')
    torch.set_num_threads(args.threads)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    train = ReviewedDataset(args.data, "training", args.image_size, args.rotate180_prob)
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
    evaluations = {"validation": val}
    for name in ("video_validation", "background_validation"):
        if (args.data / (name+".csv")).exists():
            ds = ReviewedDataset(args.data, name, args.image_size)
            if train.patients & ds.patients:
                raise ValueError("Training/holdout group leakage: " + name)
            evaluations[name] = ds
    seen = {}
    for name, ds in {"training":train, **evaluations}.items():
        for row in ds.rows:
            with np.load(ds.root / row['sample_path'], allow_pickle=False) as z:
                image = z['image'].astype(np.float64)
                digest = hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()
            if digest in seen and seen[digest] != name:
                raise ValueError("Identical image across splits")
            seen[digest] = name
    selection = {"training": train.rows, **{name: ds.rows for name,ds in evaluations.items()}}
    if args.resume:
        old_selection = saved.get("selection")
        if old_selection is None:
            old_selection = json.loads(source_path.with_name("selection.json").read_text(encoding="utf-8"))
        if selection != old_selection:
            raise ValueError("Выборки изменились. Для нового набора используйте --checkpoint, не --resume")
        if "optimizer_state_dict" not in saved:
            raise ValueError("Checkpoint не содержит состояние оптимизатора")
    if args.check_data:
        for dataset in (train,*evaluations.values()):
            for i in range(len(dataset)):
                x,y=dataset[i]
                assert x.shape==(1,args.image_size,args.image_size) and y.dtype==torch.long
        model.eval()
        with torch.inference_mode():
            x,y=next(iter(DataLoader(val,batch_size=2)))
            output=model(x)
            assert output.shape==(len(x),5,args.image_size,args.image_size)
            assert torch.isfinite(ForegroundSegmentationLoss(args.background_weight, args.perimeter_weight, args.connectivity_weight, args.class_confusion_multiplier)(output,y))
        for name,ds in evaluations.items():
            result=evaluate_native(model,ds,'cpu',ForegroundSegmentationLoss(args.background_weight,args.perimeter_weight,args.connectivity_weight,args.class_confusion_multiplier))
            if name=='background_validation' and result['empty_frames']!=len(ds):raise ValueError('Nonempty background holdout')
            print('Checked native evaluation:',name,len(ds))
        print("Data and transferred model: OK. No training, no weights saved.")
        return
    device = args.device
    if device == "auto": device="cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available(): parser.error("CUDA недоступна")
    model.to(device)
    criterion = ForegroundSegmentationLoss(args.background_weight, args.perimeter_weight, args.connectivity_weight, args.class_confusion_multiplier).to(device)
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
    def evaluate():
        metrics={name:evaluate_native(model,ds,device,criterion) for name,ds in evaluations.items()}
        if 'background_validation' in metrics and metrics['background_validation']['empty_frames'] != len(evaluations['background_validation']):
            raise ValueError('Background holdout contains nonempty masks')
        return metrics
    score=selection_score
    def allowed(metrics,baseline):return eligible(metrics,baseline,args.background_fp_limit)
    initial=evaluate()
    reference=saved.get('selection_reference',initial) if args.resume else initial
    best=score(initial)
    best_epoch=start_epoch-1
    historical=None
    if args.resume:
        best_path=source_path.with_name('best.pt')
        if not best_path.exists():
            raise ValueError('Resume requires sibling best.pt to preserve historical best')
        historical=torch.load(best_path,map_location='cpu',weights_only=True)
        if historical.get('selection') != selection:
            raise ValueError('Historical best selection mismatch; use --checkpoint for a new experiment')
        model.load_state_dict(historical['model_state_dict'])
        historical_metrics=evaluate()
        model.load_state_dict(saved['model_state_dict'])
        if allowed(historical_metrics,reference) and (not allowed(initial,reference) or score(historical_metrics)>=best):
            best=score(historical_metrics);best_epoch=historical['epoch']
        else:
            historical=None
    run=ROOT/"outputs/training/multiclass"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True,exist_ok=False)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(base_channels=base,out_channels=5,selection_rule='source-balanced native Dice - 0.1 background FP pixel rate, per-source baseline guard .01',
                  loss_version=2, evaluation_version=3, label_mapping='0 background, 1 LV, 2 LA, 3 RA, 4 RV')
    (run/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (run/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    def checkpoint(epoch,metrics):
        result=dict(epoch=epoch,model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
                    config=config,selection=selection,metrics=metrics,selection_reference=reference,val_mean_dice=metrics['validation']['mean_dice'],
                    val_class_dice=metrics['validation']['dice'],best_score=best,best_epoch=best_epoch,
                    loader_rng_state=generator.get_state(),torch_rng_state=torch.get_rng_state())
        if device=='cuda':result['cuda_rng_state']=torch.cuda.get_rng_state_all()
        return result
    def save(name,value):
        temp=run/(name+'.tmp');torch.save(value,temp);temp.replace(run/name)
    save('best.pt', historical if historical is not None else checkpoint(start_epoch-1,initial))
    print('Results:',run,flush=True)
    with (run/'history.jsonl').open('w',encoding='utf-8') as history:
        def record(epoch,loss,metrics,seconds,improved=False):
            row=dict(epoch=epoch,train_loss=loss,metrics=metrics,score=score(metrics),seconds=seconds)
            history.write(json.dumps(row)+'\n');history.flush()
            print(format_epoch_summary(epoch,args.epochs,loss,metrics,seconds,improved,best_epoch),flush=True)
        record(start_epoch-1,None,initial,0)
        for epoch in range(start_epoch,args.epochs+1):
            started=time.perf_counter()
            train_loss,_=run_epoch(model,train_loader,device,optimizer,criterion)
            metrics=evaluate();current=score(metrics)
            improved=allowed(metrics,reference) and current>best
            if improved:best=current;best_epoch=epoch
            value=checkpoint(epoch,metrics)
            save('last.pt',value)
            if improved:save('best.pt',value)
            record(epoch,train_loss,metrics,time.perf_counter()-started,improved)


if __name__ == '__main__':
    main()
