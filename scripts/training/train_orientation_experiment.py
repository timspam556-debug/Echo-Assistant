"""Controlled image-only orientation experiment. Training starts only without --check-data."""
import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from train_cardiacudc import ROOT, ReviewedDataset, UNet, ForegroundSegmentationLoss
from evaluation import native_labels
from echo_ai.orientation import OrientationNet, canonical_logits, chamber_centres_loss


def mean_dice(intersection, denominator):
    return np.where(denominator > 0, 2 * intersection / np.maximum(denominator, 1), 1).tolist()


def evaluate(segmenter, orienter, dataset, background=None):
    segmenter.eval()
    if orienter is not None:
        orienter.eval()
    intersections = np.zeros((2, 4), dtype=np.float64)
    denominators = np.zeros_like(intersections)
    correct = 0
    with torch.inference_mode():
        for i, row in enumerate(dataset.rows):
            x, _ = dataset[i]
            with np.load(dataset.root / row['sample_path'], allow_pickle=False) as data:
                truth = data['mask']
            h, w = truth.shape
            ratio = dataset.size / max(h, w)
            nh, nw = max(1, round(h * ratio)), max(1, round(w * ratio))
            for rotation in (0, 1):
                image = x[None] if rotation == 0 else x[None].flip((-2, -1))
                logits, decisions = canonical_logits(segmenter, image, orienter)
                if not torch.isfinite(logits).all():
                    raise ValueError('Nonfinite segmentation')
                correct += int(decisions[0] == (int(row.get('reference_rotation',0)) ^ rotation))
                # Undo only the known stress-test transform, after inference.
                if rotation:
                    logits = logits.flip((-2, -1))
                pred = native_labels(logits, (h, w), (nh, nw),
                                     ((dataset.size - nh) // 2, (dataset.size - nw) // 2))[0].numpy()
                for k in range(1, 5):
                    p, t = pred == k, truth == k
                    intersections[rotation, k-1] += (p & t).sum()
                    denominators[rotation, k-1] += p.sum() + t.sum()
        fp_pixels = pixels = 0
        if background is not None:
            for i, row in enumerate(background.rows):
                x, _ = background[i]
                with np.load(background.root / row['sample_path']) as data:
                    truth = data['mask']
                if truth.any():
                    raise ValueError('Nonempty background holdout')
                h, w = truth.shape
                ratio = background.size / max(h, w)
                nh, nw = max(1, round(h * ratio)), max(1, round(w * ratio))
                logits, _ = canonical_logits(segmenter, x[None], orienter)
                if not torch.isfinite(logits).all():
                    raise ValueError('Nonfinite background segmentation')
                pred = native_labels(logits, (h, w), (nh, nw),
                                     ((background.size - nh) // 2, (background.size - nw) // 2))[0]
                fp_pixels += int((pred != 0).sum())
                pixels += h*w
    dice = [mean_dice(intersections[i], denominators[i]) for i in range(2)]
    metrics = dict(dice_original=float(np.mean(dice[0])), dice_rotated180=float(np.mean(dice[1])),
                   mean_dice=float(np.mean(dice)), class_dice=dice,
                   orientation_accuracy=correct / (2 * len(dataset)),
                   checked_frames=len(dataset), background_frames=len(background) if background else 0)
    if background is not None:
        metrics['background_fp_pixel_rate'] = fp_pixels / max(pixels, 1)
    return metrics


def score(metrics):
    # Soft background cost only, no hard 3% threshold.
    return metrics['mean_dice'] - .1 * metrics.get('background_fp_pixel_rate', 0)


def summary(epoch, total, metrics, seconds=0, loss=None, improved=False):
    title = 'До обучения' if loss is None else f'Эпоха {epoch}/{total}'
    text = (f'{title} | Dice обычный={metrics["dice_original"]:.4f}'
            f' | поворот 180={metrics["dice_rotated180"]:.4f}'
            f' | ориентация={metrics["orientation_accuracy"]:.1%}')
    if 'background_fp_pixel_rate' in metrics:
        text += f' | фон={metrics["background_fp_pixel_rate"]:.2%}'
    if loss is not None:
        text += f' | ошибка={loss:.4f} | {seconds:.0f} с'
    if improved:
        text += ' | сохранена лучшая модель'
    return text


def load_data(data, size):
    datasets = {name: ReviewedDataset(data, name, size) for name in ('training', 'validation')}
    if (data / 'diagnostic.csv').exists():
        datasets['diagnostic'] = ReviewedDataset(data, 'diagnostic', size)
    if (data / 'background_validation.csv').exists():
        datasets['background_validation'] = ReviewedDataset(data, 'background_validation', size)
    seen, groups = {}, {}
    for name, ds in datasets.items():
        for i, row in enumerate(ds.rows):
            x, y = ds[i]
            if name != 'background_validation':
                if row.get('canonical_reference') not in ('original_CardiacUDC_A4C','training_anchor_direction_v1'):
                    raise ValueError('Unknown canonical reference; prepare the controlled dataset first')
                if int(row.get('reference_rotation',0)) not in (0,1):raise ValueError('Unknown orientation target')
                if not 0<float(row.get('annotation_weight',1))<=1:raise ValueError('Invalid sample weight')
                if not y.any():
                    raise ValueError('Empty mask in foreground experiment')
            with np.load(ds.root / row['sample_path']) as z:
                image = z['image'].astype(np.float64)
                import hashlib
                digest = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError('Duplicate sample in experiment')
            seen[digest] = name
            role='training' if name=='training' else 'holdout'
            if groups.setdefault(row['patient_id'], role) != role:
                raise ValueError('Patient/source leakage')
            if not torch.isfinite(x).all():
                raise ValueError('Invalid input')
    return datasets


class OrientationTrainingData(Dataset):
    def __init__(self, base):self.base=base
    def __len__(self):return len(self.base)
    def __getitem__(self,index):
        x,y=self.base[index]
        row=self.base.rows[index]
        return x,y,int(row.get('reference_rotation',0)),float(row.get('annotation_weight',1))


def orientation_training_loss(orienter,x,reference,weights):
    pair=torch.cat((x,x.flip((-2,-1))),0)
    labels=torch.cat((reference,1-reference),0)
    w=torch.cat((weights,weights)).to(x.dtype)
    errors=F.cross_entropy(orienter(pair),labels,reduction='none')
    return (errors*w).sum()/w.sum().clamp_min(1e-7)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--checkpoint-sha256')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--threads', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--orientation-lr', type=float, default=1e-3)
    p.add_argument('--train-segmentation', action='store_true')
    p.add_argument('--centres-weight', type=float, default=0)
    p.add_argument('--class-confusion-multiplier', type=float, default=1.0)
    p.add_argument('--freeze-orientation', action='store_true')
    p.add_argument('--check-data', action='store_true')
    args = p.parse_args()
    if min(args.epochs, args.threads, args.batch_size) < 1 or min(args.lr, args.orientation_lr) <= 0:
        p.error('Invalid positive options')
    if not np.isfinite([args.lr, args.orientation_lr, args.centres_weight]).all() or args.centres_weight < 0:
        p.error('Invalid weights')
    if args.centres_weight and not args.train_segmentation:
        p.error('--centres-weight requires --train-segmentation')
    if not np.isfinite(args.class_confusion_multiplier) or args.class_confusion_multiplier<1:
        p.error('class-confusion-multiplier must be finite and >= 1')
    if args.class_confusion_multiplier != 1 and not args.train_segmentation:
        p.error('Class confusion penalty requires --train-segmentation')
    if args.freeze_orientation and not args.train_segmentation:
        p.error('Nothing to train: frozen orientation requires --train-segmentation')
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    import hashlib
    import io
    checkpoint_bytes = args.checkpoint.read_bytes()
    digest = hashlib.sha256(checkpoint_bytes).hexdigest()
    if args.checkpoint_sha256 and digest != args.checkpoint_sha256:
        p.error('Starting checkpoint hash mismatch')
    saved = torch.load(io.BytesIO(checkpoint_bytes), map_location='cpu', weights_only=True)
    if saved.get('config',{}).get('architecture') == 'unet_convlstm_v1':
        p.error('Temporal weights require train_temporal.py')
    weights = saved['model_state_dict']
    if weights['out.weight'].shape[0] != 5:
        p.error('Need the five-class source model')
    size = int(saved['config'].get('image_size', 256))
    base = int(weights['inc.layers.0.weight'].shape[0])
    segmenter = UNet(out_channels=5, base_channels=base)
    segmenter.load_state_dict(weights, strict=True)
    orienter = OrientationNet()
    if 'orientation_state_dict' in saved:
        orienter.load_state_dict(saved['orientation_state_dict'], strict=True)
    elif args.freeze_orientation:
        p.error('Frozen orientation requires a trained orientation checkpoint')
    orienter.requires_grad_(not args.freeze_orientation)
    datasets = load_data(args.data, size)
    validation = datasets['validation']
    background = datasets.get('background_validation')
    print(f'Кадры: обучение {len(datasets["training"])}, проверка {len(validation)}. Исходная эпоха: {saved["epoch"]}.', flush=True)
    plain = evaluate(segmenter, None, validation, background)
    print('Контроль без нормализации:', summary(0, args.epochs, plain), flush=True)
    diagnostics=datasets.get('diagnostic')
    initial = evaluate(segmenter, orienter, validation, background)
    print(summary(0, args.epochs, initial), flush=True)
    if args.check_data:
        if diagnostics is not None:
            draft_metrics=evaluate(segmenter,orienter,diagnostics)
            print('Диагностические кадры проверены:',len(diagnostics),'(не участвуют в выборе best.pt)',flush=True)
        print('Проверка завершена: обучение не запускалось, веса не сохранялись.', flush=True)
        return
    # The default experiment trains orientation only; segmentation weights stay frozen.
    segmenter.requires_grad_(args.train_segmentation)
    params = [] if args.freeze_orientation else [dict(params=orienter.parameters(), lr=args.orientation_lr)]
    if args.train_segmentation:
        params.append(dict(params=segmenter.parameters(), lr=args.lr))
    optimizer = torch.optim.Adam(params)
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(OrientationTrainingData(datasets['training']), batch_size=args.batch_size, shuffle=True,
                        num_workers=0, generator=generator)
    criterion = ForegroundSegmentationLoss(.1, class_confusion_multiplier=args.class_confusion_multiplier)
    run = ROOT / 'outputs/training/experiments' / ('orientation_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(image_size=size, base_channels=base, out_channels=5,
                  orientation_normalization='image180_v1', experiment='orientation_v1',
                  canonical_reference='training_anchor_direction_v1', source_checkpoint_sha256=digest, device='cpu')
    selection = {k: ds.rows for k, ds in datasets.items()}
    (run/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (run/'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    best, best_dice = score(initial), initial['mean_dice']
    def save(name, epoch, metrics):
        value = dict(epoch=epoch, model_state_dict=segmenter.state_dict(),
                     orientation_state_dict=orienter.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                     config=config, metrics=metrics, selection=selection, source_epoch=saved['epoch'],
                     val_mean_dice=metrics['mean_dice'], best_score=best,
                     loader_rng_state=generator.get_state(), torch_rng_state=torch.get_rng_state())
        tmp=run/(name+'.tmp')
        torch.save(value,tmp)
        tmp.replace(run/name)
    save('best.pt',0,initial)
    save('best_dice.pt',0,initial)
    print('Результаты:', run, flush=True)
    with (run/'history.jsonl').open('w', encoding='utf-8') as history:
        history.write(json.dumps(dict(epoch=0, metrics=initial, control=plain))+'\n')
        history.flush()
        for epoch in range(1,args.epochs+1):
            start=time.perf_counter()
            orienter.train(not args.freeze_orientation)
            segmenter.train(args.train_segmentation)
            total=count=0
            for x,y,reference,annotation_weight in loader:
                optimizer.zero_grad(set_to_none=True)
                # Targets are supervised annotations, never inferred from validation masks.
                loss=orientation_training_loss(orienter,x,reference,annotation_weight)
                if args.train_segmentation:
                    # Training-only canonicalization using training annotations.
                    rotate=reference[:,None,None,None].bool()
                    canonical_x=torch.where(rotate,x.flip((-2,-1)),x)
                    canonical_y=torch.where(reference[:,None,None].bool(),y.flip((-2,-1)),y)
                    logits=segmenter(canonical_x)
                    errors=[]
                    for j in range(len(x)):
                        error=criterion(logits[j:j+1],canonical_y[j:j+1])
                        if args.centres_weight:
                            error=error+args.centres_weight*chamber_centres_loss(logits[j:j+1],canonical_y[j:j+1])
                        errors.append(error)
                    w=annotation_weight.to(x.dtype)
                    loss=loss+(torch.stack(errors)*w).sum()/w.sum().clamp_min(1e-7)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                optimizer.step()
                total+=loss.item()*len(x)
                count+=len(x)
            metrics=evaluate(segmenter,orienter,validation,background)
            draft_metrics=evaluate(segmenter,orienter,diagnostics) if diagnostics is not None and (epoch%5==0 or epoch==args.epochs) else None
            improved=score(metrics)>best
            improved_dice=metrics['mean_dice']>best_dice
            if improved:best=score(metrics)
            if improved_dice:best_dice=metrics['mean_dice']
            save('last.pt',epoch,metrics)
            if improved:save('best.pt',epoch,metrics)
            if improved_dice:save('best_dice.pt',epoch,metrics)
            if epoch%5==0:save(f'epoch_{epoch:03d}.pt',epoch,metrics)
            seconds=time.perf_counter()-start
            history.write(json.dumps(dict(epoch=epoch,loss=total/count,metrics=metrics,diagnostic_drafts=draft_metrics,seconds=seconds))+'\n')
            history.flush()
            print(summary(epoch,args.epochs,metrics,seconds,total/count,improved),flush=True)


if __name__ == '__main__':
    main()
