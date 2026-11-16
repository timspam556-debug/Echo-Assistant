"""Keyboard-first review of prepared NPZ pairs. No training or source modifications."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path.home()/'Echo Ai/dataset/mixed_lv_400_camus_echonet_v1')
    p.add_argument('--source', default='CAMUS', help='CAMUS, EchoNet или all для CardiacUDC')
    p.add_argument('--lv-class', type=int, default=None, help='Обязательно для CardiacUDC после подтверждения анатомии')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--low-dice', type=float, default=.30)
    p.add_argument('--high-dice', type=float, default=.80)
    p.add_argument('--score-first', action='store_true', help='Сначала оценить весь список и показать среднее расхождение первым')
    p.add_argument('--resume', type=Path, help='Папка предыдущего отбора')
    args = p.parse_args()
    if not 0 <= args.low_dice < args.high_dice <= 1:
        p.error('Нужно 0 <= low-dice < high-dice <= 1')
    root = args.data.resolve()
    with (root/'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        selected = [r for r in csv.DictReader(f) if r.get('sample_path') and
                    (args.source == 'all' or r.get('source') == args.source)]
    if not selected:
        p.error('Нет кадров выбранного источника; для CardiacUDC используйте --source all')
    if any(r.get('source') not in ('CAMUS', 'EchoNet') for r in selected) and args.lv_class is None:
        p.error('Для этого набора укажите подтверждённый --lv-class; номер не угадывается')
    lv_class = args.lv_class if args.lv_class is not None else 1
    if not 1 <= lv_class <= 4:
        p.error('Класс должен быть от 1 до 4')
    model = None
    if args.checkpoint:
        from echo_ai.gui.inference import Segmenter
        model = Segmenter(args.checkpoint)
        if model.info['outputs'] != 1:
            p.error('Нужна бинарная модель ЛЖ')
    if args.score_first and model is None:
        p.error('--score-first требует --checkpoint')
    config = dict(data=str(root), source=args.source, lv_class=lv_class, score_first=args.score_first,
                  checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
                  manifest_sha256=hashlib.sha256((root/'manifest.csv').read_bytes()).hexdigest(),
                  threshold=model.threshold if model else None, low=args.low_dice, high=args.high_dice)
    out = args.resume or ROOT/'outputs/selection_review'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if args.resume:
        report = json.loads((out/'review.json').read_text(encoding='utf-8'))
        if report['config'] != config:
            p.error('Параметры/датасет/веса отличаются от сохранённой работы')
    else:
        out.mkdir(parents=True, exist_ok=False)
        report = dict(config=config, records={}, position=0)
    def save():
        temp = out/'review.json.tmp'
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(out/'review.json')
        fields = list(selected[0]) + ['human_decision', 'model_dice', 'model_queue']
        temp = out/'selection.csv.tmp'
        with temp.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in selected:
                item = report['records'].get(row['sample_path'], {})
                writer.writerow({**row, 'human_decision': item.get('decision', 'unreviewed'),
                                 'model_dice': item.get('dice', ''), 'model_queue': item.get('queue', 'unscored')})
        temp.replace(out/'selection.csv')
    def load(row):
        path = (root/row['sample_path']).resolve()
        if not path.is_relative_to(root): raise ValueError('Путь за пределами датасета')
        if row.get('file_sha256') and hashlib.sha256(path.read_bytes()).hexdigest() != row['file_sha256']:
            raise ValueError('Изменён файл '+str(path))
        with np.load(path, allow_pickle=False) as data:
            image, mask = data['image'].copy(), data['mask'].copy()
        if image.ndim != 2 or mask.shape != image.shape or not np.isfinite(image).all():
            raise ValueError('Некорректная пара '+str(path))
        return image, mask == lv_class
    def evaluate(row, image, truth):
        key = row['sample_path']
        entry = report['records'].setdefault(key, {})
        pred = None
        if model:
            cache = out/(hashlib.sha256(key.encode()).hexdigest()+'.npz')
            if cache.exists():
                with np.load(cache, allow_pickle=False) as data: pred = data['prediction'].astype(bool)
            else:
                pred = model.predict(image).astype(bool)
                np.savez_compressed(cache, prediction=pred)
            if pred.shape != truth.shape: raise ValueError('Размер кэша не совпадает')
            denominator = int(pred.sum()+truth.sum())
            dice = 2*int((pred & truth).sum())/denominator if denominator else None
            # Empty reference is not silently accepted as a good negative example.
            queue = 'missing_label' if not truth.any() else ('quarantine' if dice < args.low_dice else 'manual' if dice < args.high_dice else 'agreement')
            entry.update(dice=dice, queue=queue)
        return pred
    if args.score_first:
        for i, row in enumerate(selected):
            image, truth = load(row)
            evaluate(row, image, truth)
            if i % 25 == 0:
                save()
                print(f'Scoring {i+1}/{len(selected)}', flush=True)
        order = {'manual': 0, 'missing_label': 1, 'quarantine': 2, 'agreement': 3}
        selected.sort(key=lambda r: order.get(report['records'][r['sample_path']].get('queue'), 4))
    index = [min(int(report.get('position', 0)), len(selected)-1)]
    visible = [True]
    fig, axes = plt.subplots(1, 3, figsize=(15, 8))
    fig.subplots_adjust(top=.80, bottom=.18, left=.02, right=.98)
    info = fig.text(.5, .12, '', ha='center')
    def draw():
        row = selected[index[0]]
        image, truth = load(row)
        pred = evaluate(row, image, truth)
        gray = (image-image.min())/max(float(image.max()-image.min()), 1e-8)
        for ax, title, mask, color in zip(axes, ['Снимок', 'Разметка датасета', 'Предсказание модели'],
                                        [None, truth, pred], ['white', 'lime', 'orange']):
            ax.clear(); ax.imshow(gray, cmap='gray', vmin=0, vmax=1)
            if mask is not None and visible[0] and mask.any() and not mask.all():
                ax.contour(mask, levels=[.5], colors=[color], linewidths=1)
            ax.set_title(title if mask is not None or title == 'Снимок' else 'Модель не выбрана')
            ax.axis('off')
        item = report['records'][row['sample_path']]
        completed = sum('decision' in v for v in report['records'].values())
        fig.suptitle(f"{index[0]+1}/{len(selected)} | {row['sample_path']}\n"
                     f"{row.get('patient_id', row.get('source_image', ''))} | split={row.get('split', 'не задан')}\n"
                     f"Решение: {item.get('decision', 'не оценён')} | Dice: {item.get('dice', '—')} | очередь: {item.get('queue', '—')}")
        info.set_text(f'1 — оставить   2 — исключить   3 — сомневаюсь   M — контуры | Оценено {completed}/{len(selected)}')
        report['position'] = index[0]
        save()
        fig.canvas.draw_idle()
    def move(delta):
        index[0] = max(0, min(len(selected)-1, index[0]+delta))
        draw()
    def rate(decision):
        item = report['records'][selected[index[0]]['sample_path']]
        item.update(decision=decision, updated_at=datetime.now(timezone.utc).isoformat())
        save()
        if index[0] < len(selected)-1: move(1)
        else:
            draw()
            info.set_text('Последний кадр оценён. Сохранено. Можно закрыть окно или вернуться назад.')
            fig.canvas.draw_idle()
    buttons=[]
    for n, (label, fn) in enumerate([('Назад ←', lambda e: move(-1)), ('Далее →', lambda e: move(1))]):
        button=Button(fig.add_axes([.32+n*.20, .035, .17, .05]), label)
        button.on_clicked(fn); buttons.append(button)
    def key(event):
        if event.key in ('1', '2', '3'): rate({'1':'keep','2':'exclude','3':'unsure'}[event.key])
        elif event.key in ('left','right'): move(-1 if event.key=='left' else 1)
        elif event.key == 'm':
            visible[0]=not visible[0]; draw()
    fig.canvas.mpl_connect('key_press_event', key)
    print(f'Review: {out}\n1=keep, 2=exclude, 3=unsure; automatic next. Sources are untouched.', flush=True)
    draw(); plt.show()


if __name__ == '__main__':
    main()

