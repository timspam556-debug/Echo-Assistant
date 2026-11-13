"""Запустите этот файл в IDE или командой python scripts/review/check_model.py."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# Эти настройки можно менять прямо в IDE.
CHECKPOINT = None  # None: best.pt из последней папки outputs/training/binary.
DATA = None  # None: путь из сохранённых параметров обучения.
SPLIT = "validation"
START_INDEX = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", choices=["training", "validation", "testing"], default=SPLIT)
    parser.add_argument("--index", type=int, default=START_INDEX)
    parser.add_argument("--save", type=Path, help="Сохранить текущий пример в PNG")
    parser.add_argument("--no-show", action="store_true", help="Без открытия окна")
    args = parser.parse_args()

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button
    from matplotlib.patches import Patch
    import numpy as np
    import torch
    from echo_ai.dataset import EchoDataset
    from echo_ai.models import UNet

    # Небольшое число потоков снижает нагрузку при просмотре одного кадра.
    torch.set_num_threads(2)
    checkpoint = args.checkpoint
    if checkpoint is None:
        candidates = sorted((ROOT / "outputs/training/binary").glob("*/best.pt"))
        if not candidates:
            parser.error("Не найден best.pt в outputs/training/binary; укажите --checkpoint")
        checkpoint = candidates[-1]
    if not checkpoint.is_file():
        parser.error(f"Файл весов не найден: {checkpoint}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    model = UNet(base_channels=int(config.get("base_channels", 32)))
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    data = args.data or Path(config["data"])
    if not data.exists():
        parser.error(f"Данные не найдены: {data}. Укажите --data")
    dataset = EchoDataset(data, args.split, int(config["image_size"]))
    if not 0 <= args.index < len(dataset):
        parser.error(f"Индекс должен быть от 0 до {len(dataset) - 1}")
    print(f"Weights: {checkpoint}; epoch: {saved['epoch']}")
    print("Просмотр без обучения. Стрелки влево/вправо или кнопки переключают кадры.")

    fig, axes = plt.subplots(1, 4, figsize=(15, 5))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.78, bottom=0.23, wspace=0.08)
    index = [args.index]

    def draw():
        image, target = dataset[index[0]]
        with torch.inference_mode():
            probability = torch.sigmoid(model(image.unsqueeze(0)))[0, 0].numpy()
        gray, truth = image[0].numpy(), target[0].numpy().astype(bool)
        predicted = probability >= 0.5
        intersection = (predicted & truth).sum()
        dice = (2 * intersection + 1e-7) / (predicted.sum() + truth.sum() + 1e-7)
        overlays = [None, truth, predicted, None]
        titles = ["УЗИ (вход модели)", "Разметка", "Предсказание", "Сравнение"]
        for ax, title, mask in zip(axes, titles, overlays):
            ax.clear()
            ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
            ax.set_title(title)
            ax.axis("off")
            if mask is not None:
                rgba = np.zeros((*mask.shape, 4))
                rgba[mask] = (0.1, 0.85, 0.3, 0.45)
                ax.imshow(rgba)
        comparison = np.zeros((*truth.shape, 4))
        comparison[truth & predicted] = (0.1, 0.85, 0.3, 0.5)
        comparison[predicted & ~truth] = (1.0, 0.2, 0.2, 0.7)
        comparison[truth & ~predicted] = (0.1, 0.55, 1.0, 0.7)
        axes[3].imshow(comparison)
        name = Path(dataset.samples[index[0]][0]).name.removesuffix(".nii.gz")
        fig.suptitle(f"{name}  |  {args.split}  |  {index[0] + 1}/{len(dataset)}\n"
                     f"Dice кадра: {dice:.3f}  |  эпоха весов: {saved['epoch']}  |  порог: 0.5")
        fig.canvas.draw_idle()

    fig.legend(handles=[Patch(color="#19d94d", label="Совпадение"),
                        Patch(color="#ff3333", label="Лишнее выделение"),
                        Patch(color="#198cff", label="Пропущенная область")],
               loc="lower center", bbox_to_anchor=(0.5, 0.10), ncol=3)

    def move(delta):
        index[0] = (index[0] + delta) % len(dataset)
        draw()

    previous = Button(fig.add_axes([0.30, 0.025, 0.17, 0.055]), "Назад")
    following = Button(fig.add_axes([0.53, 0.025, 0.17, 0.055]), "Далее")
    previous.on_clicked(lambda event: move(-1))
    following.on_clicked(lambda event: move(1))
    def on_key(event):
        if event.key in ("right", "left"):
            move(1 if event.key == "right" else -1)
    fig.canvas.mpl_connect("key_press_event", on_key)
    try:
        draw()
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.save, dpi=140)
            print(f"Saved: {args.save.resolve()}")
        if not args.no_show:
            plt.show()
    finally:
        dataset.close()
        plt.close(fig)


if __name__ == "__main__":
    main()
