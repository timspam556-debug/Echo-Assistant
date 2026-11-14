"""Просмотр предсказаний четырёхклассовой U-Net. Запускайте этот файл в IDE."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
CHECKPOINT = None  # None: best.pt из последнего запуска outputs/training/multiclass.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-only", action="store_true", help="Исходная разметка без модели")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--split", choices=["training", "validation"], default="validation")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    from matplotlib.widgets import Button, RadioButtons, Slider
    import numpy as np
    import torch
    from train_cardiacudc import ReviewedDataset, UNet

    torch.set_num_threads(2)
    checkpoint = args.checkpoint
    if args.labels_only:
        checkpoint = None
    if checkpoint is None and not args.labels_only:
        choices = sorted((ROOT / "outputs/training/multiclass").glob("*/best.pt"))
        checkpoint = choices[-1] if choices else None
    model = None
    cfg = {"data": str(Path.home()/"Echo Ai"/"dataset"/"cardiacUDC_reviewed"), "image_size": 256}
    saved = {}
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg = saved["config"]
        if cfg.get("out_channels") != 5:
            parser.error("Нужны веса модели с пятью выходными каналами")
        model = UNet(out_channels=5, base_channels=cfg["base_channels"])
        model.load_state_dict(saved["model_state_dict"])
        model.eval()
    data = args.data or Path(cfg["data"])
    datasets = {split: ReviewedDataset(data, split, cfg["image_size"])
                for split in ("training", "validation")}
    if not 0 <= args.index < len(datasets[args.split]):
        parser.error("Некорректный индекс кадра")
    training_label = "Исходная разметка, без модели" if model is None else (f"диагностический шаг {saved['step']}" if saved.get("diagnostic_only") else f"эпоха {saved['epoch']}")
    print(f"Weights: {checkpoint}; {training_label}", flush=True)
    print("Inference only. No training or weight updates.", flush=True)
    colors = ["black", "#36c96b", "#ffb52e", "#398aff", "#ef60ba"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-.5, 5.5), 5)
    state = {"split": args.split, "index": args.index, "alpha": .55, "result": None}
    fig, axes = plt.subplots(1, 2 if model is None else 4, figsize=(12, 7) if model is None else (16, 7))
    fig.subplots_adjust(left=.02, right=.98, top=.78, bottom=.35, wspace=.07)
    fig.legend(handles=[Patch(color=colors[k], label=f"Класс {k}") for k in range(1, 5)],
               loc="lower center", bbox_to_anchor=(.58,.265), ncol=4)
    metrics = fig.text(.58,.25,"",ha="center",va="top",fontsize=10)
    fig.text(.58,.165,"Разметка датасета: зелёный — класс 1; жёлтый — 2; синий — 3; розовый — 4.",
             ha="center",fontsize=9)

    def render():
        gray, truth, pred = state["result"]
        for ax, title in zip(axes, ["УЗИ (вход модели)", "Правильная маска", "Предсказание", "Ошибки"]):
            ax.clear(); ax.axis("off"); ax.set_title(title)
            ax.imshow(gray,cmap="gray",vmin=0,vmax=1)
        overlays = [(axes[1], truth)] if pred is None else [(axes[1],truth),(axes[2],pred)]
        for ax, mask in overlays:
            ax.imshow(np.ma.masked_where(mask==0,mask),cmap=cmap,norm=norm,
                      alpha=state["alpha"],interpolation="nearest")
        if pred is not None:
            error = np.zeros((*truth.shape,4))
            error[truth!=pred] = (1,.1,.1,.65)
            axes[3].imshow(error,interpolation="nearest")
        fig.canvas.draw_idle()

    def draw():
        ds = datasets[state["split"]]
        image, target = ds[state["index"]]
        prediction = None
        if model is not None:
            with torch.inference_mode():
                logits = model(image[None])
                if not torch.isfinite(logits).all():
                    raise ValueError("Предсказание содержит NaN/Inf")
                prediction = logits.argmax(1)[0].numpy()
        truth = target.numpy()
        state["result"] = image[0].numpy(), truth, prediction
        if prediction is None:
            metrics.set_text("Показана исходная разметка. Предсказание и Dice не вычисляются.")
        else:
            dice=[]
            for k in range(1,5):
                a,b=prediction==k,truth==k
                denominator=int(a.sum()+b.sum())
                value=f"{2*(a & b).sum()/denominator:.3f}" if denominator else "нет в обеих"
                dice.append(f"{k}: {value}")
            coverage=" | ".join(f"{k}: {100*np.mean(prediction==k):.1f}%" for k in range(5))
            metrics.set_text("Dice кадра: " + " | ".join(dice) + "\nПлощадь предсказания (0 = фон): " + coverage)
        row=ds.rows[state["index"]]
        fig.suptitle(f"{row['source_image'].removeprefix('cardiacUDC_dataset/')} — кадр {row['frame_index']}\n"
                     f"{state['split']}: {state['index']+1}/{len(ds)} | {training_label} | {checkpoint.name if checkpoint else 'веса не нужны'}",fontsize=12)
        render()

    def move(delta):
        state["index"]=(state["index"]+delta)%len(datasets[state["split"]])
        draw()
    def change_split(label):
        state["split"],state["index"]=label,0
        draw()
    def alpha(value):
        state["alpha"]=value
        render()
    previous=Button(fig.add_axes([.30,.035,.16,.055]),"Назад")
    random_button=Button(fig.add_axes([.48,.035,.16,.055]),"Случайный")
    following=Button(fig.add_axes([.66,.035,.16,.055]),"Далее")
    previous.on_clicked(lambda event:move(-1))
    following.on_clicked(lambda event:move(1))
    rng=np.random.default_rng()
    def random_frame(event):
        state["index"]=int(rng.integers(len(datasets[state["split"]])))
        draw()
    random_button.on_clicked(random_frame)
    radio=RadioButtons(fig.add_axes([.035,.045,.17,.11]),["training","validation"],
                       active=["training","validation"].index(args.split))
    radio.on_clicked(change_split)
    slider=Slider(fig.add_axes([.43,.12,.36,.025]),"Непрозрачность",0,1,valinit=state["alpha"])
    slider.on_changed(alpha)
    def key(event):
        if event.key in ("left","right"):move(-1 if event.key=="left" else 1)
    fig.canvas.mpl_connect("key_press_event",key)
    draw()
    if args.save:
        args.save.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(args.save,dpi=130)
        print(f"Saved: {args.save.resolve()}")
    if not args.no_show:plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
