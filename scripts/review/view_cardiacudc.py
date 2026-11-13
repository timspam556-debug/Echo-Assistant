"""Просмотр подготовленных кадров CardiacUDC: запустите файл в IDE."""
import argparse
import csv
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path.home() / "Echo Ai" / "dataset" / "cardiacUDC_prepared"
GROUP = "samples"  # samples, review или all


class QualityStore:
    """Решения относятся к конкретной подготовленной папке и sample_path."""
    fields = ["sample_path", "source_image", "frame_index", "decision", "updated_at"]

    def __init__(self, root):
        self.path = root / "quality_reviews.csv"
        self.records = self.read()

    def read(self):
        if not self.path.exists():
            return {}
        with self.path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != self.fields:
                raise ValueError("Неизвестный формат quality_reviews.csv")
            records = {}
            for row in reader:
                if row["decision"] not in ("good", "bad"):
                    raise ValueError("Неизвестная оценка в quality_reviews.csv")
                records[row["sample_path"]] = row
            return records

    def set(self, row, decision):
        records = self.read()
        key = row["sample_path"]
        if decision is None:
            records.pop(key, None)
        else:
            records[key] = {"sample_path": key, "source_image": row["source_image"],
                            "frame_index": row["frame_index"], "decision": decision,
                            "updated_at": datetime.now(timezone.utc).isoformat()}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                    dir=self.path.parent, prefix=".quality_", suffix=".tmp", delete=False) as f:
                temporary = Path(f.name)
                writer = csv.DictWriter(f, fieldnames=self.fields)
                writer.writeheader()
                writer.writerows(records.values())
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, self.path)
            self.records = records
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--group", choices=["samples", "review", "all"], default=GROUP)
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

    root = args.data.resolve()
    manifest = root / "manifest.csv"
    if not manifest.is_file():
        parser.error(f"Не найден manifest.csv: {root}")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row.get("sample_path")]
    groups = {
        "samples": [r for r in rows if r["status"] == "candidate"],
        "review": [r for r in rows if r["status"] == "review"],
        "all": rows,
    }
    if not groups[args.group]:
        parser.error(f"Нет сохранённых кадров в группе {args.group}")
    if not 0 <= args.index < len(groups[args.group]):
        parser.error("Индекс выходит за пределы выбранной группы")

    quality = QualityStore(root)

    colors = ["#000000", "#36c96b", "#ffb52e", "#398aff", "#ef60ba"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 5.5), cmap.N)
    state = {"group": args.group, "index": args.index, "alpha": 0.45, "image": None, "mask": None}
    fig, axes = plt.subplots(1, 3, figsize=(14, 9))
    fig.subplots_adjust(left=0.03, right=0.98, bottom=0.43, top=0.80, wspace=0.08)
    legend = [Patch(color=colors[k], label=f"Класс {k}") for k in range(1, 5)]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.59, 0.33), ncol=4)
    fig.text(0.59, 0.33, "Названия структур ещё не подтверждены. Это разметка, не предсказание модели.",
             ha="center", va="top", fontsize=9)
    details = fig.text(0.59, 0.28, "", ha="center", va="top", fontsize=9)

    quality_text = fig.text(0.59, 0.225, "", ha="center", fontsize=11)

    def update_quality(message=None):
        selected = groups[state["group"]]
        decision = None
        if selected:
            decision = quality.records.get(selected[state["index"]]["sample_path"], {}).get("decision")
        good = sum(quality.records.get(r["sample_path"], {}).get("decision") == "good" for r in rows)
        bad = sum(quality.records.get(r["sample_path"], {}).get("decision") == "bad" for r in rows)
        label = {"good": "ХОРОШИЙ", "bad": "ПЛОХОЙ", None: "НЕ ОЦЕНЁН"}[decision]
        quality_text.set_text(message or f"Кадр: {label} | Хороших: {good} | Плохих: {bad} | Осталось: {len(rows)-good-bad}")
        quality_text.set_color({"good": "#16803a", "bad": "#c02020", None: "#333333"}[decision])

    def render():
        image, mask = state["image"], state["mask"]
        for ax in axes:
            ax.clear()
            ax.axis("off")
        axes[0].set_title("УЗИ")
        axes[1].set_title("Маска классов")
        axes[2].set_title("Разметка поверх УЗИ")
        if image is not None:
            low, high = float(image.min()), float(image.max())
            if high == low:
                high = low + 1
            for ax in (axes[0], axes[2]):
                ax.imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            axes[1].imshow(mask, cmap=cmap, norm=norm, interpolation="nearest")
            axes[2].imshow(np.ma.masked_where(mask == 0, mask), cmap=cmap, norm=norm,
                           alpha=state["alpha"], interpolation="nearest")
        fig.canvas.draw_idle()

    def load_current():
        selected = groups[state["group"]]
        state["image"] = state["mask"] = None
        update_quality()
        if not selected:
            fig.suptitle(f"Группа {state['group']} пуста")
            details.set_text("")
            render()
            return
        row = selected[state["index"]]
        path = (root / row["sample_path"]).resolve()
        try:
            if not path.is_relative_to(root):
                raise ValueError("Путь выходит за папку датасета")
            with np.load(path, allow_pickle=False) as pair:
                image, mask = pair["image"], pair["mask"]
            if image.ndim != 2 or image.shape != mask.shape:
                raise ValueError("Несовпадение размеров изображения и маски")
            if not np.isfinite(image).all() or not np.isin(mask, range(5)).all():
                raise ValueError("Некорректные значения изображения или маски")
            state["image"], state["mask"] = image, mask
            source = row["source_image"].removeprefix("cardiacUDC_dataset/")
            fig.suptitle(f"{source}\nКадр {row['frame_index']} (с 0) | "
                         f"{state['group']}: {state['index']+1}/{len(selected)} | "
                         f"Заливка: {row.get('fill_action', 'не применялась')}", fontsize=12)
            counts = " | ".join(f"Класс {k}: {np.count_nonzero(mask == k)} px" for k in range(1, 5))
            details.set_text(f"{counts}\nРазмер: {image.shape[1]} × {image.shape[0]} | "
                             f"Яркость: {image.min():g}–{image.max():g} | {image.dtype}")
        except (OSError, ValueError, KeyError) as exc:
            fig.suptitle("Не удалось открыть кадр")
            details.set_text(str(exc))
            if args.no_show:
                raise
        render()

    def move(delta):
        count = len(groups[state["group"]])
        if count:
            state["index"] = (state["index"] + delta) % count
            load_current()

    def change_group(label):
        state["group"], state["index"] = label, 0
        load_current()

    def change_alpha(value):
        state["alpha"] = value
        render()

    def rate(decision):
        selected = groups[state["group"]]
        if not selected or state["mask"] is None:
            return
        try:
            quality.set(selected[state["index"]], decision)
            update_quality()
        except (OSError, ValueError) as exc:
            update_quality(f"Оценка НЕ сохранена: {exc}")
        fig.canvas.draw_idle()

    def next_unrated(event=None):
        selected = groups[state["group"]]
        for step in range(1, len(selected)+1):
            candidate = (state["index"] + step) % len(selected)
            if selected[candidate]["sample_path"] not in quality.records:
                state["index"] = candidate
                load_current()
                return
        update_quality("В этой группе все кадры оценены")
        fig.canvas.draw_idle()

    good_button = Button(fig.add_axes([0.23, 0.16, 0.16, 0.045]), "Хороший [G]", color="#c7efce")
    bad_button = Button(fig.add_axes([0.41, 0.16, 0.16, 0.045]), "Плохой [B]", color="#f5cccc")
    reset_button = Button(fig.add_axes([0.59, 0.16, 0.15, 0.045]), "Сбросить [U]")
    unrated_button = Button(fig.add_axes([0.76, 0.16, 0.21, 0.045]), "Неоценённый [N]")
    good_button.on_clicked(lambda event: rate("good"))
    bad_button.on_clicked(lambda event: rate("bad"))
    reset_button.on_clicked(lambda event: rate(None))
    unrated_button.on_clicked(next_unrated)

    previous = Button(fig.add_axes([0.31, 0.035, 0.16, 0.055]), "Назад")
    following = Button(fig.add_axes([0.66, 0.035, 0.16, 0.055]), "Далее")
    random_button = Button(fig.add_axes([0.485, 0.035, 0.16, 0.055]), "Случайный")
    previous.on_clicked(lambda event: move(-1))
    following.on_clicked(lambda event: move(1))
    rng = np.random.default_rng()
    def random_frame(event):
        count = len(groups[state["group"]])
        if count:
            state["index"] = int(rng.integers(count))
            load_current()
    random_button.on_clicked(random_frame)
    radio = RadioButtons(fig.add_axes([0.035, 0.035, 0.16, 0.16]),
                         ["samples", "review", "all"], active=["samples", "review", "all"].index(args.group))
    radio.on_clicked(change_group)
    slider = Slider(fig.add_axes([0.42, 0.11, 0.37, 0.025]), "Непрозрачность", 0, 1, valinit=state["alpha"])
    slider.on_changed(change_alpha)
    def key(event):
        if event.key in ("g", "b", "u"):
            rate({"g": "good", "b": "bad", "u": None}[event.key])
        elif event.key == "n":
            next_unrated()
        elif event.key in ("left", "right"):
            move(-1 if event.key == "left" else 1)
    fig.canvas.mpl_connect("key_press_event", key)
    load_current()
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=130)
        print(f"Saved: {args.save.resolve()}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
