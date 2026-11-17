import csv
from cardiac import collect_cardiac, read_npz, display_image
from functools import wraps
import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QPointF, QRectF, Signal, QProcess
from PySide6.QtGui import QAction, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea,
    QDialog, QDialogButtonBox, QLineEdit, QInputDialog, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget, QListWidget)

COLORS = np.array([[0,0,0], [240,70,70], [65,145,255], [190,85,230], [70,215,125]], dtype=np.uint8)
NAMES = ['Ластик / фон', 'Красный — ЛЖ', 'Синий — ЛП', 'Фиолетовый — ПП', 'Зелёный — ПЖ']
EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def array_to_qimage(arr):
    arr = np.ascontiguousarray(arr)
    h, w, _ = arr.shape
    return QImage(arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


def safe_extract(zf, dest):
    root = dest.resolve()
    for info in zf.infolist():
        name = info.filename.replace('\\', '/')
        target = (root / name).resolve()
        if not target.is_relative_to(root):
            raise ValueError('Unsafe ZIP path')
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst)


def collect_pairs(root):
    imgs = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTS
            and next((part.lower() for part in p.relative_to(root).parts[:-1] if part.lower() in ('images', 'masks', 'edited_masks')), None) == 'images']
    imgs.sort(key=lambda p: str(p).lower())
    pairs = []
    for p in imgs:
        parent = next(q for q in reversed(p.parents) if q.name.lower() == 'images' and q.is_relative_to(root))
        relative = p.relative_to(parent)
        mask_dir = parent.parent / 'masks'
        mask = None
        exact = mask_dir / (str(relative) + '.png')
        if exact.is_file():
            mask = exact
        for suffix in ([] if mask is not None else ['.png', '.tif', '.tiff']):
            candidate = (mask_dir / relative).with_suffix(suffix)
            if candidate.is_file():
                mask = candidate
                break
        key = str(p.relative_to(root)).replace('\\', '/')
        pairs.append((key, p, mask))
    return pairs


class Canvas(QWidget):
    changed = Signal()
    def __init__(self):
        super().__init__()
        self.image = None
        self.mask = None
        self.zoom = 1.0
        self.offset = QPointF(30, 30)
        self.brush = 10
        self.cls = 1
        self.opacity = 110
        self.overlay = True
        self.panning = False
        self.drawing = False
        self.last = None
        self.pan_last = None
        self.history = []
        self.redo_stack = []
        self.setMouseTracking(True)
        self.setMinimumSize(450, 420)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_data(self, img, mask):
        self.image = img.convert('RGBA')
        self.mask = mask.copy()
        self.history.clear()
        self.redo_stack.clear()
        self.zoom = min(1.5, max(0.2, min((self.width()-60)/img.width, (self.height()-60)/img.height)))
        self.offset = QPointF(30,30)
        self.update()

    def screen_to_image(self, pos):
        return ((pos.x()-self.offset.x())/self.zoom, (pos.y()-self.offset.y())/self.zoom)

    def render_overlay(self):
        rgb = np.asarray(self.image, dtype=np.uint8).copy()
        if self.overlay:
            m = self.mask
            selection = (m != 0)
            rgb[selection, :3] = ((rgb[selection, :3].astype(np.uint16) * (255-self.opacity)
                                     + COLORS[m[selection]].astype(np.uint16) * self.opacity) // 255).astype(np.uint8)
        return array_to_qimage(rgb)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#171c23'))
        if self.image is None:
            p.setPen(QColor('#c0c8d2'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Откройте images/masks или CardiacUDC с manifest.csv')
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        img = self.render_overlay()
        p.drawImage(QRectF(self.offset.x(), self.offset.y(), img.width()*self.zoom, img.height()*self.zoom), img)
        p.setPen(QPen(QColor('#f5f5f5'), 1))
        p.drawRect(QRectF(self.offset.x(), self.offset.y(), img.width()*self.zoom, img.height()*self.zoom))

    def wheelEvent(self, event):
        if self.image is None:
            return
        anchor = event.position()
        before = self.screen_to_image(anchor)
        self.zoom = max(0.1, min(20, self.zoom * (1.15 if event.angleDelta().y() > 0 else 1/1.15)))
        self.offset = QPointF(anchor.x()-before[0]*self.zoom, anchor.y()-before[1]*self.zoom)
        self.update()

    def mousePressEvent(self, event):
        if self.mask is None:
            return
        if event.button() == Qt.MouseButton.MiddleButton or (event.button() == Qt.MouseButton.LeftButton and QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.panning = True
            self.pan_last = event.position()
        elif event.button() == Qt.MouseButton.LeftButton:
            self.history.append(self.mask.copy())
            if len(self.history) > 20:
                self.history.pop(0)
            self.redo_stack.clear()
            self.drawing = True
            self.last = self.screen_to_image(event.position())
            self.draw_line(self.last, self.last)

    def mouseMoveEvent(self, event):
        if self.panning:
            delta = event.position() - self.pan_last
            self.offset += delta
            self.pan_last = event.position()
            self.update()
        elif self.drawing:
            new = self.screen_to_image(event.position())
            self.draw_line(self.last, new)
            self.last = new

    def mouseReleaseEvent(self, event):
        if self.drawing:
            self.drawing = False
            self.changed.emit()
        self.panning = False

    def draw_line(self, a, b):
        if self.mask is None:
            return
        from PIL import ImageDraw
        h,w = self.mask.shape
        temp = Image.new('L', (w,h), 0)
        dr = ImageDraw.Draw(temp)
        dr.line([tuple(map(round,a)), tuple(map(round,b))], fill=255, width=self.brush)
        r = self.brush / 2
        for x,y in (a,b):
            dr.ellipse((x-r,y-r,x+r,y+r), fill=255)
        self.mask[np.asarray(temp) > 0] = self.cls
        self.update()

    def undo(self):
        if self.mask is not None and self.history:
            self.redo_stack.append(self.mask.copy())
            self.mask = self.history.pop()
            self.changed.emit()
            self.update()

    def redo(self):
        if self.mask is not None and self.redo_stack:
            self.history.append(self.mask.copy())
            self.mask = self.redo_stack.pop()
            self.changed.emit()
            self.update()


def report_errors(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            QMessageBox.critical(self, 'Ошибка операции', str(exc))
            return False
    return wrapped


class DatasetFolderDialog(QDialog):
    """Editable path entry avoids relying on the native Windows folder picker."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Открыть датасет — папка или полный путь')
        self.setMinimumWidth(720)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Вставьте путь к папке с manifest.csv или подпапками images/masks:'))
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText(r'C:\Users\username\Echo Ai\dataset\cardiacUDC_filled')
        layout.addWidget(self.path_edit)
        choices = QHBoxLayout()
        for name in ('cardiacUDC_filled', 'cardiacUDC_prepared'):
            path = Path.home() / 'Echo Ai' / 'dataset' / name
            button = QPushButton(name)
            button.setEnabled(path.is_dir())
            button.clicked.connect(lambda checked=False, p=path: self.path_edit.setText(str(p)))
            choices.addWidget(button)
            if path.is_dir() and not self.path_edit.text():
                self.path_edit.setText(str(path))
        browse = QPushButton('Обзор…')
        browse.clicked.connect(self.browse)
        choices.addWidget(browse)
        layout.addLayout(choices)
        self.error = QLabel('')
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Open).setText('Открыть датасет')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('Отмена')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, 'Выберите папку датасета',
            self.path_edit.text().strip().strip('"'),
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontUseNativeDialog)
        if path:
            self.path_edit.setText(path)

    def accept(self):
        import os
        text = os.path.expandvars(self.path_edit.text().strip().strip('"').strip("'"))
        if not text:
            self.error.setText('Введите путь к папке датасета.')
            return
        path = Path(text).expanduser()
        if path.is_file() and path.name.lower() == 'manifest.csv':
            path = path.parent
        if not path.is_dir():
            self.error.setText('Папка не найдена. Вставьте полный путь или нажмите «Обзор…».')
            return
        self.selected_path = path.resolve()
        super().accept()


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Echo AI · Dataset Editor')
        self.resize(1350, 830)
        self.import_process = None
        self.metadata = {}
        self.root = None
        self.workspace = None
        self.temp = None
        self.pairs = []
        self.statuses = {}
        self.edited = set()
        self.index = -1
        self.dirty = False
        self.canvas = Canvas()
        self.canvas.changed.connect(self.mark_dirty)
        self.setup_ui()

    def open_live_dataset(self):
        from live_dataset import LiveDataset
        self.live_window = LiveDataset()
        self.live_window.show()

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        top = QHBoxLayout()
        for label, fn in [('Живой датасет', self.open_live_dataset), ('Разметка видео', self.open_video_editor), ('Открыть папку', self.open_folder), ('Открыть ZIP', self.open_zip), ('Импорт CardiacUDC', self.import_cardiac), ('Сохранить', self.save_clicked), ('Экспорт принятых', self.export_zip)]:
            btn = QPushButton(label)
            btn.clicked.connect(fn)
            top.addWidget(btn)
        top.addStretch()
        layout.addLayout(top)
        tools = QHBoxLayout()
        self.classes = QComboBox()
        self.classes.addItems(NAMES)
        self.classes.setCurrentIndex(1)
        self.classes.currentIndexChanged.connect(lambda v: setattr(self.canvas, 'cls', v))
        tools.addWidget(QLabel('Цвет / камера:'))
        tools.addWidget(self.classes)
        self.size = QSpinBox()
        self.size.setRange(1,150)
        self.size.setValue(10)
        self.size.valueChanged.connect(lambda v: setattr(self.canvas, 'brush', v))
        tools.addWidget(QLabel('Кисть:'))
        tools.addWidget(self.size)
        erase = QPushButton('Ластик (фон)')
        erase.clicked.connect(lambda: self.classes.setCurrentIndex(0))
        tools.addWidget(erase)
        undo = QPushButton('↶ Отменить')
        undo.clicked.connect(self.canvas.undo)
        tools.addWidget(undo)
        redo = QPushButton('↷ Повторить')
        redo.clicked.connect(self.canvas.redo)
        tools.addWidget(redo)
        self.show_overlay = QCheckBox('Маска')
        self.show_overlay.setChecked(True)
        self.show_overlay.toggled.connect(self.toggle_overlay)
        tools.addWidget(self.show_overlay)
        self.alpha = QSlider(Qt.Orientation.Horizontal)
        self.alpha.setRange(0,255)
        self.alpha.setValue(110)
        self.alpha.setFixedWidth(110)
        self.alpha.valueChanged.connect(self.set_alpha)
        tools.addWidget(QLabel('Прозрачность:'))
        tools.addWidget(self.alpha)
        tools.addStretch()
        layout.addLayout(tools)
        split = QSplitter()
        self.items = QListWidget()
        self.items.setMinimumWidth(230)
        self.items.currentRowChanged.connect(self.goto)
        split.addWidget(self.items)
        split.addWidget(self.canvas)
        split.setStretchFactor(1, 1)
        layout.addWidget(split)
        bottom = QHBoxLayout()
        prev = QPushButton('← Назад')
        prev.clicked.connect(lambda: self.navigate(-1))
        bottom.addWidget(prev)
        nxt = QPushButton('Далее →')
        nxt.clicked.connect(lambda: self.navigate(1))
        bottom.addWidget(nxt)
        for label, status in [('✓ Принять', 'accepted'), ('✕ Отклонить', 'rejected'), ('? Не проверено', 'unreviewed')]:
            b = QPushButton(label)
            b.clicked.connect(lambda _, s=status: self.set_status(s))
            bottom.addWidget(b)
        self.progress = QLabel('Датасет не открыт')
        bottom.addWidget(self.progress)
        bottom.addStretch()
        layout.addLayout(bottom)
        self.statusBar().showMessage('Колесо: масштаб · Средняя кнопка / Shift+ЛКМ: перемещение · ЛКМ: кисть')
        for shortcut, method in [('Ctrl+Z', self.canvas.undo), ('Ctrl+Y', self.canvas.redo), ('Ctrl+S', self.save_clicked)]:
            action = QAction(self)
            action.setShortcut(shortcut)
            action.triggered.connect(method)
            self.addAction(action)

    @report_errors
    def open_video_editor(self):
        from video_editor import VideoEditor
        if not hasattr(self, 'video_window') or self.video_window.cap is None:
            self.video_window = VideoEditor(Canvas)
        self.video_window.show()
        self.video_window.raise_()
        self.video_window.activateWindow()

    def toggle_overlay(self, val):
        self.canvas.overlay = val
        self.canvas.update()

    def set_alpha(self, val):
        self.canvas.opacity = val
        self.canvas.update()

    @report_errors
    def mark_dirty(self):
        self.dirty = True
        self.save_current()

    @report_errors
    def open_folder(self):
        dialog = DatasetFolderDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.load_dataset(dialog.selected_path)

    @report_errors
    def import_cardiac(self):
        if self.import_process is not None:
            QMessageBox.information(self, 'Импорт', 'Импорт уже выполняется.')
            return
        source = QFileDialog.getExistingDirectory(self, 'CardiacUDC: папка с томами .z01 + .change2zip или NIfTI')
        if not source:
            return
        prepared, _ = collect_cardiac(Path(source))
        if prepared is not None:
            self.load_dataset(Path(source))
            return
        parent = QFileDialog.getExistingDirectory(self, 'Где создать новую папку подготовленных NPZ?')
        if not parent:
            return
        from datetime import datetime
        output = Path(parent) / ('cardiacudc_import_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        if output.resolve().is_relative_to(Path(source).resolve()):
            raise ValueError('Результат импорта должен находиться вне исходного набора.')
        limit, ok = QInputDialog.getInt(self, 'Объём импорта',
            'Число последовательностей (0 = все). Сначала рекомендуется 1:', 1, 0, 100000)
        if not ok:
            return
        script = Path(__file__).resolve().parent.parent / 'data' / 'prepare_cardiacudc.py'
        if not script.is_file():
            raise FileNotFoundError(f'Не найден скрипт подготовки: {script}')
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.import_process = process
        self.import_log = ''
        def progress():
            text = bytes(process.readAllStandardOutput()).decode('utf-8', errors='replace')
            self.import_log = (self.import_log + text)[-12000:]
            lines = self.import_log.strip().splitlines()
            self.statusBar().showMessage('Импорт: ' + (lines[-1] if lines else 'подготовка…'))
        def finished(code, status):
            progress()
            self.import_process = None
            process.deleteLater()
            if code != 0 or status != QProcess.ExitStatus.NormalExit:
                QMessageBox.critical(self, 'Импорт не завершён',
                    f'Результаты: {output}\nПроверьте report.json.\n{self.import_log[-3000:]}')
                return
            QMessageBox.information(self, 'Импорт завершён',
                f'NPZ сохранены: {output}\nСохранены только кадры с непустой разметкой. Выберите отдельную папку правок.')
            self.load_dataset(output)
        def failed(error):
            if error == QProcess.ProcessError.FailedToStart:
                self.import_process = None
                QMessageBox.critical(self, 'Ошибка запуска', process.errorString())
                process.deleteLater()
        process.readyReadStandardOutput.connect(progress)
        process.finished.connect(finished)
        process.errorOccurred.connect(failed)
        process.start(sys.executable, ['-u', str(script), '--source', source,
                                     '--output', str(output), '--limit-sequences', str(limit)])
        self.statusBar().showMessage('Импорт CardiacUDC выполняется; окно остаётся доступным…')

    def open_zip(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Открыть ZIP', '', 'ZIP (*.zip)')
        if not path:
            return
        pending = tempfile.TemporaryDirectory(prefix='echo_editor_')
        try:
            with zipfile.ZipFile(path) as zf:
                safe_extract(zf, Path(pending.name))
            if self.load_dataset(Path(pending.name), source_id=str(Path(path).resolve())):
                previous = self.temp
                self.temp = pending
                pending = None
                if previous is not None:
                    previous.cleanup()
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка ZIP', str(e))
        finally:
            if pending is not None:
                pending.cleanup()

    @report_errors
    def load_dataset(self, root, source_id=None):
        self.save_current()
        pairs, metadata = collect_cardiac(root)
        if pairs is None:
            pairs = collect_pairs(root)
        if not pairs:
            QMessageBox.warning(self, 'Нет изображений', 'Ожидаются images/ или manifest.csv с существующими NPZ-кадрами.')
            return
        workspace = QFileDialog.getExistingDirectory(self, 'Выберите постоянную папку для исправленных масок и статусов')
        if not workspace:
            return
        candidate = Path(workspace).resolve()
        root = root.resolve()
        if candidate == root or candidate.is_relative_to(root) or root.is_relative_to(candidate):
            QMessageBox.warning(self, 'Папка результатов', 'Выберите отдельную папку вне исходного датасета.')
            return False
        state_path = candidate / 'review.json'
        identity = source_id or str(root)
        try:
            state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
            if state and state.get('source') != identity:
                raise ValueError('Папка результатов принадлежит другому датасету или старой версии. Выберите новую пустую папку.')
            statuses = state.get('statuses', {})
            if not isinstance(statuses, dict) or any(v not in ('accepted', 'rejected', 'unreviewed') for v in statuses.values()):
                raise ValueError('Некорректные статусы в review.json')
            edited = set(state.get('edited', []))
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка состояния', str(e))
            return False
        self.root = root
        self.source_id = identity
        self.workspace = candidate
        self.pairs = pairs
        self.metadata = metadata
        self.statuses = statuses
        self.edited = edited
        self.canvas.image = None
        self.canvas.mask = None
        self.canvas.update()
        self.index = -1
        self.items.blockSignals(True)
        self.items.clear()
        for key, _, _ in pairs:
            self.items.addItem(key)
        self.items.blockSignals(False)
        self.items.setCurrentRow(0)
        self.update_progress()
        return True

    def edited_path(self, key):
        return self.workspace / 'edited_masks' / Path(key + '.png')

    def save_state(self):
        if self.workspace is None:
            return
        self.workspace.mkdir(parents=True, exist_ok=True)
        p = self.workspace / 'review.json'
        pending = p.with_suffix('.json.tmp')
        pending.write_text(json.dumps({'source':self.source_id, 'statuses':self.statuses, 'edited':sorted(self.edited)}, ensure_ascii=False, indent=2), encoding='utf-8')
        pending.replace(p)

    @report_errors
    def save_clicked(self):
        self.save_current()

    def save_current(self):
        if not self.dirty or self.index < 0 or self.workspace is None:
            return
        key = self.pairs[self.index][0]
        p = self.edited_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        pending = p.with_suffix('.png.tmp')
        Image.fromarray(self.canvas.mask).save(pending, format='PNG')
        pending.replace(p)
        self.edited.add(key)
        self.save_state()
        self.dirty = False
        self.update_progress()

    @report_errors
    def goto(self, row):
        if row < 0 or row >= len(self.pairs) or row == self.index:
            return
        self.save_current()
        key, path, mask_path = self.pairs[row]
        try:
            if path.suffix.lower() == '.npz':
                arrays = read_npz(path)
                img = display_image(arrays['image'])
                mask = arrays['mask'].astype(np.uint8)
            else:
                with Image.open(path) as src:
                    img = src.convert('RGBA')
                mask = np.zeros((img.height, img.width), dtype=np.uint8)
            override = self.edited_path(key)
            mp = override if override.is_file() else mask_path
            if mp is not None and mp.suffix.lower() != '.npz':
                with Image.open(mp) as source:
                    mask = np.asarray(source).copy()
            if mask.shape != (img.height, img.width) or not np.isin(mask, range(5)).all():
                raise ValueError('Размер маски должен совпадать с изображением; допустимы только ID 0–4')
            mask = mask.astype(np.uint8)
            self.canvas.set_data(img, mask)
            self.index = row
            self.dirty = False
            self.update_progress()
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка изображения или маски', f'{key}\n{e}')
            self.items.blockSignals(True)
            self.items.setCurrentRow(self.index)
            self.items.blockSignals(False)

    def navigate(self, delta):
        if self.pairs:
            self.items.setCurrentRow(max(0, min(len(self.pairs)-1, self.index+delta)))

    @report_errors
    def set_status(self, status):
        if self.index < 0:
            return
        self.save_current()
        key = self.pairs[self.index][0]
        self.statuses[key] = status
        self.save_state()
        self.update_progress()
        self.navigate(1)

    def update_progress(self):
        for i, (key, _, _) in enumerate(self.pairs):
            s = self.statuses.get(key, 'unreviewed')
            prefix = {'accepted':'✓ ', 'rejected':'✕ ', 'unreviewed':'· '}[s]
            self.items.item(i).setText(prefix+key)
        accepted = sum(self.statuses.get(k)=='accepted' for k,_,_ in self.pairs)
        rejected = sum(self.statuses.get(k)=='rejected' for k,_,_ in self.pairs)
        self.progress.setText(f'{self.index+1}/{len(self.pairs)} · Принято {accepted} · Отклонено {rejected}')

    @report_errors
    def export_zip(self):
        if not self.pairs:
            return
        self.save_current()
        target, _ = QFileDialog.getSaveFileName(self, 'Экспорт датасета', 'echo_accepted.zip', 'ZIP (*.zip)')
        if not target:
            return
        target = Path(target).resolve()
        if (target == self.root or target.is_relative_to(self.root)
                or target == self.workspace or target.is_relative_to(self.workspace)):
            QMessageBox.warning(self, 'Путь экспорта', 'Сохраните ZIP вне исходного датасета и папки результатов.')
            return
        count = 0
        manifest = io.StringIO()
        writer = csv.writer(manifest)
        writer.writerow(['image','mask','status','edited','sample_path','source_image','source_label','frame_index'])
        pending = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.zip', delete=False) as tmp:
                pending = Path(tmp.name)
            with zipfile.ZipFile(pending, 'w', zipfile.ZIP_DEFLATED) as zf:
                for key, img, original in self.pairs:
                    if self.statuses.get(key) != 'accepted':
                        continue
                    override = self.edited_path(key)
                    mask_path = override if override.is_file() else original
                    is_npz = img.suffix.lower() == '.npz'
                    arrays = read_npz(img) if is_npz else None
                    image_name = 'images/' + key + ('.png' if is_npz else '')
                    mask_name = 'masks/' + key + ('.png' if is_npz else '') + '.png'
                    if is_npz:
                        shape = arrays['image'].shape
                        mask = arrays['mask']
                    else:
                        with Image.open(img) as source_image:
                            shape = (source_image.height, source_image.width)
                        mask = np.zeros(shape, dtype=np.uint8)
                    if mask_path is not None and mask_path.suffix.lower() != '.npz':
                        with Image.open(mask_path) as src:
                            mask = np.asarray(src).copy()
                    if mask.shape != shape or not np.isin(mask, range(5)).all():
                        raise ValueError(f'Некорректная маска: {key}')
                    sample_name = ''
                    if is_npz:
                        sample_name = 'samples/' + key
                        arrays.setdefault('original_mask', arrays['mask'].copy())
                        arrays['mask'] = mask.astype(np.uint8)
                        raw = io.BytesIO()
                        np.savez_compressed(raw, **arrays)
                        zf.writestr(sample_name, raw.getvalue())
                        preview = io.BytesIO()
                        display_image(arrays['image']).convert('L').save(preview, 'PNG')
                        zf.writestr(image_name, preview.getvalue())
                    else:
                        zf.write(img, image_name)
                    out = io.BytesIO()
                    Image.fromarray(mask.astype(np.uint8)).save(out, 'PNG')
                    zf.writestr(mask_name, out.getvalue())
                    meta = self.metadata.get(key, {})
                    writer.writerow([image_name, mask_name, 'accepted', override.is_file(), sample_name, meta.get('source_image', ''), meta.get('source_label', ''), meta.get('frame_index', '')])
                    count += 1
                zf.writestr('source_metadata.json', json.dumps(self.metadata, ensure_ascii=False).encode('utf-8'))
                zf.writestr('manifest.csv', manifest.getvalue().encode('utf-8-sig'))
            pending.replace(target)
            QMessageBox.information(self, 'Экспорт завершён', f'Экспортировано {count} пар.\n{target}')
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка экспорта', str(e))
        finally:
            if pending is not None and pending.exists():
                pending.unlink()

    def closeEvent(self, event):
        if self.import_process is not None:
            QMessageBox.information(self, 'Импорт', 'Дождитесь завершения импорта перед закрытием редактора.')
            event.ignore()
            return
        try:
            self.save_current()
        except Exception as exc:
            QMessageBox.critical(self, 'Ошибка сохранения', str(exc))
            event.ignore()
            return
        if self.temp is not None:
            self.temp.cleanup()
        super().closeEvent(event)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = Main()
    window.show()
    sys.exit(app.exec())
