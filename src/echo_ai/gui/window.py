"""Echo AI desktop workbench. No training, no automatic clinical conclusions."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import cv2
from PySide6.QtCore import Qt, QTimer, QThread, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QFileDialog, QLabel, QComboBox, QSlider, QSpinBox,
    QDoubleSpinBox, QFormLayout, QGroupBox, QMessageBox, QInputDialog,
    QPlainTextEdit, QCheckBox, QStackedWidget, QTabBar, QLayout,
    QDialog, QDialogButtonBox, QListWidget, QListWidgetItem)
from .media import Media, distance
from .canvas import Canvas
from .echonet import load_tracings
from .workbench_ui import ToolPanel,add_tool_dock,adapt_dock,compact_form,style_window,model_title
from .measurement_panel import MeasurementPanel
from .ui_paths import data_start,data_root,remember_source,choose_data_root


class PredictionJob(QThread):
    result = Signal(object, object)
    failed = Signal(str)
    def __init__(self, path, segmenter, image, parent, media=None, index=None):
        super().__init__(parent)
        self.path, self.segmenter, self.image = path, segmenter, image.copy()
        self.media, self.index = media, index

    def run(self):
        try:
            from .inference import Segmenter
            stat=Path(self.path).stat()
            if (self.segmenter is None or self.segmenter.path != str(Path(self.path).resolve())
                    or getattr(self.segmenter,'signature',None)!=(stat.st_size,stat.st_mtime_ns)):
                self.segmenter = Segmenter(self.path)
            if self.segmenter.temporal:
                if self.media is not None and self.media.is_sequence and self.media.count>1:
                    reader = Media(self.media.path, getattr(self.media, "axis", 2))
                    try:
                        frames=reader.context(self.index,self.segmenter.sequence_length,self.segmenter.frame_stride)
                    finally:
                        reader.close()
                    result=self.segmenter.predict_sequence(frames,return_probabilities=True)
                    from echo_ai.temporal_context import causal_indices
                    indices=causal_indices(self.index,self.segmenter.sequence_length,self.segmenter.frame_stride)
                    result.update(context_indices=indices,input_mode='causal_sequence',history_available=len(set(indices))>1)
                else:
                    result=self.segmenter.predict(self.image,return_probabilities=True)
                    result['context_indices']=[self.index or 0]*self.segmenter.sequence_length
            else:result=self.segmenter.predict(self.image,return_probabilities=True)
            self.result.emit(result, self.segmenter)
        except Exception as exc:
            self.failed.emit(str(exc))


class WorkspaceStack(QStackedWidget):
    """Inactive workspaces must not increase the active page's minimum width."""
    def minimumSizeHint(self):
        page=self.currentWidget()
        return page.minimumSizeHint().expandedTo(page.minimumSize()) if page else super().minimumSizeHint()

    def sizeHint(self):
        return self.currentWidget().sizeHint() if self.currentWidget() else super().sizeHint()


class Window(QMainWindow):
    def __init__(self, root):
        super().__init__()
        self.root = Path(root)
        self.media = self.segmenter = self.job = None
        self.batch_dialog = None
        self.index, self.states = 0, {}
        self.probabilities = {}
        self.probability_revisions = {}
        self.uncertainty_maps = {}
        self.dirty, self.busy = False, False
        self.spacing = None
        self.calibration = "unknown"
        self.events = []
        self.references = {}
        self.reference_source = None
        self.setWindowTitle("Echo AI · рабочая панель")
        self.resize(1280, 820)
        self.setMinimumSize(720,520)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.canvas = Canvas()
        self.canvas.setMinimumSize(320,220)
        self.canvas.changed.connect(self.edited)
        self.build()
        self.setup_workspaces()
        self.scan_models()
        style_window(self)
        self.shortcuts = []
        for key, callback in (("Left", lambda: self.move(-1)), ("Right", lambda: self.move(1)),
                              ("Space", self.play), ("Ctrl+Z", self.canvas.undo),
                              ("Ctrl+Y", self.canvas.redo), ("Ctrl+Shift+Z", self.canvas.redo),
                              ("Ctrl+S", self.export), ("F11", self.open_demo)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        self.update_workspace_shortcuts()

    def button(self, text, callback, layout):
        b = QPushButton(text)
        b.clicked.connect(callback)
        layout.addWidget(b)
        return b

    def build(self):
        central = QWidget()
        self.setCentralWidget(central)
        main = QVBoxLayout(central)
        top = QHBoxLayout()
        self.open_button = self.button("Открыть файл…", self.open_file, top)
        self.predict_button = self.button("Обработать кадр", self.predict, top)
        self.predict_button.setProperty('primary',True)
        top.addStretch()
        self.button("Демонстрация", self.open_demo, top)
        self.tools_button = self.button("Инструменты", lambda:self.tool_dock.setVisible(not self.tool_dock.isVisible()), top)
        self.tools_button.setCheckable(True);self.tools_button.setChecked(True)
        main.addLayout(top)
        self.file_info = QLabel("Откройте снимок для работы или видео для демонстрации.")
        self.file_info.setWordWrap(True);main.addWidget(self.file_info)
        main.addWidget(self.canvas,1)
        self.side_tools=ToolPanel()
        model_page=self.side_tools.add_page('Модель')
        self.models=QComboBox();self.models.setMinimumWidth(0)
        self.models.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.models.setMinimumContentsLength(15);model_page.addWidget(self.models)
        self.button('Выбрать веса .pt…',self.add_model,model_page)
        model_note=QLabel('Выберите модель и нажмите «Обработать кадр». Для видео с историей кадров откройте просмотрщик последовательностей.')
        model_note.setWordWrap(True);model_page.addWidget(model_note);model_page.addStretch()
        annotation_page=self.side_tools.add_page('Разметка')
        display_page=self.side_tools.add_page('Отображение')
        measure_page=self.side_tools.add_page('Измерения')
        file_page=self.side_tools.add_page('Файл и настройки')
        tools = QGroupBox("Разметка и измерения")
        form = QFormLayout(tools)
        compact_form(form)
        self.tools = QComboBox()
        self.tools.addItems(["Просмотр", "Кисть", "Ластик", "Полигон", "Расстояние", "Метка"])
        self.tools.currentTextChanged.connect(self.set_tool)
        form.addRow("Инструмент", self.tools)
        self.classes = QComboBox()
        self.classes.addItems(["1 · Класс 1 · зелёный", "2 · Класс 2 · жёлтый", "3 · Класс 3 · синий", "4 · Класс 4 · розовый"])
        self.classes.currentIndexChanged.connect(lambda n: setattr(self.canvas, "label", n+1))
        form.addRow("Класс", self.classes)
        self.brush = QSpinBox()
        self.brush.setRange(1, 100)
        self.brush.setValue(8)
        self.brush.valueChanged.connect(lambda n: setattr(self.canvas, "radius", n))
        form.addRow("Радиус кисти, px", self.brush)
        opacity = QSlider(Qt.Orientation.Horizontal)
        opacity.setRange(0, 100)
        opacity.setValue(40)
        opacity.valueChanged.connect(self.set_alpha)
        form.addRow("Маска", opacity)
        display_box=QGroupBox("Обработка и отображение масок")
        display_form=QFormLayout(display_box);compact_form(display_form)
        annotation_form=form
        form=display_form
        self.threshold = QDoubleSpinBox()
        self.threshold.setDecimals(2)
        self.threshold.setRange(.01, .99)
        self.threshold.setSingleStep(.01)
        self.threshold.setValue(.5)
        self.threshold.setEnabled(False)
        self.threshold.valueChanged.connect(self.change_threshold)
        form.addRow("Порог ЛЖ", self.threshold)
        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(1, 99)
        self.threshold_slider.setValue(50)
        self.threshold_slider.setEnabled(False)
        self.threshold_slider.valueChanged.connect(lambda v: self.threshold.setValue(v/100))
        form.addRow(self.threshold_slider)
        self.threshold_hint = QLabel("Для изменения порога обработайте кадр бинарной моделью.")
        self.threshold_hint.setWordWrap(True)
        form.addRow(self.threshold_hint)
        self.largest_region = QCheckBox("Оставить крупнейшую область")
        self.largest_region.setEnabled(False)
        self.largest_region.toggled.connect(self.change_component_filter)
        form.addRow(self.largest_region)
        self.component_hint = QLabel("Фильтр только для бинарного предсказания; обучение не меняется.")
        self.component_hint.setWordWrap(True)
        form.addRow(self.component_hint)
        self.cosmetic_largest = QCheckBox("Косметика: одна область на камеру")
        form.addRow(self.cosmetic_largest)
        self.cosmetic_area = QSpinBox()
        self.cosmetic_area.setRange(0, 10000)
        self.cosmetic_area.setValue(20)
        form.addRow("Удалять островки меньше (пикс.)", self.cosmetic_area)
        self.cosmetic_radius = QSpinBox()
        self.cosmetic_radius.setRange(0, 10)
        self.cosmetic_radius.setValue(1)
        form.addRow("Радиус сглаживания (пикс.)", self.cosmetic_radius)
        cosmetic_button = QPushButton("Применить косметику к кадру")
        cosmetic_button.clicked.connect(self.apply_cosmetics)
        form.addRow(cosmetic_button)
        display_page.addWidget(display_box)
        form=annotation_form
        self.phase = QComboBox()
        self.phase.addItems(["Не задана", "ED · конец диастолы", "ES · конец систолы"])
        self.phase.currentTextChanged.connect(self.set_phase)
        form.addRow("Фаза (вручную)", self.phase)
        self.view = QComboBox()
        self.view.addItems(["Не задана", "2CH", "4CH", "Другая"])
        self.view.currentTextChanged.connect(self.set_view)
        form.addRow("Проекция (вручную)", self.view)
        controls = QHBoxLayout()
        self.button("Отменить правку", self.canvas.undo, controls)
        self.button("Повторить", self.canvas.redo, controls)
        self.button("Вписать", self.canvas.fit, controls)
        form.addRow(controls)
        clear = QPushButton("Очистить разметку кадра")
        clear.clicked.connect(self.clear_frame)
        form.addRow(clear)
        annotation_page.addWidget(tools)
        annotation_page.addStretch()
        reference_box = QGroupBox("Отображение и эталон ЛЖ")
        reference_form = QFormLayout(reference_box)
        compact_form(reference_form)
        self.overlay = QComboBox()
        self.overlay.addItems(["Рабочая маска", "Эталон EchoNet", "Сравнение", "Без масок", "Вероятность класса 1", "Неуверенность модели"])
        self.overlay.currentTextChanged.connect(self.set_overlay)
        reference_form.addRow("Отображение", self.overlay)
        self.heat_scale = QLabel("0                 0,5                 1")
        self.heat_scale.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.heat_scale.setStyleSheet("QLabel { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0000ff, stop:0.333333 #00ffff, stop:0.666667 #ffff00, stop:1 #ff0000); color: white; font-weight: bold; padding: 5px; }")
        self.heat_scale.setVisible(False)
        reference_form.addRow(self.heat_scale)
        self.heat_hint = QLabel()
        self.heat_hint.setWordWrap(True)
        self.heat_hint.setVisible(False)
        reference_form.addRow(self.heat_hint)
        self.reference_info = QLabel("Эталон не загружен")
        self.reference_info.setWordWrap(True)
        reference_form.addRow(self.reference_info)
        ref_buttons = QHBoxLayout()
        self.reference_prev = self.button("◀ Эталон", lambda: self.reference_jump(-1), ref_buttons)
        self.reference_next = self.button("Эталон ▶", lambda: self.reference_jump(1), ref_buttons)
        reference_form.addRow(ref_buttons)
        load_reference = QPushButton("Выбрать VolumeTracings.csv…")
        load_reference.clicked.connect(self.attach_reference)
        reference_form.addRow(load_reference)
        self.reference_class = QComboBox()
        self.reference_class.addItem("Авто: бинарная модель с меткой ЛЖ", None)
        for k in range(1, 5):
            self.reference_class.addItem(f"Сравнивать класс {k} с ЛЖ", k)
        self.reference_class.currentIndexChanged.connect(lambda _: self.refresh())
        reference_form.addRow("Класс для Dice", self.reference_class)
        legend = QLabel("Голубой — эталон ЛЖ (только чтение). В сравнении — голубой контур поверх рабочей маски. Кисть меняет только рабочую маску.")
        legend.setWordWrap(True)
        reference_form.addRow(legend)
        display_page.addWidget(reference_box)
        display_page.addStretch()
        self.measurement_panel=MeasurementPanel(calibration=False)
        self.measurement_panel.changed.connect(self.measurement_changed)
        measure_page.addWidget(self.measurement_panel)
        scale_box = QGroupBox("Масштаб исходного изображения")
        scale_form = QFormLayout(scale_box)
        compact_form(scale_form)
        self.sx, self.sy = QDoubleSpinBox(), QDoubleSpinBox()
        for widget in (self.sx, self.sy):
            widget.setDecimals(6)
            widget.setRange(.000001, 1000)
            widget.setValue(1)
        scale_form.addRow("X, мм/пиксель", self.sx)
        scale_form.addRow("Y, мм/пиксель", self.sy)
        b = QPushButton("Применить ко всему файлу")
        b.clicked.connect(self.apply_scale)
        scale_form.addRow(b)
        b = QPushButton("По последнему отрезку…")
        b.clicked.connect(self.calibrate)
        scale_form.addRow(b)
        b = QPushButton("Сбросить → пиксели")
        b.clicked.connect(self.reset_scale)
        scale_form.addRow(b)
        self.scale_info = QLabel("Без калибровки: px и px²")
        self.scale_info.setWordWrap(True)
        scale_form.addRow(self.scale_info)
        measure_page.addWidget(scale_box)
        self.metrics = QPlainTextEdit()
        self.metrics.setReadOnly(True)
        self.metrics.setMinimumHeight(140)
        measure_page.addWidget(self.metrics)
        hint = QLabel("Колесо — увеличение; средняя кнопка — перемещение.\n"
                      "Полигон: точки левой кнопкой; Enter или правая — залить; Esc — отменить.\n"
                      "Расстояние: две точки. Метка: точка и подпись.\n"
                      "Площади и расстояния — геометрия, не клиническое заключение.")
        hint.setWordWrap(True)
        measure_page.addWidget(hint);measure_page.addStretch()
        self.button('Открыть сохранённую работу…',self.load_session,file_page)
        self.button('Сохранить работу…',self.export,file_page)
        self.button('Обработать диапазон видео…',self.open_batch,file_page)
        self.button('Отчёт по выбранным кадрам…',self.export_report,file_page)
        self.button('Экспорт видео с масками…',self.export_overlay_video,file_page)
        self.button('Контроль масок и динамика…',self.open_quality_review,measure_page)
        self.data_folder=QLabel(str(data_root()));self.data_folder.setWordWrap(True)
        file_page.addWidget(QLabel('Папка данных'));file_page.addWidget(self.data_folder)
        self.button('Изменить папку данных…',self.choose_data_folder,file_page)
        self.tool_dock=add_tool_dock(self,self.side_tools)
        self.tool_dock.visibilityChanged.connect(self.tools_button.setChecked)
        playback = QHBoxLayout()
        self.button("Назад", lambda: self.move(-1), playback)
        self.play_button = self.button("Пуск", self.play, playback)
        self.button("Вперёд", lambda: self.move(1), playback)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self.seek)
        playback.addWidget(self.slider, 1)
        self.frame_number = QSpinBox()
        self.frame_number.setRange(0, 0)
        self.frame_number.valueChanged.connect(self.seek)
        playback.addWidget(self.frame_number)
        self.position = QLabel("Кадр —")
        playback.addWidget(self.position)
        main.addLayout(playback)
        interval_box=QGroupBox('Диапазон и воспроизведение');interval=QFormLayout(interval_box);compact_form(interval)
        self.start,self.end=QSpinBox(),QSpinBox()
        for widget in (self.start,self.end):
            widget.setRange(0,0);widget.valueChanged.connect(self.range_changed)
        interval.addRow('Первый кадр',self.start);interval.addRow('Последний кадр',self.end)
        self.button('Начало на текущем кадре',lambda:self.start.setValue(self.index),file_page)
        self.button('Конец на текущем кадре',lambda:self.end.setValue(self.index),file_page)
        self.button('Весь файл',self.full_range,file_page)
        self.button('Отобрать кадр',self.select_frame,file_page)
        self.fps=QDoubleSpinBox();self.fps.setRange(1,120);self.fps.setValue(25)
        self.fps.valueChanged.connect(lambda v:self.timer.setInterval(max(1,round(1000/v))))
        interval.addRow('Скорость, кадров/с',self.fps);file_page.addWidget(interval_box);file_page.addStretch()
        self.statusBar().showMessage("CPU · максимум 2 потока для модели · запуск только по кнопке")

    def setup_workspaces(self):
        from .sequence_viewer import SequenceViewer
        editor=self.takeCentralWidget()
        host=QWidget();layout=QVBoxLayout(host);layout.setContentsMargins(0,0,0,0);layout.setSpacing(0)
        self.workspace_navigation=QTabBar();self.workspace_navigation.setObjectName('workspaceNavigation')
        self.workspace_navigation.addTab('Рабочая панель');self.workspace_navigation.addTab('Видео и архивы')
        self.workspace_navigation.setExpanding(False);layout.addWidget(self.workspace_navigation)
        self.workspace_stack=WorkspaceStack();self.workspace_stack.layout().setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        self.workspace_stack.addWidget(editor);layout.addWidget(self.workspace_stack,1)
        self.sequence_window=SequenceViewer(self.root,parent=self.workspace_stack,embedded=True)
        self.workspace_stack.addWidget(self.sequence_window)
        self.sequence_window.demo_mode_changed.connect(lambda enabled:self.workspace_navigation.setVisible(not enabled))
        self._workspace_index=0;self._editor_dock_visible=True
        self.workspace_navigation.currentChanged.connect(self.change_workspace)
        self.setCentralWidget(host);self.update_workspace_shortcuts()

    def update_workspace_shortcuts(self):
        for shortcut in getattr(self,'shortcuts',[]):shortcut.setEnabled(self._workspace_index==0)
        for shortcut in self.sequence_window.shortcuts:shortcut.setEnabled(self._workspace_index==1)

    def change_workspace(self,index):
        if index==self._workspace_index:return
        if self.busy or self.sequence_window.busy:
            self.workspace_navigation.blockSignals(True);self.workspace_navigation.setCurrentIndex(self._workspace_index);self.workspace_navigation.blockSignals(False)
            target=self.sequence_window if self._workspace_index==1 else self
            target.statusBar().showMessage('Дождитесь завершения обработки перед переключением режима.')
            return
        if index==1:
            self.pause();self._editor_dock_visible=not self.tool_dock.isHidden()
            self.tool_dock.hide();self.statusBar().hide()
        else:
            self.sequence_window.pause()
            if self.sequence_window.demo_active:self.sequence_window.set_demo(False)
            self.tool_dock.setVisible(self._editor_dock_visible);self.statusBar().show()
        self._workspace_index=index;self.workspace_stack.setCurrentIndex(index)
        self.workspace_stack.updateGeometry();self.update_workspace_shortcuts()
        self.setWindowTitle('Echo AI · '+('Видео и архивы' if index else 'рабочая панель'))

    def resizeEvent(self,event):
        super().resizeEvent(event);adapt_dock(self)

    def choose_data_folder(self):
        folder=choose_data_root(self)
        if folder:self.data_folder.setText(str(folder))

    def open_demo(self):
        if not self.open_sequence_viewer():return
        viewer=self.sequence_window
        path=self.models.currentData()
        if path:viewer.select_model(path)
        if self.media is not None:viewer.open_source(str(self.media.path))
        viewer.set_demo(True)

    def log(self, action, **details):
        self.events.append({"time_utc": datetime.now(timezone.utc).isoformat(),
                            "action": action, "frame": self.index, **details})

    def scan_models(self):
        paths=[]
        for folder in ('models','outputs/training/binary','outputs/training/multiclass','outputs/training/experiments','outputs/training/temporal','outputs/training/unet3d'):
            paths.extend(p for p in (self.root/folder).rglob('*.pt') if p.name in ('best.pt','last.pt') or folder=='models')
        for p in sorted(set(paths),key=lambda p:('unet3d' not in p.parts,'temporal' not in p.parts,-p.stat().st_mtime)):
            self.models.addItem(model_title(p),str(p))
            self.models.setItemData(self.models.count()-1,str(p),Qt.ItemDataRole.ToolTipRole)

    def open_sequence_viewer(self,path=None):
        self.workspace_navigation.setCurrentIndex(1)
        if self._workspace_index!=1:return False
        if isinstance(path,(str,Path)):self.sequence_window.open_source(path)
        return True

    def add_model(self):
        name, _ = QFileDialog.getOpenFileName(self, "Выберите доверенный checkpoint U-Net", str(self.root/"outputs/training"), "PyTorch (*.pt *.pth)")
        if name:
            self.models.addItem(Path(name).name, name)
            self.models.setCurrentIndex(self.models.count()-1)

    def error(self, message):
        self.pause()
        QMessageBox.warning(self, "Echo AI", str(message))

    def may_discard(self):
        if not self.dirty:
            return True
        choice = QMessageBox.question(self, "Несохранённые изменения", "Сохранить работу перед продолжением?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
        if choice == QMessageBox.StandardButton.Save:
            return self.export()
        return choice == QMessageBox.StandardButton.Discard

    def open_file(self, path_override=None, axis_override=None):
        if self.busy or self.sequence_window.busy:
            return
        self.pause()
        if isinstance(path_override, str):
            name = path_override
        else:
            name, _ = QFileDialog.getOpenFileName(self, "Открыть исследование", str(data_start()),
                "Поддерживаемые (*.mp4 *.avi *.mov *.mkv *.webm *.png *.jpg *.jpeg *.bmp *.tif *.tiff *.nii *.nii.gz *.npz *.dcm *.dicom *.z?? *.change2zip *.zip)")
        if not name:
            return
        from .archive_media import is_archive
        if is_archive(name):
            self.open_sequence_viewer(name)
            return
        if not self.may_discard():return
        self.workspace_navigation.setCurrentIndex(0)
        axis = 2
        if axis_override is not None:
            axis = int(axis_override)
        elif name.lower().endswith((".nii", ".nii.gz")):
            axis, ok = QInputDialog.getInt(self, "Ось кадров NIfTI", "Ось последовательности: CAMUS/CardiacUDC обычно 2.\nЭто не автоматическое определение времени; 3D объём тоже имеет три оси.", 2, 0, 2)
            if not ok:
                return
        candidate = None
        try:
            candidate = Media(name, axis)
            frame = candidate.frame(0)
        except Exception as exc:
            if candidate:
                candidate.close()
            self.error(exc)
            return
        if self.media:
            self.media.close()
        self.media = candidate
        remember_source(name)
        self.references = {}
        self.reference_source = None
        self.canvas.reference = None
        self.reference_class.blockSignals(True)
        self.reference_class.setCurrentIndex(0)
        self.reference_class.blockSignals(False)
        self.states, self.events, self.index = {}, [], 0
        self.probabilities = {}
        self.probability_revisions = {}
        self.uncertainty_maps = {}
        self.spacing = candidate.spacing
        self.calibration = "imported" if self.spacing else "unknown"
        if self.spacing:
            self.sx.setValue(self.spacing[0]); self.sy.setValue(self.spacing[1])
        self.canvas.spacing = self.spacing
        for widget in (self.slider, self.frame_number, self.start, self.end):
            widget.blockSignals(True)
            widget.setRange(0, candidate.count-1)
            widget.setValue(candidate.count-1 if widget is self.end else 0)
            widget.blockSignals(False)
        self.fps.setValue(candidate.fps if candidate.fps else 25)
        state = self.empty_state(frame)
        if candidate.mask is not None:
            state["mask"] = candidate.mask.copy()
            for key in ("lines", "markers", "phase", "view", "model", "edited", "threshold", "largest_component", "component_stats"):
                if key in candidate.metadata:
                    state[key] = candidate.metadata[key]
            self.states[0] = state
        self.canvas.fit()
        self.canvas.set_frame(frame, state)
        try:
            if candidate.path.suffix.lower() == ".avi":
                self.references, self.reference_source = load_tracings(candidate.path, frame.shape[:2], candidate.count)
            elif candidate.reference_mask is not None:
                self.references = {0: candidate.reference_mask}
                self.reference_source = candidate.metadata.get("reference_source", "NPZ")
        except Exception as exc:
            self.error(f"Видео открыто, но эталон не загружен: {exc}")
        self.overlay.setCurrentText("Сравнение" if self.references else "Рабочая маска")
        self.log("open", source=str(candidate.path), nifti_axis=axis)
        self.dirty = False
        self.file_info.setText(f"{candidate.path.name} · {candidate.count} кадров\n{candidate.note}")
        self.refresh()
        if self.references:
            self.seek(min(self.references))
        return True

    def open_batch(self):
        if self.busy or self.sequence_window.busy:
            return
        self.pause()
        self.sequence_window.pause()
        from .batch_segmentation_dialog import BatchSegmentationDialog
        dialog = self.batch_dialog = BatchSegmentationDialog(self)
        dialog.set_defaults(source=str(self.media.path) if self.media else None,
                            model=self.models.currentData(),
                            axis=getattr(self.media, 'axis', 2),
                            start=self.start.value(), end=self.end.value() if self.media else None,
                            spacing=self.spacing)
        dialog.openResult.connect(self.load_session)
        dialog.exec()
        self.batch_dialog = None
        dialog.deleteLater()

    def export_overlay_video(self):
        if self.media is None or self.busy or self.sequence_window.busy:
            return
        self.pause()
        if self.start.value() == self.end.value():
            self.error('Выберите диапазон из нескольких кадров')
            return
        if QMessageBox.question(self,'Визуализация видео',
            'Будет экспортирован выбранный диапазон с рабочими масками. Необработанные кадры останутся без наложения. '
            'Видео без звука; скорость соответствует настройке воспроизведения. Исходные персональные надписи не удаляются. Продолжить?') != QMessageBox.StandardButton.Yes:
            return
        name,kind=QFileDialog.getSaveFileName(self,'Экспорт видео',str(data_root()/'echo_overlay.mp4'),'MP4 (*.mp4);;AVI (*.avi)')
        if not name:return
        path=Path(name)
        if not path.suffix:path=path.with_suffix('.avi' if kind.startswith('AVI') else '.mp4')
        from .video_export_dialog import VideoExportDialog
        args=dict(path=path,source=self.media.path,states=self.states,start=self.start.value(),
                  end=self.end.value(),axis=getattr(self.media,'axis',2),fps=self.fps.value(),alpha=self.canvas.alpha,
                  expected_signature=self.media.source_signature)
        dialog=VideoExportDialog(args,self);dialog.job.start();dialog.exec();dialog.deleteLater()

    def open_quality_review(self):
        if self.media is None or self.busy or self.sequence_window.busy:
            return
        self.pause()
        indices = [i for i in sorted(self.states) if self.start.value() <= i <= self.end.value()]
        if not indices:
            self.error('В выбранном диапазоне нет сохранённых рабочих масок. Сначала выполните сегментацию.')
            return
        from .quality_dialog import QualityDialog
        dialog = QualityDialog(self.states, indices, self.spacing, self, source=str(self.media.path))
        dialog.start()
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.selected_frame is not None:
            self.seek(dialog.selected_frame)
        dialog.deleteLater()

    def export_report(self):
        if self.media is None or self.busy or self.sequence_window.busy:
            return
        self.pause()
        candidates = set(self.states) | {self.index}
        dialog = QDialog(self)
        dialog.setWindowTitle('Кадры для отчёта')
        layout = QVBoxLayout(dialog)
        note = QLabel('Выберите кадры. В отчёт попадут текущие рабочие маски и измерения.\n'
                      'Дополнительная нормализация не применяется. Изображения не обезличиваются.')
        note.setWordWrap(True)
        layout.addWidget(note)
        frames = QListWidget()
        for index in sorted(candidates):
            item = QListWidgetItem(f'Кадр {index}')
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if index == self.index else Qt.CheckState.Unchecked)
            frames.addItem(item)
        layout.addWidget(frames)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        selected_indices = [frames.item(i).data(Qt.ItemDataRole.UserRole)
                            for i in range(frames.count()) if frames.item(i).checkState() == Qt.CheckState.Checked]
        if not selected_indices:
            self.error('Выберите хотя бы один кадр')
            return
        name, kind = QFileDialog.getSaveFileName(self, 'Сохранить отчёт', str(data_root()/'echo_report.pdf'),
                                                'PDF (*.pdf);;HTML (*.html);;JSON (*.json)')
        if not name:
            return
        path = Path(name)
        if not path.suffix:
            path = path.with_suffix('.'+kind.split()[0].lower())
        try:
            from .result_report import build_report, export_report
            selected = {i: self.canvas.state if i == self.index else self.states[i] for i in selected_indices}
            export_report(path, build_report(self.media, selected, self.spacing))
            self.statusBar().showMessage(f'Отчёт сохранён: {path}')
        except Exception as exc:
            self.error(exc)

    def load_session(self, path_override=None):
        if self.busy:
            return
        self.pause()
        if isinstance(path_override, str):
            name = path_override
        else:
            name, _ = QFileDialog.getOpenFileName(self, "Открыть session.json", str(data_start()), "Работа Echo AI (*.json)")
        if not name:
            return
        try:
            path = Path(name)
            from .session import load_session
            try:
                bundle = load_session(path, lazy=True)
            except ValueError as exc:
                if 'Исходный файл не найден' not in str(exc):
                    raise
                relocated, _ = QFileDialog.getOpenFileName(self, 'Укажите исходный файл работы', str(path.parent), 'Все файлы (*)')
                if not relocated:
                    return
                bundle = load_session(path, source_override=relocated, lazy=True)
            report = bundle['report']
            source = Path(report['source'])
            states = bundle['states']
            restored_references = bundle['references']
            spacing = report.get('spacing_mm')
            if not self.open_file(str(source), report.get("nifti_axis", 2)):
                return
            self.states = states
            source = report.get("reference_source")
            if source and Path(source).is_file() and self.media.path.suffix.lower() == ".avi":
                try:
                    self.references, self.reference_source = load_tracings(self.media.path, self.canvas.image.shape[:2], self.media.count, source)
                except Exception as exc:
                    self.error(f"Работа восстановлена, но внешний эталон недоступен: {exc}")
            self.references.update(restored_references)
            if restored_references:
                self.reference_source = source or "Сохранённая работа"
            label = report.get("reference_class")
            self.reference_class.blockSignals(True)
            self.reference_class.setCurrentIndex(max(0, self.reference_class.findData(label)))
            self.reference_class.blockSignals(False)
            self.overlay.setCurrentText("Сравнение" if self.references else "Рабочая маска")
            self.spacing = self.canvas.spacing = tuple(spacing) if spacing else None
            self.calibration = report.get("calibration", "unknown")
            if self.spacing:
                self.sx.setValue(self.spacing[0]); self.sy.setValue(self.spacing[1])
            self.events = report.get("events", [])
            start, end = report["range_inclusive"]
            if not 0 <= start <= end < self.media.count:
                raise ValueError("Некорректный диапазон")
            self.start.setValue(start)
            self.end.setValue(end)
            self.fps.setValue(report.get("playback_fps", 25))
            self.seek(report['current_frame'])
            self.dirty = False
            self.log("restore_session", session=str(path))
        except Exception as exc:
            self.error(exc)

    def set_overlay(self, mode):
        if mode in ("Эталон EchoNet", "Без масок", "Вероятность класса 1", "Неуверенность модели") and self.tools.currentText() in ("Кисть", "Ластик", "Полигон"):
            self.tools.setCurrentText("Просмотр")
        self.canvas.overlay_mode = mode
        self.update_heatmap()
        self.canvas.update()

    def current_probability(self):
        if not self.media or self.canvas.state is None:
            return None
        revision = self.canvas.state.get("_prediction_revision")
        if revision is None or revision != self.probability_revisions.get(self.index):
            return None
        return self.probabilities.get(self.index)

    def current_uncertainty(self):
        if not self.media or self.canvas.state is None:
            return None
        revision = self.canvas.state.get("_prediction_revision")
        if revision is None or revision != self.probability_revisions.get(self.index):
            return None
        return self.uncertainty_maps.get(self.index)

    def update_heatmap(self):
        uncertain = self.overlay.currentText() == "Неуверенность модели"
        probability = self.current_uncertainty() if uncertain else self.current_probability()
        self.canvas.probability = probability
        heat = uncertain or self.overlay.currentText() == "Вероятность класса 1"
        self.heat_scale.setVisible(heat and probability is not None)
        self.heat_hint.setVisible(heat)
        if uncertain:
            self.heat_hint.setText("Красный — меньшая оценка уверенности, синий — большая. "
                "Карта относится к исходному предсказанию, не к ручной правке; не калибрована и не доказывает ошибку."
                if probability is not None else "Нет карты этого кадра в памяти. Обработайте кадр заново, подтвердив замену маски при необходимости.")
        elif probability is None:
            self.heat_hint.setText("Нет карты вероятностей этого кадра. Обработайте его бинарной моделью. После открытия сохранённой работы требуется повторная обработка.")
        else:
            self.heat_hint.setText(
                f"Вероятность модели: min={float(probability.min()):.3f}, max={float(probability.max()):.3f}. "
                "Синий — 0, красный — 1. Шкала фиксирована. Порог и фильтр островков не влияют. "
                "Ползунок «Маска» регулирует наложение; 100% — только цвета карты. "
                "Это оценка модели, не гарантия правильности.")

    def attach_reference(self):
        if not self.media or self.busy:
            return
        if self.media.path.suffix.lower() != ".avi":
            self.error("Выберите исходное AVI EchoNet с неизменённым именем")
            return
        self.pause()
        name, _ = QFileDialog.getOpenFileName(self, "Разметка EchoNet", str(self.media.path.parent), "CSV (*.csv)")
        if not name:
            return
        try:
            refs, source = load_tracings(self.media.path, self.canvas.image.shape[:2], self.media.count, name)
            if not refs:
                raise ValueError("В CSV нет разметки для имени этого видео")
            self.references, self.reference_source = refs, source
            self.overlay.setCurrentText("Сравнение")
            self.dirty = True
            self.log("attach_reference", source=source)
            self.reference_jump(1)
        except Exception as exc:
            self.error(exc)

    def reference_jump(self, direction):
        if not self.media or self.busy or not self.references:
            return
        self.pause()
        indices = sorted(self.references)
        if direction > 0:
            target = next((i for i in indices if i > self.index), indices[0])
        else:
            target = next((i for i in reversed(indices) if i < self.index), indices[-1])
        # Expand selection explicitly so navigation never silently clamps to an unlabelled frame.
        if target < self.start.value():
            self.start.setValue(target)
        if target > self.end.value():
            self.end.setValue(target)
        self.seek(target)

    def select_frame(self):
        if self.media and not self.busy:
            self.pause()
            self.edited()
            self.statusBar().showMessage(f"Кадр {self.index} отобран; будет включён в сохранённую работу")

    def empty_state(self, image):
        return {"mask": np.zeros(image.shape[:2], np.uint8), "lines": [], "markers": [],
                "phase": "Не задана", "view": "Не задана", "model": None, "edited": False}

    def edited(self):
        if self.media:
            self.states[self.index] = self.canvas.state
            self.dirty = True
            self.log("annotation_changed")
            self.refresh()

    def rebuild_binary_mask(self, threshold):
        state = self.canvas.state
        raw = (self.probabilities[self.index] > threshold).astype(np.uint8)
        state["component_stats"] = {"removed_regions": 0, "removed_pixels": 0}
        if state.get("largest_component", False):
            count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
            if count > 1:
                largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                filtered = (labels == largest).astype(np.uint8)
                state["component_stats"] = {
                    "removed_regions": count-2,
                    "removed_pixels": int(raw.sum())-int(filtered.sum())}
                raw = filtered
        state["mask"] = raw

    def apply_cosmetics(self):
        if not self.media or self.busy:
            return
        self.pause()
        from .postprocess import clean_mask
        self.canvas.snapshot()
        self.canvas.state["mask"] = clean_mask(
            self.canvas.state["mask"], self.cosmetic_area.value(),
            self.cosmetic_radius.value(), self.cosmetic_largest.isChecked())
        self.canvas.state["edited"] = True
        self.edited()

    def change_component_filter(self, enabled):
        if not self.media or self.busy or self.current_probability() is None:
            self.refresh()
            return
        self.pause()
        state = self.canvas.state
        if state.get("edited"):
            answer = QMessageBox.question(self, "Заменить ручные правки?",
                "Фильтр заново построит маску из предсказания и заменит ручные правки. Продолжить?")
            if answer != QMessageBox.StandardButton.Yes:
                self.refresh()
                return
        self.canvas.snapshot()
        state["largest_component"] = enabled
        self.rebuild_binary_mask(state.get("threshold", .5))
        state["edited"] = False
        self.log("component_filter_changed", enabled=enabled, **state["component_stats"])
        self.edited()

    def change_threshold(self, value):
        if not self.media or self.busy or self.current_probability() is None:
            return
        self.pause()
        state = self.canvas.state
        if state.get("edited"):
            answer = QMessageBox.question(self, "Заменить ручные правки?",
                "Изменение порога заново построит маску и заменит ручные правки этого кадра. Продолжить?")
            if answer != QMessageBox.StandardButton.Yes:
                self.refresh()
                return
        self.canvas.snapshot()
        self.rebuild_binary_mask(value)
        state["threshold"] = value
        state["edited"] = False
        if self.overlay.currentText() != "Вероятность класса 1":
            self.overlay.setCurrentText("Сравнение" if self.references else "Рабочая маска")
        self.log("threshold_changed", threshold=value)
        self.edited()

    def refresh(self):
        if not self.media:
            return
        for widget in (self.slider, self.frame_number):
            widget.blockSignals(True)
            widget.setValue(self.index)
            widget.blockSignals(False)
        for widget, key in ((self.phase, "phase"), (self.view, "view")):
            widget.blockSignals(True)
            widget.setCurrentText(self.canvas.state[key])
            widget.blockSignals(False)
        stamp = f" · ≈{self.index/self.media.fps:.2f} с" if self.media.fps else " · время неизвестно"
        self.position.setText(f"{self.index} / {self.media.count-1}{stamp}")
        self.scale_info.setText(f"X={self.spacing[0]:.6g}, Y={self.spacing[1]:.6g} мм/px" if self.spacing else "Без калибровки: px и px²")
        threshold = self.canvas.state.get("threshold", .5)
        self.threshold.blockSignals(True)
        self.threshold.setValue(threshold)
        self.threshold.blockSignals(False)
        self.threshold_slider.blockSignals(True)
        self.threshold_slider.setValue(round(threshold*100))
        self.threshold_slider.blockSignals(False)
        from .measurement import class_labels
        for k, label in class_labels(self.canvas.state.get("model")).items():
            self.classes.setItemText(k-1, f"{k} · {label} · " + ["зелёный", "жёлтый", "синий", "розовый"][k-1])
        self.update_heatmap()
        available = self.current_probability() is not None and not self.busy
        self.largest_region.blockSignals(True)
        self.largest_region.setChecked(self.canvas.state.get("largest_component", False))
        self.largest_region.blockSignals(False)
        self.largest_region.setEnabled(available)
        stats = self.canvas.state.get("component_stats", {})
        if self.canvas.state.get("largest_component", False):
            note = " После фильтра были ручные правки." if self.canvas.state.get("edited") else ""
            self.component_hint.setText(
                f"Фильтр применён: удалено областей {stats.get('removed_regions', 0)}, "
                f"пикселей {stats.get('removed_pixels', 0)}. Площади и сравнение — по рабочей маске." + note
                + (" Для отключения после загрузки работы обработайте кадр снова." if not available else ""))
        else:
            self.component_hint.setText("Фильтр выключен. Островки не удаляются. Связность: 8 соседей.")
        self.threshold.setEnabled(available)
        self.threshold_slider.setEnabled(available)
        self.threshold_hint.setText("Меньше порог — больше выделенная область. Модель повторно не запускается."
            if available else "Для изменения порога обработайте кадр бинарной моделью. После открытия сохранённой работы требуется повторная обработка.")
        reference = self.references.get(self.index)
        self.canvas.reference = reference
        self.reference_prev.setEnabled(bool(self.references) and not self.busy)
        self.reference_next.setEnabled(bool(self.references) and not self.busy)
        if reference is not None:
            self.reference_info.setText(f"Эталон ЛЖ: кадр {self.index}. Размечены: {', '.join(map(str, sorted(self.references)))}")
        else:
            self.reference_info.setText("Эталонной разметки этого кадра нет" if self.reference_source else "Эталон не загружен")
        self.canvas.preview_mask=self.measurement_panel.set_input(self.canvas.state['mask'],self.spacing,
            dict(source=str(self.media.path),frame_index=self.index,model=self.canvas.state.get('model'),
                 timestamp_seconds=self.index/self.media.fps if self.media.fps else None,edited=bool(self.canvas.state.get('edited'))))
        active=self.measurement_panel.measure_mode.isChecked()
        normalized=active and self.measurement_panel.options().enabled
        self.canvas.preview_title=('Нормализованная маска' if normalized and self.measurement_panel.preview.currentIndex()==0 else 'Исходная рабочая маска') if active else ''
        measurement_mask=self.measurement_panel.processed if active else self.canvas.state['mask']
        unit = "мм" if self.spacing else "px"
        result = [f"Отрезок {i+1}: {distance(line, self.spacing):.2f} {unit}" for i, line in enumerate(self.canvas.state["lines"])]
        factor = self.spacing[0]*self.spacing[1] if self.spacing else 1
        for k in range(1, 5):
            area = int((measurement_mask == k).sum())
            if area:
                result.append(f"Площадь класса {k}: {area*factor:.2f} {unit}²")
        if active:result.append('Площади: '+('нормализованная маска' if normalized else 'исходная маска'))
        info = self.canvas.state.get("model")
        if info:
            result.append(f"Модель: {Path(info.get('checkpoint', 'не указана')).name} · выходов {info.get('outputs', '?')}")
            if info.get('temporal'):
                name=info.get('model_name','ConvLSTM')
                if info.get('input_mode')=='repeated_frame':result.append(f"{name}: повтор снимка ×{info.get('sequence_length', '?')}; без истории движения")
                else:result.append(f"{name}: окно {info.get('sequence_length', '?')}, шаг {info.get('frame_stride',1)}; кадры {info.get('context_indices',[])}")
            if info.get("diagnostic_only"):
                result.append("ВНИМАНИЕ: диагностическая модель переобучения на малой выборке")
        if reference is not None:
            result.append(f"Эталон ЛЖ: {int(reference.sum())*factor:.2f} {unit}²")
            label = self.reference_class.currentData()
            if label is None and info and info.get("outputs") == 1 and class_labels(info)[1].lower() in ("lv cavity", "лж"):
                label = 1
            if info and label is not None:
                pred = self.canvas.state["mask"] == label
                truth = reference.astype(bool)
                denominator = int(pred.sum()+truth.sum())
                dice = 2*int((pred & truth).sum())/denominator if denominator else 1.0
                kind = "рабочая маска с правками" if self.canvas.state.get("edited") else "предсказание"
                if normalized:kind+="; до нормализации"
                result.append(f"Dice ЛЖ / класс {label} ({kind}): {dice:.4f}")
                if info.get("outputs") == 1:
                    result.append(f"Порог: {threshold:.2f}")
            elif info:
                result.append("Для Dice выберите, какой класс модели соответствует ЛЖ; остальные камеры не размечены.")
        self.metrics.setPlainText("\n".join(result) or "Выберите инструмент или запустите сегментацию")
        self.canvas.update()

    def seek(self, value):
        if not self.media or self.busy:
            return
        value = max(self.start.value(), min(self.end.value(), value))
        try:
            frame = self.media.frame(value)
            state = self.states.get(value) or self.empty_state(frame)
            self.index = value
            self.canvas.set_frame(frame, state)
            self.refresh()
        except Exception as exc:
            self.error(exc)

    def move(self, delta):
        self.pause()
        self.seek(self.index+delta)

    def pause(self):
        self.timer.stop()
        self.play_button.setText("Пуск")

    def play(self):
        if not self.media or self.busy:
            return
        if self.timer.isActive():
            self.pause()
            return
        self.tools.setCurrentText("Просмотр")
        if self.index >= self.end.value():
            self.seek(self.start.value())
        self.timer.start(max(1, round(1000/self.fps.value())))
        self.play_button.setText("⏸ Пауза")

    def tick(self):
        if self.index >= self.end.value():
            self.pause()
        else:
            self.seek(self.index+1)

    def range_changed(self):
        self.pause()
        if self.start.value() > self.end.value():
            other = self.end if self.sender() is self.start else self.start
            other.blockSignals(True)
            other.setValue(self.start.value() if other is self.end else self.end.value())
            other.blockSignals(False)
        if self.media:
            self.dirty = True
            self.seek(self.index)

    def full_range(self):
        if self.media and not self.busy:
            self.start.setValue(0)
            self.end.setValue(self.media.count-1)

    def measurement_changed(self):
        panel=self.measurement_panel
        if panel.measure_mode.isChecked() and self.tools.currentText() in ('Кисть','Ластик','Полигон'):
            self.tools.setCurrentText('Просмотр')
        if self.media is not None:self.refresh()
        elif not panel.measure_mode.isChecked():self.canvas.preview_mask=None;self.canvas.preview_title='';self.canvas.update()

    def set_tool(self, name):
        self.pause()
        if name in ('Кисть','Ластик','Полигон') and self.measurement_panel.measure_mode.isChecked():
            self.measurement_panel.measure_mode.setChecked(False)
        self.canvas.tool = name
        if name in ("Кисть", "Ластик", "Полигон") and self.overlay.currentText() in ("Эталон EchoNet", "Без масок", "Вероятность класса 1", "Неуверенность модели"):
            self.overlay.setCurrentText("Сравнение" if self.references else "Рабочая маска")
        self.canvas.pending = []
        self.canvas.update()

    def set_alpha(self, value):
        self.canvas.alpha = value/100
        self.canvas.update()

    def set_phase(self, text):
        if self.media and not self.busy:
            self.pause()
            self.canvas.snapshot()
            self.canvas.state["phase"] = text
            self.edited()

    def set_view(self, text):
        if self.media and not self.busy:
            self.pause()
            self.canvas.snapshot()
            self.canvas.state["view"] = text
            self.edited()

    def apply_scale(self):
        if not self.media:
            return
        self.pause()
        self.spacing = (self.sx.value(), self.sy.value())
        self.canvas.spacing = self.spacing
        self.calibration = "manual_xy"
        self.dirty = True
        self.log("calibration", spacing_mm=self.spacing)
        self.refresh()

    def reset_scale(self):
        if not self.media:
            return
        self.spacing = self.canvas.spacing = None
        self.calibration = "unknown"
        self.dirty = True
        self.log("calibration_reset")
        self.refresh()

    def calibrate(self):
        if not self.media or not self.canvas.state["lines"]:
            self.error("Сначала инструментом «Расстояние» отметьте известный отрезок")
            return
        pixels = distance(self.canvas.state["lines"][-1])
        if pixels < 1:
            self.error("Для калибровки нужен отрезок длиннее одного пикселя")
            return
        mm, ok = QInputDialog.getDouble(self, "Калибровка по отрезку", "Длина отрезка, мм. Метод предполагает одинаковый масштаб X и Y.\nЕсли это неверно, задайте X и Y отдельно. Применяется ко всему файлу.", 10, .001, 10000, 3)
        if ok:
            self.sx.setValue(mm/pixels); self.sy.setValue(mm/pixels)
            self.apply_scale()
            self.calibration = "manual_segment_isotropic"

    def clear_frame(self):
        if self.media and not self.busy and QMessageBox.question(self, "Очистить", "Удалить маску, отрезки и метки этого кадра?") == QMessageBox.StandardButton.Yes:
            self.pause()
            self.canvas.snapshot()
            self.canvas.state.clear()
            self.canvas.state.update(self.empty_state(self.canvas.image))
            self.canvas.state["edited"] = True
            self.edited()

    def predict(self):
        if not self.media or self.busy:
            return
        path = self.models.currentData()
        if not path:
            self.error("Добавьте checkpoint модели проекта (.pt)")
            return
        self.pause()
        if self.canvas.state.get("edited") or np.any(self.canvas.state["mask"]):
            answer = QMessageBox.question(self, "Заменить маску", "Предсказание заменит текущую маску. Продолжить? Правку можно отменить.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.busy = True
        self.threshold.setEnabled(False)
        self.threshold_slider.setEnabled(False)
        for widget in (self.canvas, self.open_button, self.predict_button, self.slider, self.frame_number,
                       self.start, self.end, self.phase, self.view, self.models):
            widget.setEnabled(False)
        self.statusBar().showMessage("Загрузка / сегментация в отдельном потоке…")
        self.job = PredictionJob(path, self.segmenter, self.canvas.image, self, media=self.media, index=self.index)
        self.job.result.connect(self.predicted)
        self.job.failed.connect(self.error)
        self.job.finished.connect(self.prediction_finished)
        self.job.start()

    def predicted(self, result, segmenter):
        self.segmenter = segmenter
        self.canvas.snapshot()
        from uuid import uuid4
        revision = uuid4().hex
        self.canvas.state["_prediction_revision"] = revision
        self.probability_revisions.pop(self.index, None)
        self.probability_revisions[self.index] = revision
        confidence = result.get("confidence")
        if confidence is not None:
            self.uncertainty_maps[self.index] = (1. - np.asarray(confidence,dtype=np.float32))
        else:
            self.uncertainty_maps.pop(self.index,None)
        # Retain only a bounded number of recent full-resolution auxiliary maps.
        while len(self.probability_revisions) > 16:
            oldest = next(iter(self.probability_revisions))
            self.probability_revisions.pop(oldest)
            self.probabilities.pop(oldest,None)
            self.uncertainty_maps.pop(oldest,None)
        probability = result["probabilities"]
        if probability is not None:
            self.probabilities[self.index] = probability.copy()
        else:
            self.probabilities.pop(self.index, None)
        self.canvas.state["largest_component"] = False
        self.canvas.state["component_stats"] = {"removed_regions": 0, "removed_pixels": 0}
        self.canvas.state["mask"] = result["mask"]
        self.canvas.state["threshold"] = segmenter.threshold
        self.canvas.state["model"] = segmenter.info.copy()
        for key in ['context_indices','input_mode','history_available','repeated_frame_count']:
            if key in result:self.canvas.state['model'][key]=result[key]
        if 'uncertainty' in result:
            self.canvas.state['model']['uncertainty'] = dict(result['uncertainty'])
        self.canvas.state["edited"] = False
        self.overlay.setCurrentText("Сравнение" if self.references else "Рабочая маска")
        self.log("segmentation", model=self.canvas.state["model"])
        self.edited()

    def prediction_finished(self):
        self.busy = False
        for widget in (self.canvas, self.open_button, self.predict_button, self.slider, self.frame_number,
                       self.start, self.end, self.phase, self.view, self.models):
            widget.setEnabled(True)
        self.statusBar().showMessage("Готово · результат требует проверки врачом")
        self.job.deleteLater()
        self.job = None
        self.refresh()

    def export(self):
        if not self.media or self.busy:
            return False
        self.pause()
        base = QFileDialog.getExistingDirectory(self, "Куда сохранить работу", str(data_root()))
        if not base:
            return False
        out = Path(base)/("echo_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        try:
            self.states[self.index] = self.canvas.state
            report = {"schema_version": 1, "source": str(self.media.path),
                "source_signature": [self.media.path.stat().st_size, self.media.path.stat().st_mtime_ns],
                "nifti_axis": getattr(self.media, "axis", 2),
                "reference_source": self.reference_source,
                "reference_class": self.reference_class.currentData(),
                "range_inclusive": [self.start.value(), self.end.value()],
                "current_frame": self.index,
                "source_fps": self.media.fps, "playback_fps": self.fps.value(),
                "spacing_mm": self.spacing, "calibration": self.calibration,
                "events": self.events,
                "note": "Сохранены посещённые с правками/предсказаниями кадры и текущий кадр. Диапазон — ссылки на исходное видео; видео не копируется. Нет автоматического обезличивания."}
            from .session import save_session
            save_session(out, self.media, self.states, report, self.references)
            self.dirty = False
            self.statusBar().showMessage(f"Сохранено: {out}")
            QMessageBox.information(self, "Сохранено", f"{len(self.states)} кадров и session.json\n{out}\nNPZ можно снова открыть в панели. Исходное видео сохраните отдельно.")
            return True
        except Exception as exc:
            self.error(f"Экспорт не завершён; неполная папка оставлена: {out}\n{exc}")
            return False

    def closeEvent(self, event):
        if self.batch_dialog is not None and not self.batch_dialog.can_close():
            event.ignore()
            return
        if self.sequence_window.busy:
            self.sequence_window.pause();self.sequence_window.statusBar().showMessage("Дождитесь завершения обработки перед закрытием");event.ignore();return
        if self.busy:
            self.statusBar().showMessage("Дождитесь завершения сегментации перед закрытием")
            event.ignore()
        elif not self.may_discard():
            event.ignore()
        else:
            self.pause()
            if self.media:
                self.media.close()
            self.sequence_window.close()
            event.accept()


def run(root):
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    window = Window(root)
    window.show()
    sys.exit(app.exec())
