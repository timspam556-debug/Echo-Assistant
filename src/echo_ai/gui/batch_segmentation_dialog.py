"""Independent batch pre-annotation dialog. No shared video decoder or GUI masks."""
from pathlib import Path
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLineEdit, QPushButton, QLabel, QSpinBox, QComboBox, QCheckBox, QDoubleSpinBox,
    QProgressBar, QFileDialog, QMessageBox, QWidget)

from .batch_segmentation import run_batch
from .media import Media


class BatchSegmentationJob(QThread):
    progress = Signal(int, int, int)
    result = Signal(object, object)
    failed = Signal(str)

    def __init__(self, arguments, parent=None):
        super().__init__(parent)
        self.arguments = arguments

    def run(self):
        try:
            path, report = run_batch(**self.arguments, cancelled=self.isInterruptionRequested,
                                     progress=self.progress.emit)
            self.result.emit(path, report)
        except Exception as exc:
            self.failed.emit(str(exc))


class BatchSegmentationDialog(QDialog):
    """``openResult(str)`` requests the host to open the completed/partial session.

    Hosts must call ``can_close()`` before destroying this dialog while its job runs.
    ``set_defaults`` only fills controls; inference starts on the explicit button.
    """
    openResult = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Предразметка диапазона кадров')
        self.resize(690, 480)
        self.job = None
        self.session_path = None
        self._probed_source = None
        self._count = 0
        layout = QVBoxLayout(self)
        note = QLabel('Модель обработает выбранный диапазон и сохранит новую отдельную работу. '
                      'Ручные правки текущего исследования не изменяются. Кадры нумеруются с нуля.')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.settings = QWidget()
        form = QFormLayout(self.settings)
        self.source = QLineEdit()
        self.model = QLineEdit()
        self.destination = QLineEdit()
        for title, field, handler in [('Исходный файл', self.source, self.choose_source),
                                       ('Веса модели', self.model, self.choose_model),
                                       ('Папка результатов', self.destination, self.choose_destination)]:
            row = QHBoxLayout()
            row.addWidget(field)
            button = QPushButton('Выбрать…')
            button.clicked.connect(handler)
            row.addWidget(button)
            form.addRow(title, row)
        self.axis = QComboBox()
        self.axis.addItems(['0', '1', '2'])
        self.axis.setCurrentIndex(2)
        self.axis.setToolTip('Ось NIfTI, трактуемая как последовательность. Для обычного видео не используется.')
        form.addRow('Ось кадров NIfTI', self.axis)
        self.first, self.last = QSpinBox(), QSpinBox()
        self.first.setRange(0, 0)
        self.last.setRange(0, 0)
        form.addRow('Первый кадр', self.first)
        form.addRow('Последний кадр включительно', self.last)
        self.scale = QCheckBox('Задать масштаб вручную')
        self.sx, self.sy = QDoubleSpinBox(), QDoubleSpinBox()
        for spin in (self.sx, self.sy):
            spin.setDecimals(6)
            spin.setRange(.000001, 1000)
            spin.setValue(1)
            spin.setEnabled(False)
            self.scale.toggled.connect(spin.setEnabled)
        form.addRow(self.scale)
        form.addRow('X, мм/пиксель', self.sx)
        form.addRow('Y, мм/пиксель', self.sy)
        layout.addWidget(self.settings)
        self.status = QLabel('Выберите исходник, модель и папку результатов.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        row = QHBoxLayout()
        self.start_button = QPushButton('Начать предразметку')
        self.cancel_button = QPushButton('Остановить после текущего кадра')
        self.open_button = QPushButton('Открыть сохранённую работу')
        self.cancel_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.start_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.cancel)
        self.open_button.clicked.connect(self.open_result)
        for button in (self.start_button, self.cancel_button, self.open_button):
            row.addWidget(button)
        layout.addLayout(row)
        self.source.editingFinished.connect(self.probe)
        self.axis.currentIndexChanged.connect(self.probe)

    @property
    def is_running(self):
        return self.job is not None

    def set_defaults(self, source=None, model=None, axis=2, start=0, end=None, spacing=None):
        if self.is_running:
            return
        self.axis.blockSignals(True)
        self.axis.setCurrentIndex(axis if axis in (0, 1, 2) else 2)
        self.axis.blockSignals(False)
        if source is not None:
            self.source.setText(str(source))
            self.probe()
        if model is not None:
            self.model.setText(str(model))
        self.first.setValue(start)
        if end is not None:
            self.last.setValue(end)
        self.scale.setChecked(spacing is not None)
        if spacing is not None:
            self.sx.setValue(spacing[0])
            self.sy.setValue(spacing[1])

    def choose_source(self):
        name, _ = QFileDialog.getOpenFileName(self, 'Исходный файл', self.source.text(),
            'Исследования (*.mp4 *.avi *.mov *.mkv *.webm *.nii *.nii.gz *.dcm *.dicom *.npz *.png *.jpg *.jpeg *.tif *.tiff);;Все файлы (*)')
        if name:
            self.source.setText(name)
            self.probe()

    def choose_model(self):
        name, _ = QFileDialog.getOpenFileName(self, 'Веса модели', self.model.text(), 'Веса PyTorch (*.pt *.pth);;Все файлы (*)')
        if name:
            self.model.setText(name)

    def choose_destination(self):
        name = QFileDialog.getExistingDirectory(self, 'Папка результатов', self.destination.text())
        if name:
            self.destination.setText(name)

    def probe(self, *args):
        if self.is_running:
            return
        if not self.source.text().strip():
            self._count = 0
            self._probed_source = None
            self.status.setText("Выберите исходный файл.")
            return
        reader = None
        try:
            reader = Media(self.source.text().strip(), self.axis.currentIndex())
            identity = (str(reader.path.resolve()), self.axis.currentIndex())
            self._count = reader.count
            self.first.setRange(0, reader.count - 1)
            self.last.setRange(0, reader.count - 1)
            if identity != self._probed_source:
                self.first.setValue(0)
                self.last.setValue(reader.count - 1)
                self.scale.setChecked(False)
                self._probed_source = identity
            self.status.setText(f'Кадров: {reader.count}. {reader.note}')
        except Exception as exc:
            self._count = 0
            self.status.setText(f'Не удалось открыть источник: {exc}')
        finally:
            if reader is not None:
                reader.close()

    def start(self):
        if self.is_running:
            return
        self.probe()
        if not self._count:
            return
        if self.first.value() > self.last.value():
            QMessageBox.warning(self, 'Предразметка', 'Первый кадр должен предшествовать последнему.')
            return
        if not Path(self.model.text().strip()).is_file() or not self.destination.text().strip():
            QMessageBox.warning(self, 'Предразметка', 'Выберите файл весов и папку результатов.')
            return
        arguments = dict(source=self.source.text().strip(), checkpoint=self.model.text().strip(),
                         output_root=self.destination.text().strip(), start=self.first.value(),
                         end=self.last.value(), nifti_axis=self.axis.currentIndex(),
                         spacing=(self.sx.value(), self.sy.value()) if self.scale.isChecked() else None)
        self.session_path = None
        self.settings.setEnabled(False)
        self.start_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setRange(0, self.last.value() - self.first.value() + 1)
        self.progress.setValue(0)
        self.status.setText('Загрузка модели…')
        self.job = BatchSegmentationJob(arguments, self)
        self.job.progress.connect(self.update_progress)
        self.job.result.connect(self.completed)
        self.job.failed.connect(self.failed)
        self.job.finished.connect(self.job_finished)
        self.job.start()

    def update_progress(self, done, total, index):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.status.setText(f'Сохранено {done} из {total}; кадр {index}.')

    def completed(self, path, report):
        count = len(report['frames'])
        self.session_path = str(path) if count else None
        status = {'completed': 'Завершено', 'cancelled': 'Остановлено', 'failed': 'Ошибка'}[report['batch_status']]
        text = f'{status}. Сохранено кадров: {count}.\n{path}'
        if report.get('error'):
            text += '\n' + report['error']
        self.status.setText(text)

    def failed(self, message):
        self.status.setText('Не удалось начать обработку: ' + message)

    def job_finished(self):
        job = self.job
        self.job = None
        if job is not None:
            job.deleteLater()
        self.settings.setEnabled(True)
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.open_button.setEnabled(self.session_path is not None)

    def cancel(self):
        if self.job is not None:
            self.job.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.status.setText('Останавливаю после текущего кадра. Завершённые кадры останутся сохранёнными.')

    def open_result(self):
        if self.session_path and not self.is_running:
            self.openResult.emit(self.session_path)

    def can_close(self):
        if self.is_running:
            self.cancel()
            return False
        return True

    def reject(self):
        if self.can_close():
            super().reject()

    def closeEvent(self, event):
        if self.can_close():
            event.accept()
        else:
            event.ignore()
