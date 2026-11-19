"""Read-only full-sequence viewer with native causal ConvLSTM inference."""
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt,QTimer
from PySide6.QtGui import QImage,QPixmap,QKeySequence,QShortcut
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QLabel,
    QPushButton,QFileDialog,QComboBox,QCheckBox,QSlider,QSpinBox,QDoubleSpinBox,QMessageBox)
from .archive_media import is_archive
from .sequence_jobs import SourceJob,SequencePredictionJob
from .media import display_rgb
from .canvas import COLORS


class SequenceViewer(QMainWindow):
    def __init__(self,root,parent=None):
        super().__init__(parent)
        if parent is not None:self.setWindowFlag(Qt.WindowType.Window,True)
        self.root=Path(root);self.media=None;self.archive=None;self.segmenter=None;self.job=None
        self.busy=False;self.index=0;self.image=None;self.reference=None;self.result=None;self.load_ok=False
        self.setWindowTitle('Echo AI · Последовательности / ConvLSTM / CardiacUDC')
        self.resize(1500,900)
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick)
        self.build();self.scan_models()
        self.shortcuts=[]
        for key,fn in [('Left',lambda:self.step(-1)),('Right',lambda:self.step(1)),('Space',self.play)]:
            shortcut=QShortcut(QKeySequence(key),self);shortcut.activated.connect(fn);self.shortcuts.append(shortcut)

    def button(self,text,fn,row):
        b=QPushButton(text);b.clicked.connect(fn);row.addWidget(b);return b

    def build(self):
        central=QWidget();self.setCentralWidget(central);layout=QVBoxLayout(central)
        top=QHBoxLayout()
        self.open_button=self.button('Открыть видео / NIfTI / архив…',self.open_source,top)
        self.folder_button=self.button('Папка CardiacUDC…',self.open_folder,top)
        self.series=QComboBox();self.series.setMinimumWidth(400);self.series.setEditable(True)
        self.series.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.series.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.series.completer().setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.series.currentIndexChanged.connect(self.select_sequence);top.addWidget(self.series,1)
        self.previous_sequence=self.button('◀ Запись',lambda:self.change_sequence(-1),top)
        self.next_sequence=self.button('Запись ▶',lambda:self.change_sequence(1),top)
        layout.addLayout(top)
        self.source_info=QLabel('Можно выбрать любую часть .z01–.z06 или .change2zip. Все части должны лежать рядом.')
        self.source_info.setTextFormat(Qt.TextFormat.PlainText);self.source_info.setWordWrap(True);layout.addWidget(self.source_info)
        row=QHBoxLayout();self.models=QComboBox();self.models.setMinimumWidth(280);self.models.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon);self.models.setMinimumContentsLength(20);row.addWidget(self.models,1)
        self.add_button=self.button('Выбрать .pt…',self.add_model,row)
        self.refresh_button=self.button('Обновить модели',self.scan_models,row)
        self.predict_button=self.button('Обработать кадр',self.predict,row)
        self.auto=QCheckBox('Обрабатывать при переходе');self.auto.toggled.connect(self.toggle_auto);row.addWidget(self.auto)
        self.mode=QComboBox();self.mode.addItems(['ConvLSTM','Один кадр без LSTM','Повтор последнего кадра'])
        self.mode.currentIndexChanged.connect(self.render);row.addWidget(self.mode);layout.addLayout(row)
        self.model_info=QLabel('Модель запускается по кнопке. Во время предсказания перемотка временно недоступна.')
        self.model_info.setWordWrap(True);self.model_info.setTextFormat(Qt.TextFormat.PlainText);layout.addWidget(self.model_info)
        panels=QHBoxLayout();self.panels=[];self.captions=[]
        for title in ['Исходный кадр','Предсказание','Исходная разметка']:
            box=QVBoxLayout();caption=QLabel(title);caption.setAlignment(Qt.AlignmentFlag.AlignCenter);box.addWidget(caption)
            label=QLabel('Откройте последовательность');label.setMinimumSize(250,300);label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet('background:#101722;color:#d0d8e0;');box.addWidget(label,1);panels.addLayout(box,1)
            self.panels.append(label);self.captions.append(caption)
        layout.addLayout(panels,1)
        note=QLabel('Маска из архива показана без заливки и правок. Кадр без меток не считается подтверждённым фоном. Косметическая обработка не применяется.')
        note.setWordWrap(True);layout.addWidget(note)
        colors=QLabel('1 · ЛЖ · зелёный     2 · ЛП · жёлтый     3 · ПП · синий     4 · ПЖ · розовый')
        layout.addWidget(colors)
        control=QHBoxLayout()
        self.previous=self.button('◀ Кадр',lambda:self.step(-1),control)
        self.play_button=self.button('▶ Пуск',self.play,control)
        self.next=self.button('Кадр ▶',lambda:self.step(1),control)
        self.slider=QSlider(Qt.Orientation.Horizontal);self.slider.valueChanged.connect(self.seek)
        self.slider.sliderPressed.connect(self.pause);control.addWidget(self.slider,1)
        self.frame_number=QSpinBox();self.frame_number.setRange(0,0);self.frame_number.valueChanged.connect(self.seek);control.addWidget(self.frame_number)
        control.addWidget(QLabel('FPS просмотра'))
        self.fps=QDoubleSpinBox();self.fps.setRange(.5,120);self.fps.setValue(25);self.fps.setDecimals(1)
        self.fps.valueChanged.connect(lambda v:self.timer.setInterval(max(1,round(1000/v))))
        control.addWidget(self.fps);layout.addLayout(control)
        self.position=QLabel('Кадр не выбран');layout.addWidget(self.position)
        self.statusBar().showMessage('Открытие архива и предсказание выполняются в фоне. Исходники не изменяются.')
        self.enable_controls()

    def enable_controls(self):
        free=not self.busy;have=self.media is not None
        for widget in (self.open_button,self.folder_button,self.models,self.add_button,self.refresh_button,self.auto):widget.setEnabled(free)
        self.predict_button.setEnabled(free and have)
        for widget in (self.slider,self.frame_number,self.previous,self.next):widget.setEnabled(free and have)
        self.series.setEnabled(free and self.archive is not None)
        for widget in (self.previous_sequence,self.next_sequence):widget.setEnabled(free and self.archive is not None)
        self.mode.setEnabled(free and bool(self.result and self.result.get('controls')))
        self.play_button.setEnabled(have)

    def scan_models(self):
        if self.busy:return
        previous=self.models.currentData()
        paths=[]
        for folder in ['outputs/training/temporal','outputs/training/experiments','outputs/training/multiclass','outputs/training/binary','models']:
            root=self.root/folder
            for p in root.rglob('*.pt'):
                if p.name not in ('best.pt','last.pt') and folder!='models':continue
                paths.append(p)
        paths=sorted(set(paths),key=lambda p:('temporal' not in p.parts,-p.stat().st_mtime))
        self.models.clear()
        for p in paths:
            try:title=str(p.relative_to(self.root))
            except ValueError:title=str(p)
            self.models.addItem(title,str(p))
        if previous:
            index=self.models.findData(previous)
            if index<0:self.models.addItem(Path(previous).name,previous);index=self.models.count()-1
            self.models.setCurrentIndex(index)

    def add_model(self):
        if self.busy:return
        path,_=QFileDialog.getOpenFileName(self,'Веса модели',str(self.root/'outputs/training'),'PyTorch (*.pt *.pth)')
        if path:
            index=self.models.findData(path)
            if index<0:self.models.addItem(Path(path).name,path);index=self.models.count()-1
            self.models.setCurrentIndex(index)

    def open_folder(self):
        if self.busy:return
        folder=QFileDialog.getExistingDirectory(self,'Папка с частями CardiacUDC',str(Path.home()/'Echo Ai/dataset/cardiacUDC'))
        if folder:self.open_source(folder)

    def open_source(self,path_override=None):
        if self.busy:return
        if isinstance(path_override,(str,Path)):path=str(path_override)
        else:
            path,_=QFileDialog.getOpenFileName(self,'Открыть последовательность',str(Path.home()/'Echo Ai/dataset'),
                'Видео / CardiacUDC (*.mp4 *.avi *.mov *.mkv *.webm *.nii *.nii.gz *.z?? *.change2zip *.zip *.npz *.png *.jpg *.jpeg *.dcm *.dicom)')
        if not path:return
        self.pause();self.start_load(SourceJob(path=path,parent=self))

    def start_load(self,job):
        self.busy=True;self.load_ok=False;self.job=job;self.enable_controls()
        self.statusBar().showMessage('Чтение источника в фоне…')
        job.loaded.connect(self.source_loaded);job.failed.connect(self.show_error);job.finished.connect(self.source_finished);job.start()

    def source_loaded(self,media,archive):
        old_media,old_archive=self.media,self.archive
        self.media,self.archive=media,archive
        if old_media is not None:old_media.close()
        if old_archive is not None and old_archive is not archive:old_archive.close()
        self.series.blockSignals(True);self.series.clear()
        if archive is not None:
            for entry in archive.entries:self.series.addItem(entry.removeprefix('cardiacUDC_dataset/'),entry)
            self.series.setCurrentIndex(self.series.findData(media.entry))
        self.series.blockSignals(False)
        self.slider.blockSignals(True);self.frame_number.blockSignals(True)
        self.slider.setRange(0,media.count-1);self.frame_number.setRange(0,media.count-1)
        self.slider.blockSignals(False);self.frame_number.blockSignals(False)
        if media.fps:self.fps.setValue(media.fps)
        name=getattr(media,'entry',media.path.name)
        self.source_info.setText(f'{media.path}\n{name} · {media.count} кадров. {media.note}')
        self.source_info.setToolTip(str(media.path))
        self.load_ok=True;self.display_frame(0)

    def source_finished(self):
        job=self.job;self.job=None;self.busy=False;self.enable_controls()
        if job:job.deleteLater()
        if self.load_ok:
            self.statusBar().showMessage('Последовательность загружена. Стрелки: кадры; пробел: воспроизведение.')
            if self.auto.isChecked():self.predict(auto=True)

    def select_sequence(self,index):
        if self.busy or self.archive is None:return
        entry=self.series.itemData(index)
        if not entry or (self.media is not None and entry==getattr(self.media,'entry',None)):return
        self.pause();self.start_load(SourceJob(archive=self.archive,entry=entry,parent=self))

    def change_sequence(self,delta):
        if self.busy or self.archive is None:return
        index=max(0,min(self.series.count()-1,self.series.currentIndex()+delta));self.series.setCurrentIndex(index)

    def show_error(self,message):
        self.pause();self.statusBar().showMessage(str(message))
        if self.archive is not None and self.media is not None:
            self.series.blockSignals(True);self.series.setCurrentIndex(self.series.findData(getattr(self.media,'entry',None)));self.series.blockSignals(False)
        QMessageBox.warning(self,'Echo AI',str(message))

    def display_frame(self,index):
        frame=self.media.frame(index)
        self.index=index;self.image=frame;self.result=None
        self.reference=self.media.label_frame(index)
        for widget in (self.slider,self.frame_number):widget.blockSignals(True);widget.setValue(index);widget.blockSignals(False)
        self.position.setText(f'Кадр {index}/{self.media.count-1} · размер {frame.shape[1]}×{frame.shape[0]}')
        self.render();self.enable_controls()

    def seek(self,index):
        if self.busy or self.media is None:return
        try:
            index=max(0,min(int(index),self.media.count-1));self.display_frame(index)
            if self.auto.isChecked():self.predict(auto=True)
        except Exception as exc:self.show_error(exc)

    def step(self,delta):self.pause();self.seek(self.index+delta)

    def pause(self):
        self.timer.stop();self.play_button.setText('▶ Пуск')

    def play(self):
        if self.media is None:return
        if self.timer.isActive():self.pause();return
        if not self.busy and self.index>=self.media.count-1:self.seek(0)
        self.timer.start(max(1,round(1000/self.fps.value())));self.play_button.setText('Пауза')
        if not self.busy and self.auto.isChecked() and self.result is None:self.predict(auto=True)

    def tick(self):
        if self.busy or self.media is None:return
        if self.index>=self.media.count-1:self.pause()
        else:self.seek(self.index+1)

    def toggle_auto(self,enabled):
        if enabled and self.media is not None and not self.busy:self.predict(auto=True)

    def predict(self,checked=False,auto=False):
        if self.busy or self.media is None:return
        path=self.models.currentData()
        if not path:self.show_error('Выберите checkpoint .pt');return
        if not auto:self.pause()
        self.busy=True;self.enable_controls()
        self.statusBar().showMessage('Сегментация в фоне. В режиме модели скорость воспроизведения ограничена скоростью CPU.')
        self.job=SequencePredictionJob(path,self.segmenter,self.media,self.index,self)
        self.job.predicted.connect(self.predicted);self.job.failed.connect(self.show_error)
        self.job.finished.connect(self.prediction_finished);self.job.start()

    def predicted(self,result,segmenter,index):
        if index!=self.index:return
        self.segmenter=segmenter;self.result=result
        info=segmenter.info
        kind=f'ConvLSTM, окно {segmenter.sequence_length}, шаг {segmenter.frame_stride}' if segmenter.temporal else 'U-Net, один кадр'
        indices=result.get('context_indices',[index])
        self.model_info.setText(f'{kind} · эпоха {info.get("epoch")} · {segmenter.path}\nВходные кадры: {", ".join(map(str,indices))}. Состояние ConvLSTM сбрасывается для каждого окна.')
        self.render()

    def prediction_finished(self):
        job=self.job;self.job=None;self.busy=False;self.enable_controls()
        if job:job.deleteLater()
        self.statusBar().showMessage('Предсказание готово. Исходная разметка и веса не менялись.')

    def paint_panel(self,label,mask=None):
        rgb=display_rgb(self.image).copy()
        if mask is not None:
            for k in range(1,5):
                selected=mask==k
                rgb[selected]=np.rint(.55*rgb[selected]+.45*np.asarray(COLORS[k])).astype('uint8')
        rgb=np.ascontiguousarray(rgb)
        image=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy()
        label.setPixmap(QPixmap.fromImage(image).scaled(label.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))

    def render(self,*args):
        if self.image is None:return
        self.paint_panel(self.panels[0]);self.paint_panel(self.panels[2],self.reference)
        self.captions[2].setText('Разметка из файла (без правок)' if self.reference is not None else 'Разметка из файла: нет меток')
        mask=None;title='Предсказание: ещё не рассчитано'
        if self.result:
            controls=self.result.get('controls')
            if controls:
                name=('temporal','single','repeated')[self.mode.currentIndex()]
                mask=controls[name];title=self.mode.currentText()
            else:mask=self.result['mask'];title='U-Net · один кадр'
        self.paint_panel(self.panels[1],mask);self.captions[1].setText(title)

    def resizeEvent(self,event):super().resizeEvent(event);self.render()

    def closeEvent(self,event):
        if self.busy:
            self.pause();self.statusBar().showMessage('Дождитесь завершения загрузки/предсказания перед закрытием.');event.ignore();return
        self.pause()
        if self.media is not None:self.media.close()
        if self.archive is not None:self.archive.close()
        event.accept()


def run(root,source=None,model=None):
    import sys
    app=QApplication.instance() or QApplication(sys.argv);app.setStyle('Fusion')
    window=SequenceViewer(root)
    if model:
        index=window.models.findData(str(Path(model).resolve()))
        if index<0:window.models.addItem(Path(model).name,str(Path(model).resolve()));index=window.models.count()-1
        window.models.setCurrentIndex(index)
    window.show()
    if source:QTimer.singleShot(0,lambda:window.open_source(source))
    return app.exec()
