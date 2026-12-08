"""Read-only full-sequence viewer with native causal ConvLSTM inference."""
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt,QTimer,Signal
from PySide6.QtGui import QImage,QPixmap,QKeySequence,QShortcut
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QLabel,
    QPushButton,QFileDialog,QComboBox,QCheckBox,QSlider,QSpinBox,QDoubleSpinBox,QMessageBox,QSizePolicy,QGridLayout,QGroupBox,QFormLayout)
from .archive_media import is_archive
from .sequence_jobs import SourceJob,SequencePredictionJob
from .media import display_rgb
from .canvas import COLORS
from .workbench_ui import ToolPanel,add_tool_dock,adapt_dock,compact_form,style_window,model_title
from .measurement_panel import MeasurementPanel
from .measurement import Normalization, normalize_mask
from .ui_paths import data_start,data_root,remember_source,choose_data_root


class SequenceViewer(QMainWindow):
    demo_mode_changed=Signal(bool)

    def __init__(self,root,parent=None,embedded=False):
        super().__init__(parent)
        self.embedded=embedded
        if embedded:self.setWindowFlags(Qt.WindowType.Widget)
        elif parent is not None:self.setWindowFlag(Qt.WindowType.Window,True)
        self.root=Path(root);self.media=None;self.archive=None;self.segmenter=None;self.job=None
        self.demo_active=False;self._demo_restore=None;self.prediction_ok=False
        self.busy=False;self.index=0;self.image=None;self.reference=None;self.result=None;self.load_ok=False
        self.setWindowTitle('Echo AI · Последовательности и временные модели')
        self.resize(1280,820);self.setMinimumSize(720,520)
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick)
        self.build();self.scan_models();style_window(self)
        self.shortcuts=[]
        for key,fn in [('Left',lambda:self.step(-1)),('Right',lambda:self.step(1)),('Space',self.play),('F11',lambda:self.set_demo(not self.demo_active)),('Escape',self.exit_demo)]:
            shortcut=QShortcut(QKeySequence(key),self);shortcut.activated.connect(fn);self.shortcuts.append(shortcut)

    def button(self,text,fn,row):
        b=QPushButton(text);b.clicked.connect(fn);row.addWidget(b);return b

    def build(self):
        central=QWidget();self.setCentralWidget(central);layout=QVBoxLayout(central)
        self.normal_header=QWidget();top=QHBoxLayout(self.normal_header);top.setContentsMargins(0,0,0,0)
        self.open_button=self.button('Открыть…',self.open_source,top)
        self.predict_button=self.button('Обработать кадр',self.predict,top);self.predict_button.setProperty('primary',True)
        top.addStretch()
        self.demo_button=self.button('Демонстрация',lambda:self.set_demo(True),top)
        self.tools_button=self.button('Инструменты',lambda:self.tool_dock.setVisible(not self.tool_dock.isVisible()),top)
        self.tools_button.setCheckable(True);self.tools_button.setChecked(True);layout.addWidget(self.normal_header)
        self.demo_header=QWidget();demo=QHBoxLayout(self.demo_header);demo.setContentsMargins(0,0,0,0)
        self.demo_title=QLabel('ECHO AI  /  Демонстрация');demo.addWidget(self.demo_title,1)
        self.demo_normalize=QCheckBox('Нормализация');self.demo_normalize.setChecked(True)
        self.demo_normalize.setToolTip('Крупнейшая область каждого класса, сглаживание и заполнение замкнутых пустот. Радиус и минимум площади — из панели нормализации.')
        self.demo_normalize.toggled.connect(self.render);demo.addWidget(self.demo_normalize)
        self.demo_open_button=self.button('Открыть…',self.open_source,demo)
        self.button('Выйти · Esc',self.exit_demo,demo)
        layout.addWidget(self.demo_header);self.demo_header.hide()
        self.summary=QLabel('Откройте видео или часть архива. Модель и настройки — в панели инструментов.')
        self.summary.setWordWrap(True);layout.addWidget(self.summary)
        self.panel_host=QWidget();self.panel_grid=QGridLayout(self.panel_host);self.panel_grid.setContentsMargins(0,0,0,0)
        self.panels=[];self.captions=[];self.panel_boxes=[]
        for title in ['Исходный кадр','Результат модели','Разметка из файла']:
            wrapper=QWidget();box=QVBoxLayout(wrapper);box.setContentsMargins(0,0,0,0)
            caption=QLabel(title);caption.setAlignment(Qt.AlignmentFlag.AlignCenter);box.addWidget(caption)
            label=QLabel('Откройте последовательность');label.setMinimumSize(160,120)
            label.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter);label.setStyleSheet('background:#080f1a;color:#a9bacf;border-radius:6px;')
            box.addWidget(label,1);self.panels.append(label);self.captions.append(caption);self.panel_boxes.append(wrapper)
        layout.addWidget(self.panel_host,1)
        self.legend=QLabel('1 · зелёный    2 · жёлтый    3 · синий    4 · розовый')
        self.legend.setWordWrap(True);layout.addWidget(self.legend)
        controls=QHBoxLayout()
        self.previous=self.button('Назад',lambda:self.step(-1),controls);self.previous.setToolTip('Предыдущий кадр · ←')
        self.play_button=self.button('Пуск',self.play,controls)
        self.next=self.button('Вперёд',lambda:self.step(1),controls);self.next.setToolTip('Следующий кадр · →')
        self.slider=QSlider(Qt.Orientation.Horizontal);self.slider.valueChanged.connect(self.seek)
        self.slider.sliderPressed.connect(self.pause);controls.addWidget(self.slider,1)
        self.frame_number=QSpinBox();self.frame_number.setRange(0,0);self.frame_number.valueChanged.connect(self.seek);controls.addWidget(self.frame_number)
        layout.addLayout(controls)
        self.position=QLabel('Кадр не выбран');layout.addWidget(self.position)
        self.side_tools=ToolPanel()
        source_page=self.side_tools.add_page('Источник')
        self.folder_button=self.button('Папка CardiacUDC…',self.open_folder,source_page)
        self.series=QComboBox();self.series.setEditable(True);self.series.setMinimumWidth(0)
        self.series.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon);self.series.setMinimumContentsLength(12)
        self.series.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.series.completer().setFilterMode(Qt.MatchFlag.MatchContains);self.series.completer().setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.series.currentIndexChanged.connect(self.select_sequence);source_page.addWidget(self.series)
        row=QHBoxLayout();self.previous_sequence=self.button('Запись −',lambda:self.change_sequence(-1),row)
        self.next_sequence=self.button('Запись +',lambda:self.change_sequence(1),row);source_page.addLayout(row)
        self.source_info=QLabel('Выберите видео, NIfTI или любую часть .z01–.z06. Части архива должны лежать рядом.')
        self.source_info.setWordWrap(True);self.source_info.setTextFormat(Qt.TextFormat.PlainText);source_page.addWidget(self.source_info)
        self.data_folder=QLabel(str(data_root()));self.data_folder.setWordWrap(True)
        source_page.addWidget(QLabel('Папка данных'));source_page.addWidget(self.data_folder)
        self.button('Изменить папку данных…',self.choose_data_folder,source_page);source_page.addStretch()
        model_page=self.side_tools.add_page('Модель')
        self.models=QComboBox();self.models.setMinimumWidth(0)
        self.models.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon);self.models.setMinimumContentsLength(12)
        model_page.addWidget(self.models)
        self.add_button=self.button('Выбрать веса .pt…',self.add_model,model_page)
        self.refresh_button=self.button('Обновить список',self.scan_models,model_page)
        self.auto=QCheckBox('Обрабатывать при переходе');self.auto.toggled.connect(self.toggle_auto);model_page.addWidget(self.auto)
        self.mode=QComboBox();self.mode.addItems(['ConvLSTM','Один кадр без LSTM','Повтор последнего кадра'])
        self.mode.currentIndexChanged.connect(self.render);model_page.addWidget(self.mode)
        self.model_info=QLabel('Выберите модель. Обработка запускается по кнопке; во время вычисления перемотка недоступна.')
        self.model_info.setWordWrap(True);self.model_info.setTextFormat(Qt.TextFormat.PlainText);model_page.addWidget(self.model_info);model_page.addStretch()
        view_page=self.side_tools.add_page('Отображение и показ')
        self.layout_mode=QComboBox();self.layout_mode.addItems(['Сравнение','Только результат','С разметкой из файла'])
        self.layout_mode.currentIndexChanged.connect(self.arrange_panels);view_page.addWidget(self.layout_mode)
        self.mask_visible=QCheckBox('Показывать маску');self.mask_visible.setChecked(True);self.mask_visible.toggled.connect(self.render);view_page.addWidget(self.mask_visible)
        view_page.addWidget(QLabel('Прозрачность маски'))
        self.opacity=QSlider(Qt.Orientation.Horizontal);self.opacity.setRange(0,100);self.opacity.setValue(45)
        self.opacity.valueChanged.connect(self.render);view_page.addWidget(self.opacity)
        self.loop=QCheckBox('Повторять видео');self.loop.setChecked(True);view_page.addWidget(self.loop)
        form=QFormLayout();compact_form(form)
        self.fps=QDoubleSpinBox();self.fps.setRange(.5,120);self.fps.setValue(25);self.fps.setDecimals(1)
        self.fps.valueChanged.connect(lambda v:self.timer.setInterval(max(1,round(1000/v))))
        form.addRow('Скорость просмотра, FPS',self.fps);view_page.addLayout(form)
        note=QLabel('F11 — демонстрация, Esc — выход, пробел — пуск/пауза.\nНормализация масок доступна в разделе измерений. Отсутствие разметки не подтверждает отсутствие сердца.\nВ режиме модели скорость показа ограничена временем обработки кадра.')
        note.setWordWrap(True);view_page.addWidget(note);view_page.addStretch()
        measurement_page=self.side_tools.add_page('Измерения и нормализация')
        self.measurement_panel=MeasurementPanel();measurement_page.addWidget(self.measurement_panel);measurement_page.addStretch()
        self.measurement_panel.changed.connect(self.render)
        self.tool_dock=add_tool_dock(self,self.side_tools)
        self.tool_dock.visibilityChanged.connect(self.tools_button.setChecked)
        self.side_tools.navigation.setCurrentIndex(1)
        self.models.currentIndexChanged.connect(self.model_changed)
        self.arrange_panels();self.enable_controls()
        self.statusBar().showMessage('Готово · исходные файлы не изменяются')

    def choose_data_folder(self):
        folder=choose_data_root(self)
        if folder:self.data_folder.setText(str(folder))

    def model_changed(self,*args):
        if self.busy:return
        self.result=None
        self.model_info.setText('Модель выбрана. Нажмите «Обработать кадр» или включите демонстрацию.')
        self.models.setToolTip(str(self.models.currentData() or ''))
        self.render();self.enable_controls()

    def select_model(self,path):
        if self.busy:return
        path=str(Path(path).resolve());index=self.models.findData(path)
        if index<0:self.models.addItem(Path(path).name,path);index=self.models.count()-1
        self.models.setCurrentIndex(index)

    def arrange_panels(self,*args):
        if not hasattr(self,'layout_mode'):return
        selected=[1] if self.layout_mode.currentIndex()==1 else [0,1,2] if self.layout_mode.currentIndex()==2 else [0,1]
        while self.panel_grid.count():self.panel_grid.takeAt(0)
        columns=1 if self.panel_host.width()<600 else 2 if self.panel_host.width()<1050 else len(selected)
        for i,wrapper in enumerate(self.panel_boxes):wrapper.setVisible(i in selected)
        for n,i in enumerate(selected):self.panel_grid.addWidget(self.panel_boxes[i],n//columns,n%columns)
        self.render()

    def exit_demo(self):self.set_demo(False)

    def set_demo(self,enabled):
        enabled=bool(enabled)
        if enabled==self.demo_active:return
        self.pause()
        host=self.window()
        if enabled:
            self._demo_restore=dict(dock=not self.tool_dock.isHidden(),auto=self.auto.isChecked(),mode=self.mode.currentIndex(),
                                    layout=self.layout_mode.currentIndex(),fullscreen=host.isFullScreen(),geometry=host.saveGeometry())
            self.demo_active=True
            if not self.busy:self.segmenter=None
            self.tool_dock.hide();self.normal_header.hide();self.demo_header.show();self.statusBar().hide()
            self.mode.setCurrentIndex(0);self.layout_mode.setCurrentIndex(0)
            self.auto.blockSignals(True);self.auto.setChecked(bool(self.models.currentData()));self.auto.blockSignals(False)
            self.demo_mode_changed.emit(True)
            host.showFullScreen()
            self.render()
            if self.media is not None:self.play()
        else:
            self.demo_active=False
            previous=self._demo_restore;self._demo_restore=None
            self.normal_header.show();self.demo_header.hide();self.statusBar().show()
            if previous:
                self.auto.blockSignals(True);self.auto.setChecked(previous['auto']);self.auto.blockSignals(False)
                self.mode.setCurrentIndex(previous['mode']);self.layout_mode.setCurrentIndex(previous['layout'])
                if not previous['fullscreen']:host.showNormal();host.restoreGeometry(previous['geometry'])
                self.tool_dock.setVisible(previous['dock'])
            self.demo_mode_changed.emit(False)
            self.render()
        self.enable_controls()

    def enable_controls(self):
        free=not self.busy;have=self.media is not None
        for widget in (self.open_button,self.demo_open_button,self.folder_button,self.models,self.add_button,self.refresh_button,self.auto):widget.setEnabled(free)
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
        for folder in ['outputs/training/unet3d','outputs/training/temporal','outputs/training/experiments','outputs/training/multiclass','outputs/training/binary','models']:
            root=self.root/folder
            for p in root.rglob('*.pt'):
                if p.name not in ('best.pt','last.pt') and folder!='models':continue
                paths.append(p)
        paths=sorted(set(paths),key=lambda p:('unet3d' not in p.parts,'temporal' not in p.parts,-p.stat().st_mtime))
        self.models.blockSignals(True);self.models.clear()
        for p in paths:
            self.models.addItem(model_title(p),str(p))
            self.models.setItemData(self.models.count()-1,str(p),Qt.ItemDataRole.ToolTipRole)
        if previous:
            index=self.models.findData(previous)
            if index<0:self.models.addItem(Path(previous).name,previous);index=self.models.count()-1
            self.models.setCurrentIndex(index)
        self.models.blockSignals(False)
        if previous!=self.models.currentData():self.model_changed()

    def add_model(self):
        if self.busy:return
        path,_=QFileDialog.getOpenFileName(self,'Веса модели',str(self.root/'outputs/training'),'PyTorch (*.pt *.pth)')
        if path:
            index=self.models.findData(path)
            if index<0:self.models.addItem(Path(path).name,path);index=self.models.count()-1
            self.models.setCurrentIndex(index)

    def open_folder(self):
        if self.busy:return
        folder=QFileDialog.getExistingDirectory(self,'Папка с частями CardiacUDC',str(data_start()))
        if folder:self.open_source(folder)

    def open_source(self,path_override=None):
        if self.busy:return
        if isinstance(path_override,(str,Path)):path=str(path_override)
        else:
            path,_=QFileDialog.getOpenFileName(self,'Открыть последовательность',str(data_start()),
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
        self.measurement_panel.source_spacing(media.spacing)
        self.measurement_panel.set_input(None)
        remember_source(media.path)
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
        self.summary.setText(f'{Path(name).name} · {media.count} кадров')
        for panel in self.panels:panel.clear();panel.setText('Загрузка кадра…')
        self.load_ok=True;self.display_frame(0)

    def source_finished(self):
        job=self.job;self.job=None;self.busy=False;self.enable_controls()
        if job:job.deleteLater()
        if self.load_ok:
            self.statusBar().showMessage('Последовательность загружена. Стрелки: кадры; пробел: воспроизведение.')
            if self.auto.isChecked():self.predict(auto=True)
            if self.demo_active:self.play()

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
        if self.demo_active and self.auto.isChecked():self.position.setText(f'Обработка кадра {index}…')
        else:self.render()
        self.enable_controls()

    def seek(self,index):
        if self.busy or self.media is None:return
        try:
            index=max(0,min(int(index),self.media.count-1));self.display_frame(index)
            if self.auto.isChecked():self.predict(auto=True)
        except Exception as exc:self.show_error(exc)

    def step(self,delta):self.pause();self.seek(self.index+delta)

    def pause(self):
        self.timer.stop();self.play_button.setText('Пуск')

    def play(self):
        if self.media is None:return
        if self.timer.isActive():self.pause();return
        if not self.busy and self.index>=self.media.count-1:self.seek(0)
        self.timer.start(max(1,round(1000/self.fps.value())));self.play_button.setText('Пауза')
        if not self.busy and self.auto.isChecked() and self.result is None:self.predict(auto=True)

    def tick(self):
        if self.busy or self.media is None:return
        if self.index>=self.media.count-1:
            if self.demo_active and self.loop.isChecked():self.seek(0)
            else:self.pause()
        else:self.seek(self.index+1)

    def toggle_auto(self,enabled):
        if enabled and self.media is not None and not self.busy:self.predict(auto=True)

    def predict(self,checked=False,auto=False):
        if self.busy or self.media is None:return
        path=self.models.currentData()
        if not path:self.show_error('Выберите checkpoint .pt');return
        if not auto:self.pause()
        self.busy=True;self.prediction_ok=False;self.enable_controls()
        self.statusBar().showMessage('Сегментация в фоне. В режиме модели скорость воспроизведения ограничена скоростью CPU.')
        self.job=SequencePredictionJob(path,self.segmenter,self.media,self.index,self,freeze_checkpoint=self.demo_active)
        self.job.predicted.connect(self.predicted);self.job.failed.connect(self.show_error)
        self.job.finished.connect(self.prediction_finished);self.job.start()

    def predicted(self,result,segmenter,index):
        if index!=self.index:return
        self.segmenter=segmenter;self.result=result;self.prediction_ok=True
        self.position.setText(f'Кадр {index}/{self.media.count-1} · размер {self.image.shape[1]}×{self.image.shape[0]}')
        info=segmenter.info
        name=segmenter.info.get('model_name','ConvLSTM' if segmenter.temporal else 'U-Net')
        self.mode.blockSignals(True);self.mode.setItemText(0,name)
        self.mode.setItemText(1,'Один кадр (T=1)' if name=='3D U-Net' else 'Один кадр без LSTM');self.mode.blockSignals(False)
        kind=f'{name}, окно {segmenter.sequence_length}, шаг {segmenter.frame_stride}' if segmenter.temporal else 'U-Net, один кадр'
        if result.get('input_mode')=='repeated_frame':kind=f'{name} · повтор снимка ×{segmenter.sequence_length}'
        indices=result.get('context_indices',[index])
        self.model_info.setText(f'{kind} · эпоха {info.get("epoch")}\nКадры: {", ".join(map(str,indices))}')
        if result.get('input_mode')=='repeated_frame':self.model_info.setText(self.model_info.text()+'\nРеальной истории движения нет.')
        self.model_info.setToolTip(str(segmenter.path))
        self.demo_title.setText(f'ECHO AI  /  {kind}  /  эпоха {info.get("epoch")}')
        self.render()

    def prediction_finished(self):
        job=self.job;self.job=None;self.busy=False;self.enable_controls()
        if job:job.deleteLater()
        if self.prediction_ok:self.statusBar().showMessage('Предсказание готово')
        else:self.render()

    def paint_panel(self,label,mask=None):
        rgb=display_rgb(self.image).copy()
        if mask is not None:
            for k in range(1,5):
                selected=mask==k
                alpha=self.opacity.value()/100
                rgb[selected]=np.rint((1-alpha)*rgb[selected]+alpha*np.asarray(COLORS[k])).astype('uint8')
        rgb=np.ascontiguousarray(rgb)
        image=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy()
        label.setPixmap(QPixmap.fromImage(image).scaled(label.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))

    def render(self,*args):
        if self.image is None:return
        if self.demo_active and self.busy and not self.prediction_ok:return
        self.paint_panel(self.panels[0]);self.paint_panel(self.panels[2],self.reference)
        self.captions[2].setText('Разметка из файла (без правок)' if self.reference is not None else 'Разметка из файла: нет меток')
        mask=None;title='Предсказание: ещё не рассчитано'
        if self.result:
            controls=self.result.get('controls')
            if controls:
                name=('temporal','single','repeated')[self.mode.currentIndex()]
                mask=controls[name];title=self.mode.currentText()
            else:
                mask=self.result['mask']
                title=self.segmenter.info.get('model_name','ConvLSTM') if self.segmenter is not None and self.segmenter.temporal else 'U-Net · один кадр'
        if self.result and self.result.get('input_mode')=='repeated_frame' and self.mode.currentIndex()!=1:
            title=f"{self.segmenter.info.get('model_name','ConvLSTM')} · повтор снимка ×{self.segmenter.sequence_length}"
        context=dict(source=str(self.media.path),archive_entry=getattr(self.media,'entry',None),frame_index=self.index,
                     timestamp_seconds=self.index/self.media.fps if self.media.fps else None,
                     model=self.segmenter.info if self.segmenter else None,comparison_mode=title,
                     input_mode=self.result.get('input_mode') if self.result else None,
                     context_indices=self.result.get('context_indices') if self.result else None,
                     history_available=self.result.get('history_available') if self.result else None,
                     repeated_frame_count=self.result.get('repeated_frame_count') if self.result else None) if self.media else {}
        from .measurement import class_labels
        self.legend.setText("    ".join(f"{k} · {name} · " + ["зелёный", "жёлтый", "синий", "розовый"][k-1] for k, name in class_labels(context.get("model")).items()))
        processed=self.measurement_panel.set_input(mask,context=context)
        if self.demo_active and mask is not None:
            # Independent of hidden measurement switches; raw predictions stay intact.
            if self.demo_normalize.isChecked():
                settings=self.measurement_panel.options()
                mask=normalize_mask(mask,Normalization(True,True,settings.radius,settings.min_area,True))
                title+=' · нормализовано'
            else:title+=' · исходная маска'
        elif self.measurement_panel.measure_mode.isChecked() and mask is not None:
            mask=processed
            title+=' · '+('нормализовано' if self.measurement_panel.options().enabled and self.measurement_panel.preview.currentIndex()==0 else 'исходная маска')
        if not self.mask_visible.isChecked():mask=None
        self.paint_panel(self.panels[1],mask);self.captions[1].setText(title)

    def resizeEvent(self,event):
        super().resizeEvent(event);adapt_dock(self);self.arrange_panels()

    def closeEvent(self,event):
        if self.busy:
            self.pause();self.statusBar().showMessage('Дождитесь завершения загрузки/предсказания перед закрытием.');event.ignore();return
        self.pause()
        if self.demo_active:self.set_demo(False)
        if self.media is not None:self.media.close()
        if self.archive is not None:self.archive.close()
        self.media=self.archive=self.image=self.reference=self.result=None
        self.measurement_panel.set_input(None)
        self.series.blockSignals(True);self.series.clear();self.series.blockSignals(False)
        for panel in self.panels:panel.clear();panel.setText('Откройте последовательность')
        self.summary.setText('Откройте видео или часть архива.');self.enable_controls()
        event.accept()


def run(root,source=None,model=None):
    import sys
    from .window import Window
    app=QApplication.instance() or QApplication(sys.argv);app.setStyle('Fusion')
    window=Window(root);window.open_sequence_viewer();viewer=window.sequence_window
    if model:viewer.select_model(model)
    window.show()
    if source:QTimer.singleShot(0,lambda:viewer.open_source(source))
    return app.exec()
