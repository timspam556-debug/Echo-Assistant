"""Video context and frame annotation. Playback never changes the annotation target."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile
import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QImage, QPixmap, QFont, QFontDatabase
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QSpinBox, QComboBox, QCheckBox, QSplitter,
    QFileDialog, QInputDialog, QMessageBox, QListWidget)


def atomic_json(path, value):
    pending = path.with_suffix('.json.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    pending.replace(path)


def guarded(fn):
    def wrapped(self, *args):
        try:
            return fn(self, *args[:fn.__code__.co_argcount - 1])
        except Exception as exc:
            self.timer.stop()
            QMessageBox.critical(self, 'Ошибка', str(exc))
    return wrapped


class VideoEditor(QMainWindow):
    def __init__(self, canvas_type, parent=None):
        super().__init__(parent)
        font_path = Path(os.environ.get('WINDIR', r'C:\Windows'))/'Fonts/segoeui.ttf'
        if font_path.is_file():
            QFontDatabase.addApplicationFont(str(font_path))
        self.setFont(QFont('Segoe UI', 10))
        self.setWindowTitle('Echo AI — Разметка видео')
        self.resize(1450, 900)
        self.prediction_worker = None
        self.cap = None
        self.project = None
        self.state = None
        self.selected = None
        self.frame = 0
        self.dirty = False
        self.selected_image = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.canvas = canvas_type()
        self.canvas.changed.connect(self.changed)
        self.setup()

    def open_live_dataset(self):
        from live_dataset import LiveDataset
        self.live_window = LiveDataset()
        self.live_window.show()

    def open_sequence_viewer(self):
        import sys
        repo=Path(__file__).resolve().parents[2]
        if str(repo/'src') not in sys.path:sys.path.insert(0,str(repo/'src'))
        from echo_ai.gui.sequence_viewer import SequenceViewer
        if not hasattr(self,'sequence_window'):self.sequence_window=SequenceViewer(repo)
        self.sequence_window.show();self.sequence_window.raise_()

    def setup(self):
        root = QWidget(); self.setCentralWidget(root); layout = QVBoxLayout(root)
        top = QHBoxLayout()
        for name, fn in [('Просмотр последовательностей', self.open_sequence_viewer), ('Живой датасет', self.open_live_dataset), ('Открыть видео / новый проект', self.new_project), ('Продолжить проект', self.open_project),
                         ('Предложить кадры', self.suggest_frames), ('Сохранить', self.save_clicked), ('Экспорт принятых', self.export)]:
            b = QPushButton(name); b.clicked.connect(fn); top.addWidget(b)
        layout.addLayout(top)
        hint = QLabel('Слева — видео для понимания движения. Справа — фиксированный кадр для разметки. Воспроизведение не меняет маску.')
        hint.setWordWrap(True); layout.addWidget(hint)
        split = QSplitter();layout.addWidget(split,1)
        left = QWidget(); lv = QVBoxLayout(left)
        self.video_label = QLabel('Откройте видео');self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(440,330);self.video_label.setStyleSheet('background:#151b22;color:white;')
        lv.addWidget(self.video_label,1)
        self.position = QLabel('Кадр —');self.position.setWordWrap(True);lv.addWidget(self.position)
        self.slider = QSlider(Qt.Orientation.Horizontal);self.slider.valueChanged.connect(self.seek);lv.addWidget(self.slider)
        controls = QHBoxLayout()
        for label,fn in [('Назад на кадр',lambda:self.seek(self.frame-1)),('Пуск / Пауза',self.play),('Вперёд на кадр',lambda:self.seek(self.frame+1))]:
            b=QPushButton(label);b.clicked.connect(fn);controls.addWidget(b)
        self.speed=QComboBox();self.speed.addItems(['0.25×','0.5×','1×']);self.speed.setCurrentIndex(1);self.speed.currentIndexChanged.connect(self.update_speed);controls.addWidget(self.speed)
        lv.addLayout(controls)
        loopbar=QHBoxLayout();self.loop=QCheckBox('Цикл вокруг кадра разметки');self.loop.setChecked(True);loopbar.addWidget(self.loop)
        self.radius=QSpinBox();self.radius.setRange(1,150);self.radius.setValue(15);loopbar.addWidget(QLabel('± кадров'));loopbar.addWidget(self.radius);lv.addLayout(loopbar)
        pick=QPushButton('Размечать показанный кадр →');pick.clicked.connect(self.select_frame);lv.addWidget(pick)
        self.records=QListWidget();self.records.setMaximumHeight(150);self.records.itemClicked.connect(self.open_record);lv.addWidget(self.records)
        split.addWidget(left)
        right=QWidget();rv=QVBoxLayout(right)
        self.target=QLabel('Кадр разметки не выбран');self.target.setWordWrap(True);rv.addWidget(self.target)
        modelbar=QHBoxLayout()
        self.model_picker=QComboBox();self.model_picker.setMinimumWidth(280)
        repo=Path(__file__).resolve().parents[2]
        default=repo/'outputs/training/multiclass/20261116_203239_381600/best.pt'
        paths=[default] if default.is_file() else []
        for branch in ['outputs/training/multiclass','outputs/training/experiments','outputs/training/temporal','models']:
            paths.extend(p for p in sorted((repo/branch).rglob('best.pt')) if p not in paths)
        for p in paths:self.model_picker.addItem(p.parent.name+' / best.pt',str(p))
        modelbar.addWidget(self.model_picker,1)
        choose=QPushButton('Выбрать веса…');choose.clicked.connect(self.choose_prediction_model);modelbar.addWidget(choose)
        self.predict_button=QPushButton('Предсказать маску');self.predict_button.clicked.connect(self.predict_mask);modelbar.addWidget(self.predict_button)
        rv.addLayout(modelbar)
        bar=QHBoxLayout();self.classes=QComboBox();self.classes.addItems(['Ластик / фон', 'Красный — ЛЖ', 'Синий — ЛП', 'Фиолетовый — ПП', 'Зелёный — ПЖ']);self.classes.setCurrentIndex(1)
        self.classes.currentIndexChanged.connect(lambda v:setattr(self.canvas,'cls',v));bar.addWidget(self.classes)
        self.brush=QSpinBox();self.brush.setRange(1,150);self.brush.setValue(10);self.brush.valueChanged.connect(lambda v:setattr(self.canvas,'brush',v));bar.addWidget(QLabel('Кисть'));bar.addWidget(self.brush)
        for name,fn in [('Отмена',self.canvas.undo),('Повтор',self.canvas.redo)]:
            b=QPushButton(name);b.clicked.connect(fn);bar.addWidget(b)
        rv.addLayout(bar)
        alpha=QHBoxLayout();show=QCheckBox('Показать маску');show.setChecked(True);show.toggled.connect(self.overlay);alpha.addWidget(show)
        opacity=QSlider(Qt.Orientation.Horizontal);opacity.setRange(0,255);opacity.setValue(110);opacity.valueChanged.connect(self.opacity);alpha.addWidget(QLabel('Наложение'));alpha.addWidget(opacity);rv.addLayout(alpha)
        rv.addWidget(self.canvas,1)
        self.background=QCheckBox('Пустой кадр: подтверждаю отсутствие целевых структур');rv.addWidget(self.background)
        statusbar=QHBoxLayout()
        for name,status in [('Принять','accepted'),('Неопределённый','uncertain'),('Отклонить','rejected')]:
            b=QPushButton(name);b.clicked.connect(lambda checked=False,s=status:self.set_status(s));statusbar.addWidget(b)
        rv.addLayout(statusbar);split.addWidget(right);split.setSizes([650,750])
        for shortcut,fn in [('Space',self.play),('Left',lambda:self.seek(self.frame-1)),('Right',lambda:self.seek(self.frame+1)),
                            ('Ctrl+S',self.save_clicked),('Ctrl+Z',self.canvas.undo),('Ctrl+Y',self.canvas.redo),('Ctrl+Return',self.select_frame)]:
            a=QAction(self);a.setShortcut(shortcut);a.triggered.connect(fn);self.addAction(a)
        self.statusBar().showMessage('Пробел: видео · ←/→: соседний кадр · Ctrl+Enter: выбрать кадр · Ctrl+S: сохранить · кисть/масштаб как в редакторе')

    def choose_prediction_model(self):
        path,_=QFileDialog.getOpenFileName(self,'Пяти-классовая модель','', 'Веса (*.pt)',options=QFileDialog.Option.DontUseNativeDialog)
        if path:
            index=self.model_picker.findData(path)
            if index<0:self.model_picker.addItem(Path(path).parent.name+' / '+Path(path).name,path);index=self.model_picker.count()-1
            self.model_picker.setCurrentIndex(index)

    @guarded
    def predict_mask(self):
        if self.selected is None:
            QMessageBox.information(self,'Выберите кадр','Сначала нажмите «Размечать показанный кадр».');return
        if self.prediction_worker is not None:return
        path=self.model_picker.currentData()
        if not path:raise ValueError('Выберите файл модели .pt')
        self.timer.stop();self.save_current()
        from annotation_prediction import PredictionWorker
        self.prediction_context=(self.project,self.selected,str(path))
        worker=PredictionWorker(path,self.selected_image,self,video_path=self.state['video'],frame_index=self.selected)
        self.prediction_worker=worker
        worker.predicted.connect(self.apply_prediction)
        worker.failed.connect(self.prediction_error)
        worker.finished.connect(self.prediction_finished)
        self.centralWidget().setEnabled(False)
        self.statusBar().showMessage('Модель размечает выбранный кадр…')
        worker.start()

    @guarded
    def apply_prediction(self,mask):
        project,index,path=self.prediction_context
        if self.project!=project or self.selected!=index:return
        if mask.shape!=self.canvas.mask.shape or not np.isin(mask,range(5)).all():raise ValueError('Неверная маска модели')
        self.canvas.history.append(self.canvas.mask.copy())
        self.canvas.history=self.canvas.history[-20:];self.canvas.redo_stack.clear()
        self.canvas.mask=mask.copy();self.canvas.update()
        record=self.state['records'][str(index)]
        record['model_draft_checkpoint']=path
        self.changed()
        self.statusBar().showMessage('Черновик сохранён. Исправьте маску и нажмите «Принять». Ctrl+Z возвращает прежнюю маску.')

    def prediction_error(self,message):
        QMessageBox.critical(self,'Ошибка предсказания',message)

    def prediction_finished(self):
        worker=self.prediction_worker;self.prediction_worker=None
        self.centralWidget().setEnabled(True)
        if worker:worker.deleteLater()

    def overlay(self,v):self.canvas.overlay=v;self.canvas.update()
    def opacity(self,v):self.canvas.opacity=v;self.canvas.update()

    @guarded
    def suggest_frames(self):
        from video_candidates import CandidateDialog, CandidatePool
        self.timer.stop();self.save_current()
        if not hasattr(self, 'candidate_pool'):
            self.candidate_pool = CandidatePool()
        folder = Path(self.state['video']).parent if self.state else Path.home()/'Echo Ai/dataset/Video_Without_Mask'
        excluded = set()
        if self.state:
            excluded = {(str(Path(self.state['video']).resolve()), int(k)) for k in self.state['records']}
        dialog = CandidateDialog(self, folder, self.candidate_pool, excluded)
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, dialog.refresh)
        if dialog.exec() and dialog.selection:
            self.use_candidate(*dialog.selection)

    def use_candidate(self, video, index):
        video = video.resolve()
        if self.state is None or Path(self.state['video']).resolve() != video:
            default = Path.home()/'Echo Ai/dataset/video_annotations'/video.stem
            dest, ok = QInputDialog.getText(self, 'Проект для выбранного видео',
                'Папка правок: существующий проект продолжится, новая папка создастся:', text=str(default))
            if not ok or not dest.strip():return
            folder = Path(dest.strip().strip('"')).resolve()
            if (folder/'project.json').is_file():
                state = json.loads((folder/'project.json').read_text(encoding='utf-8'))
                if Path(state['video']).resolve() != video:
                    raise ValueError('Эта папка проекта относится к другому видео. Выберите отдельную папку.')
                self.load_project(folder/'project.json')
            else:
                self.create_project(video,folder)
        self.seek(index);self.select_frame()

    @guarded
    def new_project(self):
        self.timer.stop()
        path,_=QFileDialog.getOpenFileName(self,'Выберите видео',str(Path.home()/'Echo Ai/dataset/Video_Without_Mask'),'Видео (*.mp4 *.avi *.mov *.mkv)',options=QFileDialog.Option.DontUseNativeDialog)
        if not path:return
        default=Path.home()/'Echo Ai/dataset/video_annotations'/Path(path).stem
        dest,ok=QInputDialog.getText(self,'Папка проекта','Путь к новой папке правок (создаётся автоматически):',text=str(default))
        if not ok or not dest.strip():return
        self.create_project(Path(path),Path(dest.strip().strip('"')))

    def create_project(self,video,folder):
        self.save_current()
        video=video.resolve();folder=folder.resolve()
        if folder.exists() and any(folder.iterdir()):raise ValueError('Папка непустая. Для существующего проекта нажмите «Продолжить проект».')
        cap=cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened():raise ValueError('Видео не открывается')
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS))
            if count<1 or not np.isfinite(fps) or fps<=0:raise ValueError('Не удалось определить FPS/число кадров')
            state=dict(version=1,video=str(video),video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                       frames=count,fps=fps,records={})
            folder.mkdir(parents=True,exist_ok=True);(folder/'masks').mkdir(exist_ok=True)
            atomic_json(folder/'project.json',state)
        finally:cap.release()
        self.load_project(folder/'project.json')

    @guarded
    def open_project(self):
        self.timer.stop()
        path,_=QFileDialog.getOpenFileName(self,'Открыть проект','', 'Проект (project.json)',options=QFileDialog.Option.DontUseNativeDialog)
        if path:self.load_project(Path(path))

    def load_project(self,path):
        self.save_current();self.timer.stop()
        state=json.loads(path.read_text(encoding='utf-8'));video=Path(state['video'])
        if state.get('version')!=1:raise ValueError('Неизвестная версия проекта')
        if hashlib.sha256(video.read_bytes()).hexdigest()!=state['video_sha256']:raise ValueError('Исходное видео изменилось')
        for k,r in state['records'].items():
            if not k.isdigit() or not 0<=int(k)<state['frames'] or r['status'] not in ('unreviewed','accepted','uncertain','rejected'):raise ValueError('Некорректная запись проекта')
        cap=cv2.VideoCapture(str(video))
        if not cap.isOpened():raise ValueError('Видео не открывается')
        if self.cap:self.cap.release()
        self.cap=cap;self.state=state;self.project=path.parent;self.selected=None;self.selected_image=None;self.dirty=False
        self.canvas.image=None;self.canvas.mask=None;self.canvas.history.clear();self.canvas.redo_stack.clear();self.canvas.update();self.target.setText('Кадр разметки не выбран')
        self.slider.blockSignals(True);self.slider.setRange(0,state['frames']-1);self.slider.blockSignals(False)
        self.seek(0);self.refresh()

    def decode(self,index):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=self.cap.read()
        if not ok:raise ValueError(f'Не удалось прочитать кадр {index}')
        return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

    @guarded
    def seek(self,index):
        if self.cap is None:return
        index=max(0,min(int(index),self.state['frames']-1));rgb=self.decode(index);self.frame=index
        h,w=rgb.shape[:2];q=QImage(rgb.data,w,h,w*3,QImage.Format.Format_RGB888).copy()
        self.video_label.setPixmap(QPixmap.fromImage(q).scaled(self.video_label.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
        self.slider.blockSignals(True);self.slider.setValue(index);self.slider.blockSignals(False)
        self.position.setText(f'Видео: кадр {index} / {self.state["frames"]-1} · {index/self.state["fps"]:.2f} с · {Path(self.state["video"]).name}')

    def update_speed(self):
        if self.state and self.timer.isActive():
            self.timer.setInterval(max(1,round(1000/(self.state['fps']*[.25,.5,1][self.speed.currentIndex()]))))

    def play(self):
        if self.cap is None:return
        if self.timer.isActive():self.timer.stop()
        else:self.timer.start(max(1,round(1000/(self.state['fps']*[.25,.5,1][self.speed.currentIndex()]))))

    def tick(self):
        lo,hi=0,self.state['frames']-1
        if self.loop.isChecked() and self.selected is not None:
            lo=max(0,self.selected-self.radius.value());hi=min(hi,self.selected+self.radius.value())
        self.seek(lo if self.frame<lo or self.frame>=hi else self.frame+1)

    @guarded
    def select_frame(self):
        if self.cap is None:return
        self.timer.stop();self.save_current()
        index=self.frame;rgb=self.decode(index);mask_path=self.project/'masks'/f'{index:06d}.png'
        mask=np.zeros(rgb.shape[:2],np.uint8)
        if mask_path.exists():
            with Image.open(mask_path) as im:mask=np.asarray(im).copy()
            if mask.shape!=rgb.shape[:2] or not np.isin(mask,range(5)).all():raise ValueError('Некорректная маска')
        record=self.state['records'].get(str(index), {})
        if record.get('mask_file'):
            candidate=(self.project/record['mask_file']).resolve()
            if not candidate.is_relative_to(self.project.resolve()):raise ValueError('Mask outside project')
            with Image.open(candidate) as im:mask=np.asarray(im).copy()
            if mask.shape!=rgb.shape[:2] or not np.isin(mask,range(5)).all():raise ValueError('Invalid mask')
        self.selected=index;self.selected_image=rgb;self.canvas.set_data(Image.fromarray(rgb),mask)
        record=self.state['records'].setdefault(str(index),dict(status='unreviewed',empty_confirmed=False))
        self.background.setChecked(record.get('empty_confirmed',False));self.dirty=True;self.save_current()
        self.target.setText(f'РАЗМЕЧАЕТСЯ КАДР {index} · {index/self.state["fps"]:.2f} с (не меняется при просмотре видео)')

    @guarded
    def open_record(self,item):
        self.seek(int(item.data(Qt.ItemDataRole.UserRole)));self.select_frame()

    @guarded
    def changed(self):
        if self.selected is None:return
        record=self.state['records'][str(self.selected)];record['status']='unreviewed';record['empty_confirmed']=False
        self.background.setChecked(False);self.dirty=True;self.save_current()

    def save_current(self):
        if self.project is None or self.selected is None:return
        if self.dirty:
            # Immutable revision: project.json is the single commit point.
            import uuid
            p=self.project/'masks'/f'{self.selected:06d}_{uuid.uuid4().hex}.png'
            Image.fromarray(self.canvas.mask).save(p,format='PNG')
            record=self.state['records'][str(self.selected)]
            previous=record.get('mask_file')
            record['mask_file']=p.relative_to(self.project).as_posix()
            try:atomic_json(self.project/'project.json',self.state)
            except Exception:
                if previous is None:record.pop('mask_file',None)
                else:record['mask_file']=previous
                raise
            self.dirty=False
        self.refresh()

    @guarded
    def save_clicked(self):self.save_current()

    @guarded
    def set_status(self,status):
        if self.selected is None:return
        empty=not self.canvas.mask.any()
        if status=='accepted' and empty and not self.background.isChecked():
            QMessageBox.warning(self,'Пустая маска','Нулевая маска не означает отсутствие разметки. Подтвердите отсутствие всех целевых структур или выберите «Неопределённый».');return
        record=self.state['records'][str(self.selected)]
        record.update(status=status,empty_confirmed=bool(empty and self.background.isChecked() and status=='accepted'))
        self.dirty=True;self.save_current()

    def refresh(self):
        self.records.clear()
        labels={'unreviewed':'Не проверен','accepted':'Принят','uncertain':'Неопределённый','rejected':'Отклонён'}
        for key,r in sorted(self.state['records'].items(),key=lambda x:int(x[0])):
            self.records.addItem(f'Кадр {key} — {labels[r["status"]]}'+(' (пустой)' if r.get('empty_confirmed') else ''))
            self.records.item(self.records.count()-1).setData(Qt.ItemDataRole.UserRole,int(key))
        self.statusBar().showMessage(f'Проект: {self.project} · Правки сохраняются автоматически. Статус после изменения маски сбрасывается.')

    @guarded
    def export(self):
        if self.project is None:return
        self.timer.stop();self.save_current()
        path,_=QFileDialog.getSaveFileName(self,'Экспорт принятых кадров','video_accepted.zip','ZIP (*.zip)',options=QFileDialog.Option.DontUseNativeDialog)
        if path:
            count=self.export_to(Path(path));QMessageBox.information(self,'Экспорт',f'Сохранено {count} принятых кадров. Неопределённые и отклонённые исключены.')

    def export_to(self,path):
        self.save_current();path=path.resolve()
        if path.suffix.lower()!='.zip':raise ValueError('Укажите файл .zip')
        if path==Path(self.state['video']).resolve():raise ValueError('Нельзя перезаписывать видео')
        accepted=[(int(k),r) for k,r in self.state['records'].items() if r['status']=='accepted']
        if not accepted:raise ValueError('Нет принятых кадров')
        pending=None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.zip',delete=False) as f:pending=Path(f.name)
            table=io.StringIO();writer=csv.DictWriter(table,fieldnames=['sample_path','image','mask','status','source_image','source_label','source_video','video_sha256','frame_index','timestamp_seconds','fps','empty_confirmed']);writer.writeheader()
            with zipfile.ZipFile(pending,'w',zipfile.ZIP_DEFLATED) as z:
                for index,r in sorted(accepted):
                    rgb=self.decode(index)
                    mask_path=(self.project/r.get('mask_file',f'masks/{index:06d}.png')).resolve()
                    if not mask_path.is_relative_to(self.project.resolve()):raise ValueError('Mask outside project')
                    with Image.open(mask_path) as im:mask=np.asarray(im).copy()
                    if mask.shape!=rgb.shape[:2] or not np.isin(mask,range(5)).all():raise ValueError('Некорректная маска при экспорте')
                    if not mask.any() and not r.get('empty_confirmed'):raise ValueError('Пустой кадр не подтверждён')
                    name=f'{self.state["video_sha256"][:16]}_frame_{index:06d}'
                    sample=f'samples/{name}.npz';image=f'images/{name}.png';mp=f'masks/{name}.png'
                    buf=io.BytesIO();np.savez_compressed(buf,image=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),mask=mask);z.writestr(sample,buf.getvalue())
                    for arr,dest in [(rgb,image),(mask,mp)]:
                        buf=io.BytesIO();Image.fromarray(arr).save(buf,'PNG');z.writestr(dest,buf.getvalue())
                    writer.writerow(dict(sample_path=sample,image=image,mask=mp,status='accepted',source_image=self.state['video'],source_label='',source_video=self.state['video'],video_sha256=self.state['video_sha256'],frame_index=index,timestamp_seconds=index/self.state['fps'],fps=self.state['fps'],empty_confirmed=r.get('empty_confirmed',False)))
                z.writestr('manifest.csv',table.getvalue().encode('utf-8-sig'))
                z.writestr('source_metadata.json',json.dumps(self.state,ensure_ascii=False).encode('utf-8'))
            pending.replace(path)
        finally:
            if pending is not None and pending.exists():pending.unlink()
        return len(accepted)

    def closeEvent(self,event):
        if self.prediction_worker is not None:
            QMessageBox.information(self,'Предсказание','Дождитесь завершения предсказания перед закрытием.');event.ignore();return
        self.timer.stop()
        try:self.save_current()
        except Exception as exc:
            QMessageBox.critical(self,'Ошибка сохранения',str(exc));event.ignore();return
        if self.cap:self.cap.release();self.cap=None
        event.accept()
