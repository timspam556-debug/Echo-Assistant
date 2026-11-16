"""Browse candidate frames; suggestions never create labels or decisions."""
from pathlib import Path
import random
import cv2
from PySide6.QtCore import Qt,QSize
from PySide6.QtGui import QImage,QIcon,QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QLineEdit,
 QPushButton,QCheckBox,QListWidget,QListWidgetItem,QAbstractItemView,QFileDialog,QApplication)

EXTENSIONS={'.mp4','.avi','.mov','.mkv'}

def is_a4c(path):
    name=path.stem.lower()
    return 'a4c' in name or 'apical 4' in name or '4 chamber' in name

class CandidatePool:
    def __init__(self):
        self.seen=set()
        self.random=random.Random()

    def batch(self,folder,only_a4c=True,excluded=None,limit=12):
        excluded=excluded or set()
        files=sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS and (not only_a4c or is_a4c(p)))
        self.random.shuffle(files)
        result=[];errors=[]
        # Up to two rounds: first distribute candidates over different recordings.
        for _ in range(2):
            for path in files:
                if len(result)>=limit:break
                cap=cv2.VideoCapture(str(path))
                try:
                    if not cap.isOpened():
                        errors.append(path.name);continue
                    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS))
                    if count<1:continue
                    # Spread proposals across time; avoid dense adjacent-frame queues.
                    indices=list(range(max(0,int(count*.05)),max(1,int(count*.95)),max(1,count//16)))
                    self.random.shuffle(indices)
                    for index in indices:
                        key=(str(path.resolve()),index)
                        if key in self.seen or key in excluded:continue
                        self.seen.add(key)
                        cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=cap.read()
                        if not ok:continue
                        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                        result.append((path.resolve(),index,fps,rgb));break
                finally:cap.release()
            if len(result)>=limit:break
        return result,errors

class CandidateDialog(QDialog):
    def __init__(self,parent,folder,pool,excluded):
        super().__init__(parent)
        self.setWindowTitle('Выберите кадр для разметки');self.resize(1040,780)
        self.pool=pool;self.excluded=excluded;self.selection=None
        layout=QVBoxLayout(self)
        hint=QLabel('Выберите понравившийся кадр. «Другая подборка» пропускает показанные варианты без оценки и разметки.');hint.setWordWrap(True);layout.addWidget(hint)
        row=QHBoxLayout();self.folder=QLineEdit(str(folder));row.addWidget(self.folder)
        browse=QPushButton('Папка видео…');browse.clicked.connect(self.browse);row.addWidget(browse);layout.addLayout(row)
        row=QHBoxLayout();self.a4c=QCheckBox('Только A4C (по названию файла)');self.a4c.setChecked(True);row.addWidget(self.a4c)
        self.next_button=QPushButton('Другая подборка');self.next_button.clicked.connect(self.refresh);row.addWidget(self.next_button)
        reset=QPushButton('Показать пропущенные снова');reset.clicked.connect(self.reset);row.addWidget(reset);layout.addLayout(row)
        self.list=QListWidget();self.list.setViewMode(QListWidget.ViewMode.IconMode);self.list.setIconSize(QSize(290,205));self.list.setGridSize(QSize(320,260));self.list.setResizeMode(QListWidget.ResizeMode.Adjust);self.list.setMovement(QListWidget.Movement.Static);self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection);self.list.setWordWrap(True);layout.addWidget(self.list,1)
        self.list.itemDoubleClicked.connect(lambda _:self.choose())
        self.info=QLabel('');self.info.setWordWrap(True);layout.addWidget(self.info)
        row=QHBoxLayout();choose=QPushButton('Размечать выбранный кадр');choose.clicked.connect(self.choose);row.addWidget(choose)
        cancel=QPushButton('Отмена');cancel.clicked.connect(self.reject);row.addWidget(cancel);layout.addLayout(row)

    def browse(self):
        path=QFileDialog.getExistingDirectory(self,'Папка с видео',self.folder.text(),QFileDialog.Option.DontUseNativeDialog)
        if path:self.folder.setText(path);self.refresh()

    def reset(self):self.pool.seen.clear();self.refresh()

    def refresh(self):
        self.next_button.setEnabled(False);self.list.clear();self.info.setText('Читаю миниатюры…');QApplication.processEvents()
        try:
            folder=Path(self.folder.text().strip().strip('"'))
            if not folder.is_dir():raise ValueError('Папка не найдена. Укажите путь выше.')
            candidates,errors=self.pool.batch(folder,self.a4c.isChecked(),self.excluded)
            for path,index,fps,rgb in candidates:
                h,w=rgb.shape[:2];q=QImage(rgb.data,w,h,w*3,QImage.Format.Format_RGB888).copy()
                time=f' · {index/fps:.2f} с' if fps>0 else ''
                item=QListWidgetItem(QIcon(QPixmap.fromImage(q)),f'{path.stem}\nКадр {index}{time}')
                item.setData(Qt.ItemDataRole.UserRole,(str(path),index));item.setToolTip(str(path));self.list.addItem(item)
            self.info.setText(f'Предложено {len(candidates)} кадров. Это подбор по разным видео и моментам времени, не оценка качества моделью.' if candidates else 'Новых вариантов нет. Можно вернуть пропущенные, выбрать другую папку или отключить фильтр A4C.')
            if errors:self.info.setText(self.info.text()+f' Не удалось открыть видео: {len(set(errors))}.')
        except Exception as exc:self.info.setText(str(exc))
        finally:self.next_button.setEnabled(True)

    def choose(self):
        item=self.list.currentItem()
        if item is None:self.info.setText('Сначала выберите миниатюру.');return
        path,index=item.data(Qt.ItemDataRole.UserRole);self.selection=(Path(path),int(index));self.accept()
