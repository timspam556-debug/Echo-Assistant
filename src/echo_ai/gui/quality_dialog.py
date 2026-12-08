"""Modal mask review: read-only worker, navigable findings and area trends."""
from pathlib import Path
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPainter, QColor, QPen
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QCheckBox,
    QComboBox,QTableWidget,QTableWidgetItem,QHeaderView,QProgressBar,QFileDialog,QMessageBox,QWidget,
    QDoubleSpinBox,QFormLayout)
from .quality_review import analyze_masks,export_review,ReviewThresholds

FLAGS={'fragmentation':'Фрагментация','disappeared':'Исчезновение','appeared':'Появление',
       'area_jump':'Скачок площади','low_overlap':'Низкое перекрытие','centroid_jump':'Сдвиг центра'}

class ReviewJob(QThread):
    result=Signal(object)
    progress=Signal(int,int)
    failed=Signal(str)
    def __init__(self,states,indices,spacing,thresholds,parent):
        super().__init__(parent)
        self.args=(states,indices,spacing,thresholds)
    def run(self):
        try:
            result=analyze_masks(*self.args,cancelled=self.isInterruptionRequested,progress=self.progress.emit)
            if result is not None: self.result.emit(result)
        except Exception as exc: self.failed.emit(str(exc))

class AreaPlot(QWidget):
    def __init__(self):
        super().__init__();self.rows=[];self.unit='px²';self.setMinimumHeight(130)
    def set_rows(self,rows,unit):
        self.rows=rows;self.unit=unit;self.update()
    def paintEvent(self,event):
        painter=QPainter(self);painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(),QColor('#152233'));painter.setPen(QColor('#d5dfec'))
        if not self.rows:
            painter.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,'Нет данных для выбранного класса');return
        start=min(r['frame_index'] for r in self.rows);end=max(r['frame_index'] for r in self.rows)
        maximum=max(1.,max(r['area'] for r in self.rows))
        left,top,right,bottom=55,20,self.width()-16,self.height()-24
        if right<=left or bottom<=top:return
        painter.drawText(5,15,f'{maximum:.1f} {self.unit}')
        painter.drawText(5,bottom,'0');painter.drawText(left,bottom+17,str(start));painter.drawText(right-30,bottom+17,str(end))
        painter.drawLine(left,top,left,bottom);painter.drawLine(left,bottom,right,bottom)
        previous=None
        for row in self.rows:
            x=left+(right-left)*(row['frame_index']-start)/max(1,end-start)
            y=bottom-(bottom-top)*row['area']/maximum
            painter.setPen(QPen(QColor('#62c6ff'),2))
            if previous and row['comparable_previous'] and row['frame_index']==previous[0]+1:
                painter.drawLine(int(previous[1]),int(previous[2]),int(x),int(y))
            painter.setPen(QPen(QColor('#ffb659' if row['flags'] else '#62c6ff'),5))
            painter.drawPoint(int(x),int(y));previous=(row['frame_index'],x,y)

class QualityDialog(QDialog):
    def __init__(self,states,indices,spacing,parent=None,source=None):
        super().__init__(parent);self.setWindowTitle('Контроль масок и динамика');self.resize(950,650)
        self.states,self.indices,self.spacing=states,indices,spacing
        self.source=source
        self.report=None;self.job=None;self.selected_frame=None
        layout=QVBoxLayout(self)
        note=QLabel('Анализ существующих рабочих масок: эвристические сигналы для проверки, не клиническая оценка. '
                    'Пропущенные кадры и разные модели не сравниваются; маски не изменяются. *Энтропия относится к исходному предсказанию всего кадра.')
        note.setWordWrap(True);layout.addWidget(note)
        form=QFormLayout();self.inputs={}
        for key,label,value in [('area_change','Скачок площади (доля)',.5),('min_iou','Минимальное перекрытие IoU',.25),
                                ('centroid_shift','Сдвиг центра / диагональ',.1),('fragment_fraction','Доля вне крупнейшей области',.15)]:
            spin=QDoubleSpinBox();spin.setRange(0,1);spin.setSingleStep(.05);spin.setDecimals(2);spin.setValue(value)
            self.inputs[key]=spin;form.addRow(label,spin)
        layout.addLayout(form)
        controls=QHBoxLayout()
        self.run_button=QPushButton('Анализировать');self.run_button.clicked.connect(self.start);controls.addWidget(self.run_button)
        self.cancel_button=QPushButton('Отмена');self.cancel_button.clicked.connect(self.cancel);self.cancel_button.setEnabled(False);controls.addWidget(self.cancel_button)
        self.classes=QComboBox();self.classes.addItem('Все классы',0)
        for k in range(1,5):self.classes.addItem(f'Класс {k}',k)
        self.classes.currentIndexChanged.connect(self.refresh);controls.addWidget(self.classes)
        self.flagged=QCheckBox('Только подозрительные');self.flagged.toggled.connect(self.refresh);controls.addWidget(self.flagged)
        layout.addLayout(controls)
        self.progress=QProgressBar();self.progress.setRange(0,max(1,len(indices)));layout.addWidget(self.progress)
        self.summary=QLabel(f'Кадров с рабочими масками: {len(indices)}');layout.addWidget(self.summary)
        self.plot=AreaPlot();layout.addWidget(self.plot)
        self.table=QTableWidget(0,9);self.table.setHorizontalHeaderLabels(['Кадр','Класс','Площадь','Области','IoU','Изменение','Ручная правка','Энтропия модели*','Сигналы'])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.cellDoubleClicked.connect(lambda *_:self.open_frame());layout.addWidget(self.table,1)
        row=QHBoxLayout();self.open_button=QPushButton('Перейти к кадру');self.open_button.clicked.connect(self.open_frame);row.addWidget(self.open_button)
        self.export_button=QPushButton('Экспорт анализа CSV/JSON…');self.export_button.clicked.connect(self.export);row.addWidget(self.export_button)
        self.open_button.setEnabled(False);self.export_button.setEnabled(False);layout.addLayout(row)
    def start(self):
        if self.job:return
        self.report=None;self.table.setRowCount(0);self.plot.set_rows([],'px²')
        self.open_button.setEnabled(False);self.export_button.setEnabled(False)
        self.run_button.setEnabled(False);self.cancel_button.setEnabled(True)
        for spin in self.inputs.values():spin.setEnabled(False)
        self.progress.setValue(0);self.summary.setText('Анализ масок…')
        self.job=ReviewJob(self.states,self.indices,self.spacing,ReviewThresholds(**{k:s.value() for k,s in self.inputs.items()}),self)
        self.job.progress.connect(self.update_progress);self.job.result.connect(self.completed)
        self.job.failed.connect(lambda msg:self.summary.setText('Ошибка: '+msg))
        self.job.finished.connect(self.job_finished);self.job.start()
    def update_progress(self,done,total):
        self.progress.setRange(0,max(1,total));self.progress.setValue(done)
    def completed(self,report):
        self.report=report
        self.report["source"]=self.source
        self.refresh()
    def job_finished(self):
        job=self.job;self.job=None;job.deleteLater()
        self.run_button.setEnabled(True);self.cancel_button.setEnabled(False)
        for spin in self.inputs.values():spin.setEnabled(True)
        if self.report is None and self.summary.text()=='Анализ масок…':self.summary.setText('Анализ отменён')
        self.export_button.setEnabled(self.report is not None);self.open_button.setEnabled(self.report is not None)
    def cancel(self):
        if self.job:self.job.requestInterruption()
    def reject(self):
        if self.job:self.cancel();return
        super().reject()
    def closeEvent(self,event):
        if self.job:self.cancel();event.ignore()
        else:event.accept()
    def refresh(self,*args):
        if self.report is None:return
        k=self.classes.currentData()
        rows=[r for r in self.report['rows'] if not k or r['class_id']==k]
        self.plot.set_rows(rows if k else [],self.report['area_unit'])
        visible=[r for r in rows if not self.flagged.isChecked() or r['flags']]
        self.summary.setText(f"Кадров: {self.report['frames_analyzed']} · с сигналами: {self.report['flagged_frames']} · площадь: {self.report['area_unit']}. Для графика выберите класс.")
        if len(visible)>5000:
            self.summary.setText(self.summary.text()+' · в таблице первые 5000 строк; экспорт содержит все.')
            visible=visible[:5000]
        self.table.setRowCount(len(visible))
        for i,r in enumerate(visible):
            values=[str(r['frame_index']),r['label'],f"{r['area']:.2f}",str(r['regions']),
                    '—' if r['iou'] is None else f"{r['iou']:.2f}",
                    '—' if r['area_change'] is None else f"{r['area_change']:.0%}",
                    'да' if r['edited'] else 'нет','—' if r['mean_model_entropy'] is None else f"{r['mean_model_entropy']:.3f}",', '.join(FLAGS[x] for x in r['flags'])]
            for j,value in enumerate(values):
                item=QTableWidgetItem(value)
                if j==0:item.setData(Qt.ItemDataRole.UserRole,r['frame_index'])
                self.table.setItem(i,j,item)
    def open_frame(self):
        if self.job or self.table.currentRow()<0:return
        self.selected_frame=self.table.item(self.table.currentRow(),0).data(Qt.ItemDataRole.UserRole)
        self.accept()
    def export(self):
        if self.report is None or self.job:return
        name,kind=QFileDialog.getSaveFileName(self,'Сохранить анализ','mask_review.csv','CSV (*.csv);;JSON (*.json)')
        if not name:return
        path=Path(name)
        if not path.suffix:path=path.with_suffix('.json' if kind.startswith('JSON') else '.csv')
        try:export_review(path,self.report)
        except Exception as exc:QMessageBox.warning(self,'Экспорт анализа',str(exc))
