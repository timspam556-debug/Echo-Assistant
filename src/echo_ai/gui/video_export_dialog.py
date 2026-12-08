from PySide6.QtCore import QThread,Signal
from PySide6.QtWidgets import QDialog,QVBoxLayout,QLabel,QProgressBar,QPushButton,QMessageBox
from .video_export import export_video

class VideoExportJob(QThread):
    progress=Signal(int,int);result=Signal(bool);failed=Signal(str)
    def __init__(self,args,parent):
        super().__init__(parent);self.args=args
    def run(self):
        try:self.result.emit(export_video(**self.args,cancelled=self.isInterruptionRequested,progress=self.progress.emit))
        except Exception as exc:self.failed.emit(str(exc))

class VideoExportDialog(QDialog):
    def __init__(self,args,parent=None):
        super().__init__(parent);self.setWindowTitle('Экспорт видео с рабочими масками')
        self.job=VideoExportJob(args,self);self.success=False
        layout=QVBoxLayout(self);self.status=QLabel('Экспорт…');layout.addWidget(self.status)
        self.progress=QProgressBar();self.progress.setRange(0,args['end']-args['start']+1);layout.addWidget(self.progress)
        self.button=QPushButton('Отменить');self.button.clicked.connect(self.cancel_or_close);layout.addWidget(self.button)
        self.job.progress.connect(self.update_progress);self.job.result.connect(self.completed)
        self.job.failed.connect(lambda text:self.status.setText('Ошибка: '+text))
        self.job.finished.connect(self.job_finished)
    def update_progress(self,done,total):
        self.progress.setValue(done);self.status.setText(f'Кадров: {done}/{total}')
    def completed(self,success):
        self.success=success;self.status.setText('Видео сохранено' if success else 'Экспорт отменён; существующий файл не изменён')
    def job_finished(self):
        job=self.job;self.job=None;job.deleteLater();self.button.setText('Закрыть')
    def cancel_or_close(self):
        if self.job:self.job.requestInterruption();self.status.setText('Отмена после текущего кадра…')
        else:self.accept()
    def reject(self):
        if self.job:self.cancel_or_close()
        else:super().reject()
    def closeEvent(self,event):
        if self.job:self.cancel_or_close();event.ignore()
        else:event.accept()
