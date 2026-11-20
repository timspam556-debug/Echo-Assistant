"""Background inference for annotation drafts; never trains a model."""
import sys
from pathlib import Path
import numpy as np
from PySide6.QtCore import QThread,Signal

class PredictionWorker(QThread):
    predicted=Signal(object)
    failed=Signal(str)
    def __init__(self,checkpoint,image,parent=None,video_path=None,frame_index=None):
        super().__init__(parent);self.checkpoint=str(checkpoint);self.image=image.copy();self.video_path=video_path;self.frame_index=frame_index
    def run(self):
        try:
            root=Path(__file__).resolve().parents[2]
            sys.path.insert(0,str(root/'src')) if str(root/'src') not in sys.path else None
            from echo_ai.gui.inference import Segmenter
            model=Segmenter(self.checkpoint)
            if model.info['outputs']!=5:
                raise ValueError('Выберите пяти-классовую модель: бинарные веса выделяют только ЛЖ.')
            if model.temporal and self.video_path:
                if self.frame_index is None:raise ValueError('Для видео нужен номер кадра')
                from echo_ai.gui.media import Media
                media=Media(self.video_path)
                try:
                    if not 0<=self.frame_index<media.count:raise ValueError('Номер кадра вне источника')
                    if media.is_sequence and media.count>1:mask=model.predict_sequence(media.context(self.frame_index,model.sequence_length,model.frame_stride))
                    else:mask=model.predict(self.image)
                finally:media.close()
            else:mask=model.predict(self.image)
            if mask.shape!=self.image.shape[:2] or not np.isin(mask,range(5)).all():
                raise ValueError('Модель вернула некорректную маску')
            self.predicted.emit(mask.astype(np.uint8))
        except Exception as exc:self.failed.emit(str(exc))
