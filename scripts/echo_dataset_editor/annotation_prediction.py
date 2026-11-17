"""Background inference for annotation drafts; never trains a model."""
import sys
from pathlib import Path
import numpy as np
from PySide6.QtCore import QThread,Signal

class PredictionWorker(QThread):
    predicted=Signal(object)
    failed=Signal(str)
    def __init__(self,checkpoint,image,parent=None):
        super().__init__(parent);self.checkpoint=str(checkpoint);self.image=image.copy()
    def run(self):
        try:
            root=Path(__file__).resolve().parents[2]
            sys.path.insert(0,str(root/'src')) if str(root/'src') not in sys.path else None
            from echo_ai.gui.inference import Segmenter
            model=Segmenter(self.checkpoint)
            if model.info['outputs']!=5:
                raise ValueError('Выберите пяти-классовую модель: бинарные веса выделяют только ЛЖ.')
            mask=model.predict(self.image)
            if mask.shape!=self.image.shape[:2] or not np.isin(mask,range(5)).all():
                raise ValueError('Модель вернула некорректную маску')
            self.predicted.emit(mask.astype(np.uint8))
        except Exception as exc:self.failed.emit(str(exc))
