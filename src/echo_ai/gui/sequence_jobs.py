"""Nonblocking source loading and inference for the sequence viewer."""
from pathlib import Path
from PySide6.QtCore import QThread,Signal
from .archive_media import ArchiveIndex,is_archive,load_regular
from echo_ai.temporal_context import causal_indices


class SourceJob(QThread):
    loaded=Signal(object,object)
    failed=Signal(str)
    def __init__(self,path=None,archive=None,entry=None,parent=None):
        super().__init__(parent);self.path=path;self.archive=archive;self.entry=entry

    def run(self):
        owned=None;media=None
        try:
            if self.archive is not None:
                archive=self.archive;media=archive.load(self.entry)
            elif is_archive(self.path):
                archive=owned=ArchiveIndex(self.path);media=archive.load(archive.entries[0])
            else:
                archive=None;media=load_regular(self.path)
            self.loaded.emit(media,archive)
        except Exception as exc:
            if media is not None:media.close()
            if owned is not None:owned.close()
            self.failed.emit(str(exc))


class SequencePredictionJob(QThread):
    predicted=Signal(object,object,int)
    failed=Signal(str)
    def __init__(self,path,segmenter,media,index,parent=None,freeze_checkpoint=False):
        super().__init__(parent);self.path=str(path);self.segmenter=segmenter;self.media=media;self.index=index;self.freeze_checkpoint=freeze_checkpoint

    def run(self):
        try:
            from .inference import Segmenter
            resolved=str(Path(self.path).resolve())
            reuse=self.freeze_checkpoint and self.segmenter is not None and self.segmenter.path==resolved
            if not reuse:
                stat=Path(self.path).stat()
                if (self.segmenter is None or self.segmenter.path!=resolved
                        or getattr(self.segmenter,'signature',None)!=(stat.st_size,stat.st_mtime_ns)):
                    self.segmenter=Segmenter(resolved)
            model=self.segmenter
            if model.temporal:
                if self.media.is_sequence and self.media.count>1:
                    indices=causal_indices(self.index,model.sequence_length,model.frame_stride)
                    frames=self.media.context(self.index,model.sequence_length,model.frame_stride)
                    result=model.predict_sequence(frames,return_probabilities=True,return_controls=not self.freeze_checkpoint)
                    result.update(context_indices=indices,input_mode='causal_sequence',history_available=len(set(indices))>1)
                else:
                    result=model.predict(self.media.frame(self.index),return_probabilities=True,return_controls=not self.freeze_checkpoint)
                    result['context_indices']=[self.index]*model.sequence_length
            else:
                result=model.predict(self.media.frame(self.index),return_probabilities=True)
                result['context_indices']=[self.index]
            self.predicted.emit(result,model,self.index)
        except Exception as exc:self.failed.emit(str(exc))
