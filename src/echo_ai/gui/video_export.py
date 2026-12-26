"""Export a local visualization, never modify source media or working masks."""
from pathlib import Path
import os
import tempfile
import math
import cv2
import numpy as np
from .media import Media, display_rgb
from .measurement import checked_mask

COLORS = ((54,201,107),(255,181,46),(57,138,255),(239,96,186))

def export_video(path, source, states, start, end, axis=2, fps=None, alpha=.45,
                 cancelled=lambda:False, progress=lambda done,total:None, expected_signature=None):
    path, source = Path(path).resolve(), Path(source).resolve()
    if path == source or (path.exists() and os.path.samefile(path,source)):
        raise ValueError('Нельзя перезаписать исходное исследование')
    if path.suffix.lower() not in ('.mp4','.avi'):
        raise ValueError('Выберите MP4 или AVI')
    if not math.isfinite(alpha) or not 0<=alpha<=1:
        raise ValueError('Неподходящая прозрачность')
    media=Media(source,axis)
    temporary=None;writer=None
    try:
        if expected_signature is not None and media.source_signature != list(expected_signature):
            raise ValueError("Исходник изменён после открытия исследования")
        if not 0<=start<=end<media.count:
            raise ValueError('Некорректный диапазон')
        fps=float(fps if fps is not None else media.fps or 25.)
        if not math.isfinite(fps) or not 1<=fps<=120:
            raise ValueError('FPS экспорта должен быть 1..120')
        first=display_rgb(media.frame(start))
        h,w=first.shape[:2]
        # Common codecs require even spatial dimensions. Pad rather than crop.
        size=(w+w%2,h+h%2)
        with tempfile.NamedTemporaryFile(dir=path.parent,suffix=path.suffix,delete=False) as stream:
            temporary=Path(stream.name)
        codec='mp4v' if path.suffix.lower()=='.mp4' else 'MJPG'
        writer=cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*codec),fps,size)
        if not writer.isOpened():
            raise OSError('Кодек экспорта недоступен; попробуйте AVI')
        total=end-start+1
        for done,i in enumerate(range(start,end+1),1):
            if cancelled():return False
            rgb=display_rgb(media.frame(i)).copy()
            if rgb.shape[:2]!=(h,w):
                raise ValueError('Размер кадра изменился')
            state=states.get(i)
            # A merely selected but never processed blank frame is not segmented.
            if state is not None and (state.get('model') or state.get('edited') or np.any(state['mask'])):
                mask=checked_mask(state['mask'])
                if mask.shape!=(h,w):raise ValueError('Размер рабочей маски не совпадает с кадром')
                for k,color in enumerate(COLORS,1):
                    selected=mask==k
                    rgb[selected]=np.rint((1-alpha)*rgb[selected]+alpha*np.array(color)).astype('uint8')
            if size!=(w,h):rgb=cv2.copyMakeBorder(rgb,0,h%2,0,w%2,cv2.BORDER_CONSTANT,value=(0,0,0))
            writer.write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            progress(done,total)
        writer.release();writer=None
        if cancelled():return False
        current=source.stat()
        if [current.st_size,current.st_mtime_ns]!=media.source_signature:
            raise ValueError('Исходник изменён во время экспорта')
        # Verify decoder can open the produced file and reports expected frame count.
        check=cv2.VideoCapture(str(temporary))
        try:
            ok,frame=check.read()
            if not ok or frame is None or int(check.get(cv2.CAP_PROP_FRAME_COUNT))!=total:
                raise OSError('Созданное видео не прошло проверку')
        finally:check.release()
        temporary.replace(path)
        return True
    finally:
        if writer is not None:writer.release()
        media.close()
        if temporary is not None:temporary.unlink(missing_ok=True)
