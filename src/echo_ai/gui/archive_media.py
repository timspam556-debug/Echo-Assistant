"""Read-only full CardiacUDC sequences from multipart or regular ZIP archives."""
import gzip
from pathlib import Path
import re
import zipfile
import nibabel as nib
import numpy as np
from echo_ai.cardiac_source import Source
from .media import Media


def is_archive(path):
    path=Path(path)
    return path.is_dir() or bool(re.search(r'\.z\d\d$',path.name,re.I)) or path.suffix.lower() in ('.zip','.change2zip')


class ArchiveIndex:
    def __init__(self,path):
        self.path=Path(path).resolve();self.source=None;self.zip=None
        try:
            folder=self.path if self.path.is_dir() else self.path.parent
            if any(folder.glob('cardiacUDC_dataset.z[0-9][0-9]')):
                if self.path.is_file() and not self.path.name.startswith('cardiacUDC_dataset.'):
                    raise ValueError('Выберите часть именно архива cardiacUDC_dataset')
                self.source=Source(folder)
                names=self.source.names
            elif self.path.is_file() and self.path.suffix.lower()=='.zip':
                self.zip=zipfile.ZipFile(self.path)
                names=[n for n in self.zip.namelist() if n.endswith('.nii.gz') or n.endswith('.nii')]
            elif self.path.is_dir():
                self.source=Source(self.path);names=self.source.names
            else:
                raise ValueError('Не найдены все части архива. Нужны .z01–.z06 и .change2zip рядом в одной папке.')
            self.names=set(names)
            self.entries=sorted(n for n in names if n.endswith(('_image.nii.gz','_image.nii')))
            if not self.entries:raise ValueError('В архиве не найдены последовательности *_image.nii.gz')
        except Exception:
            self.close();raise

    def load_nii(self,name):
        if name not in self.names:raise ValueError('Запись отсутствует в архиве')
        if self.source is not None:return self.source.load(name)
        data=self.zip.read(name)
        if name.endswith('.gz'):data=gzip.decompress(data)
        return nib.Nifti1Image.from_bytes(data)

    def load(self,entry):
        if entry not in self.entries:raise ValueError('Выберите изображение, не файл маски')
        image=self.load_nii(entry)
        label_name=entry.replace('_image.nii','_label.nii')
        labels=None;warning=None
        if label_name in self.names:
            try:
                label_nii=self.load_nii(label_name)
                if not np.allclose(image.affine,label_nii.affine):raise ValueError('Не совпадает геометрия маски')
                labels=np.asarray(label_nii.dataobj)
            except Exception as exc:warning='Исходная маска недоступна: '+str(exc)
        media=VolumeMedia(self.path,entry,image,labels)
        if warning:media.note+='; '+warning
        return media

    def close(self):
        if self.zip is not None:self.zip.close();self.zip=None


class VolumeMedia(Media):
    def __init__(self,path,entry,nii,labels=None):
        self.path=Path(path);self.entry=entry;self.cap=None
        values=np.asarray(nii.dataobj)
        if values.ndim not in (2,3) or not np.isfinite(values).all():raise ValueError('Нужен конечный массив X,Y,T')
        # Materialize in the loader thread so playback never decompresses a volume.
        self.nii=nib.Nifti1Image(values,nii.affine)
        self.array=None;self.axis=2;self.count=values.shape[2] if values.ndim==3 else 1
        self.fps=0.;self.spacing=None;self.mask=None;self.reference_mask=None
        self.metadata={'archive_entry':entry};self.labels=None
        self.note='Полная исходная последовательность X,Y,T; FPS просмотра задаётся вручную'
        if labels is not None:
            if labels.shape!=values.shape or not np.isfinite(labels).all() or not np.isin(labels,range(5)).all():
                self.note+='; маска несовместима с классами 0–4 и не отображается'
            else:self.labels=labels.astype('uint8')
        self.frame(0)

    @property
    def is_sequence(self):return len(self.nii.shape)==3

    def label_frame(self,index):
        if not 0<=index<self.count:raise IndexError('Frame outside source')
        if self.labels is None:return None
        mask=(self.labels[:,:,index] if self.labels.ndim==3 else self.labels).T.copy()
        if not mask.any():return None  # Unannotated, not confirmed empty anatomy.
        mask.setflags(write=False)
        return mask


def load_regular(path):
    path=Path(path)
    if path.name.lower().endswith(('.nii','.nii.gz')):
        nii=nib.load(path);labels=None;warning=None
        paired=path.with_name(path.name.replace('_image.nii','_label.nii'))
        if paired!=path and paired.exists():
            try:
                label_nii=nib.load(paired)
                if not np.allclose(nii.affine,label_nii.affine):raise ValueError('Не совпадает геометрия маски')
                labels=np.asarray(label_nii.dataobj)
            except Exception as exc:warning='Исходная маска недоступна: '+str(exc)
        media=VolumeMedia(path,path.name,nii,labels)
        if warning:media.note+='; '+warning
        return media
    return Media(path)
