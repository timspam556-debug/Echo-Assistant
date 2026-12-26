"""Read immutable causal CardiacUDC windows from preprocessed source-volume caches."""
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
import csv
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F


from echo_ai.temporal_context import causal_indices


def file_sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def resize_image(image,size):
    image=image.astype(np.float32)
    image=(image-image.min())/max(float(image.max()-image.min()),1e-8)
    h,w=image.shape;ratio=size/max(h,w)
    nh,nw=max(1,round(h*ratio)),max(1,round(w*ratio))
    x=F.interpolate(torch.from_numpy(image.copy())[None,None],size=(nh,nw),mode='bilinear',align_corners=False)
    return F.pad(x,((size-nw)//2,size-nw-(size-nw)//2,(size-nh)//2,size-nh-(size-nh)//2))[0,0].numpy()


class TemporalDataset(Dataset):
    def __init__(self,root,split,sequence_length=5,verify=True,frame_stride=1):
        self.root=Path(root).resolve();self.split=split;self.length=sequence_length;self.stride=frame_stride
        causal_indices(0,sequence_length,frame_stride)
        report=json.loads((self.root/'report.json').read_text(encoding='utf-8'))
        if not report['complete']:raise ValueError('Incomplete preparation')
        self.size=int(report['image_size']);self.max_context=int(report['max_context'])
        if (sequence_length-1)*frame_stride+1>self.max_context:raise ValueError('Window span exceeds prepared context')
        with (self.root/(split+'.csv')).open(encoding='utf-8',newline='') as f:self.rows=list(csv.DictReader(f))
        if not self.rows:raise ValueError('Empty split')
        self.sequences=json.loads((self.root/'sequences.json').read_text(encoding='utf-8'))
        self.maps={};checked=set();self._cache=OrderedDict()
        for r in self.rows:
            if r['split']!=split or r['quality_decision']!='good':raise ValueError('Invalid split row')
            if r['sequence_key'] not in self.sequences:raise ValueError('Unknown sequence')
            seq=self.sequences[r['sequence_key']]
            if seq['patient_id']!=r['patient_id'] or seq['split']!=split:raise ValueError('Sequence leakage')
            self.maps[r['sequence_key']]={int(t):j for j,t in enumerate(seq['frame_indices'])}
            indices=causal_indices(int(r['frame_index']),sequence_length,self.stride)
            if any(t not in self.maps[r['sequence_key']] for t in indices):raise ValueError('Missing causal context')
            for pathkey,digest in [('sample_path',r['file_sha256']),('frames_path',seq['frames_sha256'])]:
                path=(self.root/(r[pathkey] if pathkey=='sample_path' else seq[pathkey])).resolve()
                if not path.is_relative_to(self.root) or not path.is_file():raise ValueError('Invalid path')
                if verify and path not in checked and file_sha(path)!=digest:raise ValueError('Changed dataset file: '+str(path))
                checked.add(path)
        self.patients={r['patient_id'] for r in self.rows}

    def __len__(self):return len(self.rows)

    def clip_indices(self,index):return causal_indices(int(self.rows[index]['frame_index']),self.length,self.stride)

    def native_mask(self,index):
        with np.load(self.root/self.rows[index]['sample_path'],allow_pickle=False) as d:return d['mask'].copy()

    def current_image(self,index):
        with np.load(self.root/self.rows[index]['sample_path'],allow_pickle=False) as d:return d['image'].copy()

    def __getitem__(self,index):
        row=self.rows[index];key=row['sequence_key'];seq=self.sequences[key]
        if key not in self._cache:
            self._cache[key]=np.load(self.root/seq['frames_path'],mmap_mode='r',allow_pickle=False)
            if len(self._cache)>2:
                _,old=self._cache.popitem(last=False)
                old._mmap.close()
        self._cache.move_to_end(key)
        positions=[self.maps[key][t] for t in self.clip_indices(index)]
        clip=np.array(self._cache[key][positions],dtype=np.float32,copy=True)
        if clip.shape!=(self.length,self.size,self.size) or not np.isfinite(clip).all():raise ValueError('Invalid context')
        mask=self.native_mask(index)
        if not np.isin(mask,range(5)).all():raise ValueError('Invalid mask classes')
        h,w=mask.shape;scale=self.size/max(h,w);nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
        y=F.interpolate(torch.from_numpy(mask.astype(np.float32))[None,None],size=(nh,nw),mode='nearest')
        y=F.pad(y,((self.size-nw)//2,self.size-nw-(self.size-nw)//2,(self.size-nh)//2,self.size-nh-(self.size-nh)//2))[0,0].long()
        return torch.from_numpy(clip[:,None]),y,float(row.get('annotation_weight',1))

    def close(self):
        for a in self._cache.values():a._mmap.close()
        self._cache.clear()


def validate_splits(train,val):
    if train.patients&val.patients:raise ValueError('Patient leakage')
    if {r['pixel_sha256'] for r in train.rows}&{r['pixel_sha256'] for r in val.rows}:raise ValueError('Image leakage')
    train_seq={r['sequence_key'] for r in train.rows};val_seq={r['sequence_key'] for r in val.rows}
    if train_seq&val_seq:raise ValueError('Sequence leakage')
    if {train.sequences[k]['volume_sha256'] for k in train_seq}&{val.sequences[k]['volume_sha256'] for k in val_seq}:raise ValueError('Duplicate source volume across splits')
