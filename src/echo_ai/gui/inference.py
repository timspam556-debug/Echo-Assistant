"""Inference for ordinary U-Net and causal ConvLSTM checkpoints."""
import io
import os
import hashlib
import re
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from echo_ai.models import UNet
from .media import gray
from echo_ai.temporal_context import causal_indices


def _integer(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, Integral) or not minimum <= value <= maximum:
        raise ValueError(f'Некорректный {name}: ожидается целое число {minimum}..{maximum}')
    return int(value)


def _class_labels(config, channels):
    """Use declared semantics only. An output channel count is not anatomy."""
    count = 2 if channels == 1 else channels
    declaration = next((config[key] for key in ('class_labels', 'class_mapping', 'label_mapping')
                        if config.get(key) is not None), None)
    if declaration is None and channels == 1 and config.get('target') == 'LV cavity':
        declaration = {0: 'background', 1: 'LV cavity'}
    if declaration is None:
        return {i: f'class {i}' for i in range(count)}, 'unknown'
    if isinstance(declaration, str):
        pairs = []
        for item in declaration.split(','):
            match = re.fullmatch(r'\s*(\d+)\s*(?::|=|\s)\s*(\S.*?)\s*', item)
            if not match:
                raise ValueError('Некорректное описание классов в checkpoint')
            pairs.append((int(match[1]), match[2]))
    elif isinstance(declaration, (list, tuple)):
        pairs = list(enumerate(declaration))
    elif isinstance(declaration, Mapping):
        pairs = []
        for key, value in declaration.items():
            if isinstance(key, bool) or not (isinstance(key, Integral) or isinstance(key, str) and key.isdecimal()):
                raise ValueError('Номера классов должны быть целыми неотрицательными числами')
            pairs.append((int(key), value))
    else:
        raise ValueError('Некорректное описание классов в checkpoint')
    labels = dict(pairs)
    if (len(labels) != len(pairs) or set(labels) != set(range(count))
            or any(not isinstance(value, str) or not value.strip() for value in labels.values())):
        raise ValueError('Описание классов должно задавать все выходные метки без повторов')
    return {key: value.strip() for key, value in labels.items()}, 'declared'


class Segmenter:
    def __init__(self,path):
        torch.set_num_threads(2)
        self.path=str(Path(path).resolve())
        # Read one atomic checkpoint revision, even while last.pt is being replaced.
        with Path(path).open('rb') as f:
            stat=os.fstat(f.fileno());raw=f.read()
        self.signature=(stat.st_size,stat.st_mtime_ns)
        self.checkpoint_sha256=hashlib.sha256(raw).hexdigest()
        saved=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        if not isinstance(saved, Mapping) or not isinstance(saved.get('model_state_dict'), Mapping):
            raise ValueError('Checkpoint должен содержать model_state_dict')
        state=saved['model_state_dict'];cfg=saved.get('config',{})
        if not isinstance(cfg, Mapping):raise ValueError('config должен быть словарём')
        architecture=cfg.get('architecture')
        if architecture not in (None,'unet_convlstm_v1','unet3d_causal_v1'):
            raise ValueError(f'Неподдерживаемая архитектура: {architecture}')
        for key, weights in saved.items():
            if not str(key).endswith('state_dict') or key == 'optimizer_state_dict':continue
            if not isinstance(weights, Mapping):raise ValueError(f'Некорректный {key}')
            for name, value in weights.items():
                if not isinstance(value, torch.Tensor) or value.is_complex() or not torch.isfinite(value).all():
                    raise ValueError(f'Некорректные веса {key}/{name}: ожидаются конечные тензоры')
        self.temporal=architecture in ('unet_convlstm_v1','unet3d_causal_v1')
        self.model_name='3D U-Net' if architecture=='unet3d_causal_v1' else 'ConvLSTM' if self.temporal else 'U-Net'
        if 'out.weight' not in state or state['out.weight'].ndim != (5 if architecture=='unet3d_causal_v1' else 4):
            raise ValueError('Размерность выходных весов не соответствует архитектуре')
        channels=self.channels=int(state['out.weight'].shape[0])
        if channels not in (1,5):raise ValueError('Нужны веса U-Net проекта с 1 или 5 выходами')
        if 'out_channels' in cfg and _integer(cfg['out_channels'],'out_channels',1,5)!=channels:
            raise ValueError('out_channels не соответствует весам')
        self.size=_integer(cfg.get('image_size',256),'image_size',16,1024)
        self.sequence_length=_integer(cfg.get('sequence_length',5),'sequence_length',1,128) if self.temporal else 1
        self.frame_stride=_integer(cfg.get('frame_stride',1),'frame_stride',1,128) if self.temporal else 1
        causal_indices(0,self.sequence_length,self.frame_stride)
        self.orienter=None;normalization=cfg.get('orientation_normalization')
        if normalization not in (None,'image180_v1') or (normalization and 'orientation_state_dict' not in saved):
            raise ValueError('Неподдерживаемая нормализация ориентации или отсутствуют её веса')
        labels,label_status=_class_labels(cfg,channels)
        if self.temporal:
            if architecture=='unet3d_causal_v1':
                from echo_ai.unet3d import build_unet3d
                self.model=build_unet3d(saved)
            else:
                from echo_ai.temporal import build_temporal
                self.model=build_temporal(saved,finetune=False)
            normalization='image180_v1' if self.model.orienter is not None else None
        else:
            self.model=UNet(out_channels=channels,base_channels=int(state['inc.layers.0.weight'].shape[0]))
            self.model.load_state_dict(state,strict=True)
            if normalization is not None or 'orientation_state_dict' in saved:
                if normalization!='image180_v1' or 'orientation_state_dict' not in saved or channels!=5:
                    raise ValueError('Несовместимый checkpoint ориентации')
                from echo_ai.orientation import OrientationNet
                self.orienter=OrientationNet();self.orienter.load_state_dict(saved['orientation_state_dict'],strict=True);self.orienter.eval()
        self.model.eval()
        self.threshold=float(cfg.get('threshold',.5))
        if not np.isfinite(self.threshold) or not .01<=self.threshold<=.99:raise ValueError('Некорректный порог')
        self.info=dict(checkpoint=self.path,outputs=channels,image_size=self.size,threshold=self.threshold,
                       checkpoint_sha256=self.checkpoint_sha256,class_labels=labels,class_mapping_status=label_status,
                       confidence_note='Model confidence is uncalibrated; not a probability of clinical correctness',
                       orientation=normalization or 'none',diagnostic_only=bool(saved.get('diagnostic_only',False)),
                       architecture=architecture,model_name=self.model_name,temporal=self.temporal,sequence_length=self.sequence_length,frame_stride=self.frame_stride,epoch=saved.get('epoch'))

    def prepare_frame(self,image):
        source=np.asarray(image)
        if (source.dtype.kind not in 'buif' or source.ndim not in (2,3) or not source.size
                or min(source.shape[:2]) < 1 or source.ndim==3 and source.shape[2] not in (3,4)):
            raise ValueError('Нужен непустой числовой кадр H×W или H×W×3/4')
        if not np.isfinite(source).all():raise ValueError('Кадр содержит NaN/Inf')
        # Scale in float64 first: subtraction in float32 may overflow even for finite input.
        values=source.astype(np.float64)
        peak=float(np.max(np.abs(values)))
        if peak:values=values/peak
        values=values-values.min()
        span=float(values.max())
        if span:values=values/span
        a=gray(values.astype(np.float32));a=(a-a.min())/max(float(a.max()-a.min()),1e-8)
        h,w=a.shape;ratio=self.size/max(h,w);nh,nw=max(1,round(h*ratio)),max(1,round(w*ratio))
        x=F.interpolate(torch.from_numpy(a.copy())[None,None],size=(nh,nw),mode='bilinear',align_corners=False)
        dh,dw=self.size-nh,self.size-nw
        return F.pad(x,(dw//2,dw-dw//2,dh//2,dh-dh//2)),(h,w,nh,nw,dh,dw)

    def restore(self,logits,geometry):
        if (not isinstance(logits,torch.Tensor) or logits.ndim!=4 or logits.shape[0]!=1
                or logits.shape[1] not in (1,5) or logits.shape[1]!=getattr(self,'channels',logits.shape[1])
                or tuple(logits.shape[-2:])!=(self.size,self.size)):
            raise ValueError('Модель вернула тензор неверной формы')
        if not torch.isfinite(logits).all():raise ValueError('Модель вернула NaN/Inf')
        h,w,nh,nw,dh,dw=geometry
        scores=logits[:,:,dh//2:dh//2+nh,dw//2:dw//2+nw]
        scores=F.interpolate(scores,size=(h,w),mode='bilinear',align_corners=False)
        binary=scores.shape[1]==1
        probabilities=scores[:,0].sigmoid()[0] if binary else scores.softmax(1)[0]
        values=probabilities.cpu().numpy() if binary else scores.argmax(1)[0].cpu().numpy()
        mask=(values>self.threshold).astype(np.uint8) if binary else values.astype(np.uint8)
        if binary:
            confidence=torch.where(torch.from_numpy(mask).bool().to(probabilities.device),probabilities,1-probabilities)
            entropy=-(probabilities*probabilities.clamp_min(1e-12).log()+(1-probabilities)*(1-probabilities).clamp_min(1e-12).log())/np.log(2)
        else:
            confidence=probabilities.max(0).values
            entropy=-(probabilities*probabilities.clamp_min(1e-12).log()).sum(0)/np.log(scores.shape[1])
        return dict(mask=mask,probabilities=values if binary else None,
                    confidence=confidence.cpu().numpy(),confidence_calibrated=False,
                    uncertainty=dict(mean_normalized_entropy=float(entropy.mean()),mean_confidence=float(confidence.mean())))

    def predict(self,image,return_probabilities=False,return_controls=False):
        if getattr(self,'temporal',False):
            return self.predict_repeated(image,return_probabilities,return_controls)
        x,geometry=self.prepare_frame(image)
        with torch.inference_mode():
            if getattr(self,'orienter',None) is not None:
                from echo_ai.orientation import canonical_logits
                logits,_=canonical_logits(self.model,x,self.orienter)
            else:logits=self.model(x)
            result=self.restore(logits,geometry)
        return result if return_probabilities or return_controls else result['mask']

    def _temporal_result(self,clip,geometry,return_controls):
        with torch.inference_mode():
            if return_controls:
                outputs=self.model(clip,controls=True)
                restored={name:self.restore(scores,geometry) for name,scores in outputs.items()}
                result=restored['temporal']
                result['controls']={name:value['mask'] for name,value in restored.items()}
                return result
            return self.restore(self.model(clip),geometry)

    def predict_repeated(self,image,return_probabilities=False,return_controls=False):
        if not self.temporal:return self.predict(image,return_probabilities,return_controls)
        x,geometry=self.prepare_frame(image)
        clip=x[:,None].expand(-1,self.sequence_length,-1,-1,-1)
        result=self._temporal_result(clip,geometry,return_controls)
        result.update(input_mode='repeated_frame',repeated_frame_count=self.sequence_length,history_available=False)
        return result if return_probabilities or return_controls else result['mask']

    def predict_sequence(self,frames,return_probabilities=False,return_controls=False):
        if len(frames)==0:raise ValueError('Нужна непустая последовательность кадров')
        if not self.temporal:
            return self.predict(frames[-1],return_probabilities,return_controls)
        if len(frames)!=self.sequence_length:raise ValueError(f'Нужно ровно {self.sequence_length} кадров')
        prepared=[];geometry=None
        for frame in frames:
            x,g=self.prepare_frame(frame)
            if geometry is not None and g!=geometry:raise ValueError('Кадры окна должны иметь одинаковый размер')
            geometry=g;prepared.append(x[0])
        clip=torch.stack(prepared,0)[None]
        result=self._temporal_result(clip,geometry,return_controls)
        result['input_mode']='sequence_window'
        return result if return_probabilities or return_controls else result['mask']
