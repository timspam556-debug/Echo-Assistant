"""Inference for ordinary U-Net and causal ConvLSTM checkpoints."""
import io
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from echo_ai.models import UNet
from .media import gray
from echo_ai.temporal_context import causal_indices


class Segmenter:
    def __init__(self,path):
        torch.set_num_threads(2)
        self.path=str(Path(path).resolve())
        # Read one atomic checkpoint revision, even while last.pt is being replaced.
        with Path(path).open('rb') as f:
            stat=os.fstat(f.fileno());raw=f.read()
        self.signature=(stat.st_size,stat.st_mtime_ns)
        saved=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        state=saved['model_state_dict'];cfg=saved.get('config',{})
        architecture=cfg.get('architecture')
        self.temporal=architecture in ('unet_convlstm_v1','unet3d_causal_v1')
        self.model_name='3D U-Net' if architecture=='unet3d_causal_v1' else 'ConvLSTM' if self.temporal else 'U-Net'
        channels=int(state['out.weight'].shape[0])
        if channels not in (1,5):raise ValueError('Нужны веса U-Net проекта с 1 или 5 выходами')
        self.size=int(cfg.get('image_size',256))
        if not 16<=self.size<=1024:raise ValueError('Недопустимый image_size')
        self.sequence_length=int(cfg.get('sequence_length',5)) if self.temporal else 1
        if not 1<=self.sequence_length<=128:raise ValueError('Недопустимая длина окна временной модели')
        self.frame_stride=int(cfg.get('frame_stride',1)) if self.temporal else 1
        causal_indices(0,self.sequence_length,self.frame_stride)
        self.orienter=None;normalization=cfg.get('orientation_normalization')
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
                       orientation=normalization or 'none',diagnostic_only=bool(saved.get('diagnostic_only',False)),
                       architecture=architecture,model_name=self.model_name,temporal=self.temporal,sequence_length=self.sequence_length,frame_stride=self.frame_stride,epoch=saved.get('epoch'))

    def prepare_frame(self,image):
        a=gray(image);a=(a-a.min())/max(float(a.max()-a.min()),1e-8)
        h,w=a.shape;ratio=self.size/max(h,w);nh,nw=max(1,round(h*ratio)),max(1,round(w*ratio))
        x=F.interpolate(torch.from_numpy(a.copy())[None,None],size=(nh,nw),mode='bilinear',align_corners=False)
        dh,dw=self.size-nh,self.size-nw
        return F.pad(x,(dw//2,dw-dw//2,dh//2,dh-dh//2)),(h,w,nh,nw,dh,dw)

    def restore(self,logits,geometry):
        if not torch.isfinite(logits).all():raise ValueError('Модель вернула NaN/Inf')
        h,w,nh,nw,dh,dw=geometry
        scores=logits[:,:,dh//2:dh//2+nh,dw//2:dw//2+nw]
        scores=F.interpolate(scores,size=(h,w),mode='bilinear',align_corners=False)
        binary=scores.shape[1]==1
        values=scores[:,0].sigmoid()[0].cpu().numpy() if binary else scores.argmax(1)[0].cpu().numpy()
        mask=(values>self.threshold).astype(np.uint8) if binary else values.astype(np.uint8)
        return dict(mask=mask,probabilities=values if binary else None)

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
                restored={name:self.restore(scores,geometry)['mask'] for name,scores in outputs.items()}
                return dict(mask=restored['temporal'],probabilities=None,controls=restored)
            return self.restore(self.model(clip),geometry)

    def predict_repeated(self,image,return_probabilities=False,return_controls=False):
        if not self.temporal:return self.predict(image,return_probabilities,return_controls)
        x,geometry=self.prepare_frame(image)
        clip=x[:,None].expand(-1,self.sequence_length,-1,-1,-1)
        result=self._temporal_result(clip,geometry,return_controls)
        result.update(input_mode='repeated_frame',repeated_frame_count=self.sequence_length,history_available=False)
        return result if return_probabilities or return_controls else result['mask']

    def predict_sequence(self,frames,return_probabilities=False,return_controls=False):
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
