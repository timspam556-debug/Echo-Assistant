"""Causal, residual bottleneck ConvLSTM for the existing five-class U-Net."""
import torch
from torch import nn
from .models import UNet
from .orientation import OrientationNet


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels, hidden_channels):
        super().__init__()
        if min(input_channels, hidden_channels)<1:
            raise ValueError('Channel counts must be positive')
        self.hidden_channels=hidden_channels
        self.gates=nn.Conv2d(input_channels+hidden_channels,4*hidden_channels,3,padding=1)
        with torch.no_grad():
            self.gates.bias[hidden_channels:2*hidden_channels].fill_(1)

    def forward(self,x,state=None):
        if state is None:
            h=x.new_zeros(len(x),self.hidden_channels,*x.shape[-2:])
            c=torch.zeros_like(h)
        else:
            h,c=state
        i,f,o,g=self.gates(torch.cat((x,h),1)).chunk(4,1)
        c=f.sigmoid()*c+i.sigmoid()*g.tanh()
        return o.sigmoid()*c.tanh(),c


class TemporalUNet(nn.Module):
    architecture='unet_convlstm_v1'

    def __init__(self,base_channels=16,hidden_channels=32,with_orientation=False):
        super().__init__()
        self.frame_model=UNet(out_channels=5,base_channels=base_channels)
        self.cell=ConvLSTMCell(base_channels*16,hidden_channels)
        self.projection=nn.Conv2d(hidden_channels,base_channels*16,1)
        # Starts as exactly the supplied single-frame model, not a random new head.
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.orienter=OrientationNet() if with_orientation else None
        self.finetune_backbone=False

    def set_finetune(self,enabled):
        self.finetune_backbone=enabled
        self.frame_model.requires_grad_(enabled)
        if self.orienter is not None:
            self.orienter.requires_grad_(False)
            self.orienter.eval()

    def train(self,mode=True):
        super().train(mode)
        self.frame_model.train(mode and self.finetune_backbone)
        if self.orienter is not None:self.orienter.eval()
        return self

    def encode(self,x):
        m=self.frame_model
        x1=m.inc(x);x2=m.down1(x1);x3=m.down2(x2);x4=m.down3(x3);x5=m.down4(x4)
        return x1,x2,x3,x4,x5

    def decode(self,features,bottleneck):
        x1,x2,x3,x4,_=features;m=self.frame_model
        x=m.up1(bottleneck,x4);x=m.up2(x,x3);x=m.up3(x,x2);x=m.up4(x,x1)
        return m.out(x)

    def normalize(self,clip):
        if clip.ndim!=5 or clip.shape[2]!=1 or clip.shape[1]<1 or min(clip.shape[-2:])<16:
            raise ValueError('Expected [batch,time,1,height,width], dimensions >=16')
        rotate=torch.zeros(len(clip),dtype=torch.bool,device=clip.device)
        if self.orienter is not None:
            with torch.no_grad():
                scores=self.orienter(clip[:,-1])
                if not torch.isfinite(scores).all():raise ValueError('Nonfinite orientation scores')
                rotate=scores.argmax(1).bool()
        clip=torch.where(rotate[:,None,None,None,None],clip.flip((-2,-1)),clip)
        return clip,rotate

    def forward(self,clip,controls=False):
        clip,rotate=self.normalize(clip)
        state=None
        # State is new for each clip. No frames from another source or future enter it.
        for t in range(clip.shape[1]):
            features=self.encode(clip[:,t])
            state=self.cell(features[-1],state)
        scores=self.decode(features,features[-1]+self.projection(state[0]))
        undo=lambda z:torch.where(rotate[:,None,None,None],z.flip((-2,-1)),z)
        if not controls:return undo(scores)
        single=self.decode(features,features[-1])
        repeated=None
        for _ in range(clip.shape[1]):repeated=self.cell(features[-1],repeated)
        repeated_scores=self.decode(features,features[-1]+self.projection(repeated[0]))
        return dict(temporal=undo(scores),single=undo(single),repeated=undo(repeated_scores))


def build_temporal(saved,hidden_channels=32,finetune=False):
    weights=saved['model_state_dict']
    if weights['out.weight'].shape[0]!=5:raise ValueError('Need five-class U-Net weights')
    base=int(weights['inc.layers.0.weight'].shape[0])
    cfg=saved.get('config',{})
    if cfg.get('architecture')==TemporalUNet.architecture:
        hidden_channels=int(cfg['hidden_channels'])
    model=TemporalUNet(base,hidden_channels,'orientation_state_dict' in saved)
    model.frame_model.load_state_dict(weights,strict=True)
    if model.orienter is not None:model.orienter.load_state_dict(saved['orientation_state_dict'],strict=True)
    if cfg.get('architecture')==TemporalUNet.architecture:
        model.cell.load_state_dict(saved['convlstm_state_dict'],strict=True)
        model.projection.load_state_dict(saved['projection_state_dict'],strict=True)
    elif cfg.get('architecture'):
        raise ValueError('Unsupported source architecture')
    model.set_finetune(finetune)
    return model
