"""Causal space-time 3D U-Net: H/W/T input, last-frame 2D segmentation output."""
import torch
from torch import nn
from torch.nn import functional as F
from .orientation import OrientationNet


class CausalConv3d(nn.Conv3d):
    def __init__(self,inputs,outputs):super().__init__(inputs,outputs,3,padding=(0,1,1))
    def forward(self,x):return super().forward(F.pad(x,(0,0,0,0,2,0)))


class DoubleConv3D(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__();self.layers=nn.Sequential(CausalConv3d(inputs,outputs),nn.ReLU(inplace=True),CausalConv3d(outputs,outputs),nn.ReLU(inplace=True))
    def forward(self,x):return self.layers(x)


class Down3D(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__();self.layers=nn.Sequential(nn.MaxPool3d((1,2,2)),DoubleConv3D(inputs,outputs))
    def forward(self,x):return self.layers(x)


class Up3D(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__();self.up=nn.ConvTranspose3d(inputs,outputs,(1,2,2),stride=(1,2,2));self.conv=DoubleConv3D(2*outputs,outputs)
    def forward(self,x,skip):
        x=self.up(x);dy=skip.size(-2)-x.size(-2);dx=skip.size(-1)-x.size(-1)
        x=F.pad(x,(dx//2,dx-dx//2,dy//2,dy-dy//2))
        return self.conv(torch.cat((skip,x),1))


class UNet3D(nn.Module):
    def __init__(self,base_channels=16):
        super().__init__();c=base_channels
        if c<1:raise ValueError('Invalid channel count')
        self.inc=DoubleConv3D(1,c);self.down1=Down3D(c,2*c);self.down2=Down3D(2*c,4*c)
        self.down3=Down3D(4*c,8*c);self.down4=Down3D(8*c,16*c)
        self.up1=Up3D(16*c,8*c);self.up2=Up3D(8*c,4*c);self.up3=Up3D(4*c,2*c);self.up4=Up3D(2*c,c)
        self.out=nn.Conv3d(c,5,1)
    def forward(self,x):
        if x.ndim!=5 or x.shape[1]!=1 or x.shape[2]<1 or min(x.shape[-2:])<16:raise ValueError('Expected B,1,T,H,W, spatial dimensions >=16')
        a=self.inc(x);b=self.down1(a);c=self.down2(b);d=self.down3(c);e=self.down4(d)
        x=self.up1(e,d);x=self.up2(x,c);x=self.up3(x,b);x=self.up4(x,a)
        return self.out(x)


class Temporal3DUNet(nn.Module):
    architecture='unet3d_causal_v1'
    def __init__(self,base_channels=16,with_orientation=False):
        super().__init__();self.network=UNet3D(base_channels);self.orienter=OrientationNet() if with_orientation else None
        if self.orienter is not None:self.orienter.requires_grad_(False);self.orienter.eval()
    def train(self,mode=True):
        super().train(mode)
        if self.orienter is not None:self.orienter.eval()
        return self
    def normalize(self,clip):
        if clip.ndim!=5 or clip.shape[2]!=1 or clip.shape[1]<1 or min(clip.shape[-2:])<16:raise ValueError('Expected B,T,1,H,W, spatial dimensions >=16')
        rotate=torch.zeros(len(clip),dtype=torch.bool,device=clip.device)
        if self.orienter is not None:
            with torch.no_grad():
                scores=self.orienter(clip[:,-1])
                if not torch.isfinite(scores).all():raise ValueError('Nonfinite orientation scores')
                rotate=scores.argmax(1).bool()
        return torch.where(rotate[:,None,None,None,None],clip.flip((-2,-1)),clip),rotate
    def forward(self,clip,controls=False):
        clip,rotate=self.normalize(clip)
        undo=lambda x:torch.where(rotate[:,None,None,None],x.flip((-2,-1)),x)
        temporal=undo(self.network(clip.transpose(1,2))[:,:,-1])
        if not controls:return temporal
        single=undo(self.network(clip[:,-1:].transpose(1,2))[:,:,-1])
        repeated=clip[:,-1:].expand(-1,clip.shape[1],-1,-1,-1)
        repeated=undo(self.network(repeated.transpose(1,2))[:,:,-1])
        return dict(temporal=temporal,single=single,repeated=repeated)


def inflate_2d(network,state):
    target=network.state_dict()
    if set(state)!=set(target):raise ValueError('Source U-Net parameter names do not match 3D U-Net')
    transferred={}
    for name,value in target.items():
        original=state[name]
        if original.shape==value.shape:transferred[name]=original.clone()
        elif value.ndim==5 and original.ndim==4 and value.shape[:2]==original.shape[:2] and value.shape[-2:]==original.shape[-2:]:
            copied=torch.zeros_like(value)
            # Last temporal plane is the CURRENT frame under left-only temporal padding.
            copied[:,:,-1]=original;transferred[name]=copied
        else:raise ValueError('Cannot inflate parameter '+name)
    network.load_state_dict(transferred,strict=True)


def build_unet3d(saved):
    state=saved['model_state_dict'];cfg=saved.get('config',{});arch=cfg.get('architecture')
    if cfg.get('orientation_normalization') not in (None,'image180_v1'):raise ValueError('Unsupported orientation normalization')
    if cfg.get('orientation_normalization') and 'orientation_state_dict' not in saved:raise ValueError('Missing orientation weights')
    if state['out.weight'].shape[0]!=5:raise ValueError('Need a five-class source model')
    if arch not in (None,'unet_convlstm_v1',Temporal3DUNet.architecture):raise ValueError('Unsupported source architecture')
    model=Temporal3DUNet(int(state['inc.layers.0.weight'].shape[0]),'orientation_state_dict' in saved)
    if arch==model.architecture:
        if state['out.weight'].ndim!=5:raise ValueError('Invalid 3D checkpoint')
        model.network.load_state_dict(state,strict=True)
    else:
        if state['out.weight'].ndim!=4:raise ValueError('Expected source 2D U-Net')
        inflate_2d(model.network,state)
    if model.orienter is not None:model.orienter.load_state_dict(saved['orientation_state_dict'],strict=True)
    return model
