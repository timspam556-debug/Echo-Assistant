"""Native-resolution validation and guarded checkpoint selection."""
import numpy as np
import torch
from torch.nn import functional as F


def native_labels(logits, original_shape, resized_shape, pad):
    h,w=resized_shape;top,left=pad
    scores=logits[:,:,top:top+h,left:left+w]
    return F.interpolate(scores,size=original_shape,mode='bilinear',align_corners=False).argmax(1)


def evaluate_native(model, dataset, device, criterion):
    model.eval();sources={};losses=[];empty=fp_frames=fp_pixels=empty_pixels=0
    with torch.inference_mode():
        for i,row in enumerate(dataset.rows):
            x,y=dataset[i]
            logits=model(x[None].to(device))
            loss=criterion(logits,y[None].to(device))
            if not torch.isfinite(loss) or not torch.isfinite(logits).all():raise ValueError('Nonfinite evaluation')
            losses.append(loss.item())
            with np.load(dataset.root/row['sample_path'],allow_pickle=False) as data:
                truth=torch.as_tensor(data['mask'].astype(np.int64),device=device)
            h,w=truth.shape;scale=dataset.size/max(h,w)
            nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
            prediction=native_labels(logits,(h,w),(nh,nw),((dataset.size-nh)//2,(dataset.size-nw)//2))[0]
            if not truth.any():
                n=int((prediction!=0).sum());empty+=1;fp_pixels+=n;empty_pixels+=h*w
                # Ignore traces smaller than 0.1% for the frame-level diagnostic.
                fp_frames+=int(n/(h*w)>=.001)
            key=row.get('domain','unknown')
            inter,denom=sources.setdefault(key,(torch.zeros(4,device=device,dtype=torch.float64),torch.zeros(4,device=device,dtype=torch.float64)))
            for k in range(1,5):
                p,t=prediction==k,truth==k
                inter[k-1]+=(p&t).sum();denom[k-1]+=p.sum()+t.sum()
    source_dice={};class_scores=[]
    for name,(inter,denom) in sources.items():
        dice=torch.where(denom>0,2*inter/denom.clamp_min(1),torch.ones_like(denom)).cpu().numpy()
        source_dice[name]=float(dice.mean());class_scores.append(dice)
    dice=np.mean(class_scores,axis=0).tolist()
    return dict(loss=float(np.mean(losses)),dice=dice,mean_dice=float(np.mean(dice)),source_dice=source_dice,
                empty_frames=empty,fp_frame_rate=fp_frames/max(empty,1),fp_pixel_rate=fp_pixels/max(empty_pixels,1))


def selection_score(metrics):
    return metrics['validation']['mean_dice'] - .1*metrics.get('background_validation',{}).get('fp_pixel_rate',0)


def eligible(metrics,reference,background_limit=1.0):
    # A source cannot lose more than one Dice percentage point vs starting weights.
    for name,value in reference['validation']['source_dice'].items():
        if metrics['validation']['source_dice'].get(name,-1)<value-.01:return False
    if 'background_validation' in reference:
        if metrics['background_validation']['fp_pixel_rate']>min(background_limit,reference['background_validation']['fp_pixel_rate']+.002):return False
    return True
