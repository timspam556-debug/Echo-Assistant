"""Train causal U-Net + ConvLSTM on true CardiacUDC context; never use future frames."""
import argparse
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from echo_ai.temporal import build_temporal,TemporalUNet
from echo_ai.losses import ForegroundSegmentationLoss
from temporal_data import TemporalDataset,validate_splits,resize_image
from evaluation import native_labels


def dice_values(inter,denom):
    return np.where(denom>0,2*inter/np.maximum(denom,1),1).tolist()


def native_prediction(logits,mask_shape,size):
    h,w=mask_shape;scale=size/max(h,w)
    nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
    return native_labels(logits,(h,w),(nh,nw),((size-nh)//2,(size-nw)//2))[0].cpu().numpy().astype('uint8')


def export_prediction(directory,index,row,image,truth,predictions):
    from PIL import Image,ImageDraw
    values=image.astype(np.float32);values=(values-values.min())/max(float(values.max()-values.min()),1e-8)
    rgb=np.repeat(np.rint(values*255).astype('uint8')[:,:,None],3,axis=2)
    palette=np.array([[0,0,0],[240,70,70],[65,145,255],[190,85,230],[70,215,125]],dtype='uint8')
    panels=[]
    for title,mask in [('Image',None),('Single frame',predictions['single']),('ConvLSTM',predictions['temporal']),('Provided mask',truth)]:
        view=rgb.copy()
        if mask is not None:
            selected=mask!=0
            view[selected]=np.rint(.55*view[selected]+.45*palette[mask[selected]]).astype('uint8')
        panel=Image.new('RGB',(view.shape[1],view.shape[0]+32),(20,25,32))
        panel.paste(Image.fromarray(view),(0,32));ImageDraw.Draw(panel).text((8,8),title,fill='white');panels.append(panel)
    canvas=Image.new('RGB',(sum(p.width for p in panels),max(p.height for p in panels)))
    offset=0
    for panel in panels:canvas.paste(panel,(offset,0));offset+=panel.width
    stem=f'{index:03d}_{row["sequence_key"]}_{int(row["frame_index"]):04d}'
    canvas.save(directory/(stem+'_comparison.png'))
    Image.fromarray(predictions['temporal']).save(directory/(stem+'_mask.png'))
    (directory/(stem+'.json')).write_text(json.dumps({k:v for k,v in row.items()},indent=2),encoding='utf-8')


def evaluate(model,dataset,device,limit=None,export_dir=None,export_count=6):
    model.eval();names=('temporal','single','repeated')
    inter={name:np.zeros(4,np.float64) for name in names};denom={name:np.zeros(4,np.float64) for name in names}
    corrected_inter=np.zeros(4,np.float64);corrected_denom=np.zeros(4,np.float64);corrected=0
    count=min(len(dataset),limit) if limit is not None else len(dataset)
    with torch.inference_mode():
        for i in range(count):
            x,_,_=dataset[i];truth=dataset.native_mask(i)
            scores=model(x[None].to(device),controls=True)
            predictions={}
            for name in names:
                if not torch.isfinite(scores[name]).all():raise ValueError('Nonfinite prediction')
                pred=native_prediction(scores[name],truth.shape,dataset.size);predictions[name]=pred
                for k in range(1,5):
                    p,t=pred==k,truth==k
                    inter[name][k-1]+=(p&t).sum();denom[name][k-1]+=p.sum()+t.sum()
                    if name=='temporal' and dataset.rows[i].get('annotation_quality')=='corrected':
                        corrected_inter[k-1]+=(p&t).sum();corrected_denom[k-1]+=p.sum()+t.sum()
            corrected+=int(dataset.rows[i].get('annotation_quality')=='corrected')
            if export_dir is not None and i<export_count:
                export_prediction(export_dir,i,dataset.rows[i],dataset.current_image(i),truth,predictions)
    metrics={name:dict(dice=dice_values(inter[name],denom[name]),mean_dice=float(np.mean(dice_values(inter[name],denom[name])))) for name in names}
    return dict(frames=count,metrics=metrics,context_gain=metrics['temporal']['mean_dice']-metrics['repeated']['mean_dice'],
                corrected_frames=corrected,corrected_dice=dice_values(corrected_inter,corrected_denom) if corrected else None)


def summary(epoch,total,metrics,loss=None,seconds=0,improved=False):
    m=metrics['metrics'];prefix='До обучения' if loss is None else f'Эпоха {epoch}/{total}'
    text=(f'{prefix} | Dice={m["temporal"]["mean_dice"]:.4f}'
          f' | один кадр={m["single"]["mean_dice"]:.4f}'
          f' | повтор кадра={m["repeated"]["mean_dice"]:.4f}'
          f' | вклад контекста={metrics["context_gain"]:+.4f}')
    if loss is not None:text+=f' | ошибка={loss:.4f} | {seconds:.0f} с'
    if improved:text+=' | сохранена лучшая модель'
    return text


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint',type=Path);source.add_argument('--resume',type=Path)
    p.add_argument('--checkpoint-sha256')
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--threads',type=int,default=5)
    p.add_argument('--sequence-length',type=int,default=None)
    p.add_argument('--frame-stride',type=int,default=None,help='Source frame spacing: 2 gives t-8,t-6,t-4,t-2,t for length 5')
    p.add_argument('--batch-size',type=int,default=None);p.add_argument('--hidden-channels',type=int,default=None)
    p.add_argument('--lr',type=float,default=None);p.add_argument('--backbone-lr',type=float,default=None)
    p.add_argument('--class-confusion-multiplier',type=float,default=None)
    p.add_argument('--finetune-backbone',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='cpu')
    p.add_argument('--check-data',action='store_true');p.add_argument('--check-samples',type=int,default=2)
    p.add_argument('--eval-only',action='store_true');p.add_argument('--export-dir',type=Path)
    p.add_argument('--export-count',type=int,default=6)
    args=p.parse_args()
    if min(args.epochs,args.threads,args.check_samples)<1 or args.export_count<0:p.error('Invalid positive options')
    if args.export_dir and not args.eval_only:p.error('--export-dir requires --eval-only')
    torch.set_num_threads(args.threads);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    path=args.resume or args.checkpoint;raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    if args.checkpoint_sha256 and digest!=args.checkpoint_sha256:p.error('Checkpoint hash mismatch')
    saved=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True);old=saved.get('config',{})
    defaults=dict(sequence_length=old.get("sequence_length",5),frame_stride=old.get("frame_stride",1),batch_size=1,hidden_channels=old.get("hidden_channels",32),lr=1e-3,backbone_lr=1e-5,
                  class_confusion_multiplier=old.get('class_confusion_multiplier',1),finetune_backbone=False)
    for name,default in defaults.items():
        value=getattr(args,name);inherited=old.get(name,default) if args.resume else default
        if args.resume and value is not None and value!=inherited:p.error('Resume must retain '+name)
        setattr(args,name,inherited if value is None else value)
    if args.resume and old.get('architecture')!=TemporalUNet.architecture:p.error('Resume requires a temporal checkpoint')
    if old.get('architecture')==TemporalUNet.architecture and args.hidden_channels!=old['hidden_channels']:
        p.error('Saved temporal hidden size differs; retain --hidden-channels')
    if min(args.sequence_length,args.frame_stride,args.batch_size,args.hidden_channels)<1 or not np.isfinite([args.lr,args.backbone_lr,args.class_confusion_multiplier]).all() or min(args.lr,args.backbone_lr)<=0 or args.class_confusion_multiplier<1:
        p.error('Invalid settings')
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    train=TemporalDataset(args.data,'training',args.sequence_length,frame_stride=args.frame_stride)
    val=TemporalDataset(args.data,'validation',args.sequence_length,frame_stride=args.frame_stride)
    try:
        validate_splits(train,val)
        if train.size!=int(old.get('image_size',256)):p.error('Dataset/checkpoint image size mismatch')
        model=build_temporal(saved,args.hidden_channels,args.finetune_backbone).to(device)
        used={row['sequence_key'] for row in train.rows+val.rows}
        selection={'training':train.rows,'validation':val.rows,'sequences':{key:train.sequences[key] for key in sorted(used)}}
        if args.resume and selection!=saved.get('selection'):p.error('Resume selection mismatch')
        print(f'Кадры-цели: обучение {len(train)}, проверка {len(val)}. Окно: {args.sequence_length}, шаг: {args.frame_stride}; охват: {(args.sequence_length-1)*args.frame_stride} кадров назад.',flush=True)
        if args.check_data:
            for ds in (train,val):
                for i in range(min(args.check_samples,len(ds))):
                    x,y,w=ds[i]
                    if not torch.allclose(x[-1,0],torch.from_numpy(resize_image(ds.current_image(i),ds.size)),atol=1e-6):raise ValueError('Last input/target alignment mismatch')
                    if x.shape!=(args.sequence_length,1,ds.size,ds.size) or y.shape!=(ds.size,ds.size) or not 0<w<=1:raise ValueError('Invalid training sample')
            metrics=evaluate(model,val,device,limit=args.check_samples)
            print(summary(0,args.epochs,metrics),flush=True)
            if old.get('architecture')!=TemporalUNet.architecture:
                if abs(metrics['metrics']['temporal']['mean_dice']-metrics['metrics']['single']['mean_dice'])>1e-6:raise ValueError('Initial temporal model must match source U-Net')
            print('Проверка завершена: обучение не запускалось, веса не сохранялись.',flush=True)
            return
        if args.export_dir:
            args.export_dir.mkdir(parents=True,exist_ok=False)
        initial=evaluate(model,val,device,export_dir=args.export_dir,export_count=args.export_count)
        print(summary(0,args.epochs,initial),flush=True)
        if args.eval_only:
            if args.export_dir:(args.export_dir/'metrics.json').write_text(json.dumps(initial,indent=2),encoding='utf-8')
            return
        groups=[dict(params=list(model.cell.parameters())+list(model.projection.parameters()),lr=args.lr)]
        if args.finetune_backbone:groups.append(dict(params=model.frame_model.parameters(),lr=args.backbone_lr))
        optimizer=torch.optim.Adam(groups)
        generator=torch.Generator().manual_seed(42)
        start=1
        if args.resume:
            optimizer.load_state_dict(saved['optimizer_state_dict']);generator.set_state(saved['loader_rng_state'])
            torch.set_rng_state(saved['torch_rng_state'])
            if device=='cuda' and 'cuda_rng_state' in saved:torch.cuda.set_rng_state_all(saved['cuda_rng_state'])
            start=int(saved['epoch'])+1
            if args.epochs<start:p.error('--epochs is the total final epoch and must exceed saved epoch')
        criterion=ForegroundSegmentationLoss(.1,class_confusion_multiplier=args.class_confusion_multiplier).to(device)
        loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0,generator=generator)
        best=initial['metrics']['temporal']['mean_dice'];best_epoch=start-1;historical=None
        if args.resume:
            best_path=path.with_name('best.pt')
            if not best_path.exists():p.error('Resume requires sibling best.pt')
            candidate=torch.load(best_path,map_location='cpu',weights_only=True)
            if candidate.get('selection')!=selection:p.error('Historical best selection mismatch')
            value=candidate['metrics']['metrics']['temporal']['mean_dice']
            if value>=best:historical=candidate;best=value;best_epoch=int(candidate['epoch'])
        run=ROOT/'outputs/training/temporal'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run.mkdir(parents=True,exist_ok=False)
        config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
        config.update(architecture=TemporalUNet.architecture,image_size=train.size,base_channels=model.frame_model.inc.layers[0].out_channels,
                      source_sha256=digest,orientation_normalization='image180_v1' if model.orienter is not None else None,
                      evaluation_version='temporal_native_v1',state_policy='reset each causal window',target='last frame')
        (run/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        (run/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
        def save(name,epoch,metrics,value=None):
            if value is None:
                value=dict(epoch=epoch,config=config,model_state_dict=model.frame_model.state_dict(),
                           convlstm_state_dict=model.cell.state_dict(),projection_state_dict=model.projection.state_dict(),
                           optimizer_state_dict=optimizer.state_dict(),metrics=metrics,selection=selection,
                           val_mean_dice=metrics['metrics']['temporal']['mean_dice'],best_score=best,best_epoch=best_epoch,
                           loader_rng_state=generator.get_state(),torch_rng_state=torch.get_rng_state())
                if model.orienter is not None:value['orientation_state_dict']=model.orienter.state_dict()
                if device=='cuda':value['cuda_rng_state']=torch.cuda.get_rng_state_all()
            temp=run/(name+'.tmp');torch.save(value,temp);temp.replace(run/name)
        save('best.pt',start-1,initial,historical)
        print('Результаты:',run,flush=True)
        with (run/'history.jsonl').open('w',encoding='utf-8') as history:
            history.write(json.dumps(dict(epoch=start-1,metrics=initial))+'\n');history.flush()
            for epoch in range(start,args.epochs+1):
                started=time.perf_counter();model.train();total=count=0
                for step,(clip,mask,weight) in enumerate(loader,1):
                    clip,mask,weight=clip.to(device),mask.to(device),weight.to(device=device,dtype=torch.float32)
                    optimizer.zero_grad(set_to_none=True);logits=model(clip)
                    errors=torch.stack([criterion(logits[j:j+1],mask[j:j+1]) for j in range(len(clip))])
                    loss=(errors*weight).mean()
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group['params']],1.,error_if_nonfinite=True)
                    optimizer.step();total+=loss.item()*len(clip);count+=len(clip)
                    if step%50==0 or step==len(loader):print(f'  train: {step}/{len(loader)}',flush=True)
                metrics=evaluate(model,val,device);current=metrics['metrics']['temporal']['mean_dice'];improved=current>best
                if improved:best=current;best_epoch=epoch
                save('last.pt',epoch,metrics)
                if improved:save('best.pt',epoch,metrics)
                if epoch%5==0:save(f'epoch_{epoch:03d}.pt',epoch,metrics)
                seconds=time.perf_counter()-started
                history.write(json.dumps(dict(epoch=epoch,train_loss=total/count,metrics=metrics,seconds=seconds,best_epoch=best_epoch))+'\n');history.flush()
                print(summary(epoch,args.epochs,metrics,total/count,seconds,improved),flush=True)
        train.close();val.close()
    finally:
        train.close()
        val.close()


if __name__=='__main__':main()
