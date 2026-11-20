"""Train causal space-time 3D U-Net; only the last frame of each window is supervised."""
import argparse,hashlib,io,json,random,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from echo_ai.unet3d import Temporal3DUNet,build_unet3d
from echo_ai.losses import ForegroundSegmentationLoss
from temporal_data import TemporalDataset,validate_splits,resize_image
from train_temporal import evaluate,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True);source.add_argument('--checkpoint',type=Path);source.add_argument('--resume',type=Path)
    p.add_argument('--epochs',type=int,default=5);p.add_argument('--threads',type=int,default=5)
    p.add_argument('--sequence-length',type=int);p.add_argument('--frame-stride',type=int)
    p.add_argument('--batch-size',type=int);p.add_argument('--lr',type=float);p.add_argument('--class-confusion-multiplier',type=float)
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--check-data',action='store_true');p.add_argument('--check-samples',type=int,default=2)
    p.add_argument('--eval-only',action='store_true');p.add_argument('--export-dir',type=Path);p.add_argument('--export-count',type=int,default=6)
    args=p.parse_args()
    if min(args.epochs,args.threads,args.check_samples)<1 or args.export_count<0:p.error('Invalid positive options')
    if args.export_dir and not args.eval_only:p.error('--export-dir requires --eval-only')
    torch.set_num_threads(args.threads);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    path=args.resume or args.checkpoint;raw=path.read_bytes();saved=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True);old=saved.get('config',{})
    if args.resume and old.get('architecture')!=Temporal3DUNet.architecture:p.error('Resume requires a 3D U-Net checkpoint')
    defaults=dict(sequence_length=old.get('sequence_length',5),frame_stride=old.get('frame_stride',4),batch_size=1,lr=3e-5,class_confusion_multiplier=old.get('class_confusion_multiplier',2))
    for name,default in defaults.items():
        inherited=old.get(name,default) if args.resume else default;value=getattr(args,name)
        if args.resume and value is not None and value!=inherited:p.error('Resume must retain '+name)
        setattr(args,name,inherited if value is None else value)
    if min(args.sequence_length,args.frame_stride,args.batch_size)<1 or not np.isfinite([args.lr,args.class_confusion_multiplier]).all() or args.lr<=0 or args.class_confusion_multiplier<1:p.error('Invalid settings')
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    train=TemporalDataset(args.data,'training',args.sequence_length,frame_stride=args.frame_stride)
    val=TemporalDataset(args.data,'validation',args.sequence_length,frame_stride=args.frame_stride)
    try:
        validate_splits(train,val)
        if train.size!=int(old.get('image_size',256)):p.error('Dataset/checkpoint image size mismatch')
        model=build_unet3d(saved).to(device)
        used={r['sequence_key'] for r in train.rows+val.rows}
        selection=dict(training=train.rows,validation=val.rows,sequences={k:train.sequences[k] for k in sorted(used)})
        if args.resume and selection!=saved.get('selection'):p.error('Resume selection mismatch')
        print(f'3D U-Net: обучение {len(train)}, проверка {len(val)}. Окно {args.sequence_length}, шаг {args.frame_stride}, размер {train.size}.',flush=True)
        print('3-я ось — время; маска только последнего кадра. Контроль «один кадр» — та же 3D-сеть с T=1.',flush=True)
        if old.get('architecture')!=model.architecture:print('Перенесена кадровая U-Net. Ветка ConvLSTM не переносится; временные свёртки обучаются заново.',flush=True)
        if args.check_data:
            for data in (train,val):
                for i in range(min(args.check_samples,len(data))):
                    x,y,w=data[i]
                    if not torch.allclose(x[-1,0],torch.from_numpy(resize_image(data.current_image(i),data.size)),atol=1e-6):raise ValueError('Current frame/target mismatch')
                    if x.shape!=(args.sequence_length,1,data.size,data.size) or y.shape!=(data.size,data.size) or not 0<w<=1:raise ValueError('Invalid training sample')
            metrics=evaluate(model,val,device,limit=args.check_samples)
            print(summary(0,args.epochs,metrics),flush=True)
            print('Проверка завершена: обучение не запускалось, веса не сохранялись.',flush=True);return
        if args.export_dir:args.export_dir.mkdir(parents=True,exist_ok=False)
        initial=evaluate(model,val,device,export_dir=args.export_dir,export_count=args.export_count)
        print(summary(0,args.epochs,initial),flush=True)
        if args.eval_only:
            if args.export_dir:(args.export_dir/'metrics.json').write_text(json.dumps(dict(architecture=model.architecture,metrics=initial),indent=2),encoding='utf-8')
            return
        optimizer=torch.optim.Adam(model.network.parameters(),lr=args.lr);generator=torch.Generator().manual_seed(42);start=1
        if args.resume:
            optimizer.load_state_dict(saved['optimizer_state_dict']);generator.set_state(saved['loader_rng_state']);torch.set_rng_state(saved['torch_rng_state'])
            if device=='cuda' and 'cuda_rng_state' in saved:torch.cuda.set_rng_state_all(saved['cuda_rng_state'])
            start=int(saved['epoch'])+1
            if args.epochs<start:p.error('--epochs is final total epoch and must exceed saved epoch')
        best=initial['metrics']['temporal']['mean_dice'];best_epoch=start-1;historical=None
        if args.resume:
            best_path=path.with_name('best.pt')
            if not best_path.exists():p.error('Resume requires sibling best.pt')
            candidate=torch.load(best_path,map_location='cpu',weights_only=True)
            if candidate.get('selection')!=selection or candidate.get('config',{}).get('architecture')!=model.architecture:p.error('Historical best mismatch')
            candidate_config=candidate.get('config',{})
            for name in ['sequence_length','frame_stride','batch_size','lr','class_confusion_multiplier']:
                if candidate_config.get(name)!=getattr(args,name):p.error('Historical best configuration mismatch: '+name)
            if candidate_config.get('image_size')!=train.size:p.error('Historical best image size mismatch')
            value=candidate['metrics']['metrics']['temporal']['mean_dice']
            if not np.isfinite(value) or not 0<=value<=1:p.error('Invalid historical best score')
            if value>=best:historical=candidate;best=value;best_epoch=int(candidate['epoch'])
        run=ROOT/'outputs/training/unet3d'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run.mkdir(parents=True,exist_ok=False)
        config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
        config.update(architecture=model.architecture,image_size=train.size,base_channels=int(model.network.inc.layers[0].weight.shape[0]),
                      source_sha256=hashlib.sha256(raw).hexdigest(),source_epoch=saved.get('epoch'),
                      orientation_normalization='image180_v1' if model.orienter is not None else None,
                      initialization='loaded_3d' if old.get('architecture')==model.architecture else 'current_plane_2d_inflation',
                      evaluation_version='temporal_native_v1',temporal_padding='left_only',target='last frame',state_policy='independent causal windows')
        (run/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8');(run/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
        def save(name,epoch,metrics,existing=None):
            value=existing
            if value is None:
                value=dict(epoch=epoch,config=config,model_state_dict=model.network.state_dict(),optimizer_state_dict=optimizer.state_dict(),
                           metrics=metrics,selection=selection,val_mean_dice=metrics['metrics']['temporal']['mean_dice'],best_score=best,best_epoch=best_epoch,
                           loader_rng_state=generator.get_state(),torch_rng_state=torch.get_rng_state())
                if model.orienter is not None:value['orientation_state_dict']=model.orienter.state_dict()
                if device=='cuda':value['cuda_rng_state']=torch.cuda.get_rng_state_all()
            temporary=run/(name+'.tmp');torch.save(value,temporary);temporary.replace(run/name)
        save('best.pt',start-1,initial,historical);print('Результаты:',run,flush=True)
        loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0,generator=generator)
        criterion=ForegroundSegmentationLoss(.1,class_confusion_multiplier=args.class_confusion_multiplier).to(device)
        with (run/'history.jsonl').open('w',encoding='utf-8') as history:
            history.write(json.dumps(dict(epoch=start-1,metrics=initial))+'\n');history.flush()
            for epoch in range(start,args.epochs+1):
                started=time.perf_counter();model.train();total=count=0
                for step,(clip,mask,weight) in enumerate(loader,1):
                    clip,mask,weight=clip.to(device),mask.to(device),weight.to(device=device,dtype=torch.float32)
                    optimizer.zero_grad(set_to_none=True);logits=model(clip)
                    errors=torch.stack([criterion(logits[i:i+1],mask[i:i+1]) for i in range(len(clip))]);loss=(errors*weight).mean()
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.network.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                    total+=loss.item()*len(clip);count+=len(clip)
                    if step%25==0 or step==len(loader):print(f'  train: {step}/{len(loader)}',flush=True)
                metrics=evaluate(model,val,device);current=metrics['metrics']['temporal']['mean_dice'];improved=current>best
                if improved:best=current;best_epoch=epoch
                save('last.pt',epoch,metrics)
                if improved:save('best.pt',epoch,metrics)
                if epoch%5==0:save(f'epoch_{epoch:03d}.pt',epoch,metrics)
                seconds=time.perf_counter()-started
                history.write(json.dumps(dict(epoch=epoch,train_loss=total/count,metrics=metrics,seconds=seconds,best_epoch=best_epoch))+'\n');history.flush()
                print(summary(epoch,args.epochs,metrics,total/count,seconds,improved),flush=True)
    finally:train.close();val.close()


if __name__=='__main__':main()
