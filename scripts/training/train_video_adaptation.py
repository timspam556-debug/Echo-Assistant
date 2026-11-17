"""Small video-domain experiment. No changes to production checkpoints."""
import argparse,csv,json,random,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,WeightedRandomSampler
from train_cardiacudc import ReviewedDataset,run_epoch,UNet,ForegroundSegmentationLoss
ROOT=Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT=ROOT/'outputs/training/multiclass/20261116_203239_381600/best.pt'

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data',type=Path,default=ROOT/'outputs/datasets/video_adaptation_v1')
 p.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
 p.add_argument('--epochs',type=int,default=10);p.add_argument('--threads',type=int,default=5)
 p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--batch-size',type=int,default=4)
 p.add_argument('--steps-per-epoch',type=int,default=32);p.add_argument('--video-fraction',type=float,default=.2)
 p.add_argument('--check-data',action='store_true');p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 args=p.parse_args()
 if min(args.epochs,args.threads,args.batch_size,args.steps_per_epoch)<1 or args.lr<=0 or not 0<args.video_fraction<1:p.error('Invalid options')
 if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
 torch.set_num_threads(args.threads);torch.manual_seed(42);np.random.seed(42);random.seed(42)
 saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
 if saved['model_state_dict']['out.weight'].shape[0]!=5:raise ValueError('Need 5-class checkpoint')
 size=int(saved['config'].get('image_size',256));base=int(saved['config']['base_channels'])
 datasets={k:ReviewedDataset(args.data,k,size) for k in ['training','validation','video_validation']}
 if datasets['training'].patients&(datasets['validation'].patients|datasets['video_validation'].patients):raise ValueError('Group leakage')
 seen={}
 for split,ds in datasets.items():
  for r in ds.rows:
   digest=r['file_sha256']
   if digest in seen and seen[digest]!=split:raise ValueError('Duplicate across splits')
   seen[digest]=split
 model=UNet(out_channels=5,base_channels=base);model.load_state_dict(saved['model_state_dict'],strict=True)
 criterion=ForegroundSegmentationLoss(.1)
 if args.check_data:
  for ds in datasets.values():
   for i in range(len(ds)):
    x,y=ds[i];assert x.shape==(1,size,size) and torch.isfinite(x).all()
  model.eval()
  with torch.inference_mode():
   x,y=datasets['video_validation'][0];loss=criterion(model(x[None]),y[None]);assert torch.isfinite(loss)
  print('All datasets and 5-class checkpoint OK; no training performed.');return
 model.to(args.device);criterion.to(args.device)
 optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
 train=datasets['training'];nnew=sum(r['domain']=='Video_Without_Mask' for r in train.rows);nold=len(train)-nnew
 if not nnew or not nold:raise ValueError('Need both domains')
 weights=[args.video_fraction/nnew if r['domain']=='Video_Without_Mask' else (1-args.video_fraction)/nold for r in train.rows]
 generator=torch.Generator().manual_seed(42)
 sampler=WeightedRandomSampler(weights,args.steps_per_epoch*args.batch_size,replacement=True,generator=generator)
 loader=DataLoader(train,batch_size=args.batch_size,sampler=sampler,num_workers=0)
 val={k:DataLoader(datasets[k],batch_size=args.batch_size,num_workers=0) for k in ['validation','video_validation']}
 run=ROOT/'outputs/training/experiments'/('video_adaptation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));run.mkdir(parents=True,exist_ok=False)
 config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
 config.update(base_channels=base,image_size=size,out_channels=5,experimental=True,seed=42,label_mapping='0 background, 1 LV, 2 LA, 3 RA, 4 RV',annotation_quality='user draft, not expert verified',augmentation='none: isolate effect of new data')
 (run/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
 (run/'selection.json').write_text(json.dumps({k:d.rows for k,d in datasets.items()},indent=2),encoding='utf-8')
 print('Results:',run,flush=True)
 print(f'Train pool: {nold} old + {nnew} new; {args.steps_per_epoch} batches/epoch; expected new fraction {args.video_fraction:.0%}',flush=True)
 def evaluate():
  return {k:run_epoch(model,l,args.device,criterion=criterion) for k,l in val.items()}
 def save(name,epoch,metrics):
  tmp=run/(name+'.tmp');torch.save(dict(epoch=epoch,model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),config=config,metrics=metrics),tmp);tmp.replace(run/name)
 with (run/'history.csv').open('w',newline='',encoding='utf-8') as f:
  writer=csv.writer(f);writer.writerow(['epoch','train_loss','old_val_loss','old_val_dice','video_val_loss','video_val_dice','seconds'])
  initial=evaluate();old_baseline=float(np.mean(initial['validation'][1]));best_video=float(np.mean(initial['video_validation'][1]))
  writer.writerow([0,'',initial['validation'][0],old_baseline,initial['video_validation'][0],best_video,0]);f.flush()
  save('best.pt',0,initial)
  print(f'BASELINE: CardiacUDC Dice={old_baseline:.4f}; video Dice={best_video:.4f}',flush=True)
  for epoch in range(1,args.epochs+1):
   start=time.perf_counter();loss,_=run_epoch(model,loader,args.device,optimizer,criterion);scores=evaluate()
   old=float(np.mean(scores['validation'][1]));new=float(np.mean(scores['video_validation'][1]));seconds=time.perf_counter()-start
   writer.writerow([epoch,loss,scores['validation'][0],old,scores['video_validation'][0],new,seconds]);f.flush();save('last.pt',epoch,scores)
   if new>best_video and old>=old_baseline-.02:best_video=new;save('best.pt',epoch,scores)
   print(f'Epoch {epoch}/{args.epochs}: loss={loss:.4f}, CardiacUDC Dice={old:.4f}, video Dice={new:.4f}, {seconds:.0f}s',flush=True)
 print('Done. best.pt requires video improvement and old Dice drop <=0.02; epoch 0 means no eligible improvement.',flush=True)
if __name__=='__main__':main()
