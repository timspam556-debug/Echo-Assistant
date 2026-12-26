"""Read-only history ablation: current frame fixed, validation labels never enter the model."""
import argparse,csv,hashlib,io,json,random,sys,time
from collections import OrderedDict,Counter
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/training')]
from echo_ai.temporal import TemporalUNet,build_temporal
from echo_ai.unet3d import Temporal3DUNet,build_unet3d
from temporal_data import TemporalDataset,validate_splits,file_sha
from train_temporal import native_prediction,dice_values
MODES=('actual','repeat','shuffled','foreign')


def make_variants(clip,donor,seed):
    if clip.ndim!=4 or len(clip)<2 or clip.shape!=donor.shape:raise ValueError('Need matching windows with at least two frames')
    order=list(range(len(clip)-1));random.Random(seed).shuffle(order)
    if order==list(range(len(order))) and len(order)>1:order=order[1:]+order[:1]
    shuffled=torch.cat((clip[order],clip[-1:]),0)
    foreign=torch.cat((donor[:-1],clip[-1:]),0)
    variants=dict(actual=clip.clone(),repeat=clip[-1:].expand_as(clip).clone(),shuffled=shuffled,foreign=foreign)
    if not all(torch.equal(value[-1],clip[-1]) for value in variants.values()):raise ValueError('Current frame changed')
    return variants,order


class ContextRunner:
    def __init__(self,model,cache_size=128):self.model=model;self.cache=OrderedDict();self.cache_size=cache_size
    def bottleneck(self,frame):
        key=hashlib.sha256(frame.contiguous().numpy().tobytes()).digest()
        if key not in self.cache:
            self.cache[key]=self.model.encode(frame)[-1]
            if len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        self.cache.move_to_end(key);return self.cache[key]
    def predict(self,variants):
        if not isinstance(self.model,TemporalUNet):return {name:self.model(value[None]) for name,value in variants.items()}
        normalized,rotate=self.model.normalize(variants['actual'][None])
        last=self.model.encode(normalized[:,-1]);result={}
        for name,clip in variants.items():
            canonical=torch.where(rotate[:,None,None,None,None],clip[None].flip((-2,-1)),clip[None]);state=None
            for t in range(clip.shape[0]):state=self.model.cell(last[-1] if t==clip.shape[0]-1 else self.bottleneck(canonical[:,t]),state)
            logits=self.model.decode(last,last[-1]+self.model.projection(state[0]))
            result[name]=torch.where(rotate[:,None,None,None],logits.flip((-2,-1)),logits)
        return result


def donor_indices(rows,seed):
    result=[]
    for i,row in enumerate(rows):
        choices=[j for j,r in enumerate(rows) if r['patient_id']!=row['patient_id'] and r['sequence_key']!=row['sequence_key']]
        if not choices:raise ValueError('Need at least two distinct validation patients/sequences')
        result.append(random.Random(seed+i).choice(choices))
    return result


def frame_dice(truth,predictions):
    classes=[k for k in range(1,5) if (truth==k).any() or any((p==k).any() for p in predictions.values())]
    if not classes:classes=list(range(1,5))
    return {name:float(np.mean([2*int(((pred==k)&(truth==k)).sum())/max(1,int((pred==k).sum()+(truth==k).sum())) if ((pred==k).any() or (truth==k).any()) else 1. for k in classes])) for name,pred in predictions.items()}


def patient_bootstrap(groups,seed,samples=1000):
    patients=sorted(groups);rng=np.random.default_rng(seed);deltas={mode:[] for mode in MODES[1:]}
    arrays={mode:np.stack([groups[p][mode] for p in patients]) for mode in MODES}
    for _ in range(samples):
        selected=rng.integers(0,len(patients),len(patients));values={}
        for mode in MODES:
            summed=arrays[mode][selected].sum(0);values[mode]=float(np.mean(dice_values(summed[0],summed[1])))
        for mode in deltas:deltas[mode].append(values['actual']-values[mode])
    return {mode:[float(v) for v in np.percentile(values,[2.5,97.5])] for mode,values in deltas.items()}


def export_example(data,index,row,predictions,directory):
    from PIL import Image,ImageDraw
    image=data.current_image(index).astype('float32');image=(image-image.min())/max(float(image.max()-image.min()),1e-8)
    rgb=np.repeat(np.rint(image*255).astype('uint8')[:,:,None],3,axis=2)
    colors=np.array([[0,0,0],[54,201,107],[255,181,46],[57,138,255],[239,96,186]],np.uint8)
    size=(320,round(rgb.shape[0]*320/rgb.shape[1]));canvas=Image.new('RGB',(960,(size[1]+30)*2),(16,23,34));draw=ImageDraw.Draw(canvas)
    for n,(name,mask) in enumerate([('image',None),('truth',predictions['truth'])]+[(m,predictions[m]) for m in MODES]):
        view=rgb.copy()
        if mask is not None:
            selected=mask>0;view[selected]=np.rint(.55*view[selected]+.45*colors[mask[selected]]).astype('uint8')
        x=(n%3)*320;y=(n//3)*(size[1]+30)
        text=name+(f' Dice={row[name+"_dice"]:.4f}' if name in MODES else '')
        draw.text((x+6,y+7),text,fill='white');canvas.paste(Image.fromarray(view).resize(size,Image.Resampling.BILINEAR),(x,y+30))
    path=directory/f'frame_{index:03d}.png';canvas.save(path);return str(path.name)


def diagnose(args):
    if args.threads<1 or args.verify_direct<0:raise ValueError('Invalid options')
    torch.set_num_threads(args.threads)
    raw=args.checkpoint.read_bytes();saved=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True);cfg=saved.get('config',{})
    arch=cfg.get('architecture')
    model=build_temporal(saved,finetune=False) if arch==TemporalUNet.architecture else build_unet3d(saved) if arch==Temporal3DUNet.architecture else None
    if model is None:raise ValueError('Need a supported temporal checkpoint')
    model.eval();length=int(cfg['sequence_length']);stride=int(cfg.get('frame_stride',1))
    if length<2:raise ValueError('Window has no history')
    train=TemporalDataset(args.data,'training',length,frame_stride=stride);data=TemporalDataset(args.data,'validation',length,frame_stride=stride)
    try:
        validate_splits(train,data)
        if data.size!=int(cfg.get('image_size',256)):raise ValueError('Image size mismatch')
        selection=saved.get('selection',{})
        if selection and selection.get('validation')!=data.rows:raise ValueError('Checkpoint validation targets differ')
        fingerprints={name:file_sha(args.data/name) for name in ['training.csv','validation.csv','sequences.json','report.json']}
        args.output.mkdir(parents=True,exist_ok=False);pred_dir=args.output/'predictions';pred_dir.mkdir();example_dir=args.output/'examples';example_dir.mkdir()
        report=dict(complete=False,architecture=arch,checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(raw).hexdigest(),epoch=saved.get('epoch'),
                    data=str(args.data.resolve()),source_manifests_sha256=fingerprints,frames=len(data),patients=len(data.patients),
                    sequence_length=length,frame_stride=stride,seed=args.seed,current_frame_policy='identical for all variants',
                    donor_policy='different validation patient and sequence; only donor past frames used',postprocessing='none',
                    per_frame_dice='Common foreground class set present in GT or any prediction; jointly absent classes excluded',
                    perturbation_effect_threshold=.005,probability_comparison='mean L1 over classes and valid image region at network resolution')
        report_path=args.output/'report.json';report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        runner=ContextRunner(model);donors=donor_indices(data.rows,args.seed);rows=[];groups={}
        accum={mode:np.zeros((2,4),np.float64) for mode in MODES};start=time.perf_counter()
        with torch.inference_mode():
            for i,source in enumerate(data.rows):
                clip=data[i][0];donor=data[donors[i]][0];truth=data.native_mask(i);variants,order=make_variants(clip,donor,args.seed+i)
                logits=runner.predict(variants)
                if i<args.verify_direct:
                    for mode,value in variants.items():torch.testing.assert_close(logits[mode],model(value[None]),atol=1e-4,rtol=1e-4)
                if not all(torch.isfinite(value).all() for value in logits.values()):raise ValueError('Nonfinite output')
                predictions={mode:native_prediction(value,truth.shape,data.size) for mode,value in logits.items()}
                scores=frame_dice(truth,predictions);indices=data.clip_indices(i);donor_row=data.rows[donors[i]]
                row=dict(index=i,patient_id=source['patient_id'],sequence_key=source['sequence_key'],source_image=source['source_image'],frame_index=int(source['frame_index']),
                         context_indices=json.dumps(indices),shuffle_order=json.dumps(order),history_unique_frames=len(set(indices)),
                         shuffle_changed_input=not torch.equal(variants['actual'],variants['shuffled']),repeat_changed_input=not torch.equal(variants['actual'],variants['repeat']),
                         foreign_changed_input=not torch.equal(variants['actual'],variants['foreign']),donor_patient=donor_row['patient_id'],donor_sequence=donor_row['sequence_key'],
                         donor_frame_index=int(donor_row['frame_index']),current_frame_unchanged=all(torch.equal(value[-1],clip[-1]) for value in variants.values()))
                sx=data.size/max(truth.shape);nh,nw=max(1,round(truth.shape[0]*sx)),max(1,round(truth.shape[1]*sx));dy,dx=(data.size-nh)//2,(data.size-nw)//2
                probability={mode:value.softmax(1)[:,:,dy:dy+nh,dx:dx+nw] for mode,value in logits.items()}
                for mode in MODES:
                    row[mode+'_dice']=scores[mode]
                    for k in range(1,5):
                        p,t=predictions[mode]==k,truth==k;counts=np.array([int((p&t).sum()),int(p.sum()+t.sum())])
                        accum[mode][:,k-1]+=counts
                        group=groups.setdefault(source['patient_id'],{m:np.zeros((2,4),np.float64) for m in MODES});group[mode][:,k-1]+=counts
                    if mode!='actual':
                        changed=predictions['actual']!=predictions[mode];foreground=truth>0;union=(predictions['actual']>0)|(predictions[mode]>0)
                        row['actual_minus_'+mode]=scores['actual']-scores[mode]
                        row[mode+'_changed_pixels']=int(changed.sum());row[mode+'_changed_fraction']=float(changed.mean())
                        row[mode+'_changed_foreground_fraction']=float((changed&foreground).sum()/max(1,int(foreground.sum())))
                        row[mode+'_changed_prediction_union_fraction']=float((changed&union).sum()/max(1,int(union.sum())))
                        row[mode+'_probability_l1']=float((probability['actual']-probability[mode]).abs().mean())
                np.savez_compressed(pred_dir/f'{i:03d}.npz',truth=truth,**predictions);rows.append(row)
                if (i+1)%10==0 or i+1==len(data):print(f'Diagnosed validation frames: {i+1}/{len(data)}',flush=True)
        with (args.output/'per_frame.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        aggregate={mode:dict(dice=dice_values(value[0],value[1]),mean_dice=float(np.mean(dice_values(value[0],value[1])))) for mode,value in accum.items()}
        intervals=patient_bootstrap(groups,args.seed)
        comparisons={}
        for mode in MODES[1:]:
            deltas=np.array([row['actual_minus_'+mode] for row in rows]);effective=[row for row in rows if row[mode+'_changed_input']] if mode in ['repeat','foreign'] else [row for row in rows if row['shuffle_changed_input']]
            comparisons[mode]=dict(pooled_dice_gain_actual=aggregate['actual']['mean_dice']-aggregate[mode]['mean_dice'],
                patient_bootstrap_95_percentile=intervals[mode],frames_actual_better_005=int((deltas>=.005).sum()),frames_actual_worse_005=int((deltas<=-.005).sum()),
                frames_similar=int((np.abs(deltas)<.005).sum()),effective_input_frames=len(effective),
                identical_masks=sum(row[mode+'_changed_pixels']==0 for row in rows),mean_changed_fraction=float(np.mean([r[mode+'_changed_fraction'] for r in rows])),
                mean_changed_foreground_fraction=float(np.mean([r[mode+'_changed_foreground_fraction'] for r in rows])),
                mean_probability_l1=float(np.mean([r[mode+'_probability_l1'] for r in rows])))
        chosen=[]
        for key,reverse in [('actual_minus_repeat',True),('actual_minus_repeat',False),('foreign_changed_fraction',True),('shuffled_changed_fraction',True)]:
            for row in sorted(rows,key=lambda r:r[key],reverse=reverse)[:2]:
                if row['index'] not in chosen:chosen.append(row['index'])
        examples=[]
        for i in chosen:
            with np.load(pred_dir/f'{i:03d}.npz',allow_pickle=False) as z:predictions={name:z[name] for name in ['truth',*MODES]}
            examples.append(export_example(data,i,rows[i],predictions,example_dir))
        for name,digest in fingerprints.items():
            if file_sha(args.data/name)!=digest:raise ValueError('Source manifests changed')
        saved_score=saved.get('metrics',{}).get('metrics',{}).get('temporal',{}).get('mean_dice')
        report.update(complete=True,aggregate=aggregate,comparisons=comparisons,examples=examples,seconds=time.perf_counter()-start,
                      saved_validation_dice=saved_score,actual_minus_saved_dice=aggregate['actual']['mean_dice']-saved_score if saved_score is not None else None,
                      current_frame_unchanged=all(row['current_frame_unchanged'] for row in rows),patient_bootstrap_samples=1000,
                      notes=['Exploratory validation diagnostics, not an independent clinical test.','Single-model paired perturbations do not establish a dataset-wide performance ceiling.'])
        report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(dict(aggregate=aggregate,comparisons=comparisons,current_frame_unchanged=report['current_frame_unchanged']),indent=2),flush=True)
        return report
    finally:train.close();data.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--seed',type=int,default=42);p.add_argument('--verify-direct',type=int,default=2);diagnose(p.parse_args())
