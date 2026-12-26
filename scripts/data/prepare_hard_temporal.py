"""Mine training-only hard examples; preserve the complete untouched validation split."""
import argparse,csv,hashlib,io,json,random,shutil,sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/training')]
from echo_ai.temporal import build_temporal,TemporalUNet
from temporal_data import TemporalDataset,validate_splits,file_sha
from train_temporal import native_prediction


def child(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root):raise ValueError('Path outside dataset')
    return path


def frame_scores(truth,predictions):
    present=[k for k in range(1,5) if (truth==k).any() or any((p==k).any() for p in predictions.values())]
    if not present:present=list(range(1,5))
    result={}
    for name,pred in predictions.items():
        values=[]
        for k in present:
            p,t=pred==k,truth==k;denom=int(p.sum()+t.sum())
            values.append(2*int((p&t).sum())/denom if denom else 1.)
        result[name]=float(np.mean(values))
    foreground=truth>0;pred=predictions['temporal']
    result['class_confusion']=float((foreground&(pred>0)&(pred!=truth)).sum()/max(1,int(foreground.sum())))
    result['context_gain']=result['temporal']-result['repeated']
    result['history_effect']='helps' if result['context_gain']>=.005 else 'hurts' if result['context_gain']<=-.005 else 'similar'
    result['hardness']=1-result['temporal']+.25*result['class_confusion']
    return result


def select_examples(scores,hard_count=120,regular_count=40,max_sequence=4,max_patient=8,seed=42):
    if min(hard_count,regular_count,max_sequence,max_patient)<1 or hard_count+regular_count>len(scores):raise ValueError('Invalid subset sizes')
    if len({r['pixel_sha256'] for r in scores})!=len(scores):raise ValueError('Duplicate training target image')
    if len({r['index'] for r in scores})!=len(scores):raise ValueError('Duplicate source index')
    if not all(np.isfinite([r['temporal'],r['hardness']]).all() for r in scores):raise ValueError('Nonfinite training score')
    sequences=Counter();patients=Counter();selected=[];used=set()
    def take(row,group):
        if row['index'] in used or sequences[row['sequence_key']]>=max_sequence or patients[row['patient_id']]>=max_patient:return False
        sequences[row['sequence_key']]+=1;patients[row['patient_id']]+=1;used.add(row['index'])
        selected.append(dict(row,selection_group=group));return True
    for row in sorted(scores,key=lambda r:(-r['hardness'],r['index'])):
        take(row,'hard')
        if len(selected)==hard_count:break
    if len(selected)!=hard_count:raise ValueError('Not enough hard examples under patient/sequence caps')
    median=float(np.median([r['temporal'] for r in scores]))
    ordinary=[r for r in scores if r['index'] not in used and r['temporal']>=median]
    random.Random(seed).shuffle(ordinary)
    for row in ordinary:
        take(row,'regular')
        if len(selected)==hard_count+regular_count:break
    if len(selected)!=hard_count+regular_count:raise ValueError('Not enough ordinary examples under patient/sequence caps')
    return selected


def write_rows(path,rows,fields=None):
    if fields is None:fields=list(rows[0])
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def materialize(data,output,train,val,selected,report):
    fields=list(train.rows[0]);chosen=[train.rows[row['index']] for row in sorted(selected,key=lambda r:r['index'])]
    write_rows(output/'training.csv',chosen,fields)
    shutil.copy2(data/'validation.csv',output/'validation.csv')
    for row in chosen+val.rows:
        path=child(output,row['sample_path']);path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():shutil.copy2(child(data,row['sample_path']),path)
        if file_sha(path)!=row['file_sha256']:raise ValueError('Changed target sample')
    metadata={};used={r['sequence_key'] for r in chosen+val.rows}
    for key in sorted(used):
        seq=dict(train.sequences[key]);path=child(output,seq['frames_path']);path.parent.mkdir(parents=True,exist_ok=True)
        if seq['split']=='validation':
            shutil.copy2(child(data,seq['frames_path']),path)
        else:
            required=sorted({t for r in selected if r['sequence_key']==key for t in train.clip_indices(r['index'])})
            old=np.load(child(data,seq['frames_path']),mmap_mode='r',allow_pickle=False)
            try:np.save(path,np.asarray(old[[train.maps[key][t] for t in required]],dtype=np.float32))
            finally:old._mmap.close()
            seq.update(frame_indices=required,frames_sha256=file_sha(path))
        if file_sha(path)!=seq['frames_sha256']:raise ValueError('Changed context cache')
        metadata[key]=seq
    (output/'sequences.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    if (data/'validation.csv').read_bytes()!=(output/'validation.csv').read_bytes():raise ValueError('Validation manifest changed')
    report.update(counts=dict(training=len(chosen),validation=len(val)),total_targets=len(chosen)+len(val),
                  sequences_total=len(metadata),processed_sequences=len(metadata),context_frames=sum(len(s['frame_indices']) for s in metadata.values()),
                  corrected_targets=sum(r.get('annotation_quality')=='corrected' for r in chosen+val.rows))


def prepare(args):
    data,output=args.data.resolve(),args.output.resolve()
    if data==output or data in output.parents or output in data.parents:raise ValueError('Use separate output folder')
    if output.exists():raise FileExistsError(output)
    if min(args.threads,args.hard,args.regular,args.max_per_sequence,args.max_per_patient)<1:raise ValueError('Invalid positive settings')
    torch.set_num_threads(args.threads)
    raw=args.checkpoint.read_bytes();saved=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True);cfg=saved.get('config',{})
    if cfg.get('architecture')!=TemporalUNet.architecture:raise ValueError('Need temporal checkpoint')
    length=int(cfg['sequence_length']);stride=int(cfg.get('frame_stride',1))
    train=TemporalDataset(data,'training',length,frame_stride=stride);val=TemporalDataset(data,'validation',length,frame_stride=stride)
    try:
        validate_splits(train,val)
        if int(cfg.get('image_size',256))!=train.size:raise ValueError('Image size mismatch')
        if args.hard+args.regular>len(train):raise ValueError('Subset larger than training split')
        fingerprints={name:file_sha(data/name) for name in ['training.csv','validation.csv','sequences.json','report.json']}
        model=build_temporal(saved,finetune=False).eval()
        output.mkdir(parents=True,exist_ok=False)
        report=dict(json.loads((data/'report.json').read_text(encoding='utf-8')),complete=False,
                    subset_from=str(data),source_manifests_sha256=fingerprints,source_checkpoint=str(args.checkpoint.resolve()),
                    source_checkpoint_sha256=hashlib.sha256(raw).hexdigest(),source_epoch=saved.get('epoch'),
                    mining_split='training_only',mining_window=dict(sequence_length=length,frame_stride=stride),
                    subset_settings=dict(hard=args.hard,regular=args.regular,max_per_sequence=args.max_per_sequence,max_per_patient=args.max_per_patient,seed=args.seed),
                    ranking='1 - per-frame macro Dice + 0.25 * foreground class confusion rate',
                    frame_dice='Same foreground classes present in truth or any of three predictions; jointly absent classes excluded',
                    history_effect_threshold=.005,cache_policy='Training caches retain only selected causal indices; validation caches copied unchanged')
        report_path=output/'report.json';report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        (output/'starting_point.pt').write_bytes(raw)
        scores=[]
        with torch.inference_mode():
            for i,row in enumerate(train.rows):
                clip,_,_=train[i];truth=train.native_mask(i)
                logits=model(clip[None],controls=True);predictions={}
                for name,value in logits.items():
                    if not torch.isfinite(value).all():raise ValueError('Nonfinite model output')
                    predictions[name]=native_prediction(value,truth.shape,train.size)
                result=dict(index=i,pixel_sha256=row['pixel_sha256'],patient_id=row['patient_id'],sequence_key=row['sequence_key'],
                            source_image=row['source_image'],frame_index=row['frame_index'],context_indices=json.dumps(train.clip_indices(i)),
                            **frame_scores(truth,predictions))
                scores.append(result)
                if (i+1)%25==0 or i+1==len(train):print(f'Scored training targets: {i+1}/{len(train)}',flush=True)
        write_rows(output/'training_scores.csv',scores)
        selected=select_examples(scores,args.hard,args.regular,args.max_per_sequence,args.max_per_patient,args.seed)
        write_rows(output/'selection.csv',selected)
        materialize(data,output,train,val,selected,report)
        for name,digest in fingerprints.items():
            if file_sha(data/name)!=digest:raise ValueError('Source dataset changed while preparing')
        report.update(selection_statistics={group:dict(count=len(rows),mean_frame_dice=float(np.mean([r['temporal'] for r in rows])),
                         history_effects=dict(Counter(r['history_effect'] for r in rows)))
                      for group in ['hard','regular'] if (rows:=[r for r in selected if r['selection_group']==group])},
                      training_history_effects=dict(Counter(r['history_effect'] for r in scores)),
                      sequence_cap_observed=max(Counter(r['sequence_key'] for r in selected).values()),
                      patient_cap_observed=max(Counter(r['patient_id'] for r in selected).values()),complete=True)
        report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        try:
            check_train=TemporalDataset(output,'training',length,frame_stride=stride);check_val=TemporalDataset(output,'validation',length,frame_stride=stride)
            try:
                validate_splits(check_train,check_val)
                for i in range(len(check_train)):
                    x,y,w=check_train[i]
                    original=train.rows.index(check_train.rows[i]);ox,oy,ow=train[original]
                    if not torch.equal(x,ox) or not torch.equal(y,oy) or w!=ow:raise ValueError('Subset changed training arrays/weights')
            finally:check_train.close();check_val.close()
        except Exception:
            report['complete']=False;report_path.write_text(json.dumps(report,indent=2),encoding='utf-8');raise
        print(json.dumps({k:report[k] for k in ['counts','source_epoch','selection_statistics','training_history_effects','context_frames','complete']},indent=2),flush=True)
        return report
    finally:train.close();val.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--hard',type=int,default=120);p.add_argument('--regular',type=int,default=40)
    p.add_argument('--max-per-sequence',type=int,default=4);p.add_argument('--max-per-patient',type=int,default=8)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--seed',type=int,default=42)
    prepare(p.parse_args())
