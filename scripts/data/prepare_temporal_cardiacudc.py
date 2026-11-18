"""Build causal context from original CardiacUDC volumes and accepted target masks."""
import argparse
from collections import defaultdict, Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from prepare_cardiacudc import Source
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/training'))
from temporal_data import causal_indices, file_sha


def pixel_key(image):
    a=np.ascontiguousarray(image,dtype=np.float64)
    return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()


def group_id(source):
    match=re.fullmatch(r'cardiacUDC_dataset/Site_G_(?:100|20)/patient-?(\d+)-4_image.nii.gz',source)
    if not match:raise ValueError('Unknown patient identity convention: '+source)
    return 'Site_G/patient'+str(int(match[1]))


def read_rows(root,names):
    rows=[];fingerprints={}
    for name in names:
        path=root/name
        if not path.exists():continue
        raw=path.read_bytes();fingerprints[name]=hashlib.sha256(raw).hexdigest()
        import io
        for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
            row=dict(row);row['_root']=root;rows.append(row)
    return rows,fingerprints


def read_sample(row):
    path=(row['_root']/row['sample_path']).resolve()
    if not path.is_relative_to(row['_root'].resolve()) or file_sha(path)!=row['file_sha256']:
        raise ValueError('Changed target sample: '+str(path))
    with np.load(path,allow_pickle=False) as z:image,mask=z['image'].copy(),z['mask'].copy()
    if image.ndim!=2 or image.shape!=mask.shape or not np.isfinite(image).all() or not np.isin(mask,range(5)).all():
        raise ValueError('Invalid target arrays')
    return image,mask


def prepare(args):
    torch.set_num_threads(args.threads)
    base,base_sha=read_rows(args.targets,['training.csv','validation.csv'])
    if not base:raise ValueError('No accepted target rows')
    selected={};groups={};rejected=set();corrections={};correction_sha={}
    if args.corrections:
        rows,correction_sha=read_rows(args.corrections,['training.csv','validation.csv','pending.csv'])
        for row in rows:
            if row.get('domain')!='CardiacUDC':continue
            if row.get('review_status') not in ('accepted','rejected'):continue
            image,mask=read_sample(row);key=pixel_key(image)
            if row['review_status']=='rejected':rejected.add(key);continue
            if not mask.any():continue
            corrections[key]=row
    for row in base:
        image,mask=read_sample(row);key=pixel_key(image)
        if key in rejected:continue
        if not mask.any():raise ValueError('An unannotated frame must not become a background training target')
        group=group_id(row['source_image']);split=row['split']
        if groups.setdefault(group,split)!=split:raise ValueError('Patient split mismatch')
        row.update(patient_id=group,domain='CardiacUDC',annotation_weight='0.85',annotation_quality='previously_accepted')
        if key in selected:raise ValueError('Duplicate accepted target image')
        selected[key]=row
    updated=added=0
    for key,row in corrections.items():
        group=group_id(row['source_image'])
        proposed=row.get('original_split',row['split'])
        split=groups.get(group,proposed)
        if split not in ('training','validation') or (group in groups and proposed!=split):raise ValueError('Corrected source split mismatch')
        groups[group]=split
        if key in selected:
            # Keep the original source frame mapping while replacing the mask revision.
            previous=selected[key];row=dict(row)
            row.update(source_image=previous['source_image'],source_label=previous.get('source_label',''),frame_index=previous['frame_index'])
            updated+=1
        else:added+=1
        row.update(patient_id=group,split=split,domain='CardiacUDC',annotation_weight='1',annotation_quality='corrected')
        selected[key]=row
    sequences=defaultdict(list)
    for key,row in selected.items():sequences[row['source_image']].append((key,row))
    source=Source(args.source)
    names=set(source.names)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'samples').mkdir();(args.output/'sequences').mkdir()
    report=dict(complete=False,source=str(args.source),targets=str(args.targets),corrections=str(args.corrections),
                image_size=args.image_size,max_context=args.max_context,target_manifest_sha256=base_sha,
                correction_manifest_sha256=correction_sha,updated_masks=updated,added_corrected_targets=added,
                rejected_targets_excluded=len(rejected),sequences_total=len(sequences),processed_sequences=0,
                causal_definition='Current frame and L-1 consecutive past source frames; start padded by repeating frame 0. No future frames.',
                preprocessing='Per-frame minmax, bilinear resize and zero letterbox to network size; float32 context cache. Native target arrays retained.',
                limitations='First controlled experiment uses accepted Site_G CardiacUDC targets with known conservative patient grouping. Sparse annotations supervise only target frames. Not all 2130 prepared masks are included.')
    report_path=args.output/'report.json';report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    manifest=[];metadata={};volume_roles={}
    for number,(name,targets) in enumerate(sorted(sequences.items()),1):
        archive_name=name if name in names else name.removeprefix('cardiacUDC_dataset/')
        if archive_name not in names:raise ValueError('Missing original volume: '+name)
        volume=source.load(archive_name)
        array=np.asarray(volume.dataobj)
        if array.ndim!=3 or not np.isfinite(array).all():raise ValueError('Invalid source volume: '+name)
        total_frames=array.shape[2]
        group=targets[0][1]['patient_id'];split=targets[0][1]['split']
        if any(r['patient_id']!=group or r['split']!=split for _,r in targets):raise ValueError('Mixed sequence identity')
        digest=hashlib.sha256(str(array.shape).encode()+np.ascontiguousarray(array).tobytes()).hexdigest()
        if volume_roles.setdefault(digest,split)!=split:raise ValueError('Identical source volume in both splits')
        required=set()
        for _,r in targets:
            t=int(r['frame_index'])
            if not 0<=t<total_frames:raise ValueError('Target outside sequence')
            required.update(causal_indices(t,args.max_context))
        indices=sorted(required)
        sequence_key=hashlib.sha256(name.encode()).hexdigest()[:24]
        directory=args.output/'sequences'/sequence_key;directory.mkdir()
        path=directory/'frames.npy'
        cache=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(len(indices),args.image_size,args.image_size))
        h,w=array.shape[1],array.shape[0];scale=args.image_size/max(h,w)
        nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
        for offset in range(0,len(indices),8):
            batch=np.stack([array[:,:,t].T for t in indices[offset:offset+8]]).astype('float32')
            x=torch.from_numpy(batch)[:,None]
            low=x.amin((-2,-1),keepdim=True);high=x.amax((-2,-1),keepdim=True)
            x=(x-low)/(high-low).clamp_min(1e-8)
            x=F.interpolate(x,size=(nh,nw),mode='bilinear',align_corners=False)
            x=F.pad(x,((args.image_size-nw)//2,args.image_size-nw-(args.image_size-nw)//2,
                       (args.image_size-nh)//2,args.image_size-nh-(args.image_size-nh)//2))
            cache[offset:offset+len(batch)]=x[:,0].numpy()
        cache.flush();del cache
        seq=dict(source_image=name,patient_id=group,split=split,frame_indices=indices,source_frame_count=total_frames,
                 native_shape=[h,w],volume_sha256=digest,frames_path=path.relative_to(args.output).as_posix(),frames_sha256=file_sha(path))
        metadata[sequence_key]=seq
        for key,r in targets:
            image,mask=read_sample(r)
            t=int(r['frame_index'])
            if not np.array_equal(array[:,:,t].T,image):raise ValueError('Frame/orientation mismatch: '+name+' '+str(t))
            sample=args.output/'samples'/(key+'.npz');np.savez_compressed(sample,image=image,mask=mask.astype('uint8'))
            row={k:v for k,v in r.items() if not k.startswith('_')}
            row.update(sample_path=sample.relative_to(args.output).as_posix(),file_sha256=file_sha(sample),
                       pixel_sha256=key,sequence_key=sequence_key,quality_decision='good')
            manifest.append(row)
        report['processed_sequences']=number
        report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        if number%10==0 or number==len(sequences):print(f'Подготовлено последовательностей: {number}/{len(sequences)}',flush=True)
        del array,volume
    fields=list(dict.fromkeys(k for r in manifest for k in r))
    for split in ('training','validation'):
        rows=[r for r in manifest if r['split']==split]
        if not rows:raise ValueError('Empty target split')
        with (args.output/(split+'.csv')).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    (args.output/'sequences.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    report.update(complete=True,counts=dict(Counter(r['split'] for r in manifest)),
                  total_targets=len(manifest),context_frames=sum(len(m['frame_indices']) for m in metadata.values()),
                  corrected_targets=sum(r['annotation_quality']=='corrected' for r in manifest),
                  early_targets_5=sum(int(r['frame_index'])<4 for r in manifest))
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    base=Path.home()/'Echo Ai/dataset'
    p.add_argument('--source',type=Path,default=base/'cardiacUDC')
    p.add_argument('--targets',type=Path,default=ROOT/'outputs/datasets/accepted_500_20261116')
    p.add_argument('--corrections',type=Path,default=base/'my_annotations_review')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-context',type=int,default=15);p.add_argument('--image-size',type=int,default=256)
    p.add_argument('--threads',type=int,default=5);args=p.parse_args()
    if args.max_context<1 or args.image_size<16 or args.threads<1:p.error('Invalid preparation settings')
    prepare(args)
