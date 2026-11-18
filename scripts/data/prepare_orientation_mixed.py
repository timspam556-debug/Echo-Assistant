"""Freeze corrected anchors plus lower-weight drafts; reserve source groups for checking."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np
from prepare_orientation_experiment import pixel_key, sha


def direction(mask):
    if not all((mask==k).any() for k in range(1,5)):
        return None
    y={k:float(np.argwhere(mask==k)[:,0].mean()) for k in range(1,5)}
    return ((y[1]+y[4])-(y[2]+y[3]))/(2*mask.shape[0])


def prepare(review, output, background_source, draft_weight=0.85):
    if not np.isfinite(draft_weight) or not 0<draft_weight<=1:raise ValueError("Draft weight must be in (0,1]")
    loaded=[]
    excluded=Counter()
    manifests={p.name:p.read_bytes() for p in review.glob('*.csv')}
    import io
    for filename, raw in manifests.items():
        for original in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
            status=original.get('review_status','unreviewed')
            if status not in ('accepted','unreviewed'):
                excluded['other_status']+=1;continue
            source=original.get('source_image','').lower()
            domain=original.get('domain')
            a4c=(domain=='CardiacUDC' and '-4_image.nii' in source) or (domain=='Video_Without_Mask' and ('a4c' in source or 'apical 4 chamber' in source))
            if not a4c:
                excluded['not_A4C']+=1;continue
            path=(review/original['sample_path']).resolve()
            if not path.is_relative_to(review.resolve()) or sha(path)!=original['file_sha256']:
                raise ValueError('Changed source or unsafe path')
            with np.load(path,allow_pickle=False) as z:
                image,mask=z['image'].copy(),z['mask'].copy()
            if image.ndim!=2 or image.shape!=mask.shape or not np.isfinite(image).all() or not np.isin(mask,range(5)).all():
                raise ValueError('Invalid arrays')
            axis=direction(mask)
            if axis is None or abs(axis)<.05:
                excluded['no_reliable_axis_label']+=1;continue
            row=dict(original)
            split=row.get('original_split',row['split'])
            if split not in ('training','validation'):
                raise ValueError('Unknown original split')
            if status!='accepted' and split=='validation':split='diagnostic'
            row.update(split=split,quality_decision='good',review_status=status,
                       annotation_weight='1.0' if status=='accepted' else str(draft_weight),
                       annotation_quality='corrected' if status=='accepted' else 'unreviewed_draft',
                       pixel_sha256=pixel_key(image),original_source_sample=original['sample_path'])
            loaded.append((row,image,mask,axis))
    axes=[axis for row,_,_,axis in loaded if row['split']=='training' and row['review_status']=='accepted']
    if not axes or abs(float(np.median(axes)))<.05:
        raise ValueError('Need unambiguous corrected training anchors')
    sign=1 if np.median(axes)>0 else -1
    seen=set();groups={};samples=[]
    for row,image,mask,axis in loaded:
        row.update(reference_rotation=int(axis*sign<0),canonical_reference='training_anchor_direction_v1',
                   orientation_label_source='mask_centroid_annotation; used as target only',orientation_axis_fraction=axis)
        key=row['pixel_sha256']
        if key in seen:raise ValueError('Duplicate image')
        seen.add(key)
        role='training' if row['split']=='training' else 'holdout'
        if groups.setdefault(row['patient_id'],role)!=role:
            raise ValueError('Source group crosses train/check split')
        samples.append((row,image,mask))
    if not all(any(r['split']==s for r,_,_ in samples) for s in ('training','validation')):
        raise ValueError('Need train and trusted validation')
    for row in csv.DictReader(io.StringIO((background_source/'background_validation.csv').read_text(encoding='utf-8-sig'))):
        path=(background_source/row['sample_path']).resolve()
        if not path.is_relative_to(background_source.resolve()) or sha(path)!=row['file_sha256']:
            raise ValueError('Invalid background source')
        with np.load(path,allow_pickle=False) as z:image,mask=z['image'].copy(),z['mask'].copy()
        if mask.any():raise ValueError('Nonempty background')
        key=pixel_key(image)
        if key in seen:raise ValueError('Duplicate background')
        seen.add(key)
        if groups.setdefault(row['patient_id'],'holdout')!='holdout':raise ValueError('Background group leakage')
        row.update(split='background_validation',pixel_sha256=key,annotation_weight='0',quality_decision='good')
        samples.append((row,image,mask))
    for name,raw in manifests.items():
        if (review/name).read_bytes()!=raw:raise ValueError('Source changed while preparing; retry')
    output.mkdir(exist_ok=False);(output/'samples').mkdir()
    rows=[]
    for row,image,mask in samples:
        path=output/'samples'/(row['pixel_sha256']+'.npz')
        np.savez_compressed(path,image=image,mask=mask)
        row.update(sample_path=path.relative_to(output).as_posix(),file_sha256=sha(path));rows.append(row)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    for split in sorted({r['split'] for r in rows}):
        with (output/(split+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(r for r in rows if r['split']==split)
    report=dict(source=str(review),source_manifest_sha256={name:hashlib.sha256(raw).hexdigest() for name,raw in manifests.items()},
                counts=dict(Counter(r['split'] for r in rows)),composition={s:dict(Counter(r['annotation_quality'] for r in rows if r['split']==s)) for s in ('training','validation','diagnostic')},
                domains={s:dict(Counter(r['domain'] for r in rows if r['split']==s)) for s in {r['split'] for r in rows}},
                excluded=dict(excluded),draft_weight=draft_weight,canonical_training_axis_sign=sign,
                reference='Orientation target comes from annotated chamber centres relative to corrected training anchors. Raw images/masks unchanged. No masks enter the orientation network at inference.',
                limitations='Only 10 trusted corrected holdout frames. Diagnostic draft masks are not gold and do not select best.pt. Source-video grouping proxies; cross-video patient identity unknown.')
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--background-source',type=Path,required=True);p.add_argument('--draft-weight',type=float,default=.85);a=p.parse_args()
    print(json.dumps(prepare(a.review,a.output,a.background_source,a.draft_weight),indent=2))
