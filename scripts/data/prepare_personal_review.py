"""Create a small foreground-only review project, primarily user video annotations."""
import argparse,csv,json,hashlib,random
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--extra-count',type=int,default=7);a=p.parse_args()
 if a.extra_count<0:p.error('extra-count must be nonnegative')
 rows=[r for f in a.source.glob('*.csv') for r in csv.DictReader(f.open(encoding='utf-8-sig',newline=''))]
 unique={}
 for row in rows:
  path=(a.source/row['sample_path']).resolve()
  if not path.is_relative_to(a.source.resolve()):raise ValueError('Unsafe sample path')
  if hashlib.sha256(path.read_bytes()).hexdigest()!=row['file_sha256']:raise ValueError('Changed source sample')
  with np.load(path,allow_pickle=False) as z:image=z['image'].copy();mask=z['mask'].copy()
  if not mask.any():continue
  if image.ndim!=2 or image.shape!=mask.shape or not np.isfinite(image).all() or not np.isin(mask,range(5)).all():raise ValueError('Invalid arrays')
  canonical=image
  if np.issubdtype(canonical.dtype,np.floating) and canonical.max()<=1.001:canonical=canonical*255
  canonical=np.rint(canonical).clip(0,255).astype('uint8')
  key=hashlib.sha256(str(canonical.shape).encode()+canonical.tobytes()).hexdigest()
  if key in unique:
   if not np.array_equal(unique[key][2],mask):raise ValueError('Conflicting duplicate masks')
   continue
  unique[key]=(dict(row),image,mask)
 users=[(k,v) for k,v in unique.items() if v[0]['domain']=='Video_Without_Mask']
 other=[(k,v) for k,v in unique.items() if v[0]['domain']=='CardiacUDC']
 random.Random(42).shuffle(other)
 extras=[];patients=set()
 for k,v in other:
  if len(extras)>=a.extra_count:break
  if v[0]['patient_id'] in patients:continue
  patients.add(v[0]['patient_id']);extras.append((k,v))
 selected=users+extras
 if not users:raise ValueError('No foreground user annotations found')
 a.output.mkdir(exist_ok=False);(a.output/'samples').mkdir()
 outrows=[]
 for i,(key,(row,image,mask)) in enumerate(selected,1):
  prefix='user' if row['domain']=='Video_Without_Mask' else 'cardiac'
  path=a.output/'samples'/f'{prefix}_{i:03d}_{key[:12]}.npz'
  np.savez_compressed(path,image=image,mask=mask)
  row.update(sample_path=path.relative_to(a.output).as_posix(),file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixel_sha256=key,
             original_table=row['split']+'.csv',original_split=row['split'],quality_decision='pending',review_status='unreviewed')
  outrows.append(row)
 fields=list(dict.fromkeys(k for r in outrows for k in r))
 with (a.output/'pending.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(outrows)
 report=dict(source=str(a.source),total=len(outrows),user_frames=len(users),cardiac_frames=len(extras),empty_frames=0,unique_images=len(unique),review_state='All unreviewed; existing masks retained; no quality assessment performed.',source_split_preserved=True)
 (a.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 (a.output/'README.md').write_text('Open this folder in Live Dataset. All frames start unreviewed in pending.csv. Existing masks are retained. Accept sends a frame to its original split; reject keeps it out of training. Source video/patient IDs preserved. User video frames from latest accepted selection + small CardiacUDC supplement. No empty masks. Review project, not ready for training until frames accepted and splits checked.\n',encoding='utf-8')
 # Verify written arrays and group assignments without evaluating annotation quality.
 groups={}
 for row in outrows:
  with np.load(a.output/row['sample_path']) as z:assert z['mask'].any()
  assert groups.setdefault(row['patient_id'],row['split'])==row['split']
 print(json.dumps(report,indent=2));print(a.output)
if __name__=='__main__':main()
