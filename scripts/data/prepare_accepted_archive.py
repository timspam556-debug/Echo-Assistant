"""Build frozen training data from accepted ZIP and a pixel provenance index."""
import argparse,csv,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np

def pixel_hash(a):
 if np.issubdtype(a.dtype,np.floating) and a.max()<=1.001:a=a*255
 a=np.rint(a).clip(0,255).astype('uint8')
 return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--provenance',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 index=json.loads(args.provenance.read_text(encoding='utf-8'));samples={};duplicates=0
 with zipfile.ZipFile(args.archive) as z:
  for exported in csv.DictReader(io.StringIO(z.read('manifest.csv').decode('utf-8-sig'))):
   if exported['status']!='accepted':continue
   with np.load(io.BytesIO(z.read(exported['sample_path'])),allow_pickle=False) as data:
    image=data['image'].copy();mask=data['mask'].copy()
   if image.ndim!=2 or image.shape!=mask.shape or not np.isfinite(image).all() or not np.isin(mask,range(5)).all():raise ValueError('Invalid arrays')
   key=pixel_hash(image)
   if key not in index:raise ValueError('Unknown source group: '+exported['sample_path'])
   row=dict(index[key]);row.update(pixel_sha256=key,quality_decision='good',archive_sample=exported['sample_path'])
   # Only originally sourced lung backgrounds are routed to background holdout.
   if row['split']=='background_validation' and mask.any():raise ValueError('Background holdout has foreground')
   if key in samples:
    if not np.array_equal(samples[key][2],mask):raise ValueError('Conflicting masks for duplicate image')
    duplicates+=1;continue
   samples[key]=(row,image,mask)
 groups={}
 for row,_,_ in samples.values():
  if groups.setdefault(row['patient_id'],row['split'])!=row['split']:raise ValueError('Group leakage')
 args.output.mkdir(exist_ok=False);(args.output/'samples').mkdir()
 rows=[]
 for key,(row,image,mask) in samples.items():
  path=args.output/'samples'/(key+'.npz');np.savez_compressed(path,image=image,mask=mask.astype('uint8'))
  row.update(sample_path=path.relative_to(args.output).as_posix(),file_sha256=hashlib.sha256(path.read_bytes()).hexdigest());rows.append(row)
 fields=list(dict.fromkeys(k for r in rows for k in r))
 from collections import Counter
 for split in sorted({r['split'] for r in rows}):
  with (args.output/(split+'.csv')).open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(r for r in rows if r['split']==split)
 report=dict(archive=str(args.archive),archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),total=len(rows),duplicates=duplicates,splits=dict(Counter(r['split'] for r in rows)),domains=dict(Counter(r['domain'] for r in rows)),empty=sum(not mask.any() for _,_,mask in samples.values()),limitations='User annotations; no quality review. Holdouts inherited by source group; small video/background holdouts. No independent clinical test.')
 (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 (args.output/'provenance.json').write_text(json.dumps({k:v[0] for k,v in samples.items()},indent=2),encoding='utf-8')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
