"""Merge all foreground accepted archive samples into a review dataset."""
import argparse,csv,hashlib,io,json,shutil,time,zipfile
from pathlib import Path
import numpy as np

def digest(a):
 if np.issubdtype(a.dtype,np.floating) and a.max()<=1.001:a=a*255
 a=np.rint(a).clip(0,255).astype('uint8')
 return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--provenance-dataset',type=Path,required=True);p.add_argument('--review',type=Path,required=True);a=p.parse_args()
 index={}
 for file in a.provenance_dataset.glob('*.csv'):
  for r in csv.DictReader(file.open(encoding='utf-8-sig')):
   with np.load(a.provenance_dataset/r['sample_path']) as d:index[digest(d['image'])]=r
 existing={};groups={};allrows=[]
 for file in a.review.glob('*.csv'):
  for r in csv.DictReader(file.open(encoding='utf-8-sig')):
   with np.load(a.review/r['sample_path']) as d:existing[digest(d['image'])]=r
   groups[r['patient_id']]=r.get('original_split',r['split']);allrows.append(r)
 target=a.review/'pending.csv';prior=target.read_bytes();rows=list(csv.DictReader(io.StringIO(prior.decode('utf-8-sig'))))
 backup=a.review/'.editor'/('before_archive_merge_'+str(time.time_ns()));backup.mkdir(parents=True)
 for file in a.review.glob('*.csv'):shutil.copy2(file,backup/file.name)
 added=empty=preserved=0
 with zipfile.ZipFile(a.archive) as z:
  for r in csv.DictReader(io.StringIO(z.read('manifest.csv').decode('utf-8-sig'))):
   if r.get('status')!='accepted':continue
   with np.load(io.BytesIO(z.read(r['sample_path'])),allow_pickle=False) as d:image=d['image'].copy();mask=d['mask'].copy()
   if not mask.any():empty+=1;continue
   if image.shape!=mask.shape or not np.isin(mask,range(5)).all():raise ValueError('Invalid arrays')
   key=digest(image)
   if key in existing:preserved+=1;continue
   if key not in index:raise ValueError('Unknown provenance')
   row=dict(index[key]);split=groups.setdefault(row['patient_id'],row['split'])
   path=a.review/'samples'/('archive_'+key+'.npz');np.savez_compressed(path,image=image,mask=mask)
   row.update(sample_path=path.relative_to(a.review).as_posix(),split=split,original_split=split,original_table=split+'.csv',quality_decision='pending',review_status='unreviewed',file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixel_sha256=key)
   rows.append(row);existing[key]=row;added+=1
 fields=list(dict.fromkeys(k for r in rows for k in r));temp=target.with_suffix('.csv.tmp')
 with temp.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 if target.read_bytes()!=prior:raise ValueError('Review changed during merge')
 temp.replace(target)
 allrows=[r for file in a.review.glob('*.csv') for r in csv.DictReader(file.open(encoding='utf-8-sig'))]
 seen=set()
 for r in allrows:
  path=a.review/r['sample_path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['file_sha256']
  with np.load(path) as d:assert d['mask'].any();key=digest(d['image'])
  assert key not in seen;seen.add(key)
 from collections import Counter
 report=dict(archive=str(a.archive),added=added,existing_preserved=preserved,background_excluded=empty,total=len(allrows),domains=dict(Counter(r['domain'] for r in allrows)),backup=str(backup))
 (a.review/'archive_merge_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
