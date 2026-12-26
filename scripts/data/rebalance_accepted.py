"""Repartition accepted samples by whole source groups; retain old CardiacUDC holdout."""
from pathlib import Path
import argparse,csv,itertools,json,shutil,hashlib
from collections import Counter,defaultdict

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 rows=[r for f in a.source.glob('*.csv') for r in csv.DictReader(f.open(encoding='utf-8-sig'))]
 groups=defaultdict(list)
 for r in rows:groups[r['patient_id']].append(r)
 video=[g for g,rs in groups.items() if rs[0]['domain']=='Video_Without_Mask']
 held={g for g in video if groups[g][0]['split']!='training'}
 # Add all three two-frame A4C source groups; keep normal and subcostal sequences in training.
 held.update(g for g in video if len(groups[g])==2)
 bg=[g for g,rs in groups.items() if rs[0]['domain']=='COVID19_background']
 bgheld={g for g in bg if groups[g][0]['split']=='background_validation'}
 target=9-sum(len(groups[g]) for g in bgheld)
 options={0:[]}
 for g in sorted(set(bg)-bgheld):
  for n,subset in list(options.items()):
   count=n+len(groups[g])
   if count<=target and count not in options:options[count]=subset+[g]
 bgheld.update(options[target])
 for r in rows:
  if r['domain']=='Video_Without_Mask':r['split']='validation' if r['patient_id'] in held else 'training'
  if r['domain']=='COVID19_background':r['split']='background_validation' if r['patient_id'] in bgheld else 'training'
 a.output.mkdir(exist_ok=False);(a.output/'samples').mkdir()
 for r in rows:
  src=a.source/r['sample_path'];assert hashlib.sha256(src.read_bytes()).hexdigest()==r['file_sha256']
  shutil.copy2(src,a.output/r['sample_path'])
 fields=list(dict.fromkeys(k for r in rows for k in r))
 for split in sorted({r['split'] for r in rows}):
  with (a.output/(split+'.csv')).open('w',encoding='utf-8',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(r for r in rows if r['split']==split)
 seen={};pixels=set()
 for r in rows:
  assert seen.setdefault(r['patient_id'],r['split'])==r['split']
  assert r['pixel_sha256'] not in pixels;pixels.add(r['pixel_sha256'])
 report=dict(total=len(rows),splits=dict(Counter(r['split'] for r in rows)),composition={s:dict(Counter(r['domain'] for r in rows if r['split']==s)) for s in {r['split'] for r in rows}},video_holdout_groups=sorted(held),background_holdout_groups=sorted(bgheld),source=str(a.source),limitations='Source-video grouping; patient identities across videos unknown. Previously used holdout, not independent test. User masks retained unchanged.')
 (a.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
