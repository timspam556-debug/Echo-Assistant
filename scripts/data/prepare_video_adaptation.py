"""Prepare an isolated experiment from accepted video projects + frozen CardiacUDC."""
import csv,json,hashlib,shutil
from pathlib import Path
import cv2,numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/datasets/accepted_500_20261116'
OUT=ROOT/'outputs/datasets/video_adaptation_v1'
PROJECTS=Path.home()/'Echo Ai/dataset/video_annotations'
HOLDOUT='Cardiac - HF - A4c.mp4'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if OUT.exists():raise ValueError('Output exists; do not overwrite frozen experiment')
 OUT.mkdir(parents=True);(OUT/'samples').mkdir()
 groups={'training':[],'validation':[],'video_validation':[]}
 fields=['sample_path','quality_decision','split','patient_id','file_sha256','domain','source_image','frame_index','annotation_quality']
 for split in ['training','validation']:
  with (BASE/(split+'.csv')).open(encoding='utf-8-sig') as f:
   for old in csv.DictReader(f):
    src=BASE/old['sample_path'];assert sha(src)==old['file_sha256']
    dest=OUT/'samples'/('old_'+Path(old['sample_path']).name);shutil.copy2(src,dest)
    groups[split].append(dict(sample_path=dest.relative_to(OUT).as_posix(),quality_decision='good',split=split,patient_id=old['patient_id'],file_sha256=sha(dest),domain='CardiacUDC',source_image=old['source_image'],frame_index=old['frame_index'],annotation_quality='previously_accepted'))
 projects=[]
 for p in sorted(PROJECTS.glob('*/project.json')):
  s=json.loads(p.read_text(encoding='utf-8'));video=Path(s['video']);assert sha(video)==s['video_sha256']
  cap=cv2.VideoCapture(str(video))
  try:
   for key,r in sorted(s['records'].items(),key=lambda x:int(x[0])):
    if r['status']!='accepted':continue
    index=int(key);cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=cap.read();assert ok
    image=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    mp=(p.parent/r.get('mask_file',f'masks/{index:06d}.png')).resolve()
    if not mp.is_relative_to(p.parent.resolve()):raise ValueError('Mask outside project')
    with Image.open(mp) as im:mask=np.asarray(im).copy()
    assert image.shape==mask.shape and np.isin(mask,range(5)).all()
    if not mask.any() and not r.get('empty_confirmed'):raise ValueError('Unconfirmed empty annotation')
    split='video_validation' if video.name==HOLDOUT else 'training'
    dest=OUT/'samples'/f'video_{s["video_sha256"][:16]}_{index:06d}.npz'
    np.savez_compressed(dest,image=image,mask=mask.astype(np.uint8))
    groups[split].append(dict(sample_path=dest.relative_to(OUT).as_posix(),quality_decision='good',split=split,patient_id='video/'+s['video_sha256'],file_sha256=sha(dest),domain='Video_Without_Mask',source_image=str(video),frame_index=index,annotation_quality='user_draft_not_expert_verified'))
   projects.append(dict(project=str(p),sha256=sha(p),video_sha256=s['video_sha256']))
  finally:cap.release()
 for key,rows in groups.items():
  assert rows,key
  with (OUT/(key+'.csv')).open('w',encoding='utf-8',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 ids={k:{r['patient_id'] for r in rows} for k,rows in groups.items()}
 assert not ids['training']&(ids['validation']|ids['video_validation'])
 hashes={}
 for split,rows in groups.items():
  for r in rows:
   with np.load(OUT/r['sample_path'],allow_pickle=False) as z:
    a=np.ascontiguousarray(z['image'],dtype=np.float64);digest=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
   if digest in hashes and hashes[digest]!=split:raise ValueError('Identical image in different splits')
   hashes[digest]=split
 report=dict(counts={k:len(v) for k,v in groups.items()},new_training=sum(r['domain']=='Video_Without_Mask' for r in groups['training']),holdout_video=HOLDOUT,projects=projects,limitations='Manual draft masks; video IDs are grouping proxies, cross-video patient identity unknown. Not an independent clinical test.',labels={'0':'background','1':'LV','2':'LA','3':'RA','4':'RV'})
 (OUT/'preparation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report['counts']));print('New training:',report['new_training'])
if __name__=='__main__':main()
