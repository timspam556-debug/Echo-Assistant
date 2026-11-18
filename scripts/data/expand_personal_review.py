"""Append all nonempty video annotation drafts to an existing personal review set."""
from pathlib import Path
import csv,hashlib,io,json,zipfile,shutil,time
import cv2,numpy as np
from PIL import Image

def pixel_hash(image):
 a=np.asarray(image)
 if np.issubdtype(a.dtype,np.floating) and a.max()<=1.001:a=a*255
 a=np.rint(a).clip(0,255).astype('uint8')
 return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()

def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--projects',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);a=p.parse_args()
 root=a.dataset;tables={f.name:list(csv.DictReader(f.open(encoding='utf-8-sig',newline=''))) for f in root.glob('*.csv')}
 allrows=[r for rows in tables.values() for r in rows];existing={};groups={}
 for r in allrows:
  with np.load(root/r['sample_path']) as z:existing[pixel_hash(z['image'])]=r
  groups[r['patient_id']]=r.get('original_split',r['split'])
 candidates={};empty=0
 def add(image,mask,group,source,index,modified,status):
  nonlocal empty
  if not mask.any():empty+=1;return
  if image.ndim!=2 or image.shape!=mask.shape or not np.isfinite(image).all() or not np.isin(mask,range(5)).all():raise ValueError('Invalid arrays: '+str(source))
  key=pixel_hash(image)
  if key not in candidates or modified>candidates[key][0]:candidates[key]=(modified,image.copy(),mask.copy(),group,str(source),str(index),status)
 for archive in list(a.repo.glob('video*.zip'))+list((a.repo/'scripts/echo_dataset_editor').glob('video*.zip')):
  with zipfile.ZipFile(archive) as z:
   for row in csv.DictReader(io.StringIO(z.read('manifest.csv').decode('utf-8-sig'))):
    with np.load(io.BytesIO(z.read(row['sample_path'])),allow_pickle=False) as data:
     add(data['image'],data['mask'],'video/'+row['video_sha256'],row.get('source_video',row.get('source_image','')),row['frame_index'],archive.stat().st_mtime,row.get('status','unreviewed'))
 for project in sorted(a.projects.glob('*/project.json')):
  state=json.loads(project.read_text(encoding='utf-8'));video=Path(state['video']);cap=cv2.VideoCapture(str(video))
  try:
   for key,record in state['records'].items():
    path=(project.parent/record.get('mask_file',f'masks/{int(key):06d}.png')).resolve()
    if not path.is_relative_to(project.parent.resolve()):raise ValueError('Mask outside project')
    if not path.is_file():raise FileNotFoundError(path)
    mask=np.asarray(Image.open(path)).copy()
    if not mask.any():empty+=1;continue
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(key));ok,bgr=cap.read()
    if not ok:raise ValueError('Cannot decode: '+str(video))
    add(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),mask,'video/'+state['video_sha256'],video,key,path.stat().st_mtime,record['status'])
  finally:cap.release()
 backup=root/'.editor'/('before_expand_'+str(time.time_ns()));backup.mkdir(parents=True)
 for name in tables:shutil.copy2(root/name,backup/name)
 target=root/'pending.csv';previous=target.read_bytes() if target.exists() else None
 added=0
 for key,(_,image,mask,group,source,index,status) in sorted(candidates.items()):
  if key in existing:continue # Existing user edits and review decisions always win.
  path=root/'samples'/('user_all_'+key[:24]+'.npz');np.savez_compressed(path,image=image,mask=mask.astype('uint8'))
  split=groups.setdefault(group,'training')
  row=dict(patient_id=group,domain='Video_Without_Mask',source_image=source,frame_index=index,split=split,sample_path=path.relative_to(root).as_posix(),quality_decision='pending',review_status='unreviewed',original_split=split,original_table=split+'.csv',file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixel_sha256=key,source_review_status=status)
  tables.setdefault('pending.csv',[]).append(row);added+=1
 rows=tables.get('pending.csv',[]);fields=list(dict.fromkeys(k for r in rows for k in r))
 temp=target.with_suffix('.csv.tmp')
 with temp.open('w',encoding='utf-8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
 if (target.read_bytes() if target.exists() else None)!=previous:raise ValueError('Dataset changed during merge; reload and retry')
 temp.replace(target)
 report=dict(added=added,total=sum(len(v) for v in tables.values()),user_frames=sum(r.get('domain')=='Video_Without_Mask' for rs in tables.values() for r in rs),preserved_existing=len(allrows),empty_records_excluded=empty,backup=str(backup))
 (root/'expansion_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
