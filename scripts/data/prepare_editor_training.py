"""Convert Dataset Editor accepted ZIP to the reviewed training format."""
import argparse,csv,hashlib,io,json,random,re,zipfile
from pathlib import Path
import numpy as np

def prepare(archive,output):
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != len(set(z.namelist())): raise ValueError('Duplicate ZIP names')
        rows=list(csv.DictReader(io.StringIO(z.read('manifest.csv').decode('utf-8-sig'))))
        if not rows or any(r['status']!='accepted' for r in rows): raise ValueError('Expected accepted frames only')
        keys=set(); identities=set()
        for r in rows:
            key=r['sample_path']
            if not key or key in keys: raise ValueError('Missing/duplicate sample')
            keys.add(key)
            match=re.fullmatch(r'cardiacUDC_dataset/Site_G_(?:100|20)/patient-?([0-9]+)-4_image.nii.gz',r['source_image'])
            if not match: raise ValueError('Unsupported patient identity: '+r['source_image'])
            r['patient_id']='Site_G/patient'+match[1]
            identity=(r['source_image'],r['frame_index'])
            if identity in identities: raise ValueError('Duplicate frame identity')
            identities.add(identity)
        patients=sorted({r['patient_id'] for r in rows});random.Random(42).shuffle(patients)
        if len(patients)<2: raise ValueError('Need two patients')
        val=set(patients[:max(1,round(len(patients)*.2))])
        output.mkdir(parents=True,exist_ok=False);(output/'samples').mkdir()
        hashes={};counts={s:np.zeros(5,dtype=np.int64) for s in ['training','validation']}
        for i,r in enumerate(rows):
            raw=z.read(r['sample_path'])
            with np.load(io.BytesIO(raw),allow_pickle=False) as data:
                image,mask=data['image'],data['mask']
                if image.ndim!=2 or image.shape!=mask.shape or not np.isfinite(image).all() or not np.isin(mask,range(5)).all():raise ValueError('Bad arrays')
                split='validation' if r['patient_id'] in val else 'training'
                digest=hashlib.sha256(image.tobytes()+str(image.shape).encode()+str(image.dtype).encode()).hexdigest()
                if digest in hashes and hashes[digest]!=split: raise ValueError('Image leakage across splits')
                hashes[digest]=split
                counts[split]+=np.bincount(mask.astype(np.uint8).ravel(),minlength=5)
            r['original_sample_path']=r['sample_path'];r['sample_path']=f'samples/frame_{i:05d}.npz'
            (output/r['sample_path']).write_bytes(raw)
            r.update(split=split,quality_decision='good',file_sha256=hashlib.sha256(raw).hexdigest())
        for split in ['training','validation']:
            with (output/(split+'.csv')).open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(r for r in rows if r['split']==split)
        report={'archive':str(archive),'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'seed':42,'patient_id_basis':'Conservative grouping by patient number across Site_G_100 and Site_G_20; cross-folder identity unverified','splits':{s:{'frames':sum(r['split']==s for r in rows),'patients':len({r['patient_id'] for r in rows if r['split']==s}),'class_pixels':counts[s].tolist()} for s in counts}}
        (output/'selection_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.archive,a.output)
