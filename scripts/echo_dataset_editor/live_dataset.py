"""Persistent dataset editing using immutable NPZ revisions and atomic CSV replacement."""
import csv, hashlib, json, shutil, tempfile, uuid, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from PySide6.QtWidgets import QFileDialog, QMessageBox, QPushButton
from main import Main, EXTS, safe_extract, report_errors

class LiveDataset(Main):
    def __init__(self):
        self.tables = {}
        self.locations = {}
        super().__init__()
        self.setWindowTitle('Echo AI · Живой датасет — правки без экспорта')
        bar = self.centralWidget().layout().itemAt(0).layout()
        for title, fn in [('Добавить снимки', self.add_files), ('Добавить папку', self.add_folder), ('Добавить ZIP', self.add_zip)]:
            b=QPushButton(title);b.clicked.connect(fn);bar.addWidget(b)

    @report_errors
    def open_folder(self):
        folder=QFileDialog.getExistingDirectory(self,'Открыть датасет или папку снимков')
        if folder:self.load_dataset(Path(folder))

    def write_tables(self):
        for name, rows in self.tables.items():
            path=self.root/name
            fields=list(dict.fromkeys(k for r in rows for k in r)) or ['sample_path','split','quality_decision','patient_id','file_sha256']
            tmp=path.with_suffix('.csv.tmp')
            with tmp.open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
            tmp.replace(path)

    def rebuild(self):
        self.pairs=[];self.metadata={};self.locations={}
        for table, rows in self.tables.items():
            for row in rows:
                key=row['sample_path'];path=(self.root/key).resolve()
                if not path.is_relative_to(self.root) or not path.is_file():raise ValueError('Invalid sample path: '+key)
                if key in self.locations:raise ValueError('Repeated sample: '+key)
                self.pairs.append((key,path,path));self.metadata[key]=row;self.locations[key]=table
                self.statuses[key]=row.get('review_status','accepted' if row.get('quality_decision')=='good' else 'unreviewed')
        self.index=-1;self.dirty=False
        self.items.blockSignals(True);self.items.clear()
        for key,_,_ in self.pairs:self.items.addItem(key)
        self.items.blockSignals(False)
        if self.pairs:self.items.setCurrentRow(0)
        self.update_progress()

    @report_errors
    def load_dataset(self, root, source_id=None):
        self.save_current()
        root=Path(root).resolve()
        tables={}
        for f in root.glob('*.csv'):
            with f.open(encoding='utf-8-sig',newline='') as stream:
                reader=csv.DictReader(stream)
                if reader.fieldnames and 'sample_path' in reader.fieldnames:tables[f.name]=list(reader)
        if source_id:
            folder=QFileDialog.getExistingDirectory(self,'Куда сохранить постоянную копию архива?')
            if not folder:return False
            target=Path(folder)/('dataset_'+uuid.uuid4().hex[:8]);shutil.copytree(root,target);root=target
        self.root=root;self.workspace=root/'.editor';self.source_id=str(root)
        self.workspace.mkdir(exist_ok=True)
        # Snapshot manifests once per opening; samples are never overwritten.
        backup=self.workspace/('backup_'+uuid.uuid4().hex[:8]);backup.mkdir()
        for name in tables:shutil.copy2(root/name,backup/name)
        self.tables=tables;self.statuses={};self.edited=set()
        self.rebuild()
        if not tables:self.import_paths(sorted(root.rglob('*')))
        return True

    def edited_path(self,key):return self.workspace/'unused'/Path(key+'.png')
    def save_state(self):pass

    def save_current(self):
        if not self.dirty or self.index<0 or self.root is None:return
        key,path,_=self.pairs[self.index];row=self.metadata[key];table=self.locations[key]
        with np.load(path,allow_pickle=False) as d:arrays={k:d[k].copy() for k in d.files}
        arrays['mask']=self.canvas.mask.copy()
        new=self.root/'samples'/('edit_'+uuid.uuid4().hex+'.npz');new.parent.mkdir(exist_ok=True)
        np.savez_compressed(new,**arrays)
        row['sample_path']=new.relative_to(self.root).as_posix();row['file_sha256']=hashlib.sha256(new.read_bytes()).hexdigest()
        self.write_tables()
        newkey=row['sample_path'];self.pairs[self.index]=(newkey,new,new)
        self.metadata[newkey]=self.metadata.pop(key);self.locations[newkey]=self.locations.pop(key)
        self.statuses[newkey]=self.statuses.pop(key,'unreviewed');self.items.item(self.index).setText(newkey)
        self.dirty=False

    @report_errors
    def set_status(self,status):
        if self.index<0:return
        self.save_current();key=self.pairs[self.index][0];row=self.metadata[key];table=self.locations[key]
        row['review_status']=status;self.statuses[key]=status
        if status=='accepted':
            destination=row.get('original_table','training.csv') if table=='pending.csv' else table
            row['quality_decision']='good';row['split']=Path(destination).stem
        else:
            destination='pending.csv';row['quality_decision']='pending'
            if table!='pending.csv':row['original_table']=table
        if destination!=table:
            self.tables[table].remove(row);self.tables.setdefault(destination,[]).append(row);self.locations[key]=destination
        self.write_tables();self.update_progress()

    @staticmethod
    def fingerprint(a):
        a=np.asarray(a)
        if a.ndim==3:a=np.asarray(Image.fromarray(a).convert('L'))
        if np.issubdtype(a.dtype,np.floating) and a.max()<=1.001:a=a*255
        a=np.rint(a).clip(0,255).astype('uint8')
        return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()

    def import_paths(self,paths):
        if self.root is None:raise ValueError('Сначала откройте папку датасета (можно пустую).')
        self.save_current();seen=set()
        for _,path,_ in self.pairs:
            with np.load(path) as d:seen.add(self.fingerprint(d['image']))
        added=duplicates=0
        for path in paths:
            path=Path(path)
            if not path.is_file() or path.suffix.lower() not in EXTS|{'.npz'}:continue
            if any(x in ('masks','edited_masks','.editor','samples') for x in path.parts) and path.suffix.lower()!='.npz':continue
            if path.suffix.lower()=='.npz':
                with np.load(path,allow_pickle=False) as d:
                    if 'image' not in d:continue
                    image=d['image'].copy();mask=d['mask'].copy() if 'mask' in d else np.zeros(image.shape[:2],np.uint8)
            else:
                image=np.asarray(Image.open(path).convert('L'));mask=np.zeros(image.shape,np.uint8)
                paired=path.parent.parent/'masks'/(path.stem+'.png')
                if path.parent.name=='images' and paired.exists():mask=np.asarray(Image.open(paired))
            if image.ndim!=2 or mask.shape!=image.shape or not np.isin(mask,range(5)).all():raise ValueError('Invalid image/mask: '+str(path))
            digest=self.fingerprint(image)
            if digest in seen:duplicates+=1;continue
            seen.add(digest);out=self.root/'samples'/('import_'+uuid.uuid4().hex+'.npz');out.parent.mkdir(exist_ok=True)
            np.savez_compressed(out,image=image,mask=mask)
            self.tables.setdefault('pending.csv',[]).append(dict(sample_path=out.relative_to(self.root).as_posix(),split='training',quality_decision='pending',patient_id='import/'+digest,file_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),pixel_sha256=digest,domain='user_import',source_image=str(path),review_status='unreviewed'))
            added+=1
        self.write_tables();self.rebuild()
        self.statusBar().showMessage(f'Добавлено: {added}; пропущено повторов: {duplicates}. Примите кадры для включения в обучение.')

    @report_errors
    def add_files(self):
        paths,_=QFileDialog.getOpenFileNames(self,'Добавить снимки','','Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.npz)')
        if paths:self.import_paths(paths)
    @report_errors
    def add_folder(self):
        path=QFileDialog.getExistingDirectory(self,'Добавить снимки из папки')
        if path:self.import_paths(sorted(Path(path).rglob('*')))
    @report_errors
    def add_zip(self):
        path,_=QFileDialog.getOpenFileName(self,'Добавить ZIP','','ZIP (*.zip)')
        if path:
            with tempfile.TemporaryDirectory() as tmp:
                with zipfile.ZipFile(path) as z:safe_extract(z,Path(tmp))
                self.import_paths(sorted(Path(tmp).rglob('*')))

if __name__=='__main__':
    import sys
    from PySide6.QtWidgets import QApplication
    app=QApplication(sys.argv);window=LiveDataset();window.show();sys.exit(app.exec())
