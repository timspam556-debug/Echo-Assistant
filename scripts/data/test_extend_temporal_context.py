import csv,hashlib,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import nibabel as nib
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/training'),str(ROOT/'scripts/data')]
from temporal_data import TemporalDataset,file_sha,resize_image,validate_splits
from extend_temporal_context import extend


class ExtendRegression(unittest.TestCase):
    def fixture(self,root):
        (root/'samples').mkdir();(root/'sequences').mkdir()
        metadata={};volumes={}
        for number,split in enumerate(['training','validation']):
            key=str(number);name=f'patient{number}_image.nii.gz'
            frames=[np.roll(np.arange(64,dtype=np.uint8).reshape(8,8),t+number,axis=1) for t in range(8)]
            volume=np.stack([frame.T for frame in frames],axis=2);volumes[name]=volume
            digest=hashlib.sha256(str(volume.shape).encode()+np.ascontiguousarray(volume).tobytes()).hexdigest()
            cache=root/'sequences'/(key+'.npy');np.save(cache,np.stack([resize_image(frame,16) for frame in frames[2:]]))
            target=root/'samples'/(key+'.npz');np.savez(target,image=frames[4],mask=np.ones((8,8),np.uint8))
            metadata[key]=dict(source_image=name,patient_id=key,split=split,frame_indices=list(range(2,8)),frames_path='sequences/'+key+'.npy',frames_sha256=file_sha(cache),volume_sha256=digest)
            row=dict(sample_path='samples/'+key+'.npz',file_sha256=file_sha(target),patient_id=key,split=split,quality_decision='good',sequence_key=key,frame_index=4,pixel_sha256=key,annotation_weight=.85,annotation_quality='previously_accepted')
            with (root/(split+'.csv')).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)
        (root/'sequences.json').write_text(json.dumps(metadata))
        (root/'report.json').write_text(json.dumps(dict(complete=True,image_size=16,max_context=3,source=str(root/'original'))))
        class OriginalSource:
            def __init__(self,path):self.names=list(volumes)
            def load(self,name):return nib.Nifti1Image(volumes[name],np.eye(4))
        return OriginalSource,volumes

    def test_extension_preserves_targets_splits_weights_and_existing_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/'base';base.mkdir();source,volumes=self.fixture(base)
            snapshot={str(p.relative_to(base)):file_sha(p) for p in base.rglob('*') if p.is_file()}
            out=Path(tmp)/'extended'
            with patch('extend_temporal_context.Source',source):report=extend(base,out,17)
            self.assertTrue(report['complete']);self.assertEqual(report['added_context_frames'],4)
            self.assertEqual(snapshot,{str(p.relative_to(base)):file_sha(p) for p in base.rglob('*') if p.is_file()})
            for split in ['training','validation']:
                self.assertEqual((base/(split+'.csv')).read_bytes(),(out/(split+'.csv')).read_bytes())
                ds=TemporalDataset(out,split,5,frame_stride=4)
                try:
                    self.assertEqual(ds.clip_indices(0),[0,0,0,0,4])
                    x,y,weight=ds[0];self.assertEqual(weight,.85)
                    volume=volumes[ds.sequences[ds.rows[0]['sequence_key']]['source_image']]
                    np.testing.assert_array_equal(x[-1,0].numpy(),resize_image(volume[:,:,4].T,16))
                    meta=ds.sequences[ds.rows[0]['sequence_key']];cache=np.load(out/meta['frames_path'])
                    for pos,frame in enumerate(meta['frame_indices']):np.testing.assert_array_equal(cache[pos],resize_image(volume[:,:,frame].T,16))
                    self.assertEqual(file_sha(out/ds.rows[0]['sample_path']),ds.rows[0]['file_sha256'])
                finally:ds.close()
            with self.assertRaises(FileExistsError):extend(base,out,17)
            with self.assertRaisesRegex(ValueError,'separate'):extend(base,base/'child',17)

    def test_changed_source_volume_leaves_incomplete_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/'base';base.mkdir();source,volumes=self.fixture(base)
            volumes['patient0_image.nii.gz'][0,0,0]+=1
            out=Path(tmp)/'extended'
            with patch('extend_temporal_context.Source',source),self.assertRaisesRegex(ValueError,'Changed original'):extend(base,out,17)
            self.assertFalse(json.loads((out/'report.json').read_text())['complete'])
            with self.assertRaisesRegex(ValueError,'Incomplete'):TemporalDataset(out,'training',1)


if __name__=='__main__':unittest.main()
