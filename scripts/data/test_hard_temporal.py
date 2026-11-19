import argparse,csv,hashlib,io,json,sys,tempfile,unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/training'),str(ROOT/'scripts/data')]
from prepare_hard_temporal import select_examples,frame_scores,prepare,write_rows
from temporal_data import TemporalDataset,file_sha,resize_image
from echo_ai.temporal import TemporalUNet


class HardMiningRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_selection_has_quotas_caps_dedup_and_reproducibility(self):
        rows=[dict(index=i,pixel_sha256=str(i),sequence_key=str(i//2),patient_id=str(i//2),temporal=.4+.02*i,hardness=.6-.02*i) for i in range(20)]
        selected=select_examples(rows,4,2,1,2,42)
        self.assertEqual(Counter(r['selection_group'] for r in selected),{'hard':4,'regular':2})
        self.assertEqual(len({r['index'] for r in selected}),6)
        self.assertLessEqual(max(Counter(r['sequence_key'] for r in selected).values()),1)
        self.assertEqual([r['index'] for r in selected if r['selection_group']=='hard'],[0,2,4,6])
        self.assertTrue(all(r['temporal']>=np.median([v['temporal'] for v in rows]) for r in selected if r['selection_group']=='regular'))
        self.assertEqual(selected,select_examples(rows,4,2,1,2,42))
        rows[1]['pixel_sha256']=rows[0]['pixel_sha256']
        with self.assertRaisesRegex(ValueError,'Duplicate'):select_examples(rows,4,2,1,2)

    def test_frame_metrics_do_not_reward_jointly_absent_classes(self):
        truth=np.ones((8,8),np.uint8);wrong=np.full_like(truth,2)
        scores=frame_scores(truth,dict(temporal=wrong,repeated=truth.copy(),single=truth.copy()))
        self.assertEqual(scores['temporal'],0);self.assertEqual(scores['repeated'],1)
        self.assertEqual(scores['class_confusion'],1);self.assertEqual(scores['hardness'],1.25)
        self.assertEqual(scores['context_gain'],-1);self.assertEqual(scores['history_effect'],'hurts')

    def fixture(self,root):
        (root/'samples').mkdir();(root/'sequences').mkdir();metadata={};rows=[]
        for seq in range(4):
            split='training' if seq<3 else 'validation';key=str(seq)
            images=[np.arange(64,dtype=np.float32).reshape(8,8)+seq*20+t for t in range(8)]
            cache=root/'sequences'/(key+'.npy');np.save(cache,np.stack([resize_image(im,16) for im in images]))
            metadata[key]=dict(patient_id=key,split=split,frame_indices=list(range(8)),frames_path='sequences/'+key+'.npy',frames_sha256=file_sha(cache),volume_sha256=key)
            for frame in [4,6]:
                name=f'{key}_{frame}.npz';mask=np.ones((8,8),np.uint8)
                sample=root/'samples'/name;np.savez(sample,image=images[frame],mask=mask)
                rows.append(dict(patient_id=key,split=split,quality_decision='good',sequence_key=key,source_image=key+'_image.nii.gz',frame_index=frame,
                                 sample_path='samples/'+name,file_sha256=file_sha(sample),pixel_sha256=name,annotation_weight='.85',annotation_quality='previously_accepted'))
        for split in ['training','validation']:write_rows(root/(split+'.csv'),[r for r in rows if r['split']==split])
        (root/'sequences.json').write_text(json.dumps(metadata))
        (root/'report.json').write_text(json.dumps(dict(complete=True,image_size=16,max_context=7,counts=dict(training=6,validation=2))))
        model=TemporalUNet(base_channels=2,hidden_channels=3)
        checkpoint=root.parent/'source.pt'
        torch.save(dict(epoch=7,config=dict(architecture=model.architecture,hidden_channels=3,image_size=16,sequence_length=3,frame_stride=2),
                        model_state_dict=model.frame_model.state_dict(),convlstm_state_dict=model.cell.state_dict(),projection_state_dict=model.projection.state_dict()),checkpoint)
        return checkpoint

    def test_full_preparation_scores_training_only_and_preserves_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();checkpoint=self.fixture(data);output=root/'subset'
            original={str(p.relative_to(data)):file_sha(p) for p in data.rglob('*') if p.is_file()}
            args=argparse.Namespace(data=data,output=output,checkpoint=checkpoint,hard=2,regular=1,max_per_sequence=2,max_per_patient=2,seed=42,threads=2)
            get=TemporalDataset.__getitem__
            def training_only(ds,index):
                if ds.split=='validation':raise AssertionError('Validation must never be ranked')
                return get(ds,index)
            with patch.object(TemporalDataset,'__getitem__',training_only),patch('torch.optim.Adam',side_effect=AssertionError('Must never train')),patch('sys.stdout',io.StringIO()):report=prepare(args)
            self.assertTrue(report['complete']);self.assertEqual(report['counts'],dict(training=3,validation=2))
            self.assertEqual((data/'validation.csv').read_bytes(),(output/'validation.csv').read_bytes())
            self.assertEqual(checkpoint.read_bytes(),(output/'starting_point.pt').read_bytes())
            self.assertEqual(original,{str(p.relative_to(data)):file_sha(p) for p in data.rglob('*') if p.is_file()})
            before=json.loads((data/'sequences.json').read_text());after=json.loads((output/'sequences.json').read_text())
            self.assertEqual(before['3'],after['3'])
            val=TemporalDataset(output,'validation',3,frame_stride=2)
            try:self.assertEqual(len(val),2)
            finally:val.close()


if __name__=='__main__':unittest.main()
