import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import sys
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from echo_ai.temporal import TemporalUNet,ConvLSTMCell,build_temporal
from temporal_data import TemporalDataset,causal_indices,validate_splits,file_sha,resize_image


class ProbeTemporal(TemporalUNet):
    def __init__(self):super().__init__(base_channels=2,hidden_channels=3)
    def encode(self,x):return (None,None,None,None,x.repeat(1,32,1,1))
    def decode(self,features,bottleneck):return bottleneck[:,:5]


class TemporalRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_causal_indices_and_start_boundary(self):
        self.assertEqual(causal_indices(0,5),[0,0,0,0,0])
        self.assertEqual(causal_indices(3,5),[0,0,1,2,3])
        self.assertEqual(causal_indices(7,5),[3,4,5,6,7])
        self.assertEqual(causal_indices(7,1),[7])
        with self.assertRaises(ValueError):causal_indices(-1,5)

    def test_stride_two_indices_and_cache_span(self):
        self.assertEqual(causal_indices(12,5,2),[4,6,8,10,12])
        self.assertEqual(causal_indices(20,5,4),[4,8,12,16,20])
        self.assertEqual(causal_indices(7,5,4),[0,0,0,3,7])
        self.assertEqual(causal_indices(3,5,2),[0,0,0,1,3])
        self.assertEqual(causal_indices(9,1,2),[9])
        for stride in [0,-1]:
            with self.assertRaises(ValueError):causal_indices(9,5,stride)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.make_dataset(root)
            data=TemporalDataset(root,'training',3,frame_stride=2)
            try:
                x,y,_=data[0]
                self.assertEqual(data.clip_indices(0),[0,2,4])
                cached=np.load(root/'sequences/0.npy')
                np.testing.assert_array_equal(x[:,0].numpy(),cached[[0,2,4]])
                np.testing.assert_allclose(x[-1,0].numpy(),resize_image(data.current_image(0),16))
                self.assertEqual(tuple(y.shape),(16,16))
            finally:data.close()
            with self.assertRaisesRegex(ValueError,'span'):TemporalDataset(root,'training',5,frame_stride=2)

    def test_initial_temporal_logits_equal_source_unet(self):
        model=TemporalUNet(base_channels=2,hidden_channels=3).eval();model.set_finetune(False)
        x=torch.rand(1,5,1,32,32)
        with torch.inference_mode():
            outputs=model(x,controls=True);expected=model.frame_model(x[:,-1])
        for name,value in outputs.items():self.assertTrue(torch.allclose(value,expected,atol=1e-6),name)
        self.assertFalse(any(p.requires_grad for p in model.frame_model.parameters()))
        self.assertTrue(any(p.requires_grad for p in model.cell.parameters()))

    def test_history_changes_output_and_has_gradients(self):
        torch.manual_seed(4);model=ProbeTemporal().eval()
        with torch.no_grad():model.projection.weight.fill_(.1)
        clip=torch.rand(1,5,1,16,16,requires_grad=True)
        output=model(clip);output.square().mean().backward()
        self.assertGreater(float(clip.grad[:,0].abs().sum()),0)
        self.assertTrue(torch.isfinite(clip.grad).all())
        changed=clip.detach().clone();changed[:,0]+=2
        with torch.inference_mode():
            self.assertFalse(torch.allclose(model(changed),output.detach(),atol=1e-7))
            self.assertTrue(torch.equal(model(clip.detach()),model(clip.detach())))

    def test_repeated_control_and_length_one(self):
        model=ProbeTemporal().eval()
        with torch.no_grad():model.projection.weight.fill_(.1)
        clip=torch.rand(1,5,1,16,16)
        with torch.inference_mode():
            outputs=model(clip,controls=True)
            explicit=model(clip[:,-1:].repeat(1,5,1,1,1))
            self.assertTrue(torch.allclose(outputs['repeated'],explicit,atol=1e-6))
            one=model(clip[:,-1:],controls=True)
            self.assertTrue(torch.allclose(one['temporal'],one['repeated'],atol=1e-6))

    def test_orientation_rotates_space_not_time(self):
        class AlwaysRotate(torch.nn.Module):
            def forward(self,x):return torch.tensor([[0.,1.]]).expand(len(x),2)
        model=ProbeTemporal();model.orienter=AlwaysRotate()
        x=torch.arange(5*16*16,dtype=torch.float32).reshape(1,5,1,16,16)
        normalized,flags=model.normalize(x)
        self.assertTrue(flags.all())
        self.assertTrue(torch.equal(normalized,x.flip((-2,-1))))

    def make_dataset(self,root):
        (root/'samples').mkdir();(root/'sequences').mkdir()
        metadata={}
        for number,split in enumerate(['training','validation']):
            key=str(number);rawframes=[np.roll(np.arange(64,dtype=np.uint8).reshape(8,8),t+number,axis=1).copy() for t in range(8)];frames=np.stack([resize_image(a,16) for a in rawframes])
            cache=root/'sequences'/(key+'.npy');np.save(cache,frames)
            target=root/'samples'/(key+'.npz');np.savez(target,image=rawframes[4],mask=np.ones((8,8),np.uint8))
            group='patient'+key
            metadata[key]=dict(patient_id=group,split=split,frame_indices=list(range(8)),frames_path='sequences/'+key+'.npy',frames_sha256=file_sha(cache),volume_sha256='volume'+key)
            row=dict(sample_path='samples/'+key+'.npz',file_sha256=file_sha(target),patient_id=group,split=split,quality_decision='good',sequence_key=key,frame_index=4,pixel_sha256='image'+key,annotation_weight=.85,annotation_quality='previously_accepted')
            with (root/(split+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
        (root/'report.json').write_text(json.dumps(dict(complete=True,image_size=16,max_context=7)))
        (root/'sequences.json').write_text(json.dumps(metadata))

    def test_dataset_uses_consecutive_frames_not_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.make_dataset(root)
            train=TemporalDataset(root,'training',5);val=TemporalDataset(root,'validation',5)
            validate_splits(train,val)
            x,y,weight=train[0]
            self.assertEqual(len(train),1)
            self.assertEqual(tuple(x.shape),(5,1,16,16))
            self.assertTrue(torch.equal(x[:,0],torch.from_numpy(np.load(root/'sequences/0.npy')[:5])))
            self.assertEqual(weight,.85)
            val.patients=train.patients
            with self.assertRaisesRegex(ValueError,'Patient leakage'):validate_splits(train,val)
            train.close();val.close()
            with self.assertRaises(ValueError):TemporalDataset(root,'training',8)
            with (root/'samples/0.npz').open('ab') as f:f.write(b'changed')
            with self.assertRaisesRegex(ValueError,'Changed dataset'):TemporalDataset(root,'training',5)

    def test_temporal_checkpoint_roundtrip_and_gui_still_repeat(self):
        from echo_ai.gui.inference import Segmenter
        model=TemporalUNet(base_channels=2,hidden_channels=3).eval()
        with torch.no_grad():model.projection.weight.fill_(.01)
        saved=dict(config=dict(architecture=model.architecture,hidden_channels=3,image_size=32),
                   model_state_dict=model.frame_model.state_dict(),convlstm_state_dict=model.cell.state_dict(),projection_state_dict=model.projection.state_dict())
        other=build_temporal(saved).eval()
        x=torch.rand(1,5,1,32,32)
        with torch.inference_mode():self.assertTrue(torch.allclose(model(x),other(x),atol=1e-6))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'temporal.pt';torch.save(saved,p)
            adapter=Segmenter(p)
            repeated=adapter.predict(np.zeros((32,32),np.uint8),return_probabilities=True)
            self.assertEqual(repeated['input_mode'],'repeated_frame')
            self.assertFalse(repeated['history_available'])
            mask=adapter.predict_sequence([np.zeros((32,32),np.uint8)]*5)
            self.assertEqual(mask.shape,(32,32))
            np.testing.assert_array_equal(mask,repeated['mask'])
            self.assertEqual(adapter.frame_stride,1)
            saved['config']['frame_stride']=2;torch.save(saved,p)
            self.assertEqual(Segmenter(p).frame_stride,2)



    def test_full_read_only_cli_and_export_never_construct_optimizer(self):
        from unittest.mock import patch
        import io
        import train_temporal
        from echo_ai.models import UNet
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.make_dataset(root)
            checkpoint=root/'source.pt'
            torch.save(dict(epoch=0,model_state_dict=UNet(out_channels=5,base_channels=2).state_dict(),config=dict(image_size=16)),checkpoint)
            common=['train_temporal.py','--data',str(root),'--checkpoint',str(checkpoint),'--threads','2']
            with patch('torch.optim.Adam',side_effect=AssertionError('Read-only check must never train')),patch('sys.stdout',io.StringIO()):
                with patch('sys.argv',common+['--check-data','--check-samples','1','--sequence-length','3','--frame-stride','2']):train_temporal.main()
                export=root/'export'
                with patch('sys.argv',common+['--eval-only','--export-dir',str(export),'--export-count','1']):train_temporal.main()
            self.assertEqual(len(list(export.glob('*_comparison.png'))),1)
            self.assertTrue((export/'metrics.json').exists())

    def test_resume_cannot_silently_change_frame_stride(self):
        from unittest.mock import patch
        import io,train_temporal
        model=TemporalUNet(base_channels=2,hidden_channels=3)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'last.pt'
            torch.save(dict(config=dict(architecture=model.architecture,hidden_channels=3,frame_stride=1),model_state_dict=model.frame_model.state_dict()),path)
            args=['train_temporal.py','--data',tmp,'--resume',str(path),'--frame-stride','2']
            with patch('sys.argv',args),patch('sys.stderr',io.StringIO()) as err,patch('torch.optim.Adam',side_effect=AssertionError('Must reject before optimizer')):
                with self.assertRaises(SystemExit):train_temporal.main()
            self.assertIn('Resume must retain frame_stride',err.getvalue())

if __name__=='__main__':unittest.main()
