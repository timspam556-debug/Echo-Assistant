import io,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from echo_ai.models import UNet
from echo_ai.unet3d import Temporal3DUNet,UNet3D,CausalConv3d,build_unet3d
from echo_ai.gui.inference import Segmenter
from temporal_data import TemporalDataset
import test_temporal


class UNet3DRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def source(self):
        torch.manual_seed(9);model=UNet(out_channels=5,base_channels=2).eval()
        saved=dict(epoch=4,config=dict(image_size=32),model_state_dict=model.state_dict())
        return model,saved

    def test_inflation_preserves_2d_logits_and_odd_spatial_dimensions(self):
        source,saved=self.source();model=build_unet3d(saved).eval()
        clip=torch.rand(1,5,1,31,35)
        with torch.inference_mode():
            outputs=model(clip,controls=True);expected=source(clip[:,-1])
        for name,value in outputs.items():
            self.assertEqual(tuple(value.shape),(1,5,31,35));self.assertTrue(torch.allclose(value,expected,atol=1e-5,rtol=1e-5),name)
        self.assertTrue(torch.equal(model.network.inc.layers[0].weight[:,:,-1],source.inc.layers[0].weight))
        self.assertEqual(model.network.inc.layers[0].weight[:,:,:-1].count_nonzero().item(),0)

    def test_every_spatial_scale_is_temporal_and_network_never_reads_future(self):
        torch.manual_seed(4);model=UNet3D(2).eval();clip=torch.rand(1,1,5,32,32)
        self.assertIsInstance(model.inc.layers[0],CausalConv3d);self.assertIsInstance(model.up4.conv.layers[0],CausalConv3d)
        with torch.inference_mode():full=model(clip);prefix=model(clip[:,:,:3])
        self.assertTrue(torch.allclose(full[:,:,:3],prefix,atol=1e-5,rtol=1e-5))
        changed=clip.clone();changed[:,:,3:]+=10
        with torch.inference_mode():self.assertTrue(torch.allclose(model(changed)[:,:,:3],full[:,:,:3],atol=1e-5,rtol=1e-5))

    def test_history_influences_output_and_gradients_after_nonzero_temporal_initialization(self):
        torch.manual_seed(4);model=Temporal3DUNet(2).eval();clip=torch.rand(1,5,1,32,32,requires_grad=True)
        with torch.no_grad():
            for layer in model.network.modules():
                if isinstance(layer,(torch.nn.Conv3d,torch.nn.ConvTranspose3d)):
                    layer.weight.copy_(layer.weight.abs()*.1+.001)
                    if layer.bias is not None:layer.bias.fill_(.01)
        scores=model(clip);scores.sum().backward()
        self.assertGreater(float(clip.grad[:,0].abs().sum()),0)
        self.assertTrue(torch.isfinite(clip.grad).all())
        changed=clip.detach().clone();changed[:,0]+=2
        with torch.inference_mode():
            self.assertGreater(float((model(changed)-scores.detach()).abs().max()),1e-7)
            self.assertTrue(torch.equal(model(clip.detach()),model(clip.detach())))

    def test_zero_initial_history_kernels_receive_trainable_gradients(self):
        source,_=self.source()
        with torch.no_grad():
            for layer in source.modules():
                if isinstance(layer,(torch.nn.Conv2d,torch.nn.ConvTranspose2d)):
                    layer.weight.copy_(layer.weight.abs()*.1+.001)
                    if layer.bias is not None:layer.bias.fill_(.01)
        model=build_unet3d(dict(config={},model_state_dict=source.state_dict()))
        model(torch.rand(1,5,1,32,32)).sum().backward()
        self.assertGreater(float(model.network.inc.layers[0].weight.grad[:,:,:-1].abs().sum()),0)

    def test_orientation_only_flips_space_and_is_frozen(self):
        class Rotate(torch.nn.Module):
            def forward(self,x):return x.new_tensor([[0,1]]).expand(len(x),2)
        model=Temporal3DUNet(2,with_orientation=True)
        self.assertFalse(any(p.requires_grad for p in model.orienter.parameters()))
        model.train();self.assertFalse(model.orienter.training)
        model.orienter=Rotate();clip=torch.arange(5*32*32,dtype=torch.float32).reshape(1,5,1,32,32)
        normalized,flags=model.normalize(clip);self.assertTrue(flags.all());self.assertTrue(torch.equal(normalized,clip.flip((-2,-1))))

    def test_checkpoint_gui_video_and_repeated_still_roundtrip(self):
        _,source=self.source();model=build_unet3d(source).eval()
        saved=dict(epoch=0,config=dict(architecture=model.architecture,image_size=32,sequence_length=5,frame_stride=4),model_state_dict=model.network.state_dict())
        other=build_unet3d(saved).eval();clip=torch.rand(1,5,1,32,32)
        with torch.inference_mode():self.assertTrue(torch.equal(model(clip),other(clip)))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pt';torch.save(saved,path);adapter=Segmenter(path)
            self.assertTrue(adapter.temporal);self.assertEqual(adapter.model_name,'3D U-Net')
            image=np.random.default_rng(5).random((24,40),dtype=np.float32)
            repeated=adapter.predict(image,return_controls=True)
            explicit=adapter.predict_sequence([image]*5,return_controls=True)
            np.testing.assert_array_equal(repeated['mask'],explicit['mask'])
            self.assertEqual(repeated['input_mode'],'repeated_frame');self.assertEqual(repeated['mask'].shape,image.shape)

    def test_read_only_cli_never_constructs_optimizer_or_saves_training_weights(self):
        import train_unet3d
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);test_temporal.TemporalRegression().make_dataset(root)
            _,saved=self.source();saved['config']['image_size']=16;path=root/'source.pt';torch.save(saved,path)
            args=['train_unet3d.py','--data',str(root),'--checkpoint',str(path),'--sequence-length','3','--frame-stride','2','--threads','2']
            before=path.read_bytes()
            with patch('torch.optim.Adam',side_effect=AssertionError('Must not train')),patch('sys.stdout',io.StringIO()):
                with patch('sys.argv',args+['--check-data','--check-samples','1']):train_unet3d.main()
                with patch('sys.argv',args+['--eval-only','--export-dir',str(root/'export'),'--export-count','1']):train_unet3d.main()
            self.assertEqual(path.read_bytes(),before);self.assertEqual(len(list((root/'export').glob('*_mask.png'))),1)

    def test_checkpoint_resume_lifecycle_with_optimizer_updates_disabled(self):
        import train_unet3d
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();test_temporal.TemporalRegression().make_dataset(data)
            _,saved=self.source();saved['config']['image_size']=16;path=root/'source.pt';torch.save(saved,path)
            common=['train_unet3d.py','--data',str(data),'--threads','2']
            with patch.object(train_unet3d,'ROOT',root),patch.object(torch.optim.Adam,'step',return_value=None),patch('sys.stdout',io.StringIO()):
                with patch('sys.argv',common+['--checkpoint',str(path),'--epochs','1','--sequence-length','3','--frame-stride','2']):train_unet3d.main()
                last=next((root/'outputs/training/unet3d').glob('*/last.pt'));first=torch.load(last,weights_only=True)
                self.assertEqual(first['epoch'],1);self.assertEqual(first['config']['architecture'],Temporal3DUNet.architecture)
                initial=build_unet3d(saved).network.state_dict()
                for key,value in first['model_state_dict'].items():self.assertTrue(torch.equal(value,initial[key]))
                with patch('sys.argv',common+['--resume',str(last),'--epochs','2']):train_unet3d.main()
                runs=list((root/'outputs/training/unet3d').glob('*/last.pt'));self.assertEqual(len(runs),2)
                resumed=[torch.load(p,weights_only=True) for p in runs if p!=last][0]
                self.assertEqual(resumed['epoch'],2)
                for key,value in resumed['model_state_dict'].items():self.assertTrue(torch.equal(value,initial[key]))
                best_path=last.with_name('best.pt');bad=torch.load(best_path,weights_only=True);bad['config']['frame_stride']=1;torch.save(bad,best_path)
                with patch('sys.argv',common+['--resume',str(last),'--epochs','2']),patch('sys.stderr',io.StringIO()) as err:
                    with self.assertRaises(SystemExit):train_unet3d.main()
                self.assertIn('Historical best configuration mismatch',err.getvalue())

    def test_resume_rejects_wrong_architecture_before_training(self):
        import train_unet3d
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,saved=self.source();path=root/'source.pt';torch.save(saved,path)
            with patch('sys.argv',['train_unet3d.py','--data',str(root),'--resume',str(path)]),patch('sys.stderr',io.StringIO()) as err:
                with self.assertRaises(SystemExit):train_unet3d.main()
            self.assertIn('Resume requires a 3D U-Net',err.getvalue())


if __name__=='__main__':unittest.main()
