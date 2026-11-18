import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
import sys
import csv
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data'))
from train_orientation_experiment import ROOT, load_data, evaluate, score
from echo_ai.orientation import OrientationNet, canonical_logits, chamber_centres_loss
from prepare_orientation_experiment import prepare


class OrientationRegression(unittest.TestCase):
    def test_image_only_normalization_and_inverse(self):
        class Orienter(torch.nn.Module):
            def forward(self,x):
                difference=x[:,:,:x.shape[-2]//2].mean((1,2,3))-x[:,:,x.shape[-2]//2:].mean((1,2,3))
                return torch.stack((difference,-difference),1)
        class Segmenter(torch.nn.Module):
            def forward(self,x):return torch.cat((x,-x,x*2),1)
        x=torch.zeros(1,1,17,23);x[:,:,:7]=1
        original,decision=canonical_logits(Segmenter(),x,Orienter())
        rotated,other=canonical_logits(Segmenter(),x.flip((-2,-1)),Orienter())
        self.assertEqual(int(decision[0]),0)
        self.assertEqual(int(other[0]),1)
        self.assertTrue(torch.equal(original,rotated.flip((-2,-1))))

    def test_default_orientation_changes_nothing(self):
        model=OrientationNet()
        x=torch.rand(3,1,32,32)
        self.assertTrue((model(x).argmax(1)==0).all())

    def test_orientation_backward_does_not_update_frozen_segmenter(self):
        model=OrientationNet()
        frozen=torch.nn.Conv2d(1,5,1).requires_grad_(False)
        original={k:v.clone() for k,v in frozen.state_dict().items()}
        x=torch.rand(2,1,32,32)
        loss=F.cross_entropy(model(torch.cat((x,x.flip((-2,-1))))),torch.tensor([0,0,1,1]))
        loss.backward()
        self.assertTrue(torch.isfinite(model.classifier.weight.grad).all())
        self.assertGreater(float(model.classifier.weight.grad.abs().sum()),0)
        for k,v in frozen.state_dict().items():self.assertTrue(torch.equal(v,original[k]))
        self.assertTrue(all(p.grad is None for p in frozen.parameters()))

    def test_centres_penalize_class_swap_and_handle_absence(self):
        y=torch.zeros(1,16,16,dtype=torch.long)
        y[:,2:7,2:7]=1;y[:,9:14,9:14]=2
        x=torch.full((1,5,16,16),-8.)
        x.scatter_(1,y[:,None],8.)
        correct=chamber_centres_loss(x,y)
        wrong=chamber_centres_loss(x[:,[0,2,1,3,4]],y)
        self.assertGreater(float(wrong),float(correct)+.01)
        z=x.clone().requires_grad_()
        loss=chamber_centres_loss(z,torch.zeros_like(y));loss.backward()
        self.assertEqual(float(loss.detach()),0)
        self.assertTrue(torch.isfinite(z.grad).all())

    def make_archive(self,root,leak=False):
        path=root/'accepted.zip';metadata={};table=io.StringIO()
        writer=csv.DictWriter(table,fieldnames=['sample_path','status']);writer.writeheader()
        with zipfile.ZipFile(path,'w') as z:
            for i,split in enumerate(['training','validation']):
                key=f'samples/{i}.npz'
                image=np.arange(256,dtype=np.uint8).reshape(16,16).copy();image[0,0]=i
                mask=np.ones((16,16),np.uint8)
                buf=io.BytesIO();np.savez(buf,image=image,mask=mask)
                z.writestr('samples/'+key,buf.getvalue())
                writer.writerow(dict(sample_path='samples/'+key,status='accepted'))
                metadata[key]=dict(domain='CardiacUDC',source_image=f'patient{i}-4_image.nii.gz',
                                   split=split,patient_id='patient0' if leak else 'patient'+str(i))
            z.writestr('manifest.csv',table.getvalue())
            z.writestr('source_metadata.json',json.dumps(metadata))
        return path

    def test_preparation_keeps_masks_and_rejects_group_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=self.make_archive(root)
            report=prepare(archive,root/'data')
            self.assertEqual(report['counts'],{'training':1,'validation':1})
            datasets=load_data(root/'data',16)
            self.assertTrue((datasets['validation'][0][1]==1).all())
            self.assertEqual(datasets['validation'].rotate180_prob,0)
            archive=self.make_archive(root,leak=True)
            with self.assertRaisesRegex(ValueError,'Patient leakage'):prepare(archive,root/'bad')
            self.assertFalse((root/'bad').exists())

    def test_gui_uses_saved_orientation_head(self):
        from echo_ai.models import UNet
        from echo_ai.gui.inference import Segmenter
        from evaluation import native_labels
        with tempfile.TemporaryDirectory() as tmp:
            model=UNet(out_channels=5,base_channels=2).eval()
            orientation=OrientationNet().eval()
            with torch.no_grad():orientation.classifier.bias.copy_(torch.tensor([-10.,10.]))
            p=Path(tmp)/'weights.pt'
            torch.save(dict(model_state_dict=model.state_dict(),orientation_state_dict=orientation.state_dict(),
                            config=dict(image_size=32,base_channels=2,orientation_normalization='image180_v1')),p)
            adapter=Segmenter(p)
            image=np.arange(23*31,dtype=np.float32).reshape(23,31)
            a=(image-image.min())/(image.max()-image.min())
            nh,nw=24,32
            x=F.interpolate(torch.from_numpy(a)[None,None],size=(nh,nw),mode='bilinear',align_corners=False)
            x=F.pad(x,(0,0,4,4))
            with torch.inference_mode():
                logits,decision=canonical_logits(model,x,orientation)
                expected=native_labels(logits,(23,31),(nh,nw),(4,0))[0].numpy()
            self.assertEqual(int(decision[0]),1)
            np.testing.assert_array_equal(adapter.predict(image),expected)

    def test_background_is_soft_cost(self):
        low=dict(mean_dice=.45,background_fp_pixel_rate=.0289)
        better=dict(mean_dice=.50,background_fp_pixel_rate=.0311)
        self.assertGreater(score(better),score(low))



class MixedOrientationRegression(unittest.TestCase):
    def test_training_labels_include_real_reverse_orientation(self):
        from train_orientation_experiment import orientation_training_loss
        class Detect(torch.nn.Module):
            def forward(self,x):
                d=(x[:,:,:4].mean((1,2,3))-x[:,:,4:].mean((1,2,3)))*10
                return torch.stack((d,-d),1)
        x=torch.zeros(2,1,8,8);x[0,:,:4]=1;x[1,:,4:]=1
        reference=torch.tensor([0,1]);weights=torch.tensor([1.,.35])
        good=orientation_training_loss(Detect(),x,reference,weights)
        bad=orientation_training_loss(Detect(),x,1-reference,weights)
        self.assertLess(float(good),.001)
        self.assertGreater(float(bad),1)

    def test_mixed_preparation_preserves_raw_inputs_and_weak_status(self):
        from prepare_orientation_mixed import prepare as prepare_mixed
        from train_orientation_experiment import OrientationTrainingData
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);review=root/'review';review.mkdir();bg=root/'bg';bg.mkdir()
            masks=np.zeros((8,8),np.uint8)
            masks[1:3,1:3]=2;masks[1:3,5:7]=3;masks[5:7,1:3]=1;masks[5:7,5:7]=4
            rows=[];raw_images={}
            for i in range(4):
                image=np.arange(64,dtype=np.uint8).reshape(8,8).copy();image[0,0]=i
                mask=masks.copy()
                if i==2:image=image[::-1,::-1].copy();mask=mask[::-1,::-1].copy()
                path=review/f'{i}.npz';np.savez(path,image=image,mask=mask);raw_images[i]=(image,mask)
                rows.append(dict(sample_path=path.name,file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    split='validation' if i in (1,3) else 'training',review_status='accepted' if i<2 else 'unreviewed',
                    patient_id='patient1' if i in (1,3) else 'patient'+str(i),
                    domain='Video_Without_Mask' if i==2 else 'CardiacUDC',
                    source_image='Example - A4c.mp4' if i==2 else 'patient-4_image.nii.gz'))
            with (review/'all.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            (bg/'background_validation.csv').write_text('sample_path\n')
            output=root/'prepared';report=prepare_mixed(review,output,bg)
            self.assertEqual(report['counts'],{'training':2,'validation':1,'diagnostic':1})
            datasets=load_data(output,16)
            training=datasets['training'];wrapper=OrientationTrainingData(training)
            idx=next(i for i,r in enumerate(training.rows) if r['domain']=='Video_Without_Mask')
            row=training.rows[idx]
            self.assertEqual(row['reference_rotation'],'1')
            self.assertEqual(row['review_status'],'unreviewed')
            self.assertEqual(row['annotation_weight'],'0.85')
            self.assertEqual(wrapper[idx][2:],(1,.85))
            with np.load(output/row['sample_path']) as z:
                np.testing.assert_array_equal(z['image'],raw_images[2][0])
                np.testing.assert_array_equal(z['mask'],raw_images[2][1])

if __name__=='__main__':unittest.main()
