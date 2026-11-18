import unittest
import torch
from torch.utils.data import DataLoader, TensorDataset
from train_cardiacudc import run_epoch, ForegroundSegmentationLoss

class ReviewRegression(unittest.TestCase):
    def test_split_restores_missing_target(self):
        y=torch.zeros(1,24,24,dtype=torch.long);y[:,4:20,4:20]=1
        pred=y.clone();pred[:,:,11:13]=0
        x=torch.full((1,5,24,24),-3.);x.scatter_(1,pred[:,None],3.);x.requires_grad_()
        base=ForegroundSegmentationLoss(.1)(x,y)
        loss=ForegroundSegmentationLoss(.1,0,1)(x,y)
        self.assertGreater(float(loss.detach()),float(base.detach()))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertLess(float(x.grad[0,1,10,11]),0)

    def test_background_metrics_distinguish_false_positives(self):
        class Constant(torch.nn.Module):
            def __init__(self,label):super().__init__();self.label=label
            def forward(self,x):
                z=torch.zeros(len(x),5,8,8);z[:,self.label]=10;return z
        loader=DataLoader(TensorDataset(torch.zeros(2,1,8,8),torch.zeros(2,8,8,dtype=torch.long)))
        good=run_epoch(Constant(0),loader,'cpu',detailed=True)
        bad=run_epoch(Constant(1),loader,'cpu',detailed=True)
        self.assertEqual(good['mean_dice'],1)
        self.assertEqual(good['fp_pixel_rate'],0)
        self.assertEqual(bad['fp_pixel_rate'],1)
        self.assertEqual(bad['fp_frame_rate'],1)

class NativeEvaluationRegression(unittest.TestCase):
    def test_background_cannot_buy_segmentation_collapse(self):
        from evaluation import eligible, selection_score
        def metrics(dice,fp):
            return {'validation':{'mean_dice':dice,'source_dice':{'a':dice}},
                    'background_validation':{'fp_pixel_rate':fp}}
        before=metrics(.86,1/(3*256*256));after=metrics(.70,0)
        self.assertFalse(eligible(after,before))
        self.assertLess(selection_score(after),selection_score(before))
        # One source must not collapse behind a better mean.
        after=metrics(.9,0);after['validation']['source_dice']={'a':.5}
        self.assertFalse(eligible(after,before))

    def test_native_evaluation_matches_gui_and_ignores_padding(self):
        import tempfile, numpy as np
        from pathlib import Path
        from train_cardiacudc import ReviewedDataset
        from evaluation import evaluate_native
        from echo_ai.gui.inference import Segmenter
        class Dummy(torch.nn.Module):
            def forward(self,x):
                z=torch.full((len(x),5,8,8),-10.)
                z[:,0]=2;z[:,1,:2]=20;z[:,1,6:]=20
                return z
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);np.savez(root/'sample.npz',image=np.zeros((4,8),np.uint8),mask=np.zeros((4,8),np.uint8))
            ds=ReviewedDataset.__new__(ReviewedDataset);ds.root=root;ds.size=8;ds.rotate180_prob=0.0
            ds.rows=[{'sample_path':'sample.npz','domain':'a'}]
            m=evaluate_native(Dummy(),ds,'cpu',ForegroundSegmentationLoss())
            self.assertEqual(m['fp_pixel_rate'],0)
            self.assertEqual(m['mean_dice'],1)
            segmenter=Segmenter.__new__(Segmenter);segmenter.size=8;segmenter.threshold=.5;segmenter.model=Dummy()
            self.assertFalse(segmenter.predict(np.zeros((4,8),np.uint8)).any())

class RotationRegression(unittest.TestCase):
    def test_joint_rotation_and_fixed_validation(self):
        import tempfile,csv,hashlib,numpy as np
        from pathlib import Path
        from train_cardiacudc import ReviewedDataset
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);image=np.arange(64,dtype=np.float32).reshape(8,8)
            mask=np.zeros((8,8),np.uint8);mask[1:3,2:4]=3
            path=root/'sample.npz';np.savez(path,image=image,mask=mask)
            for split in ['training','validation']:
                row=dict(sample_path='sample.npz',quality_decision='good',split=split,patient_id='test',file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                with (root/(split+'.csv')).open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
            original=ReviewedDataset(root,'training',8,0)[0]
            rotated=ReviewedDataset(root,'training',8,1)[0]
            self.assertTrue(torch.equal(rotated[0],torch.rot90(original[0],2,(-2,-1))))
            self.assertTrue(torch.equal(rotated[1],torch.rot90(original[1],2,(-2,-1))))
            val=ReviewedDataset(root,'validation',8)
            self.assertTrue(torch.equal(val[0][1],original[1]))
            with self.assertRaises(ValueError):ReviewedDataset(root,'validation',8,.5)
            self.assertEqual(set(rotated[1].unique().tolist()),{0,3})

    def test_background_cap(self):
        from evaluation import eligible
        reference={'validation':{'source_dice':{'a':.5}},'background_validation':{'fp_pixel_rate':.0289}}
        candidate={'validation':{'source_dice':{'a':.6}},'background_validation':{'fp_pixel_rate':.0301}}
        self.assertFalse(eligible(candidate,reference,.03))
        candidate['background_validation']['fp_pixel_rate']=.0299
        self.assertTrue(eligible(candidate,reference,.03))


class ClassConfusionRegression(unittest.TestCase):
    def test_default_matches_legacy_ce(self):
        from echo_ai.losses import foreground_classification_loss
        from torch.nn import functional as F
        x=torch.randn(2,5,8,8);y=torch.randint(0,5,(2,8,8))
        weights=torch.tensor([.1,1.,1.,1.,1.])
        self.assertTrue(torch.equal(foreground_classification_loss(x,y,weights,1),F.cross_entropy(x,y,weight=weights)))

    def test_chamber_confusion_component_is_doubled(self):
        from echo_ai.losses import foreground_classification_loss
        x=torch.tensor([-50.,0.,6.,-50.,-50.]).reshape(1,5,1,1)
        y=torch.ones(1,1,1,dtype=torch.long);weights=torch.tensor([.1,1.,1.,1.,1.])
        normal=foreground_classification_loss(x,y,weights,1)
        stronger=foreground_classification_loss(x,y,weights,2)
        self.assertAlmostEqual(float(stronger),2*float(normal),places=5)
        self.assertEqual(float(foreground_classification_loss(x,torch.zeros_like(y),weights,2)),float(foreground_classification_loss(x,torch.zeros_like(y),weights,1)))

    def test_background_gradient_unchanged_and_true_class_gradient_stronger(self):
        from echo_ai.losses import foreground_classification_loss
        y=torch.ones(1,1,1,dtype=torch.long);weights=torch.tensor([.1,1.,1.,1.,1.])
        gradients=[]
        for multiplier in (1,2):
            x=torch.tensor([3.,0.,5.,1.,1.]).reshape(1,5,1,1).requires_grad_()
            loss=foreground_classification_loss(x,y,weights,multiplier);loss.backward()
            self.assertTrue(torch.isfinite(x.grad).all());gradients.append(x.grad.flatten())
        self.assertAlmostEqual(float(gradients[0][0]),float(gradients[1][0]),places=6)
        self.assertLess(float(gradients[1][1]),float(gradients[0][1]))
        self.assertGreater(float(gradients[1][2]),float(gradients[0][2]))

    def test_invalid_multiplier(self):
        for value in (0,.5,float('nan'),float('inf')):
            with self.assertRaises(ValueError):ForegroundSegmentationLoss(class_confusion_multiplier=value)

if __name__=='__main__':unittest.main()
