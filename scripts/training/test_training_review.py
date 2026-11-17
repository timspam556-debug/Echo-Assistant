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
            ds=ReviewedDataset.__new__(ReviewedDataset);ds.root=root;ds.size=8
            ds.rows=[{'sample_path':'sample.npz','domain':'a'}]
            m=evaluate_native(Dummy(),ds,'cpu',ForegroundSegmentationLoss())
            self.assertEqual(m['fp_pixel_rate'],0)
            self.assertEqual(m['mean_dice'],1)
            segmenter=Segmenter.__new__(Segmenter);segmenter.size=8;segmenter.threshold=.5;segmenter.model=Dummy()
            self.assertFalse(segmenter.predict(np.zeros((4,8),np.uint8)).any())

if __name__=='__main__':unittest.main()
