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

if __name__=='__main__':unittest.main()
