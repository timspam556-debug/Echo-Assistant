import unittest
from unittest.mock import patch
import torch
import numpy as np
from diagnose_temporal_context import ContextRunner, TemporalUNet, make_variants, donor_indices, frame_dice, patient_bootstrap, MODES

class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_current_fixed_and_donor_current_excluded(self):
        clip=torch.arange(5.).reshape(5,1,1,1).expand(5,1,32,32)
        donor=clip+100
        variants,order=make_variants(clip,donor,42)
        self.assertNotEqual(order,list(range(4)))
        for value in variants.values(): self.assertTrue(torch.equal(value[-1],clip[-1]))
        self.assertTrue(torch.equal(variants['foreign'][:-1],donor[:-1]))
        self.assertTrue(torch.equal(variants['repeat'],clip[-1:].expand_as(clip)))

    def test_cached_forward_matches_direct_including_rotation(self):
        for rotate in [False,True]:
            model=TemporalUNet(2,3).eval()
            torch.nn.init.normal_(model.projection.weight,std=.1)
            class FixedOrientation(torch.nn.Module):
                def forward(self,x): return x.new_tensor([[0.,1.] if rotate else [1.,0.]]).expand(len(x),-1)
            model.orienter=FixedOrientation()
            variants,_=make_variants(torch.rand(5,1,32,32),torch.rand(5,1,32,32),42)
            before={key:value.clone() for key,value in model.state_dict().items()}
            with patch('torch.optim.Adam',side_effect=AssertionError('No optimizer allowed')),torch.inference_mode():
                runner=ContextRunner(model,cache_size=2)
                actual=runner.predict(variants)
                for name,value in variants.items(): torch.testing.assert_close(actual[name],model(value[None]),atol=1e-5,rtol=1e-5)
                self.assertLessEqual(len(runner.cache),2)
            for key,value in model.state_dict().items(): self.assertTrue(torch.equal(value,before[key]))

    def test_zero_projection_ignores_history(self):
        model=TemporalUNet(2,3).eval()
        variants,_=make_variants(torch.rand(5,1,32,32),torch.rand(5,1,32,32),1)
        with torch.inference_mode():
            result=ContextRunner(model).predict(variants)
            for value in result.values(): torch.testing.assert_close(value,result['actual'],atol=0,rtol=0)

    def test_donors_never_same_patient(self):
        rows=[dict(patient_id=str(i//2),sequence_key=str(i)) for i in range(6)]
        choices=donor_indices(rows,42)
        self.assertEqual(choices,donor_indices(rows,42))
        for i,j in enumerate(choices): self.assertNotEqual(rows[i]['patient_id'],rows[j]['patient_id'])
        with self.assertRaises(ValueError): donor_indices(rows[:2],42)

    def test_metrics_and_paired_bootstrap(self):
        truth=np.array([[0,1],[2,2]])
        preds={mode:truth.copy() for mode in MODES}
        self.assertEqual(frame_dice(truth,preds),{mode:1. for mode in MODES})
        preds['foreign'][0,1]=2
        self.assertLess(frame_dice(truth,preds)['foreign'],1.)
        groups={p:{mode:np.array([[2,3,4,5],[4,6,8,10]],float) for mode in MODES} for p in ['a','b']}
        self.assertEqual(patient_bootstrap(groups,42,100),{mode:[0.,0.] for mode in MODES[1:]})

if __name__=='__main__': unittest.main()
