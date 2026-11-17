import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest,tempfile,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication
from main import Canvas
from video_editor import VideoEditor

class Regression(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
 def test_failed_commit_preserves_accepted_mask(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);(p/'masks').mkdir()
   old=np.ones((4,4),np.uint8);Image.fromarray(old).save(p/'masks/000000.png')
   state={'records':{'0':{'status':'accepted'}}}
   (p/'project.json').write_text(json.dumps(state))
   w=VideoEditor(Canvas);w.project=p;w.selected=0;w.state=state
   w.state['records']['0']['status']='unreviewed';w.canvas.mask=np.full((4,4),2,np.uint8);w.dirty=True
   with patch('video_editor.atomic_json',side_effect=OSError('failure')):
    with self.assertRaises(OSError):w.save_current()
   self.assertEqual(json.loads((p/'project.json').read_text())['records']['0']['status'],'accepted')
   np.testing.assert_array_equal(np.asarray(Image.open(p/'masks/000000.png')),old)
   self.assertTrue(w.dirty)
   w.save_current()
   record=json.loads((p/'project.json').read_text())['records']['0']
   self.assertEqual(record['status'],'unreviewed')
   self.assertTrue((p/record['mask_file']).is_file())
 def test_undo_without_frame(self):
  c=Canvas();c.history=[np.zeros((2,2),np.uint8)];c.redo_stack=[c.history[0]]
  c.undo();c.redo();self.assertIsNone(c.mask)
 def test_resize_scores_before_argmax(self):
  sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
  import torch
  from echo_ai.gui.inference import Segmenter
  class Dummy(torch.nn.Module):
   def forward(self,x):
    z=torch.full((1,5,2,2),-10.);z[:,0]=0;z[:,1,:,0]=1;z[:,1,:,1]=-3;return z
  s=Segmenter.__new__(Segmenter);s.model=Dummy();s.size=2;s.threshold=.5
  mask=s.predict(np.zeros((8,8),np.uint8))
  self.assertEqual(mask.shape,(8,8));self.assertTrue((mask[:,2]==1).all());self.assertTrue((mask[:,3]==0).all())
if __name__=='__main__':unittest.main()
