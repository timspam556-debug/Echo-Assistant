import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import tempfile,unittest
from pathlib import Path
import cv2,numpy as np
from PySide6.QtWidgets import QApplication
from video_candidates import CandidatePool,CandidateDialog
from video_editor import VideoEditor
from main import Canvas

class CandidateTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
 def test_selection_and_nonrepetition(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td)
   for name in ['sample_A4c.avi','sample_PSSAx.avi']:
    w=cv2.VideoWriter(str(root/name),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
    for i in range(40):w.write(np.full((48,64,3),i*5,np.uint8))
    w.release()
   pool=CandidatePool();excluded={(str((root/'sample_A4c.avi').resolve()),2)}
   a,_=pool.batch(root,True,excluded);b,_=pool.batch(root,True,excluded)
   keys=lambda x:{(str(p),i) for p,i,_,_ in x}
   self.assertTrue(a and b);self.assertFalse(keys(a)&keys(b));self.assertFalse((keys(a)|keys(b))&excluded)
   self.assertTrue(all('A4c' in p.name for p,_,_,_ in a+b))
   d=CandidateDialog(None,root,pool,excluded);d.refresh();self.assertGreater(d.list.count(),0);d.list.setCurrentRow(0);d.choose();path,index=d.selection
   editor=VideoEditor(Canvas);editor.create_project(path,root/'project');editor.use_candidate(path,index)
   self.assertEqual(editor.selected,index);self.assertEqual(editor.state['records'][str(index)]['status'],'unreviewed')
   self.assertFalse(editor.canvas.mask.any());editor.close();d.close()

if __name__=='__main__':unittest.main()
