import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import tempfile,unittest,zipfile,io,json,hashlib
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from PySide6.QtWidgets import QApplication,QMessageBox,QPushButton,QFileDialog
from main import Canvas
from video_editor import VideoEditor

class VideoTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
 def setUp(self):
  self.dialog_patch=patch.object(QMessageBox,'critical',side_effect=lambda *args: (_ for _ in ()).throw(AssertionError(str(args[1:]))))
  self.dialog_patch.start();self.addCleanup(self.dialog_patch.stop)
 def test_video_annotation_roundtrip(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);source=root/'clip.avi'
   writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
   self.assertTrue(writer.isOpened())
   for i in range(20):
    im=np.zeros((48,64,3),np.uint8);im[10:30,10+i:30+i]=150;writer.write(im)
   writer.release();original=hashlib.sha256(source.read_bytes()).hexdigest()
   w=VideoEditor(Canvas)
   with patch.object(QFileDialog,'getOpenFileName',return_value=('', '')) as dialog:
    next(b for b in w.findChildren(QPushButton) if b.text()=='Открыть видео / новый проект').click();dialog.assert_called_once()
   w.create_project(source,root/'project');w.seek(5)
   next(b for b in w.findChildren(QPushButton) if b.text()=='Размечать показанный кадр →').click()
   w.canvas.history.append(w.canvas.mask.copy());w.canvas.cls=3;w.canvas.draw_line((20,20),(25,20));w.changed();w.set_status('accepted')
   mask=w.canvas.mask.copy();w.seek(10);w.tick()
   self.assertEqual(w.selected,5);np.testing.assert_array_equal(mask,w.canvas.mask)
   w.canvas.undo();self.assertEqual(w.state['records']['5']['status'],'unreviewed')
   w.canvas.redo();w.set_status('accepted')
   w.seek(8);w.select_frame()
   with patch.object(QMessageBox,'warning') as warning:
    w.set_status('accepted');warning.assert_called_once()
   self.assertEqual(w.state['records']['8']['status'],'unreviewed')
   w.set_status('uncertain')
   w.seek(12);w.select_frame();w.background.setChecked(True);w.set_status('accepted')
   w.seek(13);w.select_frame();w.set_status('rejected')
   self.assertEqual(w.export_to(root/'export.zip'),2)
   with zipfile.ZipFile(root/'export.zip') as z:
    meta=json.loads(z.read('source_metadata.json'));self.assertEqual(meta['video_sha256'],original)
    files=[n for n in z.namelist() if n.endswith('.npz')];self.assertEqual(len(files),2)
    for name in files:
     with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as a:
      self.assertEqual(a['image'].shape,(48,64))
      self.assertTrue(np.isin(a['mask'],range(5)).all())
      if '000005' in name:np.testing.assert_array_equal(a['mask'],mask)
      if '000012' in name:self.assertFalse(a['mask'].any())
   w.close();w2=VideoEditor(Canvas);w2.load_project(root/'project/project.json');w2.seek(5);w2.select_frame()
   np.testing.assert_array_equal(w2.canvas.mask,mask);self.assertEqual(w2.state['records']['8']['status'],'uncertain');w2.close()
   self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),original)

if __name__=='__main__':unittest.main()
