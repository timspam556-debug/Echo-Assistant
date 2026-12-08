import sys,tempfile,unittest
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from echo_ai.gui.video_export import export_video

class VideoExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.source=self.root/'source.avi'
        writer=cv2.VideoWriter(str(self.source),cv2.VideoWriter_fourcc(*'MJPG'),20,(40,32))
        if not writer.isOpened():self.skipTest('MJPG unavailable')
        for _ in range(4):writer.write(np.full((32,40,3),60,np.uint8))
        writer.release()
        self.mask=np.zeros((32,40),np.uint8);self.mask[4:20,4:20]=1
        self.states={1:dict(mask=self.mask,edited=True)}
    def test_range_overlay_and_preservation(self):
        source=self.source.read_bytes();original=self.mask.copy()
        path=self.root/'out.avi'
        self.assertTrue(export_video(path,self.source,self.states,1,3,alpha=1))
        cap=cv2.VideoCapture(str(path))
        try:
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),3)
            ok,frame=cap.read();self.assertTrue(ok)
            self.assertGreater(int(frame[10,10,1]),150)
            ok,frame=cap.read();self.assertTrue(ok)
            self.assertLess(int(frame[10,10,1]),100)
        finally:cap.release()
        self.assertEqual(source,self.source.read_bytes())
        np.testing.assert_array_equal(original,self.mask)
    def test_mp4_and_source_signature(self):
        path=self.root/'out.mp4'
        self.assertTrue(export_video(path,self.source,self.states,0,3))
        self.assertGreater(path.stat().st_size,100)
        with self.assertRaises(ValueError):
            export_video(path,self.source,self.states,0,3,expected_signature=[0,0])

    def test_cancel_failure_and_source_overwrite_rejected(self):
        path=self.root/'out.avi';path.write_bytes(b'existing')
        flag=[False]
        self.assertFalse(export_video(path,self.source,self.states,0,3,cancelled=lambda:flag[0],
                                      progress=lambda done,total:flag.__setitem__(0,True)))
        self.assertEqual(path.read_bytes(),b'existing')
        with self.assertRaises(ValueError):export_video(self.source,self.source,self.states,0,3)
        with self.assertRaises(ValueError):export_video(path,self.source,{0:dict(mask=np.zeros((2,2)),edited=True)},0,3)
        self.assertEqual(path.read_bytes(),b'existing')
        self.assertEqual(set(self.root.glob('*.avi')),{self.source,path})
if __name__=='__main__':unittest.main()
