import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys,tempfile,time,unittest
from unittest.mock import patch
import numpy as np,torch,nibabel as nib
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/echo_dataset_editor')]
from PySide6.QtWidgets import QApplication,QMessageBox
from PySide6.QtTest import QTest
from echo_ai.temporal import TemporalUNet
from echo_ai.gui.inference import Segmenter
from echo_ai.gui.media import Media
from echo_ai.gui.archive_media import load_regular
from echo_ai.gui.sequence_jobs import SequencePredictionJob
from echo_ai.gui.window import Window
from annotation_prediction import PredictionWorker


class StillRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([]);torch.set_num_threads(2)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.env=patch.dict(os.environ,{'ECHO_AI_GUI_SETTINGS':str(self.root/'prefs.ini')});self.env.start()
        torch.manual_seed(8);model=TemporalUNet(base_channels=2,hidden_channels=3).eval()
        with torch.no_grad():model.projection.weight.fill_(.02)
        self.path=self.root/'temporal.pt'
        torch.save(dict(epoch=4,config=dict(architecture=model.architecture,image_size=32,hidden_channels=3,sequence_length=5,frame_stride=4),
                        model_state_dict=model.frame_model.state_dict(),convlstm_state_dict=model.cell.state_dict(),projection_state_dict=model.projection.state_dict()),self.path)
        self.image=np.arange(24*40,dtype=np.float32).reshape(24,40)%255

    def tearDown(self):self.env.stop();self.temp.cleanup()

    def idle(self,window):
        deadline=time.monotonic()+15
        while window.busy and time.monotonic()<deadline:self.app.processEvents();QTest.qWait(10)
        self.assertFalse(window.busy);self.app.processEvents()

    def test_still_uses_full_temporal_module_and_matches_explicit_repeat(self):
        model=Segmenter(self.path);original=self.image.copy();inputs=[]
        handle=model.model.register_forward_pre_hook(lambda module,args:inputs.append(args[0].clone()))
        try:
            with patch.object(model,'prepare_frame',wraps=model.prepare_frame) as prepare:result=model.predict(self.image,return_controls=True)
            self.assertEqual(prepare.call_count,1);self.assertEqual(tuple(inputs[0].shape),(1,5,1,32,32))
            for frame in inputs[0][0]:self.assertTrue(torch.equal(frame,inputs[0][0,0]))
            explicit=model.predict_sequence([self.image]*5,return_controls=True)
            for mode in ['temporal','single','repeated']:np.testing.assert_array_equal(result['controls'][mode],explicit['controls'][mode])
            np.testing.assert_array_equal(result['mask'],explicit['controls']['repeated'])
            np.testing.assert_array_equal(self.image,original)
            self.assertEqual(result['repeated_frame_count'],5);self.assertFalse(result['history_available'])
            again=model.predict(self.image);np.testing.assert_array_equal(again,result['mask'])
        finally:handle.remove()

    def test_png_npz_2d_and_single_frame_nifti_work_without_fake_history(self):
        paths=[self.root/'image.png',self.root/'image.npz',self.root/'slice.nii.gz',self.root/'one_frame.nii.gz']
        Image.fromarray(self.image.astype('uint8')).save(paths[0]);np.savez(paths[1],image=self.image)
        nib.save(nib.Nifti1Image(self.image.T,np.eye(4)),paths[2]);nib.save(nib.Nifti1Image(self.image.T[:,:,None],np.eye(4)),paths[3])
        model=Segmenter(self.path)
        for path in paths:
            media=load_regular(path);results=[];errors=[]
            try:
                worker=SequencePredictionJob(self.path,model,media,0);worker.predicted.connect(lambda result,adapter,index:results.append(result));worker.failed.connect(errors.append);worker.run()
                self.assertFalse(errors,errors);self.assertEqual(results[0]['input_mode'],'repeated_frame')
                self.assertEqual(results[0]['context_indices'],[0]*5)
                np.testing.assert_array_equal(results[0]['mask'],model.predict_sequence([media.frame(0)]*5))
                self.assertEqual(results[0]['mask'].shape,self.image.shape)
            finally:media.close()

    def test_workbench_and_annotation_worker_accept_a_still_and_record_mode(self):
        path=self.root/'image.npz';np.savez(path,image=self.image)
        window=Window(self.root);errors=[]
        try:
            with patch.object(QMessageBox,'warning',side_effect=lambda *args:errors.append(str(args[2]))):
                window.open_file(str(path));window.models.addItem('test',str(self.path));window.models.setCurrentIndex(window.models.count()-1)
                window.predict();self.idle(window)
            self.assertFalse(errors,errors)
            self.assertEqual(window.canvas.state['model']['input_mode'],'repeated_frame')
            self.assertIn('повтор снимка',window.metrics.toPlainText())
            np.testing.assert_array_equal(window.canvas.state['mask'],Segmenter(self.path).predict(self.image))
            results=[];worker=PredictionWorker(self.path,self.image);worker.predicted.connect(results.append);worker.failed.connect(errors.append);worker.run()
            self.assertFalse(errors,errors);np.testing.assert_array_equal(results[0],window.canvas.state['mask'])
        finally:window.dirty=False;window.close();self.app.processEvents()

    def test_video_decode_error_is_not_silently_replaced_with_a_still(self):
        class Broken:
            is_sequence=True;count=10
            def context(self,*args):raise ValueError('broken video context')
            def frame(self,*args):raise AssertionError('Must not repeat a frame after decoding failed')
        errors=[];results=[];model=Segmenter(self.path);worker=SequencePredictionJob(self.path,model,Broken(),5)
        worker.failed.connect(errors.append);worker.predicted.connect(lambda *args:results.append(args));worker.run()
        self.assertEqual(errors,['broken video context']);self.assertFalse(results)


if __name__=='__main__':unittest.main()
