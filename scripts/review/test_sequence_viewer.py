import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import nibabel as nib
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/echo_dataset_editor')]
from PySide6.QtWidgets import QApplication,QMessageBox
from PySide6.QtTest import QTest
from echo_ai.gui.archive_media import ArchiveIndex,VolumeMedia
from echo_ai.gui.inference import Segmenter
from echo_ai.gui.sequence_viewer import SequenceViewer
from echo_ai.temporal import TemporalUNet


class ViewerRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([]);torch.set_num_threads(2)
        cls.preferences=tempfile.TemporaryDirectory();cls.old_settings=os.environ.get('ECHO_AI_GUI_SETTINGS')
        os.environ['ECHO_AI_GUI_SETTINGS']=str(Path(cls.preferences.name)/'settings.ini')

    @classmethod
    def tearDownClass(cls):
        if cls.old_settings is None:os.environ.pop('ECHO_AI_GUI_SETTINGS',None)
        else:os.environ['ECHO_AI_GUI_SETTINGS']=cls.old_settings
        cls.preferences.cleanup()

    def archive(self,root):
        path=root/'source.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for n in (1,2):
                image=(np.arange(32*24*7).reshape(32,24,7)+n).astype('uint8')
                mask=np.zeros(image.shape,np.uint8);mask[6:16,5:13,3]=1
                stem=f'cardiacUDC_dataset/Site_G_100/patient{n}-4'
                z.writestr(stem+'_image.nii.gz',__import__('gzip').compress(nib.Nifti1Image(image,np.eye(4)).to_bytes()))
                z.writestr(stem+'_label.nii.gz',__import__('gzip').compress(nib.Nifti1Image(mask,np.eye(4)).to_bytes()))
        return path

    def checkpoint(self,path,epoch=2,stride=1):
        torch.manual_seed(4)
        model=TemporalUNet(base_channels=2,hidden_channels=3).eval()
        with torch.no_grad():model.projection.weight.fill_(.02)
        saved=dict(epoch=epoch,model_state_dict=model.frame_model.state_dict(),
                   convlstm_state_dict=model.cell.state_dict(),projection_state_dict=model.projection.state_dict(),
                   config=dict(architecture=model.architecture,image_size=32,sequence_length=3,hidden_channels=3,frame_stride=stride))
        torch.save(saved,path)

    def wait_idle(self,window):
        import time
        end=time.monotonic()+15
        while window.busy and time.monotonic()<end:
            self.app.processEvents();QTest.qWait(10)
        self.assertFalse(window.busy,'Worker did not finish')
        self.app.processEvents()

    def test_archive_full_sequence_masks_and_start_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=self.archive(Path(tmp));index=ArchiveIndex(path)
            try:
                self.assertEqual(len(index.entries),2)
                media=index.load(index.entries[0])
                self.assertEqual(media.count,7);self.assertEqual(media.frame(0).shape,(24,32))
                self.assertIsNone(media.label_frame(0))
                mask=media.label_frame(3);self.assertTrue(mask.any());self.assertFalse(mask.flags.writeable)
                frames=media.context(1,3)
                np.testing.assert_array_equal(frames[0],media.frame(0))
                np.testing.assert_array_equal(frames[1],media.frame(0))
                np.testing.assert_array_equal(frames[2],media.frame(1))
                media.close()
            finally:index.close()

    def test_missing_split_archive_parts_report_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'cardiacUDC_dataset.z01';path.write_bytes(b'dummy')
            with self.assertRaises(FileNotFoundError):ArchiveIndex(path)

    def test_temporal_adapter_matches_raw_model_and_supports_single_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);checkpoint=root/'model.pt';self.checkpoint(checkpoint)
            index=ArchiveIndex(self.archive(root))
            try:
                media=index.load(index.entries[0]);adapter=Segmenter(checkpoint)
                frames=media.context(3,3)
                still=adapter.predict(frames[-1],return_probabilities=True)
                np.testing.assert_array_equal(still['mask'],adapter.predict_sequence([frames[-1]]*3))
                self.assertEqual(still['input_mode'],'repeated_frame')
                result=adapter.predict_sequence(frames,return_controls=True)
                inputs=[adapter.prepare_frame(frame)[0][0] for frame in frames]
                with torch.inference_mode():
                    logits=adapter.model(torch.stack(inputs)[None]);expected=adapter.restore(logits,adapter.prepare_frame(frames[-1])[1])['mask']
                np.testing.assert_array_equal(result['mask'],expected)
                self.assertEqual(set(result['controls']),{'temporal','single','repeated'})
                with self.assertRaises(ValueError):adapter.predict_sequence(frames[:2])
                media.close()
            finally:index.close()

    def test_async_viewer_load_seek_predict_and_switch_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=self.archive(root);checkpoint=root/'model.pt';self.checkpoint(checkpoint,stride=2)
            window=SequenceViewer(root);window.models.addItem('test',str(checkpoint));errors=[]
            with patch.object(QMessageBox,'warning',side_effect=lambda *args:errors.append(str(args[2]))):
                try:
                    window.show();window.open_source(archive);self.wait_idle(window)
                    self.assertEqual(window.series.count(),2)
                    window.seek(5);window.predict();self.wait_idle(window)
                    self.assertEqual(window.result['context_indices'],[1,3,5])
                    self.assertEqual(window.result['mask'].shape,(24,32))
                    self.assertFalse(window.panels[1].pixmap().isNull())
                    window.mode.setCurrentIndex(1);self.app.processEvents()
                    self.assertIn('Один кадр',window.captions[1].text())
                    old=window.segmenter
                    self.checkpoint(checkpoint,epoch=3,stride=2)
                    stat=checkpoint.stat();os.utime(checkpoint,ns=(stat.st_atime_ns,stat.st_mtime_ns+10000000))
                    window.predict();self.wait_idle(window)
                    self.assertIsNot(window.segmenter,old)
                    self.assertEqual(window.segmenter.info['epoch'],3)
                    window.change_sequence(1);self.wait_idle(window)
                    self.assertIn('patient2',window.media.entry);self.assertEqual(window.index,0)
                    self.assertIsNone(window.result)
                    window.play();QTest.qWait(100);window.pause()
                    self.assertGreater(window.index,0)
                    self.assertFalse(errors,errors)
                finally:
                    if window.busy:self.wait_idle(window)
                    window.close();self.app.processEvents()

    def test_video_context_uses_actual_previous_frames(self):
        import cv2
        from echo_ai.gui.media import Media
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'clip.avi'
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),12,(32,24))
            self.assertTrue(writer.isOpened())
            for i in range(7):writer.write(np.full((24,32,3),i*30,np.uint8))
            writer.release()
            media=Media(path)
            try:
                frames=media.context(3,3)
                for frame,index in zip(frames,[1,2,3]):np.testing.assert_array_equal(frame,media.frame(index))
                self.assertLess(frames[0].mean(),frames[-1].mean())
                frames=media.context(6,3,2)
                for frame,index in zip(frames,[2,4,6]):np.testing.assert_array_equal(frame,media.frame(index))
                early=media.context(0,3)
                for frame in early:np.testing.assert_array_equal(frame,media.frame(0))
            finally:media.close()

    def test_demo_restores_tools_and_freezes_model_until_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=self.archive(root);checkpoint=root/'model.pt';self.checkpoint(checkpoint,stride=2)
            window=SequenceViewer(root);window.select_model(checkpoint)
            try:
                window.show();window.open_source(archive);self.wait_idle(window)
                window.resize(1100,750);self.app.processEvents()
                window.layout_mode.setCurrentIndex(2);window.seek(5)
                window.set_demo(True);window.pause();self.wait_idle(window)
                self.assertTrue(window.demo_active);self.assertTrue(window.isFullScreen())
                self.assertTrue(window.tool_dock.isHidden());self.assertTrue(window.normal_header.isHidden())
                self.assertEqual(window.result['context_indices'],[1,3,5])
                self.assertNotIn('controls',window.result)
                old=window.segmenter
                self.checkpoint(checkpoint,epoch=3,stride=2)
                stat=checkpoint.stat();os.utime(checkpoint,ns=(stat.st_atime_ns,stat.st_mtime_ns+10000000))
                window.seek(6);self.wait_idle(window)
                self.assertIs(window.segmenter,old);self.assertEqual(window.segmenter.info['epoch'],2)
                window.tick();self.wait_idle(window)
                self.assertEqual(window.index,0);self.assertEqual(window.result['context_indices'],[0,0,0])
                window.set_demo(False);self.app.processEvents()
                self.assertFalse(window.auto.isChecked());self.assertFalse(window.timer.isActive())
                self.assertFalse(window.tool_dock.isHidden());self.assertEqual(window.layout_mode.currentIndex(),2)
                self.assertFalse(window.isFullScreen())
                window.predict();self.wait_idle(window)
                self.assertEqual(window.segmenter.info['epoch'],3)
                self.assertIsNot(window.segmenter,old)
                window.close();self.app.processEvents();window.show();self.app.processEvents()
                self.assertIsNone(window.media);self.assertIsNone(window.result)
            finally:
                window.pause()
                if window.busy:self.wait_idle(window)
                window.close();self.app.processEvents()

    def test_main_window_opens_archive_in_sequence_viewer(self):
        from echo_ai.gui.window import Window
        with tempfile.TemporaryDirectory() as tmp:
            window=Window(Path(tmp))
            try:
                with patch.object(window,'open_sequence_viewer') as show:
                    window.open_file(str(Path(tmp)/'cardiacUDC_dataset.z01'));show.assert_called_once()
                self.assertIsNone(window.media)
            finally:window.close()


if __name__=='__main__':unittest.main()
