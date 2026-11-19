import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys,tempfile,time,unittest,zipfile,gzip
from unittest.mock import patch
import numpy as np,nibabel as nib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from echo_ai.gui.window import Window


class UnifiedRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.env=patch.dict(os.environ,{'ECHO_AI_GUI_SETTINGS':str(self.root/'prefs.ini')});self.env.start()

    def tearDown(self):self.env.stop();self.temp.cleanup()

    def source(self):
        path=self.root/'dataset.zip';array=np.arange(32*24*7,dtype=np.float32).reshape(32,24,7)
        with zipfile.ZipFile(path,'w') as z:z.writestr('patient_image.nii.gz',gzip.compress(nib.Nifti1Image(array,np.eye(4)).to_bytes()))
        return path

    def idle(self,viewer):
        end=time.monotonic()+15
        while viewer.busy and time.monotonic()<end:self.app.processEvents();QTest.qWait(10)
        self.assertFalse(viewer.busy);self.app.processEvents()

    def visible_windows(self):return [w for w in self.app.topLevelWidgets() if w.isVisible() and w.isWindow()]

    def test_archive_opens_inside_original_window_and_preserves_unsaved_work(self):
        sample=self.root/'image.npz';mask=np.ones((24,32),np.uint8);np.savez(sample,image=np.zeros_like(mask),mask=mask)
        window=Window(self.root);window.show();self.app.processEvents()
        try:
            window.open_file(str(sample));window.canvas.state['mask'][0,0]=2;window.dirty=True;original=window.canvas.state
            window.measurement_panel.measure_mode.setChecked(True)
            with patch.object(window,'may_discard',side_effect=AssertionError('Archive switch must preserve editor')):
                window.open_file(str(self.source()))
            viewer=window.sequence_window;self.idle(viewer)
            self.assertEqual(window.workspace_stack.currentWidget(),viewer)
            self.assertFalse(viewer.isWindow());self.assertIs(viewer.window(),window)
            self.assertEqual(self.visible_windows(),[window])
            viewer.seek(4);viewer.measurement_panel.radius.setValue(3)
            window.activateWindow();self.app.processEvents();QTest.keyClick(window,Qt.Key.Key_Right);self.app.processEvents()
            self.assertEqual(viewer.index,5);self.assertEqual(window.index,0);viewer.seek(4)
            self.assertTrue(all(not key.isEnabled() for key in window.shortcuts))
            window.workspace_navigation.setCurrentIndex(0);self.app.processEvents()
            self.assertIs(window.canvas.state,original);self.assertEqual(window.canvas.state['mask'][0,0],2);self.assertTrue(window.dirty)
            self.assertTrue(window.measurement_panel.measure_mode.isChecked())
            self.assertTrue(all(not key.isEnabled() for key in viewer.shortcuts))
            self.assertTrue(all(key.isEnabled() for key in window.shortcuts))
            window.workspace_navigation.setCurrentIndex(1);self.app.processEvents()
            self.assertEqual(viewer.index,4);self.assertEqual(viewer.measurement_panel.radius.value(),3)
            self.assertEqual(self.visible_windows(),[window])
        finally:window.dirty=False;window.close();self.app.processEvents()

    def test_presentation_fullscreens_host_not_second_window_and_restores_navigation(self):
        window=Window(self.root);window.show();window.open_sequence_viewer(self.source());self.idle(window.sequence_window)
        viewer=window.sequence_window
        try:
            viewer.set_demo(True);viewer.pause();self.app.processEvents()
            self.assertTrue(window.isFullScreen());self.assertFalse(viewer.isWindow())
            self.assertTrue(window.workspace_navigation.isHidden());self.assertEqual(self.visible_windows(),[window])
            viewer.exit_demo();self.app.processEvents()
            self.assertFalse(window.isFullScreen());self.assertFalse(window.workspace_navigation.isHidden())
            self.assertEqual(window.workspace_navigation.currentIndex(),1)
            window.resize(780,720)
            for _ in range(3):self.app.processEvents()
            self.assertEqual(window.width(),780)
            window.workspace_navigation.setCurrentIndex(0)
            for _ in range(3):self.app.processEvents()
            self.assertEqual(window.width(),780)
            viewer.set_demo(True);viewer.pause();self.app.processEvents()
            self.assertTrue(window.close());self.app.processEvents();self.assertFalse(window.isVisible())
        finally:window.close();self.app.processEvents()

    def test_sequence_launcher_uses_same_single_window_shell(self):
        from echo_ai.gui.sequence_viewer import run
        def inspect():
            visible=self.visible_windows();self.assertEqual(len(visible),1)
            host=visible[0];self.assertIsInstance(host,Window)
            self.assertEqual(host.workspace_stack.currentIndex(),1)
            self.assertFalse(host.sequence_window.isWindow());host.close();return 0
        with patch.object(QApplication,'exec',side_effect=inspect):self.assertEqual(run(self.root),0)
        self.app.processEvents()

    def test_busy_job_blocks_workspace_switch_and_host_close(self):
        window=Window(self.root);window.show();window.open_sequence_viewer();viewer=window.sequence_window
        try:
            viewer.busy=True;window.workspace_navigation.setCurrentIndex(0)
            self.assertEqual(window.workspace_navigation.currentIndex(),1)
            self.assertFalse(window.close());self.assertTrue(window.isVisible())
            viewer.busy=False;window.workspace_navigation.setCurrentIndex(0)
            self.assertEqual(window.workspace_stack.currentIndex(),0)
        finally:viewer.busy=False;window.close();self.app.processEvents()


if __name__=='__main__':unittest.main()
