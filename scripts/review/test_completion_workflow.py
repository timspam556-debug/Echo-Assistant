import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from echo_ai.gui.window import Window
from echo_ai.gui.result_report import build_report, report_html, export_report


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = patch.dict(os.environ, {'ECHO_AI_GUI_SETTINGS':str(self.root/'settings.ini')})
        self.settings.start()
        self.window = Window(self.root)
        self.source = self.root/'image.npz'
        np.savez(self.source, image=np.zeros((24,32),np.uint8))
        self.window.open_file(str(self.source))

    def tearDown(self):
        self.window.dirty = False
        self.window.close()
        self.settings.stop()
        self.temp.cleanup()

    def edit(self):
        canvas = self.window.canvas
        canvas.snapshot()
        canvas.state['mask'][4:10,6:14] = 1
        canvas.state['edited'] = True
        self.window.edited()

    def test_undo_redo_and_branch_invalidation(self):
        self.edit()
        canvas = self.window.canvas
        canvas.undo()
        self.assertFalse(canvas.state['mask'].any())
        canvas.redo()
        self.assertEqual(int(canvas.state['mask'].sum()),48)
        canvas.undo()
        canvas.snapshot()
        canvas.state['mask'][0,0] = 2
        canvas.redo()
        self.assertEqual(int(canvas.state['mask'].sum()),2)

    def test_full_export_restore_and_failed_load_preserves_work(self):
        self.edit()
        with patch.object(QFileDialog,'getExistingDirectory',return_value=str(self.root)), patch.object(QMessageBox,'information'):
            self.assertTrue(self.window.export())
        manifest = next(self.root.glob('echo_*/session.json'))
        self.window.canvas.state['mask'][:] = 0
        self.window.load_session(str(manifest))
        self.assertEqual(int(self.window.canvas.state['mask'].sum()),48)
        report = json.loads(manifest.read_text(encoding='utf-8'))
        report['frames'][0]['file'] = '../not-allowed.npz'
        manifest.write_text(json.dumps(report),encoding='utf-8')
        self.window.dirty = True
        before = self.window.media
        with patch.object(QMessageBox,'warning') as warning, patch.object(self.window,'open_file') as opened:
            self.window.load_session(str(manifest))
        self.assertTrue(warning.called)
        opened.assert_not_called()
        self.assertIs(self.window.media,before)
        self.assertTrue(self.window.dirty)
        self.assertEqual(int(self.window.canvas.state['mask'].sum()),48)

    def test_report_failure_preserves_existing_file(self):
        path = self.root/'report.json'
        path.write_text('previous')
        with self.assertRaises(ValueError):
            export_report(path, {'invalid':float('nan')})
        self.assertEqual(path.read_text(), 'previous')

    def test_unknown_class_labels_and_manual_empty_mask(self):
        from echo_ai.gui.measurement import class_labels
        self.assertEqual(class_labels({'outputs':5})[1], 'Класс 1')
        self.assertEqual(class_labels({'class_labels':{'1':'LV'}})[1], 'LV')
        self.window.canvas.state['edited'] = True
        self.window.models.addItem('test','fake.pt')
        self.window.models.setCurrentIndex(self.window.models.count()-1)
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No) as question:
            self.window.predict()
        question.assert_called_once()
        self.assertFalse(self.window.busy)

    def test_probability_revision_after_undo(self):
        canvas = self.window.canvas
        canvas.snapshot()
        canvas.state['_prediction_revision'] = 'new'
        self.window.probability_revisions[0] = 'new'
        self.window.probabilities[0] = np.zeros_like(canvas.state['mask'], dtype=np.float32)
        self.assertIsNotNone(self.window.current_probability())
        canvas.undo()
        self.assertIsNone(self.window.current_probability())
        canvas.redo()
        self.assertIsNotNone(self.window.current_probability())

    def test_uncertainty_overlay_and_revision(self):
        canvas = self.window.canvas
        canvas.snapshot()
        canvas.state['_prediction_revision'] = 'new'
        self.window.probability_revisions[0] = 'new'
        self.window.uncertainty_maps[0] = np.full(canvas.state['mask'].shape,.25,np.float32)
        self.window.overlay.setCurrentText('Неуверенность модели')
        self.assertIsNotNone(canvas.probability)
        canvas.undo()
        self.assertIsNone(self.window.current_uncertainty())
        canvas.redo()
        self.assertIsNotNone(self.window.current_uncertainty())

    def test_report_units_provenance_escaping_and_exports(self):
        self.edit()
        state = self.window.canvas.state
        state['markers'] = [{'point':[2,3], 'text':'<script>unsafe</script>'}]
        state['model'] = {'checkpoint_sha256':'test', 'class_labels':{'1':'LV'}}
        report = build_report(self.window.media,{0:state},(.5,2.))
        self.assertEqual(report['frames'][0]['measurements'][0]['area'],48.)
        self.assertEqual(report['frames'][0]['measurements'][0]['label'],'LV')
        rendered = report_html(report)
        self.assertIn('&lt;script&gt;',rendered)
        self.assertNotIn('<script>',rendered)
        for suffix in ('.html','.json','.pdf'):
            path = self.root/('report'+suffix)
            export_report(path,report)
            self.assertGreater(path.stat().st_size,100)
        self.assertTrue((self.root/'report.pdf').read_bytes().startswith(b'%PDF'))


class EditedResultTests(unittest.TestCase):
    def media(self):
        media = Mock()
        media.path = Path('synthetic.avi')
        media.source_signature = [17, 100]
        media.frame.return_value = np.zeros((8, 8, 3), np.uint8)
        return media

    def state(self):
        mask = np.zeros((8, 8), np.uint8)
        mask[2:4, 2:5] = 1
        return {2: {'edited': True, 'mask': mask}}

    def test_matching_source_exports_the_manual_mask(self):
        media = self.media()
        st = SimpleNamespace(st_size=17, st_mtime_ns=100)
        with patch.object(Path, 'stat', return_value=st):
            row = build_report(media, self.state())['frames'][0]
        self.assertTrue(row['edited'])
        self.assertEqual(row['measurements'][0]['area'], 6)

    def test_changed_source_before_report_refuses_to_read_frames(self):
        media = self.media()
        with patch.object(Path, 'stat', return_value=SimpleNamespace(st_size=17, st_mtime_ns=101)):
            with self.assertRaises(ValueError):
                build_report(media, self.state())
        media.frame.assert_not_called()

    def test_changed_source_during_report_refuses_result(self):
        media = self.media()
        st = SimpleNamespace(st_size=17, st_mtime_ns=100)
        def advance(_):
            st.st_mtime_ns = 101
            return np.zeros((8, 8, 3), np.uint8)
        media.frame.side_effect = advance
        with patch.object(Path, 'stat', return_value=st), self.assertRaises(ValueError):
            build_report(media, self.state())

    def workbench(self):
        window = Mock()
        window.busy = False
        window.media = SimpleNamespace(path=Path('synthetic.avi'), count=4, fps=25)
        window.index = 2
        window.states = {}
        window.references = {}
        window.reference_source = None
        window.reference_class.findData.return_value = 0
        window.reference_class.currentData.return_value = None
        window.spacing = None
        window.events = []
        window.calibration = 'unknown'
        window.start.value.return_value, window.end.value.return_value = 0, 3
        window.fps.value.return_value = 25
        window.canvas.state = self.state()[2]
        return window

    def test_export_records_current_edited_frame(self):
        w = self.workbench()
        st = SimpleNamespace(st_size=17, st_mtime_ns=100)
        with patch('echo_ai.gui.window.data_root', return_value=Path('.')), \
             patch.object(QFileDialog, 'getExistingDirectory', return_value='.'), \
             patch.object(QMessageBox, 'information'), patch.object(Path, 'stat', return_value=st), \
             patch('echo_ai.gui.session.save_session') as save:
            self.assertTrue(Window.export(w))
        self.assertIs(save.call_args.args[2][2], w.canvas.state)
        self.assertEqual(save.call_args.args[3].get('current_frame'), 2)

    def test_restore_seeks_saved_frame(self):
        w = self.workbench()
        report = dict(source='synthetic.avi', range_inclusive=[0, 3], current_frame=2)
        with patch('echo_ai.gui.session.load_session', return_value=dict(report=report, states=self.state(), references={})):
            Window.load_session(w, 'synthetic.json')
        w.error.assert_not_called()
        w.seek.assert_called_once_with(2)

    def test_old_session_and_invalid_current_frame(self):
        from echo_ai.gui.session import _report
        media = SimpleNamespace(count=4)
        legacy = dict(schema_version=1, range_inclusive=[1, 3])
        _report(legacy, media)
        self.assertEqual(legacy.get('current_frame'), 1)
        for bad in (0, 4, True, 2.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _report(dict(legacy, current_frame=bad), media)


if __name__ == '__main__':
    unittest.main()
