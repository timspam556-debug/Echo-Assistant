import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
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


if __name__ == '__main__':
    unittest.main()
