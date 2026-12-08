"""Synthetic functional checks; no clinical/model quality claims."""
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from echo_ai.gui.batch_segmentation import run_batch
from echo_ai.gui.media import Media


class Predictor:
    instances = []

    def __init__(self, path):
        self.path = Path(path)
        stat = self.path.stat()
        self.signature = (stat.st_size, stat.st_mtime_ns)
        self.temporal = False
        self.threshold = .4
        self.sequence_length = 3
        self.frame_stride = 1
        self.info = {'checkpoint': str(path), 'outputs': 1, 'threshold': self.threshold}
        self.calls = []
        Predictor.instances.append(self)

    def predict(self, image, return_probabilities=True):
        self.calls.append(image.copy())
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[2:10, 4:13] = 1
        return {'mask': mask}

    def predict_sequence(self, frames, **kwargs):
        return self.predict(frames[-1])


class TemporalPredictor(Predictor):
    def __init__(self, path):
        super().__init__(path)
        self.temporal = True


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / 'input.npz'
        self.original = np.arange(20 * 24, dtype=np.uint16).reshape(20, 24)
        np.savez(self.source, image=self.original, mask=np.zeros((20, 24), np.uint8))
        self.weights = self.root / 'model.pt'
        self.weights.write_bytes(b'fake checkpoint for dependency injection')
        Predictor.instances.clear()

    def tearDown(self):
        self.tmp.cleanup()

    def video(self):
        path = self.root / 'input.avi'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 20, (24, 20))
        if not writer.isOpened():
            self.skipTest('MJPG encoder unavailable')
        for i in range(6):
            writer.write(np.full((20, 24, 3), 20 + i * 10, np.uint8))
        writer.release()
        return path

    def run_case(self, source=None, **kwargs):
        return run_batch(source or self.source, self.weights, self.root / 'results',
                         segmenter_factory=kwargs.pop('segmenter_factory', Predictor), **kwargs)

    def test_roundtrip_manifest_and_atomic_samples(self):
        path, report = self.run_case(spacing=(.2, .4))
        self.assertEqual(report['batch_status'], 'completed')
        self.assertEqual(report['spacing_mm'], [.2, .4])
        self.assertEqual(report['calibration'], 'manual')
        self.assertEqual(json.loads(path.read_text(encoding='utf-8')), report)
        row = report['frames'][0]
        self.assertEqual(row['phase'], 'Не задана')
        with np.load(path.parent / row['file'], allow_pickle=False) as data:
            np.testing.assert_array_equal(data['image'], self.original)
            self.assertEqual(data['mask'].shape, self.original.shape)
            metadata = json.loads(data['metadata_json'].item())
            self.assertEqual(metadata['threshold'], .4)
            self.assertEqual(metadata['model']['context_indices'], [0])
        self.assertEqual(list(path.parent.glob('*.tmp')), [])
        with np.load(self.source) as data:
            self.assertFalse(data['mask'].any())

    def test_high_fps_session_can_be_loaded(self):
        from echo_ai.gui.session import load_session
        def reader(source, axis):
            media = Media(source, axis)
            media.fps = 240
            return media
        path, report = self.run_case(media_factory=reader)
        self.assertEqual(report['source_fps'], 240)
        self.assertEqual(report['playback_fps'], 120)
        self.assertIn(0, load_session(path)['states'])

    def test_unique_output_and_one_model_revision(self):
        first, _ = self.run_case()
        second, _ = self.run_case()
        self.assertNotEqual(first.parent, second.parent)
        self.assertTrue(first.exists())
        video = self.video()
        Predictor.instances.clear()
        def update_weights(done, total, index):
            self.weights.write_bytes(b'new weights during batch')
        _, report = self.run_case(source=video, progress=update_weights)
        self.assertEqual(len(Predictor.instances), 1)
        self.assertEqual(len(Predictor.instances[0].calls), 6)
        self.assertEqual(report['checkpoint_signature'], list(Predictor.instances[0].signature))

    def test_cancel_keeps_only_committed_frames(self):
        flag = [False]
        def progress(done, total, index):
            flag[0] = done == 2
        path, report = self.run_case(source=self.video(), start=1, end=4,
                                    cancelled=lambda: flag[0], progress=progress)
        self.assertEqual(report['batch_status'], 'cancelled')
        self.assertEqual(report['range_inclusive'], [1, 2])
        self.assertEqual(report['requested_range_inclusive'], [1, 4])
        self.assertEqual([r['frame_index'] for r in report['frames']], [1, 2])
        self.assertEqual(len(list(path.parent.glob('*.npz'))), 2)

    def test_cancel_before_load_does_not_load_model(self):
        path, report = self.run_case(cancelled=lambda: True)
        self.assertEqual(report['batch_status'], 'cancelled')
        self.assertEqual(report['frames'], [])
        self.assertEqual(Predictor.instances, [])
        self.assertTrue(path.exists())

    def test_failure_retains_first_frame_and_closes_reader(self):
        class Bad(Predictor):
            def predict(self, image, **kwargs):
                if self.calls:
                    raise ValueError('Injected inference error')
                return super().predict(image, **kwargs)
        readers = []
        class Reader(Media):
            def __init__(self, *args):
                super().__init__(*args)
                self.closed = False
                readers.append(self)
            def close(self):
                super().close()
                self.closed = True
        path, report = self.run_case(source=self.video(), segmenter_factory=Bad, media_factory=Reader)
        self.assertEqual(report['batch_status'], 'failed')
        self.assertIn('Injected inference', report['error'])
        self.assertEqual(len(report['frames']), 1)
        self.assertTrue(readers[0].closed)
        self.assertEqual(len(list(path.parent.glob('*.npz'))), 1)

    def test_temporal_context_uses_pre_range_history(self):
        _, report = self.run_case(source=self.video(), start=3, end=4, segmenter_factory=TemporalPredictor)
        self.assertEqual(report['frames'][0]['model']['context_indices'], [1, 2, 3])
        self.assertTrue(report['frames'][0]['model']['history_available'])
        self.assertEqual(report['frames'][0]['model']['input_mode'], 'causal_sequence')

    def test_invalid_inputs(self):
        for arguments in [{'start': -1}, {'end': 10}, {'start': 0.1}, {'spacing': (0, 1)}, {'nifti_axis': 4}]:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.run_case(**arguments)

    def test_invalid_output_mask_not_saved(self):
        class Bad(Predictor):
            def predict(self, image, **kwargs):
                return {'mask': np.full(image.shape[:2], 7, np.uint8)}
        path, report = self.run_case(segmenter_factory=Bad)
        self.assertEqual(report['batch_status'], 'failed')
        self.assertFalse(list(path.parent.glob('*.npz')))
        self.assertEqual(report['frames'], [])

    def test_existing_window_loads_batch_session(self):
        from PySide6.QtWidgets import QApplication
        from echo_ai.gui.window import Window
        app = QApplication.instance() or QApplication([])
        path, report = self.run_case(spacing=(.2, .4))
        window = Window(ROOT)
        errors = []
        window.error = lambda message: errors.append(str(message))
        with patch('echo_ai.gui.window.QFileDialog.getOpenFileName', return_value=(str(path), '')):
            window.load_session()
        self.assertEqual(errors, [])
        self.assertEqual(window.spacing, (.2, .4))
        self.assertEqual(int(window.states[0]['mask'].sum()), 72)
        window.dirty = False
        window.close()
        app.processEvents()

    def test_dialog_close_requests_cancel_and_waits_for_worker(self):
        from PySide6.QtWidgets import QApplication
        from echo_ai.gui.batch_segmentation_dialog import BatchSegmentationDialog
        app = QApplication.instance() or QApplication([])
        dialog = BatchSegmentationDialog()
        dialog.set_defaults(source=self.source, model=self.weights, spacing=(.2, .4))
        dialog.destination.setText(str(self.root / 'results'))
        started = threading.Event()
        def fake_batch(**arguments):
            started.set()
            deadline = time.monotonic() + 3
            while not arguments['cancelled']() and time.monotonic() < deadline:
                time.sleep(.005)
            return self.root / 'partial.json', {'frames': [], 'batch_status': 'cancelled'}
        with patch('echo_ai.gui.batch_segmentation_dialog.run_batch', side_effect=fake_batch):
            dialog.start()
            self.assertTrue(started.wait(2))
            self.assertFalse(dialog.can_close())
            deadline = time.monotonic() + 4
            while dialog.is_running and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(.005)
            self.assertFalse(dialog.is_running)
            self.assertTrue(dialog.can_close())
            self.assertIn('Остановлено', dialog.status.text())
            self.assertFalse(dialog.open_button.isEnabled())
        dialog.close()
        app.processEvents()


if __name__ == '__main__':
    unittest.main()
