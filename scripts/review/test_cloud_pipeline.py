"""End-to-end synthetic inference. No training, real data or accuracy claims."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import sys
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from PySide6.QtWidgets import QApplication
from echo_ai.models import UNet
from echo_ai.temporal import TemporalUNet
from echo_ai.unet3d import Temporal3DUNet
from echo_ai.gui.batch_segmentation import run_batch
from echo_ai.gui.window import Window
from echo_ai.gui.result_report import build_report, export_report
from echo_ai.gui.session import save_session, load_session

class Pipeline(unittest.TestCase):
    def test_three_architectures_video_batch_edit_restore_report(self):
        app = QApplication.instance() or QApplication([])
        torch.set_num_threads(2)
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            os.environ['ECHO_AI_GUI_SETTINGS'] = str(root/'settings.ini')
            video = root/'clip.avi'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 20, (32,24))
            if not writer.isOpened():
                self.skipTest('MJPG unavailable')
            for i in range(4):
                writer.write(np.full((24,32,3), i*30, np.uint8))
            writer.release()
            plain = UNet(base_channels=2, out_channels=5)
            temporal = TemporalUNet(base_channels=2, hidden_channels=3)
            volume = Temporal3DUNet(base_channels=2)
            common = dict(image_size=32, class_labels=['background','LV','LA','RA','RV'])
            models = [
                dict(model_state_dict=plain.state_dict(), config=common),
                dict(model_state_dict=temporal.frame_model.state_dict(),
                     convlstm_state_dict=temporal.cell.state_dict(),
                     projection_state_dict=temporal.projection.state_dict(),
                     config=dict(common, architecture=temporal.architecture, hidden_channels=3, sequence_length=3)),
                dict(model_state_dict=volume.network.state_dict(),
                     config=dict(common, architecture=volume.architecture, sequence_length=3)),
            ]
            for n, checkpoint in enumerate(models):
                with self.subTest(architecture=n):
                    weight = root/f'{n}.pt'
                    torch.save(checkpoint, weight)
                    manifest, report = run_batch(video, weight, root/'batch', start=1, end=3)
                    self.assertEqual(report['batch_status'], 'completed', report.get('error'))
                    self.assertEqual(len(report['frames']), 3)
                    window = Window(root)
                    try:
                        window.load_session(str(manifest))
                        self.assertEqual(window.index, 1)
                        canvas = window.canvas
                        self.assertEqual(canvas.state['mask'].shape, (24,32))
                        canvas.snapshot()
                        canvas.state['mask'][0,0] = 4
                        canvas.state['edited'] = True
                        window.edited()
                        window.seek(2)
                        window.seek(1)
                        self.assertEqual(window.canvas.state['mask'][0,0], 4)
                        out = save_session(root/f'saved{n}', window.media, window.states, report)
                        restored = load_session(out)
                        self.assertTrue(restored['states'][1]['edited'])
                        self.assertEqual(restored['states'][1]['mask'][0,0], 4)
                        result = build_report(window.media, restored['states'])
                        self.assertEqual(result['frames'][0]['measurements'][0]['label'], 'LV')
                        export_report(root/f'report{n}.pdf', result)
                        self.assertTrue((root/f'report{n}.pdf').read_bytes().startswith(b'%PDF'))
                    finally:
                        window.dirty = False
                        window.close()
                        app.processEvents()
if __name__ == '__main__':
    unittest.main()
