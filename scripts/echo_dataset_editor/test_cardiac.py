import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from main import Main, safe_extract
from cardiac import collect_cardiac, read_npz

class CardiacTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_npz_roundtrip_preserves_intensity_and_original(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base/'data'
            (root/'review').mkdir(parents=True)
            image = np.arange(120, dtype=np.float32).reshape(10,12) * 2.5 - 80
            mask = np.ones((10,12), np.uint8)
            original = np.full((10,12), 2, np.uint8)
            path = root/'review/frame.npz'
            np.savez_compressed(path, image=image, mask=mask, original_mask=original)
            before = path.read_bytes()
            (root/'manifest.csv').write_text('sample_path,source_image,source_label,frame_index\nreview/frame.npz,site/a_image.nii.gz,site/a_label.nii.gz,7\n')
            work = base/'work'; work.mkdir()
            w = Main()
            with patch.object(QFileDialog, 'getExistingDirectory', return_value=str(work)):
                self.assertTrue(w.load_dataset(root))
            self.assertEqual(w.canvas.mask.shape, image.shape)
            w.canvas.mask[0,0] = 4
            w.mark_dirty()
            w.set_status('accepted')
            target = base/'accepted.zip'
            with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(target), '')), patch.object(QMessageBox, 'information'), patch.object(QMessageBox, 'critical') as error:
                w.export_zip(); error.assert_not_called()
            with zipfile.ZipFile(target) as z:
                with np.load(io.BytesIO(z.read('samples/review/frame.npz')), allow_pickle=False) as data:
                    np.testing.assert_array_equal(data['image'], image)
                    np.testing.assert_array_equal(data['original_mask'], original)
                    self.assertEqual(data['mask'][0,0], 4)
                    self.assertEqual(data['image'].dtype, image.dtype)
                self.assertEqual(json.loads(z.read('source_metadata.json'))['review/frame.npz']['frame_index'], '7')
                safe_extract(z, base/'unpacked')
            pairs, meta = collect_cardiac(base/'unpacked')
            self.assertEqual(len(pairs), 1)
            np.testing.assert_array_equal(read_npz(pairs[0][1])['image'], image)
            self.assertEqual(path.read_bytes(), before)
            w.close()

    def test_invalid_labels_and_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            p=root/'bad.npz'
            for value in (-1, 1.5, 5, float('nan')):
                np.savez(p, image=np.zeros((2,2)), mask=np.full((2,2), value))
                with self.assertRaises(ValueError): read_npz(p)
            (root/'manifest.csv').write_text('sample_path\n../outside.npz\n')
            with self.assertRaises(ValueError): collect_cardiac(root)

if __name__ == '__main__': unittest.main()
