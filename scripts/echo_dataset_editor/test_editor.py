import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import tempfile
import unittest
import zipfile
import io
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from main import Main, collect_pairs, safe_extract

class EditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_edit_export_reload(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / 'source'
            for split in ('train', 'test'):
                (root / split / 'images').mkdir(parents=True)
                (root / split / 'masks').mkdir()
                Image.new('RGB', (32, 24)).save(root / split / 'images/a.png')
                Image.fromarray(np.ones((24, 32), dtype=np.uint8)).save(root / split / 'masks/a.png')
            original = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
            workspace = base / 'work'
            workspace.mkdir()
            w = Main()
            with patch.object(QFileDialog, 'getExistingDirectory', return_value=str(workspace)):
                self.assertTrue(w.load_dataset(root))
            w.show()
            self.app.processEvents()
            c = w.canvas
            c.history.append(c.mask.copy())
            c.cls = 4
            c.draw_line((5, 5), (15, 5))
            c.changed.emit()
            self.assertTrue(np.any(c.mask == 4))
            c.undo()
            self.assertTrue(np.all(c.mask == 1))
            c.redo()
            self.assertTrue(np.any(c.mask == 4))
            w.set_status('accepted')
            w.set_status('rejected')
            w.set_status('accepted')
            target = base / 'export.zip'
            with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(target), '')), patch.object(QMessageBox, 'information'), patch.object(QMessageBox, 'critical') as err:
                w.export_zip()
                err.assert_not_called()
            with zipfile.ZipFile(target) as z:
                names = z.namelist()
                self.assertEqual(len(names), len(set(names)))
                self.assertEqual(len([n for n in names if n.startswith('masks/')]), 2)
                for name in names:
                    if name.startswith('masks/'):
                        with Image.open(io.BytesIO(z.read(name))) as m:
                            self.assertTrue(set(np.unique(m)) <= set(range(5)))
                extracted = base / 'extracted'
                safe_extract(z, extracted)
            pairs = collect_pairs(extracted)
            self.assertEqual(len(pairs), 2)
            self.assertTrue(all(mask is not None for _, _, mask in pairs))
            with patch.object(QFileDialog, 'getExistingDirectory', return_value=str(workspace)):
                self.assertTrue(w.load_dataset(root))
            self.assertTrue(np.any(w.canvas.mask == 4))
            self.assertEqual(set(w.statuses.values()), {'accepted'})
            self.assertTrue(all(p.read_bytes() == data for p, data in original.items()))
            w.close()

    def test_zip_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            data = io.BytesIO()
            with zipfile.ZipFile(data, 'w') as z:
                z.writestr('../outside.txt', 'bad')
            data.seek(0)
            with zipfile.ZipFile(data) as z:
                with self.assertRaises(ValueError):
                    safe_extract(z, Path(td) / 'out')

if __name__ == '__main__':
    unittest.main()
