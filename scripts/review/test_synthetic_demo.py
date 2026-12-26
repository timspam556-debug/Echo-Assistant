"""End-to-end checks for the weights-free Echo Assistant demo."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "scripts" / "demo" / "synthetic_demo.py"
ARTIFACTS = {"demo.npz", "measurements.json", "preview.png"}


class SyntheticDemoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def cli(self, *args):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        return subprocess.run(
            [sys.executable, "-B", str(DEMO), *map(str, args)],
            cwd=self.work, env=env, capture_output=True, timeout=60,
            text=True, encoding="utf-8", errors="replace", check=False,
        )

    def test_in_memory(self):
        run = self.cli()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("10 corrected pixels", run.stdout)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_export(self):
        out = self.work / "export with spaces"
        run = self.cli("--out", out)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual({p.name for p in out.iterdir()}, ARTIFACTS)
        doc = json.loads((out / "measurements.json").read_text(encoding="utf-8"))
        with np.load(out / "demo.npz", allow_pickle=False) as archive:
            image, raw = archive["image"], archive["mask"]
            meta = json.loads(archive["metadata_json"].item())
        self.assertEqual(raw.ndim, 2)
        self.assertEqual(raw.shape, image.shape)
        self.assertEqual(set(np.unique(raw)), {0, 1, 2, 3, 4})
        for context in (meta, doc["context"]):
            self.assertIs(context["synthetic"], True)
            self.assertIsNone(context["model"])

        # Reconstruct the corrected mask independently of the JSON summary.
        clean = np.zeros_like(raw)
        for label in range(1, 5):
            regions, _ = ndimage.label(raw == label)
            largest = np.bincount(regions.ravel())[1:].argmax() + 1
            clean[ndimage.binary_fill_holes(regions == largest)] = label
        changed = np.count_nonzero(clean != raw)
        self.assertEqual(changed, 10)
        self.assertEqual(doc["changed_pixels"], changed)
        rows = doc["rows"]
        self.assertCountEqual([row["class_id"] for row in rows], range(1, 5))
        sx, sy = doc["spacing_mm"]
        for row in rows:
            self.assertEqual(row["regions"], 1)
            area = np.count_nonzero(clean == row["class_id"]) * sx * sy
            self.assertAlmostEqual(row["area"], area)

        png = (out / "preview.png").read_bytes()
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        panels = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(panels)
        h, w = image.shape
        self.assertEqual(panels.shape[1] * h, 3 * w * panels.shape[0])

    def test_refuses_existing_directory(self):
        out = self.work / "existing"
        out.mkdir()
        original = {name: ("keep " + name).encode() for name in ARTIFACTS}
        for name, content in original.items():
            (out / name).write_bytes(content)
        run = self.cli("--out", out)
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, original)


if __name__ == "__main__":
    unittest.main()
