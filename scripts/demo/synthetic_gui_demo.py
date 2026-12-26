"""Capture the real workbench using generated geometry and check an edited report.

All generated data and reports stay in a new local output directory. Reports
include local source paths, so only the checked montage is suitable to share.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def run(output):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QDialog, QFileDialog
    from echo_ai.gui.window import Window

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'))
    subprocess.run([sys.executable, '-B', str(ROOT/'scripts/demo/synthetic_demo.py'), '--out', str(output/'generated')], check=True, env=env)
    os.environ['ECHO_AI_GUI_SETTINGS'] = str(output/'synthetic-settings.ini')
    app = QApplication.instance() or QApplication([])
    win = Window(ROOT)
    win.resize(1320, 800)
    win.show()
    app.processEvents()
    try:
        assert win.open_file(str(output/'generated/demo.npz'))
        win.side_tools.navigation.setCurrentText('Разметка')
        win.statusBar().showMessage('Synthetic geometry only; no model or patient data')
        images = []
        def capture(label):
            app.processEvents()
            name = output / (label + '.png')
            if not win.grab().save(str(name)):
                raise RuntimeError('Screenshot failed')
            with Image.open(name) as img:
                images.append(img.convert('RGB'))
        win.overlay.setCurrentText('Без масок')
        capture('input')
        win.overlay.setCurrentText('Рабочая маска')
        before = win.canvas.state['mask'].copy()
        capture('seeded-mask')
        win.tools.setCurrentText('Кисть')
        win.classes.setCurrentIndex(0)
        win.brush.setValue(2)
        scale, origin = win.canvas.transform()
        pos = QPoint(round(origin.x()+24*scale), round(origin.y()+20*scale))
        QTest.mouseClick(win.canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
        app.processEvents()
        changed = win.canvas.state['mask']
        assert not np.array_equal(before, changed) and changed[20,24] == 1 and win.canvas.state['edited']
        report = output/'local-report.json'
        with patch.object(QDialog, 'exec', return_value=QDialog.DialogCode.Accepted), patch.object(QFileDialog, 'getSaveFileName', return_value=(str(report), 'JSON (*.json)')):
            win.export_report()
        doc = json.loads(report.read_text(encoding='utf-8'))
        assert len(doc['frames']) == 1 and doc['frames'][0]['edited']
        assert len(doc['frames'][0]['measurements']) == 4
        # Never capture the export status (contains absolute file paths).
        win.statusBar().showMessage('Synthetic geometry: local JSON export verified')
        capture('brush-and-export')
        w, h = images[0].size
        montage = Image.new('RGB', (w, 3*(h+32)), '#152031')
        draw = ImageDraw.Draw(montage)
        for i, (caption, img) in enumerate(zip(('1. Generated input', '2. Seeded mask (not inferred)', '3. Actual brush edit and local report export'), images)):
            y = i*(h+32)
            draw.text((10,y+8), caption, fill='white', font=ImageFont.load_default(size=20))
            montage.paste(img, (0,y+32))
        montage.save(output/'gui-workflow.png')
        print('OK: real GUI opening/overlay, brush edit, JSON report with 4 class rows; synthetic only')
    finally:
        win.dirty = False
        win.close()
        app.processEvents()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    run(p.parse_args().out)
