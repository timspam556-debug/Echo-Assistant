import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from echo_ai.gui.quality_review import analyze_masks,export_review,ReviewThresholds
from echo_ai.gui.quality_dialog import QualityDialog
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

def state(x=4,empty=False,model='a',edited=False):
    mask=np.zeros((32,40),np.uint8)
    if not empty:mask[4:14,x:x+10]=1
    return dict(mask=mask,model={'checkpoint_sha256':model,'class_labels':{'1':'LV'}},edited=edited)

class QualityTests(unittest.TestCase):
    def test_jumps_gaps_model_change_and_manual_preservation(self):
        states={0:state(),1:state(25),2:state(empty=True,edited=True),4:state(),5:state(25,model='b')}
        originals={i:s['mask'].copy() for i,s in states.items()}
        report=analyze_masks(states,spacing=(.5,.25))
        rows={r['frame_index']:r for r in report['rows'] if r['class_id']==1}
        self.assertEqual(rows[0]['area'],12.5)
        self.assertIn('low_overlap',rows[1]['flags'])
        self.assertIn('centroid_jump',rows[1]['flags'])
        self.assertIn('disappeared',rows[2]['flags'])
        self.assertFalse(rows[4]['comparable_previous'])
        self.assertFalse(rows[5]['comparable_previous'])
        self.assertEqual(report['flagged_frames'],2)
        for i,s in states.items():np.testing.assert_array_equal(s['mask'],originals[i])
    def test_fragmentation_and_unprocessed(self):
        s=state();s['mask'][20:30,25:35]=1
        report=analyze_masks({0:s,1:dict(mask=np.zeros((32,40)),model=None,edited=False)})
        self.assertEqual(report['frames_analyzed'],1)
        self.assertIn('fragmentation',report['rows'][0]['flags'])
    def test_cancellation_and_export(self):
        self.assertIsNone(analyze_masks({0:state()},cancelled=lambda:True))
        with self.assertRaises(ValueError):ReviewThresholds(min_iou=2)
        with tempfile.TemporaryDirectory() as tmp:
            report=analyze_masks({0:state()})
            for ext in ['.json','.csv']:
                path=Path(tmp)/('review'+ext);export_review(path,report)
                self.assertGreater(path.stat().st_size,50)
    def test_dialog_worker_and_navigation(self):
        app=QApplication.instance() or QApplication([])
        dialog=QualityDialog({0:state(),1:state(empty=True)},[0,1],None)
        dialog.start()
        for _ in range(300):
            app.processEvents()
            if dialog.job is None:break
            QTest.qWait(10)
        self.assertIsNone(dialog.job)
        self.assertEqual(dialog.report['flagged_frames'],1)
        dialog.flagged.setChecked(True)
        self.assertEqual(dialog.table.rowCount(),1)
        dialog.table.selectRow(0)
        dialog.open_frame()
        self.assertEqual(dialog.selected_frame,1)
if __name__=='__main__':unittest.main()
