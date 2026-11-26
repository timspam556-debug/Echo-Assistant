import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import csv,json,sys,tempfile,unittest
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from PySide6.QtWidgets import QApplication
from echo_ai.gui.measurement import Normalization,normalize_mask,measure_mask,measurement_document,export_measurements,MeasurementSpec
from echo_ai.gui.measurement_panel import MeasurementPanel
from echo_ai.gui.window import Window
from echo_ai.gui.sequence_viewer import SequenceViewer


class MeasurementRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def mask(self):
        mask=np.zeros((70,90),np.uint8)
        mask[8:30,5:25]=1;mask[48:51,5:8]=1
        mask[8:30,45:65]=2;mask[48:51,45:48]=2
        mask[36:59,17:34]=3;mask[2,2]=4
        return mask

    def test_normalization_is_per_class_reversible_and_does_not_erase_tiny_camera(self):
        mask=self.mask();original=mask.copy()
        output=normalize_mask(mask,Normalization(True,True,1,0,False))
        np.testing.assert_array_equal(mask,original)
        self.assertEqual(output[49,6],0);self.assertEqual(output[49,46],0)
        self.assertEqual(set(np.unique(output)),{0,1,2,3,4})
        for k in range(1,5):self.assertEqual(cv2.connectedComponents((output==k).astype(np.uint8),connectivity=8)[0]-1,1)
        np.testing.assert_array_equal(normalize_mask(mask,Normalization(False)),original)
        self.assertFalse(np.shares_memory(output,mask))

    def test_holes_do_not_overwrite_other_classes_and_filter_can_remove_small_regions(self):
        mask=np.zeros((30,30),np.uint8);mask[3:25,3:25]=1;mask[8:20,8:20]=0;mask[12:16,12:16]=2
        output=normalize_mask(mask,Normalization(True,True,0,0,True))
        self.assertEqual(output[9,9],1);self.assertTrue((output[12:16,12:16]==2).all())
        tiny=np.zeros((10,10),np.uint8);tiny[4,4]=4
        self.assertFalse(normalize_mask(tiny,Normalization(True,True,0,2)).any())
        with self.assertRaises(ValueError):normalize_mask(np.array([[5]],np.uint8))

    def test_holes_left_by_removed_other_class_are_filled(self):
        for outer,inner in [(1,2),(4,1)]:
            mask=np.zeros((40,60),np.uint8)
            mask[4:28,4:28]=outer
            mask[10:18,10:18]=inner
            mask[4:24,36:56]=inner
            original=mask.copy()
            output=normalize_mask(mask,Normalization(True,True,0,0,True))
            self.assertTrue((output[4:28,4:28]==outer).all())
            self.assertTrue((output[4:24,36:56]==inner).all())
            np.testing.assert_array_equal(mask,original)
            disabled=normalize_mask(mask,Normalization(True,True,0,0,False))
            self.assertTrue((disabled[10:18,10:18]==0).all())

    def test_holes_after_minimum_filter_and_open_background(self):
        mask=np.zeros((40,60),np.uint8)
        mask[4:28,4:28]=1;mask[10:13,10:13]=2
        mask[4:28,36:56]=3;mask[4:16,44:48]=0
        output=normalize_mask(mask,Normalization(True,False,0,10,True))
        self.assertTrue((output[10:13,10:13]==1).all())
        self.assertTrue((output[4:16,44:48]==0).all())
        self.assertFalse((output==2).any())

    def test_joint_multiclass_hole_filled_without_changing_classes(self):
        mask=np.zeros((40,50),np.uint8)
        mask[5:30,5:15]=1;mask[5:30,25:35]=2
        mask[5:12,15:25]=3;mask[24:30,15:25]=4
        original=mask.copy()
        output=normalize_mask(mask,Normalization(True,True,0,0,True))
        self.assertTrue((output[12:24,15:25]>0).all())
        np.testing.assert_array_equal(output[mask>0],mask[mask>0])
        self.assertEqual(output[0,20],0)
        np.testing.assert_array_equal(mask,original)
        from echo_ai.gui.postprocess import clean_mask
        np.testing.assert_array_equal(clean_mask(mask,0,0,True),output)
        unchanged=clean_mask(mask,0,0,True,fill_holes=False)
        self.assertTrue((unchanged[12:24,15:25]==0).all())

    def test_demonstration_normalizes_every_frame_with_measurements_off(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            window=SequenceViewer(Path(tmp));mask=self.mask();mask[12:15,10:13]=0
            reference=mask.copy();window.reference=reference
            window.image=np.zeros((*mask.shape,3),np.uint8)
            window.result=dict(mask=mask)
            shown={}
            def capture(label,mask=None):
                if label is window.panels[1]:shown['mask']=None if mask is None else mask.copy()
            try:
                with patch.object(window,'paint_panel',side_effect=capture):
                    self.assertFalse(window.measurement_panel.measure_mode.isChecked())
                    window.set_demo(True)
                    self.assertTrue(window.demo_normalize.isChecked())
                    self.assertEqual(shown['mask'][49,6],0)
                    self.assertTrue((shown['mask'][12:15,10:13]==1).all())
                    np.testing.assert_array_equal(window.result['mask'],mask)
                    np.testing.assert_array_equal(window.reference,reference)
                    window.demo_normalize.setChecked(False)
                    np.testing.assert_array_equal(shown['mask'],mask)
                    window.demo_normalize.setChecked(True)
                    second=np.zeros_like(mask);second[5:25,5:25]=4;second[10:15,10:15]=0
                    window.result=dict(mask=second);window.render()
                    self.assertTrue((shown['mask'][10:15,10:15]==4).all())
                    window.set_demo(False)
                    np.testing.assert_array_equal(shown['mask'],second)
                    self.assertFalse(window.measurement_panel.measure_mode.isChecked())
            finally:window.demo_active=False;window.close()

    def test_geometry_units_holes_absence_and_anisotropic_spacing(self):
        mask=np.zeros((8,10),np.uint8);mask[2:5,3:7]=1
        px=measure_mask(mask)[0];mm=measure_mask(mask,(.5,2))[0]
        self.assertEqual(px['area'],12);self.assertEqual(px['perimeter'],14);self.assertEqual(px['width'],4);self.assertEqual(px['height'],3)
        self.assertEqual(mm['area'],12);self.assertEqual(mm['perimeter'],16);self.assertEqual(mm['width'],2);self.assertEqual(mm['height'],6)
        absent=measure_mask(mask)[1];self.assertFalse(absent['present']);self.assertEqual(absent['regions'],0)
        mask[3,4]=0;self.assertEqual(measure_mask(mask)[0]['perimeter'],18)
        with self.assertRaises(ValueError):measure_mask(mask,(0,1))

    def test_panel_returns_raw_view_but_measures_normalized_and_supports_new_parameter(self):
        panel=MeasurementPanel();mask=self.mask();original=mask.copy()
        self.assertIsNone(panel.set_input(mask,context={'frame_index':7}))
        panel.measure_mode.setChecked(True)
        shown=panel.display_mask();self.assertIsNotNone(shown);self.assertFalse(shown.flags.writeable)
        self.assertLess(panel.rows[0]['area'],float((mask==1).sum()))
        panel.preview.setCurrentIndex(1);np.testing.assert_array_equal(panel.display_mask(),original)
        self.assertLess(panel.rows[0]['area'],float((mask==1).sum()))
        panel.add_metric(MeasurementSpec('test_value','Новый параметр',0,lambda b,x,y:7))
        panel.settings_changed();self.assertEqual(panel.rows[0]['test_value'],7)
        panel.measure_mode.setChecked(False);self.assertIsNone(panel.display_mask())
        panel.measure_mode.setChecked(True);self.assertEqual(len(panel.rows),4);self.assertEqual(panel.table.rowCount(),4)
        np.testing.assert_array_equal(mask,original);panel.close()

    def test_exports_keep_processing_and_frame_provenance(self):
        mask=self.mask();settings=Normalization(True,True,1)
        document=measurement_document(mask,normalize_mask(mask,settings),settings,(.2,.3),dict(frame_index=8,model='test'))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'values.json';export_measurements(path,document)
            loaded=json.loads(path.read_text(encoding='utf-8'));self.assertEqual(loaded['context']['frame_index'],8)
            self.assertTrue(loaded['normalization']['enabled']);self.assertNotEqual(loaded['raw_mask_sha256'],loaded['processed_mask_sha256'])
            path=path.with_suffix('.csv');export_measurements(path,document)
            with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),4);self.assertEqual(json.loads(rows[0]['metadata_json'])['spacing_mm'],[.2,.3])

    def test_main_canvas_preview_never_replaces_working_mask_and_editing_exits_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);os.environ['ECHO_AI_GUI_SETTINGS']=str(root/'prefs.ini')
            path=root/'sample.npz';mask=self.mask();np.savez(path,image=np.zeros(mask.shape,np.uint8),mask=mask)
            window=Window(root)
            try:
                window.open_file(str(path));window.measurement_panel.measure_mode.setChecked(True)
                self.assertIsNotNone(window.canvas.preview_mask);np.testing.assert_array_equal(window.canvas.state['mask'],mask)
                self.assertFalse(np.array_equal(window.canvas.preview_mask,mask))
                window.measurement_panel.measure_mode.setChecked(False);self.assertIsNone(window.canvas.preview_mask)
                window.measurement_panel.measure_mode.setChecked(True);window.tools.setCurrentText('Кисть')
                self.assertFalse(window.measurement_panel.measure_mode.isChecked());np.testing.assert_array_equal(window.canvas.state['mask'],mask)
            finally:window.dirty=False;window.close();os.environ.pop('ECHO_AI_GUI_SETTINGS',None)

    def test_video_render_normalizes_each_new_prediction_but_never_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);window=SequenceViewer(root);mask=self.mask();reference=mask.copy()
            class Media:
                path=root/'video.mp4';fps=25
            window.media=Media();window.image=np.zeros((*mask.shape,3),np.uint8);window.reference=reference
            try:
                window.result=dict(mask=mask);window.measurement_panel.measure_mode.setChecked(True);window.render()
                np.testing.assert_array_equal(window.result['mask'],mask);np.testing.assert_array_equal(window.reference,reference)
                self.assertEqual(window.measurement_panel.processed[49,6],0)
                second=np.zeros_like(mask);second[30:50,30:50]=4
                window.index=1;window.result=dict(mask=second);window.render()
                self.assertEqual(window.measurement_panel.context['frame_index'],1)
                self.assertFalse((window.measurement_panel.processed==1).any());self.assertTrue((window.measurement_panel.processed==4).any())
            finally:window.media=None;window.close()


if __name__=='__main__':unittest.main()
