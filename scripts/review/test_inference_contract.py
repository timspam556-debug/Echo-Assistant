"""CPU contract checks use synthetic random weights, not model-quality evaluation."""
import copy
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from echo_ai.gui.inference import Segmenter
from echo_ai.models import UNet
from echo_ai.temporal import TemporalUNet


class InferenceContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'weights.pt'
        torch.manual_seed(7)
        self.saved = dict(model_state_dict=UNet(out_channels=1, base_channels=2).state_dict(),
                          config=dict(image_size=32), epoch=3)

    def load(self, saved=None):
        torch.save(self.saved if saved is None else saved, self.path)
        return Segmenter(self.path)

    def test_hash_and_unknown_labels_without_implicit_anatomy(self):
        model = self.load()
        self.assertEqual(model.info['checkpoint_sha256'], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(model.info['class_mapping_status'], 'unknown')
        self.assertEqual(model.info['class_labels'], {0: 'class 0', 1: 'class 1'})
        first = model.info['checkpoint_sha256']
        self.saved['epoch'] = 4
        self.assertNotEqual(first, self.load().info['checkpoint_sha256'])

    def test_declared_binary_and_multiclass_semantics(self):
        self.saved['config']['target'] = 'LV cavity'
        self.assertEqual(self.load().info['class_labels'][1], 'LV cavity')
        self.saved['model_state_dict'] = UNet(out_channels=5, base_channels=2).state_dict()
        self.saved['config'] = dict(image_size=32, label_mapping='0 background, 1 LV, 2 LA, 3 RA, 4 RV')
        model = self.load()
        self.assertEqual(model.info['class_labels'], {0: 'background', 1: 'LV', 2: 'LA', 3: 'RA', 4: 'RV'})
        self.assertEqual(model.info['class_mapping_status'], 'declared')
        result = model.predict(np.arange(19 * 37).reshape(19, 37), return_probabilities=True)
        self.assertIsNone(result['probabilities'])  # Preserve the old binary-probability interface.
        self.assertEqual(result['mask'].shape, (19, 37))
        self.assertEqual(result['confidence'].shape, (19, 37))
        self.assertTrue(np.isfinite(result['confidence']).all())
        self.assertFalse(result['confidence_calibrated'])

    def test_reject_ambiguous_label_declarations(self):
        for declaration in ({1: 'LV'}, '0 bg, 0 LV', ['bg'], {0: 'bg', 1: ''}, {0.0: 'bg', 1: 'LV'}):
            with self.subTest(declaration=declaration):
                self.saved['config']['class_labels'] = declaration
                with self.assertRaises(ValueError):
                    self.load()

    def test_unknown_architecture_fails_instead_of_loading_as_unet(self):
        self.saved['config']['architecture'] = 'unet_future_incompatible_v2'
        with self.assertRaisesRegex(ValueError, 'архитектура'):
            self.load()

    def test_finite_weights_and_valid_integer_configuration(self):
        original = copy.deepcopy(self.saved)
        self.saved['model_state_dict']['out.weight'][0, 0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'веса'):
            self.load()
        for invalid in (True, 32.5, '32', 0, 2048):
            with self.subTest(size=invalid):
                self.saved = copy.deepcopy(original)
                self.saved['config']['image_size'] = invalid
                with self.assertRaises(ValueError):
                    self.load()
        self.saved = copy.deepcopy(original)
        self.saved['config']['out_channels'] = 5
        with self.assertRaisesRegex(ValueError, 'out_channels'):
            self.load()

    def test_invalid_images_and_empty_sequence_have_clear_errors(self):
        model = self.load()
        invalid = [np.zeros((0, 3)), np.zeros((3, 0)), np.zeros((2, 3, 1)), np.zeros((2, 3, 5)),
                   np.array([['x']]), np.ones((3, 3), complex), np.full((3, 3), np.inf), np.array([1, 2])]
        for image in invalid:
            with self.subTest(shape=image.shape, dtype=image.dtype):
                with self.assertRaises(ValueError):
                    model.predict(image)
        with self.assertRaises(ValueError):
            model.predict_sequence([])

    def test_normalization_handles_extreme_finite_range_and_is_affine_invariant(self):
        model = self.load()
        source = np.arange(37 * 19, dtype=np.float64).reshape(37, 19)
        first, _ = model.prepare_frame(source)
        second, _ = model.prepare_frame(source * 20 - 700)
        self.assertTrue(torch.allclose(first, second, atol=1e-6))
        for dtype in (np.float32, np.float64):
            limit = np.finfo(dtype).max
            data = np.linspace(-1., 1., 32 * 32).reshape(32, 32) * limit
            tensor, _ = model.prepare_frame(data.astype(dtype))
            self.assertTrue(torch.isfinite(tensor).all())

    def test_binary_confidence_is_for_returned_label_and_entropy_is_bounded(self):
        model = self.load()
        model.threshold = .8
        _, geometry = model.prepare_frame(np.zeros((32, 32)))
        logits = torch.full((1, 1, 32, 32), float(np.log(.7 / .3)))
        result = model.restore(logits, geometry)
        self.assertFalse(result['mask'].any())
        np.testing.assert_allclose(result['confidence'], .3, atol=1e-6)
        np.testing.assert_allclose(result['probabilities'], .7, atol=1e-6)
        self.assertTrue(0 <= result['uncertainty']['mean_normalized_entropy'] <= 1)
        with self.assertRaisesRegex(ValueError, 'формы'):
            model.restore(torch.zeros((2, 1, 32, 32)), geometry)

    def test_temporal_controls_keep_uncertainty_and_metadata(self):
        temporal = TemporalUNet(base_channels=2, hidden_channels=3).eval()
        saved = dict(config=dict(architecture=temporal.architecture, hidden_channels=3, image_size=32,
                                 sequence_length=3, frame_stride=2),
                     model_state_dict=temporal.frame_model.state_dict(),
                     convlstm_state_dict=temporal.cell.state_dict(),
                     projection_state_dict=temporal.projection.state_dict())
        model = self.load(saved)
        result = model.predict_sequence([np.zeros((24, 31))] * 3, return_controls=True)
        self.assertEqual(set(result['controls']), {'temporal', 'single', 'repeated'})
        np.testing.assert_array_equal(result['mask'], result['controls']['temporal'])
        self.assertEqual(result['confidence'].shape, (24, 31))
        self.assertIn('uncertainty', result)
        for stride in (0, 1.5, True):
            saved['config']['frame_stride'] = stride
            with self.assertRaises(ValueError):
                self.load(saved)


if __name__ == '__main__':
    unittest.main()
