import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from patient_dice import class_dice, evaluate


class PatientDiceTests(unittest.TestCase):
    def test_overlap_empty_and_absent(self):
        a = np.array([[1, 0], [0, 0]])
        b = np.array([[0, 1], [0, 0]])
        z = np.zeros_like(a)
        self.assertEqual(class_dice(a, a, 1), 1.)
        self.assertEqual(class_dice(a, b, 1), 0.)
        self.assertEqual(class_dice(a, z, 1), 0.)
        self.assertEqual(class_dice(z, a, 1), 0.)
        self.assertIsNone(class_dice(z, z, 1))

    def test_equal_patient_weight_and_no_patient_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = np.array([[1, 0], [0, 0]])
            np.save(root/'a.npy', a)
            np.save(root/'z.npy', np.zeros_like(a))
            def row(patient, frame, prediction):
                return dict(patient_id=patient, split='test', frame_id=frame, view='synthetic', truth='a.npy', prediction=prediction, annotated_classes=[1, 2])
            rows = [dict(patient_id='TRAIN', split='training'), dict(patient_id='VAL', split='validation'), row('AA', '0', 'a.npy'), row('AA', '1', 'a.npy'), row('BB', '0', 'z.npy')]
            result = evaluate({'rows':rows}, root)
            one, two = result['table']
            self.assertEqual((one['mean_dice'], one['std_dice'], one['patients']), (.5, .5, 2))
            self.assertEqual(two['both_empty'], 3)
            self.assertIsNone(two['mean_dice'])
            self.assertEqual(result['split_patient_counts'], dict(training=1, validation=1, test=2))
            self.assertNotIn('AA', json.dumps(result))
            with self.assertRaisesRegex(ValueError, 'more than one split'):
                evaluate({'rows':rows+[dict(patient_id='AA',split='training')]}, root)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                evaluate({'rows':rows+[rows[-1]]}, root)
            with self.assertRaises(ValueError):
                evaluate({'rows':[dict(rows[-1], annotated_classes=[2])]}, root)


if __name__ == '__main__':
    unittest.main()
