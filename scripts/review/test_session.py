"""Persistence failure and round-trip tests with actual temporary source files."""
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from echo_ai.gui.media import Media
from echo_ai.gui.session import load_session, save_session


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.source = self.base/'source.png'
        image = np.zeros((24, 32, 3), np.uint8)
        image[4:15, 3:21] = [80, 120, 200]
        cv2.imencode('.png', image)[1].tofile(self.source)
        self.media = Media(self.source)
        mask = np.zeros((24, 32), np.uint8)
        mask[4:15, 3:21] = 1
        self.states = {0: dict(mask=mask, lines=[[[2., 3.], [8., 9.]]],
                        markers=[dict(point=[5., 6.], text='test')],
                        phase='Не задана', view='Не задана', model={'name':'test'}, edited=True)}
        self.report = dict(range_inclusive=[0, 0], playback_fps=25,
                           spacing_mm=[.5, .25], calibration='manual', events=[])

    def tearDown(self):
        self.media.close()
        self.temp.cleanup()

    def save(self):
        return save_session(self.base/'saved', self.media, self.states, self.report,
                            {0: self.states[0]['mask']})

    def mutate_report(self, path, change):
        report = json.loads(path.read_text(encoding='utf-8'))
        change(report)
        path.write_text(json.dumps(report), encoding='utf-8')

    def mutate_npz(self, path, change):
        frame = path.parent/'frame_000000.npz'
        with np.load(frame, allow_pickle=False) as data:
            contents = {key: data[key].copy() for key in data.files}
        change(contents)
        np.savez_compressed(frame, **contents)

    def test_roundtrip_preserves_source_states_and_references(self):
        source = self.source.read_bytes()
        path = self.save()
        result = load_session(path)
        state = result['states'][0]
        np.testing.assert_array_equal(state['mask'], self.states[0]['mask'])
        self.assertEqual(state['markers'], self.states[0]['markers'])
        self.assertEqual(state['lines'], self.states[0]['lines'])
        self.assertEqual(result['report']['spacing_mm'], [.5, .25])
        self.assertEqual(self.source.read_bytes(), source)
        self.assertFalse(result['references'][0].flags.writeable)
        state['mask'][:] = 0
        self.assertTrue(self.states[0]['mask'].any())
        self.assertFalse((path.parent/'session.json.tmp').exists())

    def test_existing_snapshot_cannot_be_overwritten(self):
        path = self.save()
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            save_session(path.parent, self.media, self.states, self.report)
        self.assertEqual(path.read_bytes(), original)

    def test_no_manifest_on_partial_save(self):
        with patch.object(self.media, 'frame', side_effect=ValueError('broken source')):
            with self.assertRaisesRegex(ValueError, 'broken source'):
                self.save()
        self.assertFalse((self.base/'saved'/'session.json').exists())

    def test_out_of_bounds_coordinates_fail_before_directory_created(self):
        self.states[0]['markers'][0]['point'] = [32., 0.]
        with self.assertRaises(ValueError):
            self.save()
        self.assertFalse((self.base/'saved').exists())

    def test_external_frame_path_and_duplicate_indices_rejected(self):
        path = self.save()
        original = path.read_bytes()
        self.mutate_report(path, lambda r:r['frames'][0].update(file='../source.png'))
        with self.assertRaisesRegex(ValueError, 'за пределами'):
            load_session(path)
        path.write_bytes(original)
        self.mutate_report(path, lambda r:r['frames'].append(copy.deepcopy(r['frames'][0])))
        with self.assertRaisesRegex(ValueError, 'Повторяющийся'):
            load_session(path)

    def test_source_signature_and_missing_source_rejected(self):
        path = self.save()
        original = self.source.read_bytes()
        self.source.write_bytes(original+b'changed')
        with self.assertRaisesRegex(ValueError, 'изменён'):
            load_session(path)
        self.source.unlink()
        with self.assertRaisesRegex(ValueError, 'не найден'):
            load_session(path)

    def test_relocation_requires_matching_signature(self):
        path = self.save()
        relocated = self.base/'renamed.png'
        shutil.copy2(self.source, relocated)
        self.source.unlink()
        result = load_session(path, source_override=relocated)
        self.assertEqual(result['report']['source'], str(relocated.resolve()))
        relocated.write_bytes(relocated.read_bytes()+b'x')
        with self.assertRaises(ValueError):
            load_session(path, source_override=relocated)

    def test_corrupt_state_is_rejected_and_reader_closed(self):
        path = self.save()
        self.mutate_npz(path, lambda d:d.update(mask=np.zeros((1, 1), np.uint8)))
        with patch('echo_ai.gui.session.Media', wraps=Media) as constructor:
            # Validate failure using real Media and an explicit close spy.
            candidate = Media(self.source)
            candidate.close = unittest.mock.Mock(wraps=candidate.close)
            constructor.return_value = candidate
            constructor.side_effect = None
            with self.assertRaises(ValueError):
                load_session(path)
            candidate.close.assert_called_once()

    def test_mismatched_metadata_index_and_nonfinite_coordinates_rejected(self):
        path = self.save()
        frame = path.parent/'frame_000000.npz'
        original = frame.read_bytes()
        def wrong_index(data):
            meta = json.loads(str(data['metadata_json'].item()))
            meta['frame_index'] = 1
            data['metadata_json'] = np.array(json.dumps(meta))
        self.mutate_npz(path, wrong_index)
        with self.assertRaises(ValueError):
            load_session(path)
        frame.write_bytes(original)
        def nonfinite(data):
            meta = json.loads(str(data['metadata_json'].item()))
            meta['lines'][0][0][0] = float('nan')
            data['metadata_json'] = np.array(json.dumps(meta))
        self.mutate_npz(path, nonfinite)
        with self.assertRaisesRegex(ValueError, 'Неконечное'):
            load_session(path)

    def test_lazy_snapshot_and_edits(self):
        path = self.save()
        states = load_session(path, lazy=True)['states']
        self.assertFalse(states.edits)
        value = states[0]
        value['mask'][:] = 0
        states[0] = value
        self.assertFalse(states[0]['mask'].any())
        again = load_session(path, lazy=True)['states']
        self.assertTrue(again[0]['mask'].any())
        sample = path.parent/'frame_000000.npz'
        sample.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'изменён'):
            again[0]

    def test_relocation_different_mtime_same_content(self):
        path = self.save()
        relocated = self.base/'relocated.png'
        shutil.copyfile(self.source, relocated)
        os.utime(relocated, (1, 1))
        self.source.unlink()
        self.assertEqual(load_session(path, source_override=relocated)['report']['source'], str(relocated))

    def test_invalid_calibration_range_and_frame_type_rejected(self):
        path = self.save()
        original = path.read_bytes()
        for mutation in (lambda r:r.update(spacing_mm=[0, 1]),
                         lambda r:r.update(range_inclusive=[0, 1]),
                         lambda r:r['frames'][0].update(frame_index=True)):
            path.write_bytes(original)
            self.mutate_report(path, mutation)
            with self.assertRaises(ValueError):
                load_session(path)


if __name__ == '__main__':
    unittest.main()
