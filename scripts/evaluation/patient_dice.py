"""Offline aggregate evaluation of paired native-resolution masks; no patient IDs in output."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def class_dice(truth, prediction, label):
    a, b = truth == label, prediction == label
    denominator = np.count_nonzero(a) + np.count_nonzero(b)
    # Both empty contributes no information about ability to segment this class.
    return None if denominator == 0 else float(2 * np.count_nonzero(a & b) / denominator)


def mask(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path.suffix != '.npy':
        raise ValueError('Mask must be a .npy file inside manifest directory')
    data = np.load(path, allow_pickle=False)
    if data.ndim != 2 or not data.size or data.dtype.kind not in 'iu' or not np.isin(data, range(5)).all():
        raise ValueError('Expected nonempty 2D integer mask with labels 0..4')
    return data


def evaluate(manifest, root):
    rows = manifest['rows']
    splits = defaultdict(set)
    seen = set()
    scores = defaultdict(lambda: defaultdict(list))
    support = defaultdict(lambda: dict(frames=0, both_empty=0, nonempty=0))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Manifest must contain rows')
    for row in rows:
        patient, split = row['patient_id'], row['split']
        if not isinstance(patient, str) or not patient.strip() or split not in ('training', 'validation', 'test'):
            raise ValueError('Explicit patient ID and known split required')
        splits[split].add(patient)
    roles = ('training', 'validation', 'test')
    for i, first in enumerate(roles):
        for second in roles[i+1:]:
            if splits[first] & splits[second]:
                raise ValueError('Patient appears in more than one split')
    for row in rows:
        if row['split'] != 'test':
            continue
        patient, view, frame = row['patient_id'], row['view'], row['frame_id']
        if not isinstance(view, str) or not view.strip() or not isinstance(frame, str) or not frame.strip():
            raise ValueError('Explicit view and frame identity required')
        key = patient, view, frame
        if key in seen:
            raise ValueError('Duplicate test frame')
        seen.add(key)
        labels = row['annotated_classes']
        if not isinstance(labels, list) or not labels or any(type(x) is not int or x not in range(1,5) for x in labels) or len(set(labels)) != len(labels):
            raise ValueError('Explicit annotated class list in 1..4 required')
        truth, pred = mask(root, row['truth']), mask(root, row['prediction'])
        if truth.shape != pred.shape:
            raise ValueError('Truth and prediction shapes differ')
        if set(np.unique(truth)) - {0, *labels}:
            raise ValueError('Truth has labels absent from annotated_classes')
        for label in labels:
            table_key = (view, label)
            count = support[table_key]
            count['frames'] += 1
            value = class_dice(truth, pred, label)
            if value is None:
                count['both_empty'] += 1
            else:
                count['nonempty'] += 1
                scores[table_key][patient].append(value)
    if not seen:
        raise ValueError('No test frames')
    table = []
    for (view, label), count in sorted(support.items()):
        values = [float(np.mean(v)) for v in scores[(view,label)].values()]
        table.append(dict(view=view, class_id=label, patients=len(values), **count,
                          mean_dice=float(np.mean(values)) if values else None,
                          std_dice=float(np.std(values, ddof=0)) if values else None,
                          min_dice=min(values) if values else None,
                          max_dice=max(values) if values else None))
    return dict(schema_version=1, split_patient_counts={s:len(splits[s]) for s in roles},
                split_overlap='none within supplied manifest',
                checkpoint_training_independence='unknown: supplied manifest split does not establish checkpoint history',
                empty_policy='both empty excluded; exactly one empty scores zero; unannotated classes ignored',
                averaging='frame Dice averaged within patient, then patients weighted equally by view/class',
                test_frames=len(seen), table=table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(json.loads(args.manifest.read_text(encoding='utf-8')), args.manifest.parent)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
