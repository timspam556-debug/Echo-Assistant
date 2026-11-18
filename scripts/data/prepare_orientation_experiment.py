"""Freeze accepted, corrected A4C masks; no GT-based rotation of validation inputs."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixel_key(image):
    values = image
    if np.issubdtype(values.dtype, np.floating) and values.max() <= 1.001:
        values = values * 255
    values = np.rint(values).clip(0, 255).astype('uint8')
    return hashlib.sha256(str(values.shape).encode() + values.tobytes()).hexdigest()


def prepare(archive, output, background_source=None):
    samples = []
    seen = set()
    groups = {}
    with zipfile.ZipFile(archive) as z:
        metadata = json.loads(z.read('source_metadata.json'))
        rows = list(csv.DictReader(io.StringIO(z.read('manifest.csv').decode('utf-8-sig'))))
        for export in rows:
            if export.get('status') != 'accepted':
                continue
            key = export['sample_path'].removeprefix('samples/')
            row = dict(metadata[key])
            # This controlled reference is defined for this acquisition/view only.
            if row.get('domain') != 'CardiacUDC' or '-4_image.nii' not in row.get('source_image', ''):
                raise ValueError('Not a confirmed reference A4C acquisition: ' + key)
            split = row.get('original_split', row['split'])
            if split not in ('training', 'validation'):
                raise ValueError('Unknown original split')
            with np.load(io.BytesIO(z.read(export['sample_path'])), allow_pickle=False) as data:
                image, mask = data['image'].copy(), data['mask'].copy()
            if (image.ndim != 2 or image.shape != mask.shape or not np.isfinite(image).all()
                    or not np.isin(mask, range(5)).all() or not mask.any()):
                raise ValueError('Invalid arrays')
            digest = pixel_key(image)
            if digest in seen:
                raise ValueError('Duplicate image')
            seen.add(digest)
            if groups.setdefault(row['patient_id'], split) != split:
                raise ValueError('Patient leakage')
            row.update(split=split, quality_decision='good', review_status='accepted',
                       pixel_sha256=digest, canonical_reference='original_CardiacUDC_A4C',
                       original_archive_sample=export['sample_path'])
            samples.append((row, image, mask))
    if not all(any(r['split'] == s for r, _, _ in samples) for s in ('training', 'validation')):
        raise ValueError('Need nonempty train and validation')
    if background_source:
        with (background_source / 'background_validation.csv').open(encoding='utf-8-sig') as f:
            for source in csv.DictReader(f):
                path = (background_source / source['sample_path']).resolve()
                if not path.is_relative_to(background_source.resolve()) or sha(path) != source['file_sha256']:
                    raise ValueError('Invalid background sample')
                with np.load(path, allow_pickle=False) as data:
                    image, mask = data['image'].copy(), data['mask'].copy()
                if mask.any():
                    raise ValueError('Background holdout is not empty')
                digest = pixel_key(image)
                if digest in seen or source['patient_id'] in groups:
                    raise ValueError('Background leakage')
                seen.add(digest)
                row = dict(source)
                row.update(split='background_validation', quality_decision='good', pixel_sha256=digest)
                samples.append((row, image, mask))
    output.mkdir(exist_ok=False)
    (output / 'samples').mkdir()
    rows = []
    for row, image, mask in samples:
        path = output / 'samples' / (row['pixel_sha256'] + '.npz')
        np.savez_compressed(path, image=image, mask=mask.astype('uint8'))
        row.update(sample_path=path.relative_to(output).as_posix(), file_sha256=sha(path))
        rows.append(row)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    for split in sorted({row['split'] for row in rows}):
        with (output / (split + '.csv')).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(row for row in rows if row['split'] == split)
    from collections import Counter
    report = dict(archive=str(archive), archive_sha256=sha(archive),
                  counts=dict(Counter(row['split'] for row in rows)),
                  domains=dict(Counter(row['domain'] for row in rows)),
                  reference='Original CardiacUDC A4C acquisition orientation; classes never remapped.',
                  validation='Fixed original inputs plus a deterministic 180-degree stress test. No mask enters orientation inference.',
                  limitations='Small reused holdout. Corrected frames are currently CardiacUDC only; transfer to other datasets remains unproven.')
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--background-source', type=Path)
    args = p.parse_args()
    print(json.dumps(prepare(args.archive, args.output, args.background_source), indent=2))
