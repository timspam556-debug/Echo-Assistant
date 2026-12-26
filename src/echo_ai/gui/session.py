"""Transactional workbench sessions. Loading never mutates the active GUI."""
import copy
import hashlib
import json
import os
from numbers import Integral, Real
from collections.abc import MutableMapping
from pathlib import Path

import numpy as np

from .media import Media


def _json(text):
    def reject(value):
        raise ValueError(f'Неконечное число в JSON: {value}')
    return json.loads(text, parse_constant=reject)


def _integer(value, description):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(description)
    return int(value)


def _spacing(value):
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, Real)
                   or not np.isfinite(v) or v <= 0 for v in value)):
        raise ValueError('Некорректная калибровка')
    return [float(v) for v in value]


def _point(value, shape):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('Некорректные координаты разметки')
    if any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) for v in value):
        raise ValueError('Некорректные координаты разметки')
    x, y = value
    if not 0 <= x < shape[1] or not 0 <= y < shape[0]:
        raise ValueError('Точка разметки находится за пределами кадра')


def _state(metadata, mask, shape):
    if not isinstance(metadata, dict):
        raise ValueError('Некорректные метаданные кадра')
    a = np.asarray(mask)
    if a.ndim != 2 or a.shape != tuple(shape) or not np.isin(a, range(5)).all():
        raise ValueError('Размер или классы маски не совпадают с исходным кадром')
    state = copy.deepcopy(metadata)
    for key in ('lines', 'markers', 'phase', 'view', 'model', 'edited'):
        if key not in state:
            raise ValueError(f'В кадре отсутствует поле {key}')
    if not isinstance(state['lines'], list) or not isinstance(state['markers'], list):
        raise ValueError('Некорректная разметка кадра')
    for line in state['lines']:
        if not isinstance(line, list) or len(line) != 2:
            raise ValueError('Отрезок должен содержать две точки')
        for point in line:
            _point(point, shape)
    for marker in state['markers']:
        if not isinstance(marker, dict) or not isinstance(marker.get('text'), str):
            raise ValueError('Некорректная метка кадра')
        _point(marker.get('point'), shape)
    if not isinstance(state['phase'], str) or not isinstance(state['view'], str):
        raise ValueError('Некорректные метки кадра')
    if state['model'] is not None and not isinstance(state['model'], dict):
        raise ValueError('Некорректное описание модели')
    if not isinstance(state['edited'], bool):
        raise ValueError('Некорректный статус правок')
    threshold = state.setdefault('threshold', .5)
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Некорректный порог модели')
    if not isinstance(state.setdefault('largest_component', False), bool):
        raise ValueError('Некорректный флаг фильтрации')
    if not isinstance(state.setdefault('component_stats', {}), dict):
        raise ValueError('Некорректные сведения о фильтрации')
    # Keep only state fields; source/export metadata belongs to the manifest.
    result = {key: state[key] for key in ('lines', 'markers', 'phase', 'view', 'model',
              'edited', 'threshold', 'largest_component', 'component_stats')}
    result['mask'] = a.astype(np.uint8, copy=True)
    return result


def _report(report, media):
    if not isinstance(report, dict) or report.get('schema_version') != 1:
        raise ValueError('Неизвестная версия работы')
    report['spacing_mm'] = _spacing(report.get('spacing_mm'))
    span = report.get('range_inclusive')
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        raise ValueError('Некорректный диапазон')
    start, end = [_integer(v, 'Некорректный диапазон') for v in span]
    if not 0 <= start <= end < media.count:
        raise ValueError('Диапазон выходит за пределы исходного файла')
    current = _integer(report.get('current_frame', start), 'Некорректный текущий кадр')
    if not start <= current <= end:
        raise ValueError('Текущий кадр вне сохранённого диапазона')
    report['current_frame'] = current
    fps = report.get('playback_fps', 25)
    if isinstance(fps, bool) or not isinstance(fps, Real) or not np.isfinite(fps) or not 1 <= fps <= 120:
        raise ValueError('Некорректная скорость воспроизведения')
    if not isinstance(report.get('events', []), list):
        raise ValueError('Некорректный журнал действий')
    if not isinstance(report.get('calibration', 'unknown'), str):
        raise ValueError('Некорректный источник калибровки')
    if report.get('reference_class') not in (None, 1, 2, 3, 4):
        raise ValueError('Некорректный класс эталона')


def _signature(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def source_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class LazyStates(MutableMapping):
    """Validated snapshot entries are read on demand; edited frames stay in memory.

    The GUI explicitly assigns a state on every edit. Source snapshot files
    must remain available; changed files are rejected rather than silently used.
    """
    def __init__(self):
        self.entries = {}
        self.edits = {}

    def __getitem__(self, index):
        if index in self.edits:
            return self.edits[index]
        path, shape, signature = self.entries[index]
        if _signature(path) != signature:
            raise ValueError(f'Сохранённый кадр {index} изменён после открытия')
        with np.load(path, allow_pickle=False) as data:
            return _state(_json(str(data['metadata_json'].item())), data['mask'], shape)

    def __setitem__(self, index, state):
        self.edits[index] = state

    def __delitem__(self, index):
        if index not in self:
            raise KeyError(index)
        self.edits.pop(index, None)
        self.entries.pop(index, None)

    def __iter__(self):
        return iter(self.entries.keys() | self.edits.keys())

    def __len__(self):
        return len(self.entries.keys() | self.edits.keys())

    def __contains__(self, index):
        return index in self.entries or index in self.edits


def load_session(path, source_override=None, lazy=False):
    """Validate all files before returning detached states for GUI installation.

    Relocation is explicit and uses SHA-256 for new snapshots, or the legacy size/mtime signature.
    No reader or writable handle to the source survives this call.
    """
    path = Path(path).resolve()
    report = _json(path.read_text(encoding='utf-8-sig'))
    if not isinstance(report, dict) or report.get('schema_version') != 1:
        raise ValueError('Неизвестная версия работы')
    if not isinstance(report.get('source'), str):
        raise ValueError('В работе не указан исходный файл')
    source = Path(source_override or report['source']).resolve()
    if not source.is_file():
        raise ValueError(f'Исходный файл не найден: {source}. Укажите перенесённый исходник или откройте NPZ отдельно.')
    original_signature = report.get('source_signature')
    actual_signature = _signature(source)
    digest = report.get('source_sha256')
    if (digest is not None and digest != source_digest(source)) or (digest is None and original_signature != actual_signature):
        raise ValueError('Исходный файл изменён: размер или время изменения не совпадают с сохранённой работой.')
    axis = _integer(report.get('nifti_axis', 2), 'Некорректная ось кадров')
    if axis not in (0, 1, 2):
        raise ValueError('Некорректная ось кадров')
    rows = report.get('frames')
    if not isinstance(rows, list) or not rows:
        raise ValueError('В работе нет сохранённых кадров')
    media = Media(source, axis)
    states, references, files = (LazyStates() if lazy else {}), {}, set()
    try:
        _report(report, media)
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get('file'), str):
                raise ValueError('Некорректное описание сохранённого кадра')
            index = _integer(row.get('frame_index'), 'Некорректный номер кадра')
            if index in states or not 0 <= index < media.count:
                raise ValueError('Повторяющийся номер кадра или номер вне исходного файла')
            sample = (path.parent / row['file']).resolve()
            if not sample.is_relative_to(path.parent) or sample in files:
                raise ValueError('Путь кадра за пределами папки работы или повторяется')
            files.add(sample)
            image = media.frame(index)
            with np.load(sample, allow_pickle=False) as data:
                metadata = _json(str(data['metadata_json'].item()))
                if metadata.get('frame_index') != index:
                    raise ValueError('Номер кадра в NPZ не совпадает с манифестом')
                saved_image = data['image']
                if saved_image.shape != image.shape or not np.isfinite(saved_image).all() or not np.array_equal(saved_image, image):
                    raise ValueError('Некорректный сохранённый снимок')
                state = _state(metadata, data['mask'], image.shape[:2])
                if lazy:
                    states.entries[index] = (sample, image.shape[:2], _signature(sample))
                else:
                    states[index] = state
                if 'reference_mask' in data:
                    ref = data['reference_mask']
                    if ref.shape != image.shape[:2] or not np.isin(ref, [0, 1]).all():
                        raise ValueError('Некорректная эталонная маска')
                    references[index] = ref.astype(np.uint8, copy=True)
                    references[index].setflags(write=False)
        if actual_signature != _signature(source):
            raise ValueError('Исходный файл изменился во время проверки')
    finally:
        media.close()
    report['source'] = str(source)
    report['source_signature'] = actual_signature
    return {'report': report, 'states': states, 'references': references}


def save_session(out_dir, media, states, report_base, references=None):
    """Write a NEW snapshot directory, committing session.json only at the end.

    Failure leaves an incomplete directory without a valid manifest; existing
    snapshots and the source are never overwritten. Returns the manifest path.
    """
    out = Path(out_dir)
    source = Path(media.path).resolve()
    signature = _signature(source)
    if getattr(media, "source_signature", signature) != signature:
        raise ValueError("Исходный файл изменён после открытия; сохранение отменено")
    report = copy.deepcopy(report_base)
    report.update(schema_version=1, source=str(source), source_signature=signature,
                  nifti_axis=getattr(media, 'axis', 2), source_fps=media.fps,
                  source_sha256=source_digest(source))
    _report(report, media)
    if not states:
        raise ValueError('Нет кадров для сохранения')
    # Validate state metadata and JSON before creating output files.
    prepared = []
    for index in sorted(states):
        state = states[index]
        index = _integer(index, 'Некорректный номер кадра')
        if not 0 <= index < media.count:
            raise ValueError('Номер кадра вне исходного файла')
        mask = np.asarray(state['mask'])
        metadata = {k: v for k, v in state.items() if k != 'mask'}
        clean = _state(metadata, mask, mask.shape)
        metadata = {k: v for k, v in clean.items() if k != 'mask'}
        metadata.update(source=str(source), frame_index=index,
                        spacing_mm=report.get('spacing_mm'), calibration=report.get('calibration', 'unknown'),
                        timestamp_seconds=index/media.fps if media.fps else None)
        ref = (references or {}).get(index)
        if ref is not None:
            ref = np.asarray(ref)
            if ref.shape != mask.shape or not np.isin(ref, [0, 1]).all():
                raise ValueError('Некорректная эталонная маска')
            metadata.update(reference_source=report.get('reference_source'), reference_structure='LV cavity')
        encoded = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
        prepared.append((index, encoded, metadata, ref))
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    out.mkdir(parents=False, exist_ok=False)
    frames = []
    for index, encoded, metadata, ref in prepared:
        mask = np.asarray(states[index]['mask'], dtype=np.uint8)
        image = media.frame(index)
        if mask.shape != image.shape[:2] or not np.isfinite(image).all():
            raise ValueError('Размер маски не совпадает с исходным кадром')
        name = f'frame_{index:06d}.npz'
        extra = {} if ref is None else {'reference_mask': ref.astype(np.uint8)}
        np.savez_compressed(out/name, image=image, mask=mask,
                            metadata_json=np.array(encoded), **extra)
        frames.append({'file': name, **metadata})
    if signature != _signature(source):
        raise ValueError('Исходный файл изменился во время сохранения')
    report['frames'] = frames
    temporary = out/'session.json.tmp'
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    manifest = out/'session.json'
    os.replace(temporary, manifest)
    return manifest
