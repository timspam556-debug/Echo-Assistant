"""Bounded-frame-memory batch inference into an independent, recoverable session.

No viewer state is accessed and existing annotations are never replaced.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import numpy as np

from .media import Media
from .session import source_digest
from .measurement import checked_mask, spacing_values
from echo_ai.temporal_context import causal_indices


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_sample(path, image, mask, metadata):
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, image=image, mask=mask,
                                metadata_json=np.array(json.dumps(metadata, ensure_ascii=False, allow_nan=False)))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_batch(source, checkpoint, output_root, start=0, end=None, nifti_axis=2,
              spacing=None, cancelled=None, progress=None, media_factory=Media,
              segmenter_factory=None):
    """Return ``(session_path, manifest)``; preserve completed frames on cancellation/error.

    Errors before the output folder exists raise; inference errors return status ``failed``.
    ``progress(done, total, frame_index)`` is called after a sample is committed.
    ``cancelled()`` is polled between frames, never interrupts a model kernel.
    One independent reader and one fixed model revision are owned by this invocation.
    """
    if segmenter_factory is None:
        from .inference import Segmenter
        segmenter_factory = Segmenter
    source, checkpoint = Path(source).resolve(), Path(checkpoint).resolve()
    if not source.is_file():
        raise ValueError('Выберите существующий исходный файл.')
    if not checkpoint.is_file():
        raise ValueError('Выберите существующий файл весов модели.')
    if nifti_axis not in (0, 1, 2):
        raise ValueError('Ось NIfTI должна быть 0, 1 или 2.')
    if isinstance(start, bool) or not isinstance(start, (int, np.integer)):
        raise ValueError('Начало диапазона должно быть целым номером кадра.')
    if end is not None and (isinstance(end, bool) or not isinstance(end, (int, np.integer))):
        raise ValueError('Конец диапазона должен быть целым номером кадра.')
    if spacing is not None:
        spacing = spacing_values(spacing)
    stat = source.stat()
    source_signature = [stat.st_size, stat.st_mtime_ns]
    media = media_factory(source, nifti_axis)
    try:
        end = media.count - 1 if end is None else int(end)
        if not 0 <= start <= end < media.count:
            raise ValueError('Диапазон кадров выходит за пределы исходного файла.')
        inherited = spacing is None
        spacing = spacing if spacing is not None else media.spacing
        if spacing is not None:
            spacing = spacing_values(spacing)
        root = Path(output_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        output = root / ('echo_batch_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8])
        output.mkdir(exist_ok=False)
        session = output / 'session.json'
        report = dict(schema_version=1, source=str(source), source_signature=source_signature, source_sha256=source_digest(source),
                      nifti_axis=nifti_axis, reference_source=None, reference_class=None,
                      range_inclusive=[int(start), end], requested_range_inclusive=[int(start), end],
                      source_fps=float(media.fps), playback_fps=max(1., min(120., float(media.fps or 25))),
                      spacing_mm=list(spacing) if spacing else None,
                      calibration=('imported' if inherited else 'manual') if spacing else 'unknown',
                      frames=[], events=[], batch_status='running',
                      checkpoint=str(checkpoint), started_at=datetime.now(timezone.utc).isoformat(),
                      note='Автоматическая предразметка. Исходные данные и правки других сессий не изменены. '
                           'Результаты требуют проверки; автоматического обезличивания нет.')
        _atomic_json(session, report)
        total = end - start + 1
        cancelled = cancelled or (lambda: False)
        try:
            model = None if cancelled() else segmenter_factory(checkpoint)
            if model is not None:
                report['model'] = dict(model.info)
                report['checkpoint_signature'] = list(getattr(model, 'signature', []))
            for index in range(start, end + 1):
                if cancelled():
                    report['batch_status'] = 'cancelled'
                    break
                image = media.frame(index)
                if model.temporal and media.is_sequence and media.count > 1:
                    context_indices = causal_indices(index, model.sequence_length, model.frame_stride)
                    result = model.predict_sequence(media.context(index, model.sequence_length, model.frame_stride),
                                                    return_probabilities=True, return_controls=False)
                    mode = 'causal_sequence'
                else:
                    result = model.predict(image, return_probabilities=True)
                    context_indices = [index] * (model.sequence_length if model.temporal else 1)
                    mode = 'repeated_frame' if model.temporal else 'single_frame'
                mask = checked_mask(result['mask'])
                if mask.shape != image.shape[:2]:
                    raise ValueError(f'Размер предсказания не совпадает с кадром {index}.')
                model_info = dict(model.info, context_indices=context_indices, input_mode=mode,
                                  history_available=len(set(context_indices)) > 1)
                if 'uncertainty' in result:
                    model_info['uncertainty'] = dict(result['uncertainty'])
                metadata = dict(source=str(source), frame_index=index, spacing_mm=report['spacing_mm'],
                                calibration=report['calibration'],
                                timestamp_seconds=index / media.fps if media.fps else None,
                                lines=[], markers=[], phase='Не задана', view='Не задана',
                                model=model_info, edited=False, threshold=float(model.threshold),
                                largest_component=False, component_stats={})
                filename = f'frame_{index:06d}.npz'
                _atomic_sample(output / filename, image, mask, metadata)
                report['frames'].append(dict(file=filename, **metadata))
                # The manifest never references a partially written sample.
                report['range_inclusive'] = [int(start), index]
                _atomic_json(session, report)
                if progress:
                    progress(len(report['frames']), total, index)
            else:
                report['batch_status'] = 'completed'
            current = source.stat()
            if [current.st_size, current.st_mtime_ns] != source_signature:
                raise ValueError('Исходный файл изменился во время обработки. Проверьте сохранённые кадры отдельно.')
        except Exception as exc:
            report['batch_status'] = 'failed'
            report['error'] = str(exc)
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        report['events'].append(dict(action='batch_segmentation', status=report['batch_status'],
                                     completed_frames=len(report['frames']), requested_frames=total,
                                     timestamp=report['finished_at']))
        _atomic_json(session, report)
        return session, report
    finally:
        media.close()
