"""Local geometric report of explicitly selected working masks; no diagnosis."""
import base64
import html
import json
import tempfile
from pathlib import Path
import cv2
import numpy as np
from .measurement import measure_mask, mask_digest, spacing_values
from .media import distance, display_rgb


def _check_source(media):
    stat = Path(media.path).stat()
    if [stat.st_size, stat.st_mtime_ns] != list(media.source_signature):
        raise ValueError('Исходное исследование изменилось; отчёт не создан')


def build_report(media, states, spacing=None):
    if not states:
        raise ValueError('Нет сохранённых кадров для отчёта')
    spacing_values(spacing)
    _check_source(media)
    rows = []
    for index, state in sorted(states.items()):
        mask = state['mask']
        image = display_rgb(media.frame(index))
        if mask.shape != image.shape[:2]:
            raise ValueError(f'Размер маски кадра {index} не совпадает с изображением')
        model = state.get('model') or {}
        values = measure_mask(mask, spacing, model=model)
        # A compact image embedded in the report remains independent of file locations.
        rgb = image.copy()
        colors = [(54,201,107),(255,181,46),(57,138,255),(239,96,186)]
        for k, color in enumerate(colors, 1):
            selected = mask == k
            rgb[selected] = (.65*rgb[selected]+.35*np.asarray(color)).astype(np.uint8)
        scale = min(1., 640 / max(rgb.shape[:2]))
        if scale < 1:
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError('Не удалось подготовить изображение отчёта')
        rows.append(dict(frame_index=index, source=str(media.path),
                         mask_sha256=mask_digest(mask), model=model,
                         edited=bool(state.get('edited')), phase=state.get('phase'),
                         view=state.get('view'), measurements=values,
                         distances=[distance(line, spacing) for line in state.get('lines',[])],
                         markers=state.get('markers',[]),
                         image_png=base64.b64encode(png).decode('ascii')))
    _check_source(media)
    return dict(schema_version=1, source=str(media.path), spacing_mm=spacing,
                linear_unit='mm' if spacing else 'px', area_unit='mm²' if spacing else 'px²',
                status='research_working_results', normalization='working masks, no additional normalization',
                note='Рабочие результаты сегментации и геометрических измерений. '
                     'Клиническая точность не подтверждена. Исходные изображения могут содержать персональные данные.',
                frames=rows)


def report_html(document):
    esc = lambda value: html.escape(str(value))
    parts = ['<html><head><meta charset="utf-8"></head><body>',
             '<h1>Echo Assistant — результаты обработки</h1>',
             '<p>'+esc(document['note'])+'</p>',
             '<p>Источник: '+esc(document['source'])+'</p>',
             '<p>Масштаб X/Y, мм/px: '+esc(document['spacing_mm'] or 'не задан')+'</p>']
    for frame in document['frames']:
        parts += [f"<h2>Кадр {frame['frame_index']}</h2>",
                  '<p>Ручные правки: '+('да' if frame['edited'] else 'нет')+'</p>',
                  '<img width="480" src="data:image/png;base64,'+frame['image_png']+'">',
                  '<table border="1" cellspacing="0" cellpadding="5"><tr><th>Класс</th><th>Площадь, '+esc(document['area_unit'])+'</th><th>Периметр, '+esc(document['linear_unit'])+'</th><th>Областей</th></tr>']
        for row in frame['measurements']:
            parts.append(f"<tr><td>{esc(row['label'])}</td><td>{row['area']:.3f}</td><td>{row['perimeter']:.3f}</td><td>{row['regions']}</td></tr>")
        parts.append('</table><p>Периметр: сумма открытых сторон пикселей.</p>')
        for i, value in enumerate(frame['distances'],1):
            parts.append(f'<p>Отрезок {i}: {value:.3f} {esc(document["linear_unit"])}</p>')
        for marker in frame['markers']:
            parts.append('<p>Метка: '+esc(marker['text'])+'; координаты: '+esc(marker['point'])+'</p>')
        parts += ['<p>Маска SHA-256: '+esc(frame['mask_sha256'])+'</p>',
                  '<p>Модель: '+esc(json.dumps(frame['model'],ensure_ascii=False))+'</p>']
    return ''.join(parts)+ '</body></html>'


def export_report(path, document):
    """Write next to the target, replacing it only after successful export."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        _write_report(temporary, document)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_report(path, document):
    if path.suffix.lower() == '.json':
        path.write_text(json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    elif path.suffix.lower() == '.html':
        path.write_text(report_html(document),encoding='utf-8')
    elif path.suffix.lower() == '.pdf':
        from PySide6.QtGui import QTextDocument, QPageSize
        from PySide6.QtPrintSupport import QPrinter
        printer = QPrinter(QPrinter.PrinterMode.HighResolution)
        printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
        printer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        printer.setOutputFileName(str(path))
        text = QTextDocument()
        text.setHtml(report_html(document))
        text.print_(printer)
        del printer  # Qt finalizes buffered output on destruction.
        with path.open('rb') as stream:
            if stream.read(5) != b'%PDF-':
                raise OSError('PDF не создан')
    else:
        raise ValueError('Выберите PDF, HTML или JSON')
