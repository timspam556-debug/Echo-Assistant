"""Read-only, non-clinical review of existing masks in original pixel coordinates."""
from dataclasses import dataclass
import csv
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np
from .measurement import checked_mask, class_labels, spacing_values


@dataclass(frozen=True)
class ReviewThresholds:
    area_change: float = .50      # |A-B|/max(A,B)
    min_iou: float = .25
    centroid_shift: float = .10   # fraction of frame diagonal
    fragment_fraction: float = .15

    def __post_init__(self):
        for value in vars(self).values():
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Review thresholds must be between zero and one')


def _signature(state):
    model = state.get('model') or {}
    return (model.get('checkpoint_sha256'), model.get('checkpoint'),
            tuple(class_labels(model).items()))


def _geometry(mask, k):
    binary = mask == k
    area = int(binary.sum())
    if not area:
        return binary, 0, 0, 0., None
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype('uint8'), connectivity=8)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max())
    y, x = np.nonzero(binary)
    return binary, area, n-1, 1-largest/area, (float(x.mean()), float(y.mean()))


def analyze_masks(states, indices=None, spacing=None, thresholds=ReviewThresholds(),
                  cancelled=lambda: False, progress=lambda done,total: None):
    """Analyze only existing states. No inference, no interpolation, no mutation.

    Temporal comparisons are made only between adjacent frames with compatible
    semantics and dimensions. Thresholds are exploratory, not clinical limits.
    """
    indices = sorted(set(states if indices is None else indices))
    rows, previous = [], None
    analyzed = 0
    sx,sy=spacing_values(spacing)
    scale=sx*sy
    for done, index in enumerate(indices, 1):
        if cancelled():
            return None
        state = states[index]
        mask = checked_mask(state['mask'])
        model = state.get('model') or {}
        if not model and not state.get('edited') and not mask.any():
            previous = None
            progress(done,len(indices))
            continue
        analyzed += 1
        labels = class_labels(model)
        uncertainty=model.get('uncertainty')
        uncertainty=uncertainty if isinstance(uncertainty,dict) else {}
        def statistic(key):
            value=uncertainty.get(key)
            return float(value) if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and 0<=value<=1 else None
        signature = _signature(state)
        geometries = {k:_geometry(mask,k) for k in range(1,5)}
        comparable = (previous is not None and previous[0]+1 == index
                      and previous[1] == signature and previous[2] == mask.shape)
        for k, (binary, area, regions, fragment, center) in geometries.items():
            flags = []
            delta = iou = shift = None
            if area and fragment > thresholds.fragment_fraction:
                flags.append('fragmentation')
            if comparable:
                old, prev_area, _, _, prev_center = previous[3][k]
                if area or prev_area:
                    delta = abs(area-prev_area)/max(area,prev_area)
                    iou = float(np.count_nonzero(binary & old)/np.count_nonzero(binary | old))
                    if not area:
                        flags.append('disappeared')
                    elif not prev_area:
                        flags.append('appeared')
                    else:
                        shift = math.dist(center,prev_center)/math.hypot(*mask.shape)
                        if delta > thresholds.area_change: flags.append('area_jump')
                        if iou < thresholds.min_iou: flags.append('low_overlap')
                        if shift > thresholds.centroid_shift: flags.append('centroid_jump')
            rows.append(dict(frame_index=index,class_id=k,label=labels[k],area_pixels=area,
                             area=area*scale,regions=regions,fragment_fraction=fragment,
                             area_change=delta,iou=iou,centroid_shift=shift,
                             comparable_previous=bool(comparable),edited=bool(state.get('edited')),
                             flags=flags, mean_model_entropy=statistic('mean_normalized_entropy'),
                             mean_model_confidence=statistic('mean_confidence')))
        previous = (index, signature, mask.shape, geometries)
        progress(done,len(indices))
    return dict(schema_version=1, purpose='exploratory_mask_review_not_clinical',
                area_unit='mm²' if spacing else 'px²', thresholds=vars(thresholds),
                frames_analyzed=analyzed, flagged_frames=len({r['frame_index'] for r in rows if r['flags']}),
                rows=rows)


def export_review(path, report):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=path.suffix,delete=False) as f:
        temporary = Path(f.name)
    try:
        if path.suffix.lower()=='.json':
            temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        elif path.suffix.lower()=='.csv':
            with temporary.open('w',encoding='utf-8-sig',newline='') as f:
                fields=['source','frame_index','class_id','label','area_pixels','area','area_unit','regions',
                        'fragment_fraction','area_change','iou','centroid_shift','comparable_previous','edited','flags','mean_model_entropy','mean_model_confidence']
                writer=csv.DictWriter(f,fieldnames=fields)
                writer.writeheader()
                for row in report['rows']:
                    values=dict(row,source=report.get('source'),area_unit=report['area_unit'],flags=';'.join(row['flags']))
                    # Prevent spreadsheet formula interpretation for arbitrary model labels/paths.
                    for key in ('source','label'):
                        if isinstance(values[key],str) and values[key].lstrip().startswith(('=','+','-','@')): values[key]="'"+values[key]
                    writer.writerow(values)
        else:
            raise ValueError('Выберите JSON или CSV')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
