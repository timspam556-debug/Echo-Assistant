"""Reversible mask normalization and extensible geometric measurements, independent of Qt."""
from dataclasses import dataclass,asdict
from numbers import Integral
import csv,hashlib,json
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

LABELS={1:'ЛЖ',2:'ЛП',3:'ПП',4:'ПЖ'}
VERSION='mask_measurement_v3'

def class_labels(model=None):
    declared = model.get('class_labels', {}) if isinstance(model, dict) else {}
    return {k: str(declared.get(k, declared.get(str(k), f'Класс {k}'))) if isinstance(declared, dict) else f'Класс {k}' for k in range(1,5)}


@dataclass(frozen=True)
class Normalization:
    enabled:bool=False
    largest:bool=True
    radius:int=1
    min_area:int=0
    fill_holes:bool=False

    def __post_init__(self):
        if not isinstance(self.radius,Integral) or not isinstance(self.min_area,Integral):raise ValueError('Normalization radius/area must be integers')
        if not 0<=self.radius<=10 or not 0<=self.min_area<=100000:raise ValueError('Invalid normalization settings')


def checked_mask(mask):
    value=np.asarray(mask)
    if value.ndim!=2 or not value.size or not np.isin(value,range(5)).all():raise ValueError('Expected 2D class mask 0..4')
    return value.astype(np.uint8,copy=True)


def components(binary,minimum=0,largest=False):
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary.astype(np.uint8),connectivity=8)
    keep=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=minimum]
    if largest and keep:keep=[max(keep,key=lambda i:stats[i,cv2.CC_STAT_AREA])]
    return np.isin(labels,keep)


def normalize_mask(mask,options=Normalization()):
    original=checked_mask(mask)
    if not options.enabled:return original
    scores=np.zeros((5,*original.shape),np.float32)
    for k in range(1,5):
        region=components(original==k,options.min_area,options.largest)
        score=region.astype(np.float32)
        if options.radius:
            score=cv2.GaussianBlur(score,(2*options.radius+1,2*options.radius+1),0)
            # Mild smoothing must not erase a small surviving chamber completely.
            if region.any() and not (score>=.5).any():score=region.astype(np.float32)
        scores[k]=score
    maximum=scores.max(0);result=scores.argmax(0).astype(np.uint8)
    result[maximum<.5]=0
    for k in range(1,5):
        tied=(original==k)&(scores[k]>=.5)&np.isclose(scores[k],maximum,rtol=0,atol=1e-7)
        result[tied]=k
    # Class competition/smoothing can split regions: enforce the selected policy last.
    if options.largest or options.min_area:
        for k in range(1,5):result[(result==k)&~components(result==k,options.min_area,options.largest)]=0
    if options.fill_holes and result.any():
        # All surviving classes form the enclosure, including multi-class boundaries.
        # Work on the final mask so removed islands no longer block filling.
        foreground=result>0
        holes=binary_fill_holes(foreground)&~foreground
        if holes.any():
            nearest=distance_transform_edt(~foreground,return_distances=False,return_indices=True)
            result[holes]=result[tuple(nearest[:,holes])]
    return result


def spacing_values(spacing):
    if spacing is None:return 1.,1.
    if len(spacing)!=2 or not np.isfinite(spacing).all() or min(spacing)<=0:raise ValueError('Need positive X/Y pixel spacing')
    return float(spacing[0]),float(spacing[1])


def pixel_perimeter(binary,sx,sy):
    # Exposed pixel-cell edges, including holes; correct for anisotropic X/Y spacing.
    padded=np.pad(binary.astype(np.int8),1)
    return float(np.abs(np.diff(padded,axis=0)).sum()*sx+np.abs(np.diff(padded,axis=1)).sum()*sy)


def extent(binary,axis,scale):
    used=np.flatnonzero(binary.any(axis=axis))
    return float((used[-1]-used[0]+1)*scale) if len(used) else 0.


@dataclass(frozen=True)
class MeasurementSpec:
    key:str
    title:str
    power:int
    calculate:object
    default:bool=True
    description:str=''


MEASUREMENTS=(
    MeasurementSpec('area','Площадь',2,lambda b,x,y:float(b.sum()*x*y)),
    MeasurementSpec('perimeter','Периметр',1,pixel_perimeter,description='Сумма открытых сторон пикселей, включая границы отверстий.'),
    MeasurementSpec('regions','Обл.',0,lambda b,x,y:int(cv2.connectedComponents(b.astype(np.uint8),connectivity=8)[0]-1),description='Число связных областей: 8 соседей.'),
    MeasurementSpec('width','Ширина',1,lambda b,x,y:extent(b,0,x),False,'Габарит области по горизонтали кадра; не анатомический диаметр.'),
    MeasurementSpec('height','Высота',1,lambda b,x,y:extent(b,1,y),False,'Габарит области по вертикали кадра; не анатомический диаметр.'),
)


def measure_mask(mask,spacing=None,specs=MEASUREMENTS,model=None):
    value=checked_mask(mask);sx,sy=spacing_values(spacing);rows=[]
    for k,label in class_labels(model).items():
        binary=value==k
        rows.append(dict(class_id=k,label=label,present=bool(binary.any()),**{s.key:s.calculate(binary,sx,sy) for s in specs}))
    return rows


def mask_digest(mask):
    value=checked_mask(mask)
    return hashlib.sha256(str(value.shape).encode()+value.tobytes()).hexdigest()


def measurement_document(raw,processed,options,spacing,context,specs=MEASUREMENTS):
    rows=measure_mask(processed,spacing,specs,context.get("model"))
    return dict(version=VERSION,context=dict(context),normalization=asdict(options),spacing_mm=list(spacing) if spacing else None,
                linear_unit='mm' if spacing else 'px',perimeter_method='exposed_pixel_cell_edges',
                raw_mask_sha256=mask_digest(raw),processed_mask_sha256=mask_digest(processed),
                changed_pixels=int(np.count_nonzero(raw!=processed)),
                metric_units={s.key:('mm' if spacing else 'px')+('²' if s.power==2 else '') if s.power else 'count' for s in specs},rows=rows)


def export_measurements(path,document):
    path=Path(path)
    if path.suffix.lower()=='.json':path.write_text(json.dumps(document,ensure_ascii=False,indent=2),encoding='utf-8');return
    if path.suffix.lower()!='.csv':raise ValueError('Use CSV or JSON')
    metadata={key:value for key,value in document.items() if key!='rows'}
    rows=[dict(row,metadata_json=json.dumps(metadata,ensure_ascii=False)) for row in document['rows']]
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
