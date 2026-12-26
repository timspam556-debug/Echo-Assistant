import argparse, io, json
from pathlib import Path
import cv2
import numpy as np
from echo_ai.gui.measurement import Normalization, normalize_mask, measurement_document

p = argparse.ArgumentParser(description="Generated geometry only; no model or patient input")
p.add_argument("--out", type=Path, help="new directory; omit for in-memory checks")
out = p.parse_args().out
y, x = np.ogrid[:80, :96]
gold = np.zeros((80, 96), np.uint8)
for k, (cx, cy) in enumerate(((24,20), (72,20), (24,58), (72,58)), 1):
    gold[(x-cx)**2*121 + (y-cy)**2*225 <= 225*121] = k
image = (25 + (7*x + 11*y) % 17 + 27*gold).astype(np.uint8)
raw = gold.copy()
raw[19:22, 23:26], raw[0, 0] = 0, 1
before = raw.copy()
opts = Normalization(enabled=True, largest=True, radius=0, fill_holes=True)
clean = normalize_mask(raw, opts)
np.testing.assert_array_equal(raw, before)
np.testing.assert_array_equal(clean, gold)
ctx = {"source":"generated-geometry-v1", "synthetic":True, "model":None, "frame_index":0}
spacing = (0.25, 0.5)  # fictional mm per pixel (X, Y)
doc = measurement_document(raw, clean, opts, spacing, ctx)
if (doc["changed_pixels"] != 10 or len(doc["rows"]) != 4 or
    any(r["regions"] != 1 or r["area"] != np.count_nonzero(gold == r["class_id"])/8
        for r in doc["rows"])):
    raise RuntimeError("geometry or units mismatch")

bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
palette = np.array([[0,0,0],[20,170,255],[240,170,20],[70,210,90],[220,75,180]], np.uint8)
def overlay(mask):
    return np.where(mask[...,None] != 0, cv2.addWeighted(bgr,.4,palette[mask],.6,0), bgr)
panels = cv2.resize(np.hstack((bgr,overlay(raw),overlay(clean))), None, fx=3, fy=3,
                    interpolation=cv2.INTER_NEAREST)
for i, title in enumerate(("SYNTHETIC INPUT", "SEEDED MASK", "NORMALIZED")):
    cv2.putText(panels,title,(6+i*288,17),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
ok, png = cv2.imencode(".png",panels)
if not ok: raise RuntimeError("PNG encode failed")
np.testing.assert_array_equal(cv2.imdecode(png,cv2.IMREAD_COLOR),panels)
buf = io.BytesIO()
np.savez_compressed(buf,image=image,mask=raw,metadata_json=json.dumps(dict(ctx,spacing_mm=spacing)))
buf.seek(0)
with np.load(buf,allow_pickle=False) as data:
    np.testing.assert_array_equal(data["mask"],raw)
    np.testing.assert_array_equal(data["image"],image)
report = json.dumps(doc,ensure_ascii=False,indent=2)
if out is not None:
    out.mkdir(parents=True,exist_ok=False)
    (out/"demo.npz").write_bytes(buf.getvalue())
    (out/"preview.png").write_bytes(png.tobytes())
    (out/"measurements.json").write_text(report,encoding="utf-8")
print("OK: 4 classes; 10 corrected pixels; 3 panels; no model/weights")
