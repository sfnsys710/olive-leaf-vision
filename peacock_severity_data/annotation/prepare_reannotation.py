"""Intra-annotator agreement: 50 batch leaves to re-annotate from scratch, blind to the first pass.
Stratified by source and severity (tertiles within source, among diseased leaves with at least one lesion): 35 Uğuz + 15 Diker.
Pilot leaves are left out (annotated before the protocol revision); healthy leaves too (leaf outline only, nothing to compare).
Each image gets the same start as in the first pass: the automatic leaf outline when the first pass had one, else nothing.
Names are new (r_001 …) and shuffled; reannotation_list.csv (outside the folder) maps them back.
Run:  uv run --with pillow --with numpy --with scipy --with scikit-image python prepare_reannotation.py
"""
import csv, json, os, random, shutil
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import find_contours, approximate_polygon
from skimage.morphology import convex_hull_image

A = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/annotation"
SPLITS = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/olive_peacock_masks/splits.csv"
OUT = f"{A}/reannotation"
QUOTA = {"uguz": [12, 12, 11], "diker": [5, 5, 5]}  # per severity tertile (low, mid, high)


def leaf_mask(im, tag_is_diker=False):  # same rule as prepare_batches.py
    w = 400; h = max(1, int(w * im.height / im.width))
    hsv = np.asarray(im.resize((w, h)).convert("HSV"), dtype=np.float32) / 255
    ws = 0.5 if tag_is_diker else 0.75
    score = ws * hsv[..., 1] + (1 - ws) * (1 - hsv[..., 2])
    m = ndi.binary_opening(score > threshold_otsu(score), iterations=2)
    lab, n = ndi.label(m); best, area = None, 0
    for k in range(1, n + 1):
        c = lab == k
        edges = c[0].any() + c[-1].any() + c[:, 0].any() + c[:, -1].any()
        if edges >= 3 or (edges >= 2 and not tag_is_diker): continue
        if c.sum() > area: best, area = c, c.sum()
    if best is None: return None, (w, h)
    return ndi.binary_fill_holes(ndi.binary_closing(best, iterations=3)), (w, h)


def plausible(m):  # same rule as prepare_batches.py
    frac = m.mean()
    touches = m[0].any() + m[-1].any() + m[:, 0].any() + m[:, -1].any()
    return 0.02 < frac < 0.6 and touches <= 1 and m.sum() / convex_hull_image(m).sum() > 0.9


batch = {r["file"][:-4]: r for r in csv.DictReader(open(f"{A}/batches/batch_list.csv"))}
leaves = [r for r in csv.DictReader(open(SPLITS)) if r["name"] in batch and r["class"] == "diseased" and int(r["n_lesions"]) > 0]
rng = random.Random(11); picked = []
for src, quota in QUOTA.items():
    rows = sorted((r for r in leaves if r["source"] == src), key=lambda r: float(r["severity"]))
    thirds = np.array_split(np.arange(len(rows)), 3)
    for k, idx in zip(quota, thirds):
        picked += rng.sample([rows[i] for i in idx], k)
rng.shuffle(picked)

os.makedirs(OUT, exist_ok=True); out = []
for i, r in enumerate(picked, 1):
    b = batch[r["name"]]; new = f"r_{i:03d}.jpg"
    src_img = f"{A}/batches/{b['batch']}/{b['file']}"
    shutil.copy(src_img, f"{OUT}/{new}")
    im = Image.open(src_img).convert("RGB"); shapes = []
    if b["auto_leaf"] == "1":  # recompute the same automatic outline the first pass started from
        m, (w, hh) = leaf_mask(im, r["source"] == "diker")
        if m is not None and plausible(m):
            c = max(find_contours(np.pad(m, 1).astype(float), 0.5), key=len) - 1
            sx, sy = im.width / w, im.height / hh
            pts = [[round(float(x) * sx, 1), round(float(y) * sy, 1)] for y, x in approximate_polygon(c, tolerance=1.0)]
            shapes = [{"label": "leaf", "points": pts, "group_id": None, "shape_type": "polygon", "flags": {}, "description": "auto"}]
    json.dump({"version": "5.0.1", "flags": {}, "imagePath": new, "imageData": None,
               "imageHeight": im.height, "imageWidth": im.width, "shapes": shapes}, open(f"{OUT}/{new[:-4]}.json", "w"), indent=1)
    out.append({"reannotation": new[:-4], "name": r["name"], "source": r["source"], "severity_first": r["severity"], "auto_leaf": int(bool(shapes))})

with open(f"{A}/reannotation_list.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(len(out), "leaves in", OUT, "·", sum(o["auto_leaf"] for o in out), "with an automatic leaf outline ·",
      {s: sum(o["source"] == s for o in out) for s in QUOTA})
