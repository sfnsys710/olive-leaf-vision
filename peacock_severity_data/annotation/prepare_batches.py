"""Build the full annotation set (~500 leaves) in batch folders of 30, same format as the pilot
(JPG + LabelMe JSON with an auto 'leaf' outline). File names are neutral (b01_001.jpg) so the
annotator doesn't see healthy/diseased; batches/batch_list.csv maps them back to the source."""
import os, json, random, csv
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import find_contours, approximate_polygon
from skimage.morphology import convex_hull_image

D = "/Users/soufiane/Desktop/ph/olive/data"
A = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/annotation"
OUT = f"{A}/batches"
BATCH = 30
PLAN = [  # (folder, source tag, how many) — ~400 Uğuz (train) + ~100 Diker (test), healthy = severity 0
    ("uguz/train4", "uguz_train4", 160), ("uguz/train3", "uguz_train3", 100), ("uguz/test/olive_peacock_spot", "uguz_testpeacock", 80),
    ("uguz/Healthy", "uguz_healthy", 60), ("zeytin/hastalıklı", "diker_diseased", 80), ("zeytin/sağlam", "diker_healthy", 20)]


def leaf_mask(im, tag_is_diker=False):  # same rule as prepare_pilot.py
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


def dhash16(im):
    g = np.asarray(im.convert("L").resize((17, 16)), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()


def plausible(m):  # a wrong outline costs more to fix than one SAM2 click -> keep only clean ones
    frac = m.mean()
    touches = m[0].any() + m[-1].any() + m[:, 0].any() + m[:, -1].any()
    solidity = m.sum() / convex_hull_image(m).sum()  # leaves are near-convex; outlines cut by lesions or grabbing wood grain are not
    return 0.02 < frac < 0.6 and touches <= 1 and solidity > 0.9


# Pilot leaves (and their near-copies) are excluded.
pilot = list(csv.DictReader(open(f"{A}/pilot/pilot_list.csv")))
hashes = [dhash16(Image.open(f"{A}/pilot/{r['pilot_file']}")) for r in pilot]
used = {(r["source_tag"], r["original_file"]) for r in pilot}
diker_frames = {r["original_file"].split("_WIN_")[-1] for r in pilot if r["source_tag"].startswith("diker")}

rng = random.Random(7); picked = []
for folder, tag, k in PLAN:
    files = sorted(f for f in os.listdir(f"{D}/{folder}") if f.lower().endswith((".jpg", ".jpeg", ".png")))
    rng.shuffle(files); n = 0
    for f in files:
        if n == k: break
        if (tag, f) in used: continue
        if tag.startswith("diker") and f.split("_WIN_")[-1] in diker_frames: continue  # one half per frame
        im = Image.open(f"{D}/{folder}/{f}").convert("RGB")
        h = dhash16(im)
        if any((h != p).sum() <= 20 for p in hashes): continue  # near-copy of a picked leaf
        hashes.append(h)
        if tag.startswith("diker"): diker_frames.add(f.split("_WIN_")[-1])
        picked.append((tag, folder, f)); n += 1
    print(tag, n, "of", k)

rng.shuffle(picked)  # mix sources and classes across batches
rows = []
for i, (tag, folder, f) in enumerate(picked):
    b = i // BATCH + 1
    name = f"b{b:02d}_{i % BATCH + 1:03d}.jpg"
    os.makedirs(f"{OUT}/batch_{b:02d}", exist_ok=True)
    im = Image.open(f"{D}/{folder}/{f}").convert("RGB")
    im.save(f"{OUT}/batch_{b:02d}/{name}", quality=95)
    shapes = []
    m, (w, hh) = leaf_mask(im, tag.startswith("diker"))
    if m is not None and not plausible(m): m = None
    if m is not None:  # no outline -> annotator draws the leaf with SAM2
        c = max(find_contours(np.pad(m, 1).astype(float), 0.5), key=len) - 1
        sx, sy = im.width / w, im.height / hh
        pts = [[round(float(x) * sx, 1), round(float(y) * sy, 1)] for y, x in approximate_polygon(c, tolerance=1.0)]
        shapes = [{"label": "leaf", "points": pts, "group_id": None, "shape_type": "polygon", "flags": {}, "description": "auto"}]
    json.dump({"version": "5.0.1", "flags": {}, "imagePath": name, "imageData": None,
               "imageHeight": im.height, "imageWidth": im.width, "shapes": shapes},
              open(f"{OUT}/batch_{b:02d}/{name[:-4]}.json", "w"), indent=1)
    rows.append((f"batch_{b:02d}", name, tag, f"{folder}/{f}", int(m is not None)))

with open(f"{OUT}/batch_list.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["batch", "file", "source_tag", "original", "auto_leaf"]); w.writerows(rows)
print(len(rows), "images in", (len(rows) - 1) // BATCH + 1, "batches;", sum(r[4] for r in rows), "with auto leaf outline")
