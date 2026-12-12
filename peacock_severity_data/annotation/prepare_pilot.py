"""Build the 30-leaf annotation pilot: copies images and pre-fills the leaf outline (LabelMe JSON,
opens in X-AnyLabeling or LabelMe). You only add 'lesion' polygons."""
import os, json, random, shutil
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import find_contours, approximate_polygon

D = "/Users/soufiane/Desktop/ph/olive/data"
OUT = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/annotation/pilot"
PLAN = [  # (folder, source tag, how many)
    ("uguz/train4", "uguz_train4", 10), ("uguz/train3", "uguz_train3", 6), ("uguz/test/olive_peacock_spot", "uguz_testpeacock", 4),
    ("zeytin/hastalıklı", "diker_diseased", 5), ("uguz/Healthy", "uguz_healthy", 3), ("zeytin/sağlam", "diker_healthy", 2)]

def leaf_mask(im, tag_is_diker=False):  # probe rule (olive/benchmark_audit/legacy/peacock_probe/olive-peacock-probe.py), tuned for shadows
    w = 400; h = max(1, int(w * im.height / im.width))
    hsv = np.asarray(im.resize((w, h)).convert("HSV"), dtype=np.float32) / 255
    # Uğuz: shadows/vignettes are dark but grey -> weight saturation more.
    # Diker: grey necrotic lesions have low saturation -> keep the probe's equal weighting.
    ws = 0.5 if tag_is_diker else 0.75
    score = ws * hsv[..., 1] + (1 - ws) * (1 - hsv[..., 2])
    m = ndi.binary_opening(score > threshold_otsu(score), iterations=2)
    lab, n = ndi.label(m); best, area = None, 0
    for k in range(1, n + 1):
        c = lab == k
        edges = c[0].any() + c[-1].any() + c[:, 0].any() + c[:, -1].any()
        if edges >= 3 or (edges >= 2 and not tag_is_diker): continue   # vignette / shadow blob; Diker leaves span the frame
        if c.sum() > area: best, area = c, c.sum()
    if best is None: return None, (w, h)
    return ndi.binary_fill_holes(ndi.binary_closing(best, iterations=3)), (w, h)

def dhash16(im):
    g = np.asarray(im.convert("L").resize((17, 16)), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()

os.makedirs(OUT, exist_ok=True)
rng = random.Random(42); picked_hashes = []; log = []
for folder, tag, k in PLAN:
    files = sorted(f for f in os.listdir(os.path.join(D, folder)) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    rng.shuffle(files); n = 0
    for f in files:
        if n == k: break
        im = Image.open(os.path.join(D, folder, f)).convert("RGB")
        h = dhash16(im)
        if any((h != p).sum() <= 20 for p in picked_hashes): continue      # skip near-copies of a picked leaf
        if tag.startswith("diker") and any(x[1].split("_WIN_")[-1] == f.split("_WIN_")[-1] for x in log): continue  # one half per frame
        m, (w, hh) = leaf_mask(im, tag.startswith("diker"))
        if m is None: continue
        c = max(find_contours(np.pad(m, 1).astype(float), 0.5), key=len) - 1
        poly = approximate_polygon(c, tolerance=1.0)
        sx, sy = im.width / w, im.height / hh
        pts = [[round(float(x) * sx, 1), round(float(y) * sy, 1)] for y, x in poly]
        name = f"{tag}__{os.path.splitext(f)[0]}.jpg"
        im.save(os.path.join(OUT, name), quality=95)
        json.dump({"version": "5.0.1", "flags": {}, "imagePath": name, "imageData": None,
                   "imageHeight": im.height, "imageWidth": im.width,
                   "shapes": [{"label": "leaf", "points": pts, "group_id": None, "shape_type": "polygon", "flags": {}, "description": "auto"}]},
                  open(os.path.join(OUT, name[:-4] + ".json"), "w"), indent=1)
        picked_hashes.append(h); log.append((tag, f, name)); n += 1
with open(os.path.join(OUT, "pilot_list.csv"), "w") as fh:
    fh.write("source_tag,original_file,pilot_file\n"); fh.writelines(f"{a},{b},{c}\n" for a, b, c in log)
print(len(log), "pilot images written to", OUT)
