"""Paper 2 dataset: annotated leaves (pilot + batches) -> images/, masks/ (0 background, 1 leaf, 2 lesion, 3 unsure lesion) and
splits.csv (train / val / test, stratified by source x healthy/diseased, from both Uğuz and Diker).
'unsure' lesions get their own value (3) so metrics can be computed with and without them. Re-run after each finished batch; the split is drawn once over all 530 planned leaves (annotated or not),
so a leaf's split never changes as batches are added.
Run:  uv run --with pillow --with numpy python prepare_data.py
"""
import csv, json, os, shutil, random, collections
import numpy as np
from PIL import Image, ImageDraw

A = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/annotation"
OUT = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/olive_peacock_masks"
DONE_BATCHES = 17  # batches finished and checked; bump as annotation goes on


def cell(tag):  # (source, class), e.g. ('uguz', 'diseased')
    return tag.split("_")[0], "healthy" if tag.endswith("healthy") else "diseased"


planned = [(f"{A}/pilot/{r['pilot_file']}", r["source_tag"], 0) for r in csv.DictReader(open(f"{A}/pilot/pilot_list.csv"))]
planned += [(f"{A}/batches/{r['batch']}/{r['file']}", r["source_tag"], int(r["batch"][-2:]))
            for r in csv.DictReader(open(f"{A}/batches/batch_list.csv"))]

# 70 / 15 / 15 inside each (source, class) cell, exact counts, fixed seed
split = {}; by_cell = collections.defaultdict(list)
for p, tag, _ in planned: by_cell[cell(tag)].append(p)
for k, ps in sorted(by_cell.items()):
    ps = sorted(ps); random.Random(0).shuffle(ps)
    n_val = n_test = round(0.15 * len(ps))
    for i, p in enumerate(ps): split[p] = "test" if i < n_test else "val" if i < n_test + n_val else "train"

rows = [(p, tag) for p, tag, b in planned if b <= DONE_BATCHES]

os.makedirs(f"{OUT}/images", exist_ok=True); os.makedirs(f"{OUT}/masks", exist_ok=True)
out, skipped = [], []
for img_path, tag in rows:
    d = json.load(open(img_path[:-4] + ".json"))
    leaves = [s for s in d["shapes"] if s["label"] == "leaf"]
    if len(leaves) != 1: skipped.append((img_path, f"{len(leaves)} leaf shapes")); continue
    m = Image.new("L", (d["imageWidth"], d["imageHeight"]), 0); draw = ImageDraw.Draw(m)
    draw.polygon([tuple(p) for p in leaves[0]["points"]], fill=1)
    lesions = [s for s in d["shapes"] if s["label"] == "lesion"]
    unsure = [s for s in lesions if (s.get("description") or "").strip()]
    for s in unsure: draw.polygon([tuple(p) for p in s["points"]], fill=3)  # unsure first: where they overlap, sure wins
    for s in lesions:
        if s not in unsure: draw.polygon([tuple(p) for p in s["points"]], fill=2)
    a = np.array(m)
    name = os.path.basename(img_path)[:-4]
    source, cls = cell(tag)
    shutil.copy(img_path, f"{OUT}/images/{name}.jpg"); m.save(f"{OUT}/masks/{name}.png")
    out.append({"name": name, "source": source, "class": cls, "split": split[img_path],
                "n_lesions": len(lesions), "n_unsure": len(unsure),
                "severity": round(100 * (a >= 2).sum() / (a >= 1).sum(), 2),
                "severity_sure": round(100 * (a == 2).sum() / (a >= 1).sum(), 2), "origin": tag})

with open(f"{OUT}/splits.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for p, why in skipped: print("skipped", p, why)
c = collections.Counter((r["source"], r["class"], r["split"]) for r in out)
for k in sorted(c): print(*k, c[k])
print(len(out), "leaves written to", OUT)
