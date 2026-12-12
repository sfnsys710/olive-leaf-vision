"""Intra-annotator agreement: first pass (olive_peacock_masks/masks) vs the blind re-annotation (reannotation/r_*.json).
Pass-2 polygons are rasterised exactly as prepare_data.py does (leaf 1, unsure 3 drawn first, sure lesion 2).
Lesion = values 2 and 3 (unsure counted as lesion: the paper's main severity definition; pass 2 has no unsure tags).
Writes reannotation_agreement.csv (one row per leaf) and prints the summary, overall and per source.
Run:  uv run --with pillow --with numpy python compare_reannotation.py [--exclude r_006]
"""
import argparse, csv, json
import numpy as np
from PIL import Image, ImageDraw

A = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/annotation"
M = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/olive_peacock_masks"


def rasterise(d):  # same rules as prepare_data.py
    m = Image.new("L", (d["imageWidth"], d["imageHeight"]), 0); draw = ImageDraw.Draw(m)
    draw.polygon([tuple(p) for p in [s for s in d["shapes"] if s["label"] == "leaf"][0]["points"]], fill=1)
    lesions = [s for s in d["shapes"] if s["label"] == "lesion"]
    unsure = [s for s in lesions if (s.get("description") or "").strip()]
    for s in unsure: draw.polygon([tuple(p) for p in s["points"]], fill=3)
    for s in lesions:
        if s not in unsure: draw.polygon([tuple(p) for p in s["points"]], fill=2)
    return np.array(m), len(lesions)


dice = lambda a, b: 2 * (a & b).sum() / (a.sum() + b.sum()) if a.sum() + b.sum() else 1.0
sev = lambda m: 100 * (m >= 2).sum() / (m >= 1).sum()


def summary(rows, label):
    s1, s2 = np.array([r["severity_1"] for r in rows]), np.array([r["severity_2"] for r in rows])
    d = s2 - s1; ccc = 2 * np.cov(s1, s2, bias=True)[0, 1] / (s1.var() + s2.var() + (s1.mean() - s2.mean()) ** 2)
    n1, n2 = np.array([r["n_lesions_1"] for r in rows]), np.array([r["n_lesions_2"] for r in rows])
    ld = np.array([r["lesion_dice"] for r in rows])
    pooled = 2 * sum(r["inter"] for r in rows) / sum(r["px_1"] + r["px_2"] for r in rows)
    print(f"{label:8s} n={len(rows):2d} · lesion Dice per leaf mean {ld.mean():.3f} median {np.median(ld):.3f} (pooled {pooled:.3f}) · "
          f"leaf Dice mean {np.mean([r['leaf_dice'] for r in rows]):.3f} · severity r {np.corrcoef(s1, s2)[0, 1]:.3f}, CCC {ccc:.3f}, "
          f"mean abs diff {np.abs(d).mean():.2f} pts, bias (pass 2 − pass 1) {d.mean():+.2f} pts · lesion count: same on "
          f"{(n1 == n2).mean():.0%} of leaves, mean abs diff {np.abs(n2 - n1).mean():.2f}, pass 1 {n1.sum()} vs pass 2 {n2.sum()}")


p = argparse.ArgumentParser(); p.add_argument("--exclude", nargs="*", default=[]); a = p.parse_args()
splits = {r["name"]: r for r in csv.DictReader(open(f"{M}/splits.csv"))}
rows = []
for r in csv.DictReader(open(f"{A}/reannotation_list.csv")):
    if r["reannotation"] in a.exclude: continue
    m1 = np.array(Image.open(f"{M}/masks/{r['name']}.png"))
    m2, n2 = rasterise(json.load(open(f"{A}/reannotation/{r['reannotation']}.json")))
    l1, l2 = m1 >= 2, m2 >= 2
    rows.append({"reannotation": r["reannotation"], "name": r["name"], "source": r["source"],
                 "leaf_dice": round(dice(m1 >= 1, m2 >= 1), 4), "lesion_dice": round(dice(l1, l2), 4),
                 "severity_1": round(sev(m1), 2), "severity_2": round(sev(m2), 2),
                 "n_lesions_1": int(splits[r["name"]]["n_lesions"]), "n_lesions_2": n2,
                 "inter": int((l1 & l2).sum()), "px_1": int(l1.sum()), "px_2": int(l2.sum())})
with open(f"{A}/reannotation_agreement.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("excluded:", a.exclude or "none")
summary(rows, "all")
for s in ("uguz", "diker"): summary([r for r in rows if r["source"] == s], s)
worst = sorted(rows, key=lambda r: r["lesion_dice"])[:5]
print("lowest lesion Dice:", ", ".join(f"{r['reannotation']} ({r['source']}) {r['lesion_dice']:.2f}, sev {r['severity_1']}→{r['severity_2']}, "
                                      f"n {r['n_lesions_1']}→{r['n_lesions_2']}" for r in worst))
