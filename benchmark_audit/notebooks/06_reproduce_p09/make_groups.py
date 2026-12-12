"""Leaf groups for the 6,961-image Zeytin_224x224_Augmented set (Kaggle hikmetdurmaz/zeytin-yaprak-224-aug), used by P09.
Two images are in the same group if they are copies of the same leaf: same original file stem (Roboflow copies are named
<stem>_jpg.rf.<hash>.jpg), byte-identical (md5), or a leaf-texture twin at the strict line (≥ 0.71, validated by hand labels).
Run from olive/benchmark_audit/notebooks: uv run --with pandas --with numpy --with scipy python 06_reproduce_p09/make_groups.py"""
import re, os, numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
STRICT = 0.71
man = pd.read_csv("01_manifest/output/manifest.csv", low_memory=False)
S = man[man.set == "aug6961_split"].copy()
P = pd.read_csv("03_candidates_scores/output/pairs_scored.csv.gz")
ids = set(S.id)
stem = S.rel.map(lambda r: re.split(r"_(?:jpg|jpeg|png)\.rf\.", os.path.basename(r), flags=re.I)[0].rsplit(".", 1)[0])
loc = {k: n for n, k in enumerate(S.id)}; N = len(S)
def components(edge_list):
    e = np.concatenate(edge_list)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N)), directed=False)[1]
edges = []
for key in (stem.values, S.md5.values):                      # same stem / same bytes → chain to the first member
    first = pd.Series(np.arange(N)).groupby(key).transform("first").values; edges.append(np.stack([np.arange(N), first], 1))
S["group_stem"] = components(edges)        # primary: same original file or same bytes — exactly P09's augmentation leak
tw = P[(P.type == "leaf") & (P.tex >= STRICT) & P.i.isin(ids) & P.j.isin(ids)]
edges.append(np.stack([tw.i.map(loc).values, tw.j.map(loc).values], 1))
S["group"] = components(edges)             # strict: + texture twins ≥ 0.71 (chains look-alikes: one 319-image group)
out = S[["rel", "class_raw", "split", "group_stem", "group"]].rename(columns={"class_raw": "class", "split": "kaggle_split", "group": "group_strict"})
out.to_csv("06_reproduce_p09/groups.csv", index=False)
print(f"{N} images → primary groups (stem + md5): {out.group_stem.nunique()} · strict groups (+ twins ≥{STRICT}, {len(tw)} edges): {out.group_strict.nunique()}")
sz = out.group_strict.value_counts()
print("group size: median", int(sz.median()), "| max", int(sz.max()), "| groups with >1 image:", int((sz > 1).sum()), "covering", int(sz[sz > 1].sum()), "images")
for g in ("group_stem", "group_strict"):
    print(g, "| images in groups spanning classes:", int(out.groupby(g)["class"].transform("nunique").gt(1).sum()), "| largest:", int(out[g].value_counts().max()))
print(out.groupby("class").agg(images=("rel", "size"), primary_groups=("group_stem", "nunique"), strict_groups=("group_strict", "nunique")).to_string())
