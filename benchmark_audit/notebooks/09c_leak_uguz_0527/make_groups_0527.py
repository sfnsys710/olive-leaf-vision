"""Uğuz leaf groups at the LOOSER line 0.527 (+ same bytes), for notebook 09c — a sensitivity check of the strict line 0.71.
At 0.527 the method misses fewer copies but merges some different leaves (2 of 11 consensus pairs in 0.527–0.71 were
different leaves), so the 'grouped' split it gives is stricter than the one at 0.71.
Run from olive/benchmark_audit/notebooks: uv run --with pandas --with numpy --with scipy python 09c_leak_uguz_0527/make_groups_0527.py"""
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
man = pd.read_csv("01_manifest/output/manifest.csv", low_memory=False)
U = man[man.set == "uguz"].reset_index(drop=True); loc = {k: n for n, k in enumerate(U.id)}; N = len(U)
P = pd.read_csv("03_candidates_scores/output/pairs_scored.csv.gz")
S = pd.read_csv("../splits/uguz_groups_folds.csv")                      # groups at 0.71 (notebook 05), same row order check below
assert (S.rel.values == U.rel.values).all()
out = S[["rel", "md5", "class", "official_split"]].copy(); out["group_071"] = S.group.values
for line in (0.527,):
    e = P[(P.md5_equal | ((P.type == "leaf") & (P.tex >= line))) & P.i.isin(loc) & P.j.isin(loc)]
    first = pd.Series(np.arange(N)).groupby(U.md5.values).transform("first").values
    ee = np.concatenate([np.stack([e.i.map(loc).values, e.j.map(loc).values], 1), np.stack([np.arange(N), first], 1)])
    out["group"] = connected_components(coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(N, N)), directed=False)[1]
    sz = out.group.value_counts()
    print(f"line {line}: {out.group.nunique()} groups (0.71: {out.group_071.nunique()}) · largest {sz.max()} · images in multi-image groups "
          f"{int(sz[sz > 1].sum())} · groups spanning classes {int((out.groupby('group')['class'].nunique() > 1).sum())}")
te = out.official_split == "test"; tr_g = set(out.group[~te])
print(f"official test images with a 0.527-twin in train: {out.group[te].isin(tr_g).sum()} / {te.sum()} (at 0.71: {out.group_071[te].isin(set(out.group_071[~te])).sum()})")
out.to_csv("09c_leak_uguz_0527/uguz_groups_0527.csv", index=False)
