"""splits.csv gets two columns, leaf_group and no_visible_lesion, and folds_cv.csv is written (5-fold CV over all 530 leaves).
- leaf_group: copies of one physical leaf, found with the companion audit's validated duplicate method (same bytes, or
  leaf-texture score >= 0.71, from audit notebooks 01 and 03); a leaf without a copy is its own group (its name).
- no_visible_lesion: diseased by the source's label, no lesion drawn.
- folds_cv.csv: fold_as_run = the folds of the companion severity study (per source x class cell: sort by name, shuffle with
  seed 0, deal 0-4); fold = the same, with each leaf group moved into the fold of its first member, so no leaf is on both sides.
Run after prepare_data.py (which rewrites splits.csv):  uv run --with pandas --with numpy python make_folds.py
"""
import unicodedata
import numpy as np
import pandas as pd

A = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/annotation"
OUT = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/olive_peacock_masks"
AUDIT = "/Users/soufiane/Desktop/ph/olive/benchmark_audit/notebooks"
nfc = lambda s: unicodedata.normalize("NFC", s)

sp = pd.read_csv(f"{OUT}/splits.csv")
sp = sp.drop(columns=[c for c in ("leaf_group", "no_visible_lesion") if c in sp])

# each annotated leaf -> its file ids in the audit manifest (matched by source and file stem)
b = pd.read_csv(f"{A}/batches/batch_list.csv"); p = pd.read_csv(f"{A}/pilot/pilot_list.csv")
L = pd.concat([pd.DataFrame(dict(name=b.file.str.rsplit(".", n=1).str[0], src=b.source_tag.str.split("_").str[0],
                                 orig=b.original.map(lambda r: r.split("/")[-1]))),
               pd.DataFrame(dict(name=p.pilot_file.str.rsplit(".", n=1).str[0], src=p.source_tag.str.split("_").str[0],
                                 orig=p.original_file))])
key = lambda s, f: ("uguz" if s == "uguz" else "diker", nfc(f.rsplit(".", 1)[0]))
m = pd.read_csv(f"{AUDIT}/01_manifest/output/manifest.csv", low_memory=False, usecols=["id", "set", "rel"])
m = m[m.set.isin(["uguz", "diker"])]
ids = m.groupby(pd.Series([key(s, r.split("/")[-1]) for s, r in zip(m.set, m.rel)], index=m.index)).id.apply(list)
own = {i: n for n, s, o in zip(L.name, L.src, L.orig) for i in ids.get(key(s, o), [])}

# copy pairs between two different annotated leaves -> connected groups
P = pd.read_csv(f"{AUDIT}/03_candidates_scores/output/pairs_scored.csv.gz", usecols=["i", "j", "md5_equal", "type", "tex"])
P = P[P.md5_equal | ((P.type == "leaf") & (P.tex >= 0.71))]
P = P[P.i.isin(own) & P.j.isin(own)]
pairs = {tuple(sorted((own[i], own[j]))) for i, j in zip(P.i, P.j) if own[i] != own[j]}
group = {n: n for n in sp.name}
def root(n):
    while group[n] != n: n = group[n]
    return n
for a, c in sorted(pairs):
    ra, rc = root(a), root(c)
    if ra != rc: group[max(ra, rc)] = min(ra, rc)
sp["leaf_group"] = [root(n) for n in sp.name]
sp["no_visible_lesion"] = ((sp["class"] == "diseased") & (sp.n_lesions == 0)).astype(int)
sp.to_csv(f"{OUT}/splits.csv", index=False)

# folds: as run in the companion study, then grouped
f = sp[["name", "source", "class", "leaf_group"]].copy(); f["fold_as_run"] = -1
for _, g in f.groupby(f.source + "_" + f["class"]):
    idx = g.sort_values("name").sample(frac=1, random_state=0).index
    f.loc[idx, "fold_as_run"] = np.arange(len(idx)) % 5
first = f.sort_values("name").groupby("leaf_group").fold_as_run.first()
f["fold"] = f.leaf_group.map(first)
f[["name", "source", "class", "leaf_group", "fold", "fold_as_run"]].to_csv(f"{OUT}/folds_cv.csv", index=False)

multi = sp.leaf_group.value_counts(); multi = multi[multi > 1]
print(f"{len(pairs)} copy pairs · {len(multi)} groups with more than one leaf · {multi.sum()} leaves in them "
      f"({sp[sp.leaf_group.isin(multi.index)].source.value_counts().to_dict()})")
print("no_visible_lesion:", int(sp.no_visible_lesion.sum()), "· leaves moved to another fold:", int((f.fold != f.fold_as_run).sum()))
print(pd.crosstab(f.source + "_" + f["class"], f.fold, margins=True))
