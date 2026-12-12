"""Inputs for notebook 11 (P16's recipe with and without copies of the test images).
P16 trained on Kaggle techplusmentor (= aug6961_flat, 6,961 files) and tested on Uğuz images. Here: which training files are
copies of which Uğuz official-test images — same original file name (Roboflow copies are <stem>_jpg.rf.<hash>.jpg), same
bytes, or a leaf-texture twin ≥ 0.71. Name matches are generous on purpose (some Uğuz train and test files share a name):
the 'clean' training set errs towards removing too much, never too little.
Run from olive/benchmark_audit/notebooks: uv run --with pandas --with numpy python 11_p16_recipe/make_p16_sets.py"""
import os, re, numpy as np, pandas as pd
man = pd.read_csv("01_manifest/output/manifest.csv", low_memory=False)
stem = lambda r: os.path.splitext(re.split(r"_(?:jpg|jpeg|png)\.rf\.", os.path.basename(r), flags=re.I)[0])[0]
F = man[man.set == "aug6961_flat"].copy(); T = man[(man.set == "uguz") & (man.split == "test")].copy()
F["stem"], T["stem"] = F.rel.map(stem).str.lower(), T.rel.map(stem).str.lower()
P = pd.read_csv("03_candidates_scores/output/pairs_scored.csv.gz")
tw = P[P.md5_equal | ((P.type == "leaf") & (P.tex >= 0.71))][["i", "j"]]
tw = pd.concat([tw, tw.rename(columns={"i": "j", "j": "i"})])
pairs = pd.concat([F[["id", "stem"]].merge(T[["id", "stem"]], on="stem", suffixes=("_f", "_t"))[["id_f", "id_t"]].assign(how="name"),
                   F[["id", "md5"]].merge(T[["id", "md5"]], on="md5", suffixes=("_f", "_t"))[["id_f", "id_t"]].assign(how="bytes"),
                   tw[tw.i.isin(F.id) & tw.j.isin(T.id)].rename(columns={"i": "id_f", "j": "id_t"}).assign(how="twin")])
pairs.to_csv("11_p16_recipe/p16_copy_pairs.csv", index=False)
F["copy_of_test"] = F.id.isin(pairs.id_f)
T["twin_in_train"] = T.id.isin(pairs[pairs.how == "twin"].id_t); T["name_in_train"] = T.id.isin(pairs[pairs.how == "name"].id_t)
out = pd.concat([F[["id", "rel", "class", "copy_of_test"]].assign(role="train_pool"),
                 T[["id", "rel", "class", "twin_in_train", "name_in_train"]].assign(role="uguz_test")])
out.to_csv("11_p16_recipe/p16_sets.csv", index=False)
print(f"P16 training pool {len(F)}: copies of a Uğuz test image {F.copy_of_test.sum()} · not {(~F.copy_of_test).sum()}")
print(f"Uğuz test {len(T)}: validated twin in pool {T.twin_in_train.sum()} · file-name match {T.name_in_train.sum()}")
print(pairs.groupby("how").size().to_dict(), "| classes pool:", F["class"].value_counts().to_dict(), "| test:", T["class"].value_counts().to_dict())
