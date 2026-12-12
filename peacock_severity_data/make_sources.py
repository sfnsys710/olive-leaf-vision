"""sources.csv: for each of the 530 annotated leaves, where its photograph lives in the public source (archive + path), with
MD5 and size — the provenance record of the images shipped in the deposit. Also checks that each
mask lines up with the ORIGINAL file (annotation was done on JPEG q95 re-encodings: same size, near-identical pixels).
Run:  uv run --with pillow --with numpy python make_sources.py
"""
import csv, hashlib, os, unicodedata
import numpy as np
from PIL import Image

D = "/Users/soufiane/Desktop/ph/olive/data"
A = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/annotation"
OUT = "/Users/soufiane/Desktop/ph/olive/peacock_severity_data/olive_peacock_masks"
FOLDER = {"uguz_train4": "uguz/train4", "uguz_train3": "uguz/train3", "uguz_testpeacock": "uguz/test/olive_peacock_spot",
          "uguz_healthy": "uguz/Healthy", "diker_diseased": "zeytin/hastalıklı", "diker_healthy": "zeytin/sağlam"}  # as in prepare_*.py
RAR = {"Healthy": "Train1.rar", "aculus_olearius": "Train2.rar", "test": "test.rar", "train3": "train3.rar", "train4": "train4.rar"}
nfc = lambda s: unicodedata.normalize("NFC", s)

leaves = [(r["pilot_file"][:-4], f"{A}/pilot/{r['pilot_file']}", r["source_tag"], f"{FOLDER[r['source_tag']]}/{r['original_file']}")
          for r in csv.DictReader(open(f"{A}/pilot/pilot_list.csv"))]
leaves += [(r["file"][:-4], f"{A}/batches/{r['batch']}/{r['file']}", r["source_tag"], r["original"])
           for r in csv.DictReader(open(f"{A}/batches/batch_list.csv"))]

rows, diffs = [], []
for name, annotated, tag, original in leaves:
    path = f"{D}/{original}"
    if not os.path.exists(path): path = nfc(path) if os.path.exists(nfc(path)) else unicodedata.normalize("NFD", path)
    src, rel = original.split("/", 1)                       # 'uguz' | 'zeytin', path inside the extracted source
    raw = open(path, "rb").read(); im = Image.open(path).convert("RGB")
    mask = Image.open(f"{OUT}/masks/{name}.png")
    assert im.size == mask.size == Image.open(annotated).size, (name, im.size, mask.size)
    diff = float(np.abs(np.asarray(im, np.int16) - np.asarray(Image.open(annotated).convert("RGB"), np.int16)).mean())
    diffs.append(diff)
    rows.append({"name": name, "source": "uguz" if src == "uguz" else "diker", "class": "healthy" if tag.endswith("healthy") else "diseased",
                 "archive": f"github:sinanuguz/CNN_olive_dataset/{RAR[rel.split('/')[0]]}" if src == "uguz" else "kaggle:serhathoca/zeytin",
                 "path": nfc(rel), "ext": os.path.splitext(rel)[1], "md5": hashlib.md5(raw).hexdigest(), "bytes": len(raw),
                 "width": im.width, "height": im.height})

with open(f"{OUT}/sources.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
d = np.array(diffs)
print(f"{len(rows)} leaves · all sizes match masks · original vs annotated JPEG, mean abs pixel difference: "
      f"median {np.median(d):.2f}, max {d.max():.2f} grey levels · duplicate MD5s: {len(rows) - len({r['md5'] for r in rows})}")
