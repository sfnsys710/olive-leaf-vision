"""Figures and summary tables for the peacock spot severity runs — every number read from the Kaggle run outputs (no hand-typed values).
Run from this folder: uv run --with pandas --with matplotlib --with numpy --with pillow --with scipy python make_figures.py"""
import os, sys, glob
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
from figstyle import setup, save, GREEN, GOLD, TEAL, OLIVE, INK, INK2, MUTED

setup()
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
RUNS = os.path.join(HERE, "../notebooks/second_run_validation")
DATA = os.path.join(HERE, "../../peacock_severity_data/olive_peacock_masks")
MODELS = {"A": "A_unet_scratch", "C": "C_unet_resnet34_imagenet", "D": "D_dinov2_frozen", "E": "E_siglip2_frozen",
          "F": "F_segformer_b2", "G": "G_qwen3vl_frozen"}
NAME = {"A": "A  U-Net, scratch", "C": "C  ResNet-34 U-Net, ImageNet", "F": "F  SegFormer-B2, fine-tuned",
        "D": "D  DINOv2-L, frozen", "E": "E  SigLIP2, frozen", "G": "G  Qwen3-VL encoder, frozen"}
FAMILY = {"A": ("trained from scratch", OLIVE), "C": ("pretrained, fine-tuned", GREEN), "F": ("pretrained, fine-tuned", GREEN),
          "D": ("frozen foundation encoder", TEAL), "E": ("frozen foundation encoder", TEAL), "G": ("frozen foundation encoder", TEAL)}
EXPS = [("cv", "5-fold CV (530 leaves)"), ("uguz->diker", "Uğuz → Diker (test 107)"), ("diker->uguz", "Diker → Uğuz (test 423)")]
ORDER = ["A", "C", "F", "D", "E", "G"]

P = pd.concat([pd.read_csv(f"{RUNS}/{d}/output/predictions.csv") for d in MODELS.values()], ignore_index=True)
S = pd.concat([pd.read_csv(f"{RUNS}/{d}/output/results_mean_std.csv", header=[0, 1], index_col=[0, 1, 2]) for d in MODELS.values()])
S.index.names = ["model", "input", "exp"]
S.to_csv(os.path.join(FIG, "table_results_mean_std_all_models.csv"))

# ---------- Figure 1: example annotations ----------
SRC = {"uguz": "Uğuz", "diker": "Diker"}
rgb = lambda h: [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
sp = pd.read_csv(f"{DATA}/splits.csv")
picks = [sp[(sp.source == "uguz") & (sp["class"] == "healthy")].iloc[0],
         sp[(sp.source == "uguz") & (sp.severity.between(4, 6))].iloc[0],
         sp[(sp.source == "uguz") & (sp.severity.between(25, 35)) & (sp.n_unsure > 0)].iloc[0],
         sp[(sp.source == "diker") & (sp.severity.between(15, 22))].iloc[0],
         sp[(sp.source == "diker") & (sp.severity > 35)].iloc[0]]
fig, ax = plt.subplots(2, len(picks), figsize=(11, 4.6), gridspec_kw=dict(height_ratios=[1, 1]))
for c, r in enumerate(picks):
    im = np.asarray(Image.open(glob.glob(f"{DATA}/images/{r['name']}.*")[0]).convert("RGB"))
    m = np.asarray(Image.open(glob.glob(f"{DATA}/masks/{r['name']}.*")[0]))
    ys, xs = np.nonzero(m > 0); pad = 20
    box = (slice(max(0, ys.min() - pad), ys.max() + pad), slice(max(0, xs.min() - pad), xs.max() + pad))
    im, mm = im[box], m[box]
    if im.shape[0] > im.shape[1]: im, mm = np.rot90(im), np.rot90(mm)        # upright leaves → horizontal, like the others
    ax[0, c].imshow(im); ov = im.astype(float) / 255 * 0.55 + 0.45
    for v, col in [(2, GOLD), (3, TEAL)]:
        ov[mm == v] = rgb(col)
    edge = (mm > 0) & ~ndi.binary_erosion(mm > 0, iterations=3); ov[edge] = rgb(GREEN)
    ax[1, c].imshow(ov)
    for a in ax[:, c]: a.set_axis_off(); a.grid(False)
    ax[0, c].set_title(f"{SRC[r.source]} · {r['class']}", fontsize=8.5, loc="center")
    ax[1, c].set_title(f"severity {r.severity:.1f} %  ·  {r.n_lesions} lesion{'s' if r.n_lesions != 1 else ''}" + (f" ({r.n_unsure} unsure)" if r.n_unsure else ""),
                       fontsize=8, loc="center", fontweight="normal", color=INK2)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=GREEN, label="leaf outline"), Patch(color=GOLD, label="lesion"), Patch(color=TEAL, label="lesion marked unsure")],
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
fig.suptitle("Leaf and lesion annotations on the two sources (top: photo, bottom: masks)", x=0.01, ha="left", fontweight="bold", fontsize=10)
plt.tight_layout(); save(fig, f"{FIG}/fig1_annotation_examples"); plt.close(fig)

# ---------- Figure 2: lesion Dice per model and setting ----------
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for k, (e, title) in enumerate(EXPS):
    for y, mdl in enumerate(ORDER):
        mean, sd = S.loc[(mdl, "full", e), ("lesion_dice", "mean")], S.loc[(mdl, "full", e), ("lesion_dice", "std")]
        fam, col = FAMILY[mdl]
        ax[k].plot([0, mean], [y, y], color=col, lw=2, alpha=0.35, solid_capstyle="round")
        ax[k].errorbar(mean, y, xerr=sd, fmt="o", color=col, ms=8, mec="white", mew=1.5, capsize=3, elinewidth=1.2)
        ax[k].text(mean + sd + 0.03, y, f"{mean:.2f}", va="center", fontsize=8, color=INK)
    ax[k].set_title(title, fontsize=9); ax[k].set_xlim(0, 1.05); ax[k].set_xlabel("lesion Dice (mean ± s.d.)")
    ax[k].grid(axis="y", visible=False)
ax[0].set_yticks(range(len(ORDER)), [NAME[m] for m in ORDER]); ax[0].invert_yaxis()
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, ms=8, label=l) for l, c in
                    [("trained from scratch", OLIVE), ("pretrained, fine-tuned", GREEN), ("frozen foundation encoder + linear head", TEAL)]],
           loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.1))
fig.suptitle("Lesion segmentation within source and across sources", x=0.01, ha="left", fontweight="bold", fontsize=10)
plt.tight_layout(); save(fig, f"{FIG}/fig2_lesion_dice"); plt.close(fig)

# ---------- Figure 3: predicted vs annotated severity ----------
panels = [("F", "cv", "F SegFormer-B2 · 5-fold CV"), ("F", "uguz->diker", "F SegFormer-B2 · Uğuz → Diker"),
          ("F", "diker->uguz", "F SegFormer-B2 · Diker → Uğuz"), ("D", "diker->uguz", "D DINOv2 frozen · Diker → Uğuz")]
fig, ax = plt.subplots(1, 4, figsize=(12, 3.4), sharex=True, sharey=True)
for a, (mdl, e, title) in zip(ax, panels):
    d = P[(P.model == mdl) & (P.exp == e) & (P.input == "full")]
    d = d.groupby(["name", "source"], as_index=False)[["sev_true", "sev_pred"]].mean()      # mean over seeds (cross-source)
    for src, col in [("uguz", GREEN), ("diker", GOLD)]:
        x = d[d.source == src]; a.scatter(x.sev_true, x.sev_pred, s=10, color=col, alpha=0.75, lw=0, label=SRC[src])
    a.plot([0, 65], [0, 65], color=MUTED, lw=1, ls="--")
    r = np.corrcoef(d.sev_true, d.sev_pred)[0, 1]; mae = (d.sev_true - d.sev_pred).abs().mean()
    a.text(0.04, 0.95, f"r = {r:.2f}\nMAE = {mae:.1f} points\nn = {len(d)} leaves", transform=a.transAxes, va="top", fontsize=8)
    a.set_title(title, fontsize=8.5); a.set_xlabel("annotated severity (% of leaf)")
ax[0].set_ylabel("predicted severity (%)"); ax[0].set_xlim(-2, 65); ax[0].set_ylim(-2, 65)
ax[0].legend(loc="lower right", markerscale=1.8)
fig.suptitle("Severity measured from predicted masks vs annotation (cross-source points: mean of 3 seeds)", x=0.01, ha="left", fontweight="bold", fontsize=10)
plt.tight_layout(); save(fig, f"{FIG}/fig3_severity_scatter"); plt.close(fig)

# ---------- Figure 4: full image vs leaf-first ----------
LF = ["C", "D", "E", "G"]
fig, ax = plt.subplots(1, 3, figsize=(11, 2.9), sharey=True)
for k, (e, title) in enumerate(EXPS):
    for y, mdl in enumerate(LF):
        full, lf = (S.loc[(mdl, i, e), ("lesion_dice", "mean")] for i in ("full", "leaf"))
        ax[k].plot([full, lf], [y, y], color=MUTED, lw=1.5)
        ax[k].plot(full, y, "o", color=GREEN, ms=8, mec="white", mew=1.5); ax[k].plot(lf, y, "D", color=GOLD, ms=7, mec=INK2, mew=0.6)
        ax[k].text(max(full, lf) + 0.03, y, f"{lf - full:+.3f}", va="center", fontsize=8, color=INK)
    ax[k].set_title(title, fontsize=9); ax[k].set_xlim(0, 1.05); ax[k].set_xlabel("lesion Dice"); ax[k].grid(axis="y", visible=False)
ax[0].set_yticks(range(len(LF)), [NAME[m] for m in LF]); ax[0].invert_yaxis()
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=GREEN, ms=8, label="full image"),
                    plt.Line2D([], [], marker="D", ls="", color=GOLD, mec=INK2, ms=7, label="leaf-first (background blanked)")],
           loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.12))
fig.suptitle("Blanking the background does not help segmentation (label: leaf-first − full)", x=0.01, ha="left", fontweight="bold", fontsize=10)
plt.tight_layout(); save(fig, f"{FIG}/fig5_leaf_first"); plt.close(fig)

# ---------- Figure 5: what limits transfer — Diker → Uğuz per leaf, by annotated severity ----------
d = P[(P.exp == "diker->uguz") & (P.input == "full") & (P["class"] == "diseased")]
d = d.groupby(["model", "name"], as_index=False)[["lesion_dice", "sev_true"]].mean()
bins = [0, 5, 10, 20, 70]; d["bin"] = pd.cut(d.sev_true, bins, labels=["< 5 %", "5–10 %", "10–20 %", "≥ 20 %"])
g = d.groupby(["model", "bin"], observed=True).lesion_dice.mean().unstack()
fig, ax = plt.subplots(figsize=(6.5, 3.2))
for mdl, col, mk in [("F", GREEN, "o"), ("C", OLIVE, "s"), ("D", TEAL, "D"), ("G", GOLD, "^")]:
    ax.plot(range(4), g.loc[mdl].values, marker=mk, color=col, ms=7, mec="white", mew=1, label=NAME[mdl])
    ax.text(3.08, g.loc[mdl].values[-1], mdl, va="center", fontsize=8, color=INK)
ax.set_xticks(range(4), g.columns); ax.set_xlabel("annotated severity of the Uğuz test leaf"); ax.set_ylabel("lesion Dice (mean)")
ax.set_ylim(0, 1); ax.legend(loc="upper left", fontsize=7.5)
ax.set_title("Diker → Uğuz: where fine-tuned models fail (423 Uğuz leaves, 3 seeds)", fontsize=9.5)
plt.tight_layout(); save(fig, f"{FIG}/fig4_transfer_by_severity"); plt.close(fig)
g.round(3).to_csv(f"{FIG}/table_diker_to_uguz_by_severity.csv")
print(g.round(3).to_string())

# ---------- Figure 0: how the three studies connect ----------
from matplotlib.patches import FancyBboxPatch
steps = [("Public olive leaf data", "11 collections, 137,882 images\n3 originals with a paper; most\nothers copies, augmentations, merges", MUTED),
         ("1  Audit", "copies, leaks between train and test,\nbackground and session shortcuts\n→ companion audit (submitted)", OLIVE),
         ("2  Signal check", "leaf only transfers across sources\n(0.89–0.96); background, colour,\n8×8 fall to or towards chance", TEAL),
         ("3  Clean annotated dataset", "530 leaves, 2 independent sources,\n1,232 lesion polygons\n→ companion data article (submitted)", GOLD),
         ("4  Severity (this paper)", "7 segmentation models,\n5-fold CV + cross-source\nin both directions", GREEN)]
fig, ax = plt.subplots(figsize=(12, 2.0)); ax.set_xlim(0, 5); ax.set_ylim(0, 1); ax.set_axis_off()
for k, (t, d, col) in enumerate(steps):
    ax.add_patch(FancyBboxPatch((k + 0.06, 0.08), 0.84, 0.84, boxstyle="round,pad=0.02,rounding_size=0.06", fc=col, ec="none", alpha=0.18))
    ax.add_patch(FancyBboxPatch((k + 0.06, 0.74), 0.84, 0.18, boxstyle="round,pad=0.02,rounding_size=0.06", fc=col, ec="none"))
    ax.text(k + 0.48, 0.83, t, ha="center", va="center", fontsize=9, fontweight="bold", color="white" if col not in (GOLD,) else INK)
    ax.text(k + 0.48, 0.42, d, ha="center", va="center", fontsize=7.8, color=INK, linespacing=1.4)
    if k < len(steps) - 1: ax.annotate("", xy=(k + 1.06, 0.5), xytext=(k + 0.92, 0.5), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5))
plt.tight_layout(); save(fig, f"{FIG}/fig0_study_workflow"); plt.close(fig)
