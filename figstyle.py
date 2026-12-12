"""Shared figure style: green / yellow, print-ready.
Categorical order is fixed (never cycled); checked with a colour-vision-deficiency validator (all checks pass, light mode).
GOLD has low contrast on white → every gold mark carries a direct label or sits next to a labelled mark."""
import matplotlib as mpl

GREEN, GOLD, TEAL, OLIVE = "#2F7F46", "#D9A400", "#0080A0", "#8C8C1E"   # categorical, in this order
CAT = [GREEN, GOLD, TEAL, OLIVE]
INK, INK2, MUTED, GRID = "#1E2A20", "#4A564C", "#8A8F86", "#E4E6DF"   # text, secondary text, references, grid
SEQ = "YlGn"                                                          # sequential (magnitude): yellow → green
PAPER = "#FFFFFF"


def setup():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": PAPER, "axes.facecolor": PAPER,
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2, "lines.markersize": 6,
        "axes.prop_cycle": mpl.cycler(color=CAT), "axes.titlelocation": "left", "axes.titlepad": 8,
    })


def save(fig, path):
    fig.savefig(path + ".png"); fig.savefig(path + ".pdf"); print("saved", path + ".png / .pdf")
