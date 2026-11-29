"""Shared figure style.

Colour rules (validated with the dataviz palette validator):
- 11 positions never get 11 hues. Colour encodes the *line* (3 hues, all-pairs CVD-safe);
  per-position identity comes from the axis label or from small multiples.
- Magnitude (confusion matrix, counts) -> single-hue blue ramp.
- Signed values (correlation, z-scores) -> blue <-> red with a grey midpoint.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from . import config as C

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
CONTEXT = "#d4d4d4"   # grey for de-emphasised context points

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LINE_COLOR = dict(zip(C.LINES, SERIES[:3]))          # Defense blue, Midfield orange, Attack aqua
POS_COLOR = {p: LINE_COLOR[C.LINE_OF[p]] for p in C.POSITIONS}

BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#c22d2e"])


def setup():
    mpl.rcParams.update({
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def line_legend(ax, **kw):
    """Legend for the 3 line colours."""
    from matplotlib.patches import Patch
    handles = [Patch(color=LINE_COLOR[l], label=l) for l in C.LINES]
    return ax.legend(handles=handles, **kw)


def save(fig, name: str):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"saved {path.relative_to(C.ROOT)}")
    return path
