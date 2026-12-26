"""OriginPro style for the paper. Mirror ticks on all four sides of numeric plots.

Use one midpoint per linear interval. Set log subdivisions in data units and
omit minor ticks on categories and whole counts. Use the plotted artists as
legend handles so the rectangles, line styles and marker shapes match.
Filled markers have no outline. Open markers use their series color.
"""
import csv
from itertools import zip_longest
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib import font_manager

COLORS = ["#000000", "#FF0000", "#0000FF", "#FF00FF", "#808000",
          "#000080", "#8000FF", "#800080", "#800000", "#008080"]
MARKERS = ["s", "o", "^", "v", "D", "<", ">", "h", "p", "*"]
FONTS = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
WIDTHS = {"neurips": 5.5, "iclr": 5.5, "icml": 6.75, "icml-col": 3.25, "nature": 7.2, "nature-col": 3.5}


def _font():
    if not any(f.name == "Arial" for f in font_manager.fontManager.ttflist):
        for path in font_manager.findSystemFonts():
            if Path(path).stem.lower().startswith("arial"):
                font_manager.fontManager.addfont(path)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next(f for f in FONTS if f in installed)


def apply():
    font = _font()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONTS,
        "mathtext.fontset": "custom",
        "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
        "mathtext.sf": font, "mathtext.cal": font,
        "font.size": 14, "axes.labelsize": 16, "axes.titlesize": 16,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 12,
        "figure.figsize": (5.0, 4.0),
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.linewidth": 1.5, "axes.edgecolor": "black", "axes.grid": False,
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.prop_cycle": cycler(color=COLORS),
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.bottom": True, "xtick.top": True, "ytick.left": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.minor.ndivs": 2, "ytick.minor.ndivs": 2,
        "xtick.major.size": 7, "ytick.major.size": 7,
        "xtick.minor.size": 4, "ytick.minor.size": 4,
        "xtick.major.width": 1.5, "ytick.major.width": 1.5,
        "xtick.minor.width": 1.0, "ytick.minor.width": 1.0,
        "xtick.major.pad": 6, "ytick.major.pad": 6,
        "lines.linewidth": 1.8, "lines.markersize": 7,
        "lines.markeredgewidth": 0, "lines.markeredgecolor": "auto",
        "scatter.edgecolors": "none",
        "patch.edgecolor": "black", "patch.force_edgecolor": True, "patch.linewidth": 1.0,
        "hatch.linewidth": 1.0,
        "errorbar.capsize": 3,
        "boxplot.showmeans": True,
        "boxplot.boxprops.linewidth": 1.5, "boxplot.whiskerprops.linewidth": 1.5,
        "boxplot.capprops.linewidth": 1.5,
        "boxplot.medianprops.color": "black", "boxplot.medianprops.linewidth": 1.5,
        "boxplot.meanprops.marker": "s", "boxplot.meanprops.markersize": 5,
        "boxplot.meanprops.markerfacecolor": "0.3", "boxplot.meanprops.markeredgecolor": "none",
        "boxplot.flierprops.marker": "o", "boxplot.flierprops.markersize": 4,
        "contour.linewidth": 1.0,
        "legend.frameon": False, "legend.handlelength": 1.8,
        "legend.handletextpad": 0.55, "legend.columnspacing": 1.6,
        "legend.numpoints": 1, "legend.scatterpoints": 1,
        "savefig.dpi": 600, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def figsize(width, label_pt=9, aspect=0.8):
    """Figure size whose axis labels print at `label_pt` once the figure is placed `width` inches wide."""
    w = width * mpl.rcParams["axes.labelsize"] / label_pt
    return w, w * aspect


def printed_sizes(fig, width):
    """Smallest and largest font size (pt) of the saved figure when placed `width` inches wide."""
    fig.canvas.draw()
    scale = width / fig.get_tightbbox().width
    sizes = [t.get_fontsize() for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    return round(float(min(sizes) * scale), 1), round(float(max(sizes) * scale), 1)


def panel_labels(axes, start="a", inside=False, fmt="({})"):
    offset, ha, va = ((6, -6), "left", "top") if inside else ((-8, 6), "right", "bottom")
    for i, ax in enumerate(axes):
        ax.annotate(fmt.format(chr(ord(start) + i)), xy=(0, 1), xycoords="axes fraction",
                    xytext=offset, textcoords="offset points", ha=ha, va=va,
                    fontsize=16, fontweight="bold")


def image_axes(ax):
    ax.minorticks_off()
    ax.tick_params(which="both", length=0)


def colorbar(mappable, ax, label=None):
    cb = ax.figure.colorbar(mappable, ax=ax, label=label)
    cb.outline.set_linewidth(1.5)
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=0)
    return cb


def twin_y(ax, color):
    ax2 = ax.twinx()
    ax2.tick_params(axis="y", which="both", colors=color)
    ax2.spines["right"].set_color(color)
    ax2.yaxis.label.set_color(color)
    return ax2


def write_csv(data, path):
    if hasattr(data, "to_csv"):
        data.to_csv(path, index=False)
        return
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(data)
        writer.writerows(zip_longest(*data.values(), fillvalue=""))


def save(fig, stem, data, formats=("pdf", "svg", "png")):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    zlabels = [ax.zaxis.label for ax in fig.axes if ax.name == "3d"]
    for ext in formats:
        metadata = {"CreationDate": None} if ext == "pdf" else None
        fig.savefig(stem.parent / f"{stem.name}.{ext}", bbox_extra_artists=zlabels or None,
                    metadata=metadata)
    if data is not None:
        write_csv(data, stem.parent / f"{stem.name}.csv")
    plt.close(fig)


apply()
