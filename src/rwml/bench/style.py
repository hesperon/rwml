"""One look for every benchmark figure (docs and website): colours, fonts, sizes, and saving as SVG and PNG."""
from pathlib import Path

# colours by role; the method under test is always ACCENT, its plain twin BASE, the rest NEUTRAL
ACCENT, BASE, NEUTRAL, GAIN, LOSS, GRID = "#C2410C", "#1D4ED8", "#6B7280", "#15803D", "#B91C1C", "#E5E7EB"
BENCH = {"nab": "#7C3AED", "m4": "#0E7490", "nn5": "#A16207"}
RC = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
      "axes.edgecolor": "#9CA3AF",
      "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
      "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "xtick.labelsize": 8,
      "ytick.labelsize": 8, "figure.dpi": 100, "savefig.bbox": "tight", "svg.fonttype": "none"}


def pct_axis(axis, ticks=(-10, -5, -2, -1, 0, 1, 2, 5, 10, 20, 50)):
    """symmetric-log axis of percentages with plain labels (-5%, 0%, 10%)"""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    axis.set_major_locator(FixedLocator(list(ticks)))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0%"))


def use():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC)
    return plt


def save(fig, out, name, dpi=150):
    """writes <out>/<name>.png and <out>/<name>.svg; returns the two paths"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.svg"]
    fig.savefig(paths[0], dpi=dpi)
    fig.savefig(paths[1])
    return paths
