# -*- coding: utf-8 -*-
"""paperplot: data plots in the manuscript style with matplotlib, at the widths of the journal.

The same style as the MATLAB helpers (assets/matlab/pf_*.m), for projects that plot in Python. The figure is created
at the size it is PRINTED, so a font size in points is the size on the page and every text has the one size of the
journal's profile. It is saved at exactly that size: never with bbox_inches="tight", which changes the width and
with it the printed type size.

    import paperplot as pp
    fig, axes = pp.figure("journal.json", span="text", height_cm=6.2, ncols=3)   # or span="column"
    ax = axes[0]; ax.plot(x, y, color=pp.COLORS["proposed"]); pp.style(ax)
    pp.panel_labels(fig)                      # bold (a), (b), (c), or the journal's form
    pp.save(fig, "fig_result.pdf")            # vector PDF, TrueType fonts embedded

Without a profile: pp.figure(linewidth_pt=468, size_pt=7, height_cm=6.2, ncols=3).
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib import rcParams                      # noqa: E402

# One colour per method family, used identically in every figure of the paper (same values as pf_colors.m).
COLORS = {
    "physics": (0.00, 0.35, 0.61),      # blue: classical or physical method
    "ml": (0.83, 0.37, 0.00),           # orange: learned method
    "hybrid": (0.47, 0.13, 0.53),       # purple: combination of the two
    "model": (0.00, 0.50, 0.35),        # green: fitted physical model
    "baseline": (0.08, 0.08, 0.08),     # black: the comparison of the main result, drawn OPEN
    "proposed": (0.78, 0.12, 0.16),     # red: the proposed method, drawn FILLED
    "neutral": (0.40, 0.40, 0.40),      # reference lines, benchmarks
    "light": (0.75, 0.75, 0.75),        # connecting lines, ablation edges
    "fill": (0.86, 0.86, 0.86),         # ablation bars
}
INK = (0.15, 0.15, 0.15)
SANS = ("arial", "helvet", "calibri", "verdana", "tahoma", "segoe", "dejavu sans", "liberation sans", "myriad")
_STATE = {"panel": "(a)", "panel_pt": None, "size": 7.0}


def setup(size_pt=7.0, font="Times New Roman"):
    """One size and one typeface for every text; thin dark axes; ticks outward; no box; dotted light grid."""
    sans = any(k in font.lower() for k in SANS)
    rcParams.update({
        "font.family": "sans-serif" if sans else "serif",
        "font.sans-serif": [font, "Arial", "Helvetica", "DejaVu Sans"],
        "font.serif": [font, "Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "custom" if sans else "stix",
        "font.size": size_pt, "axes.labelsize": size_pt, "axes.titlesize": size_pt,
        "xtick.labelsize": size_pt, "ytick.labelsize": size_pt, "legend.fontsize": size_pt,
        "figure.titlesize": size_pt,
        "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": (0.80, 0.80, 0.80), "grid.linestyle": ":", "grid.linewidth": 0.5,
        "lines.linewidth": 1.0, "lines.markersize": 3.6, "patch.linewidth": 0.6,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,       # TrueType in the file: no Type 3 fonts
        "savefig.dpi": 600, "figure.dpi": 150,
    })
    if sans:
        rcParams["mathtext.rm"], rcParams["mathtext.it"], rcParams["mathtext.bf"] = font, font + ":italic", font + ":bold"
    _STATE["size"] = size_pt


def figure(profile=None, span="text", height_cm=6.2, nrows=1, ncols=1, linewidth_pt=None, size_pt=None, font=None,
           share=1.0, **subplots_kw):
    """A figure at its printed size. profile: a journal profile (file or bundled name); span: 'text', 'column' or
    one of the journal's named figure widths. share: the fraction of that width the figure is included at
    (\\includegraphics[width=0.8\\linewidth] -> share=0.8). Returns (fig, list of axes)."""
    if profile:
        import journal_profile as jp
        prof = jp.load(profile) if isinstance(profile, (str, os.PathLike)) else profile
        fg = prof["figures"]
        linewidth_pt = linewidth_pt or jp.width_pt(prof, span)[1]
        size_pt = size_pt or fg["size_pt"]
        font = font or fg["font"]
        _STATE["panel"], _STATE["panel_pt"] = fg["panel_label"], fg.get("panel_label_pt")
    setup(size_pt or 7.0, font or "Times New Roman")
    w_in = (linewidth_pt or 468.0) * share / 72.0
    fig, axes = plt.subplots(nrows, ncols, figsize=(w_in, height_cm / 2.54), layout="constrained", squeeze=False,
                             **subplots_kw)
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.04, hspace=0.04)
    return fig, list(axes.ravel())


def style(ax, grid="y"):
    """Call after plotting: no title, dotted grid on the value axis only ('y', 'x', 'both' or None)."""
    ax.set_title("")
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, axis=grid)
    return ax


def panel_labels(fig, form=None, size_pt=None):
    """Bold panel letters at the top left of each axes, in reading order. A figure with one axes gets none.
    form: '(a)' or 'a'; by default the form of the journal profile."""
    form = form or _STATE["panel"]
    axes = [a for a in fig.axes if a.get_visible() and a.get_label() != "<colorbar>"]
    if len(axes) < 2:
        return
    axes.sort(key=lambda a: (-round(a.get_position().y1, 1), a.get_position().x0))
    for i, a in enumerate(axes):
        letter = "abcdefghijklmnop"[i]
        a.set_title(letter if form == "a" else "(%s)" % letter, loc="left", fontweight="bold",
                    fontsize=size_pt or _STATE["panel_pt"] or _STATE["size"], pad=3)


def save(fig, path):
    """Vector PDF at exactly the size of the figure (and a PNG beside it to look at)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    if path.lower().endswith(".pdf"):
        fig.savefig(path[:-4] + ".png", dpi=300)
    w, h = fig.get_size_inches()
    print("wrote %s (%.1f x %.1f cm, type %.1f pt as printed)" % (path, w * 2.54, h * 2.54, _STATE["size"]))
    plt.close(fig)
