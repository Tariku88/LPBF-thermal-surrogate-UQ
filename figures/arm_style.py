"""One colour and one marker per interval method for every figure of the paper.

The proposed method (BCC, offset-corrected spread conformal) is red and FILLED; its main comparison (spread
conformal without the correction) is black and OPEN; every other method is open in its own colour.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import paperplot as pp  # noqa: E402

C = pp.COLORS
HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = os.path.join(HERE, "style.json")
FIGDIR = os.path.join(HERE, "..", "paper_figures")
RESULTS = os.path.join(HERE, "..", "results")

# method key -> (colour, marker, filled, label)
METHOD = {
    "db_conf_ens": (C["proposed"], "o", True, "BCC"),
    "conf_ens": (C["baseline"], "o", False, "Spread conformal"),
    "c3": (C["hybrid"], "s", False, "ResCUE"),
    "scale": (C["physics"], "^", False, "Global rescale"),
    "conf": (C["neutral"], "v", False, "Plain conformal"),
    "conf_res": (C["model"], "D", False, "Residual conformal"),
    "mond_T": (C["ml"], "<", False, "Regime Mondrian"),
}


def style(key, ms=3.6):
    col, mk, filled, lab = METHOD[key]
    return dict(color=col, marker=mk, mec=col, mfc=col if filled else "white", ms=ms, mew=0.8, label=lab)
