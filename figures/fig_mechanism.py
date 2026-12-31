"""Study 1, retrospective diagnostic of the spatial split: error, spread and residual by distance from the source
(a) and 95% coverage by distance (b). Reads results/p3d_diag.json."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_style as S  # noqa: E402
pp, C = S.pp, S.C

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(S.FIGDIR, "fig_mechanism.pdf")
D = json.load(open(os.path.join(S.RESULTS, "p3d_diag.json")))
rows = D["D1_profile_near"] + D["D1_profile_far"]
d = np.array([0.5 * (r["d_lo"] + r["d_hi"]) for r in rows])
split = 0.5 * (D["D1_profile_near"][-1]["d_hi"] + D["D1_profile_far"][0]["d_lo"])

fig, (a, b) = pp.figure(S.PROFILE, span="text", height_cm=5.6, ncols=2)

for ax in (a, b):
    ax.axvspan(0, split, color=C["fill"], alpha=0.45, lw=0, zorder=0)

series = [("ures_med", r"Scaled residual $U_{\max}\,\overline{|r|}$", C["hybrid"], "s"),
          ("abs_err_med", "Absolute error", C["baseline"], "o"),
          ("bias", "Mean signed error", C["proposed"], "D"),
          ("s_epi_med", "Ensemble spread", C["physics"], "^")]
for key, lab, col, mk in series:
    a.plot(d, [r[key] for r in rows], "-", color=col, lw=0.8, marker=mk, ms=3.2, mfc="white" if key != "bias" else col,
           mec=col, label=lab)
a.set_yscale("log")
a.set(xlabel="Distance from the source centre (mm)", ylabel=r"Temperature error scale ($^\circ$C)", xlim=(0, 1.2), ylim=(0.3, 100))
a.text(0.03, 0.42, "calibration half", va="bottom")
a.text(split + 0.03, 0.42, "scored half", va="bottom")
a.legend(loc="upper right", frameon=False, handlelength=1.6)
pp.style(a)

for key in ("c3", "conf_res", "conf_ens", "scale"):
    st = S.style(key)
    b.plot(d, [r["cov95_" + key] for r in rows], "-", lw=0.8, **st)
b.axhline(0.95, color=C["neutral"], lw=0.6, ls="--")
b.set(xlabel="Distance from the source centre (mm)", ylabel="Empirical coverage of the 95% interval",
      xlim=(0, 1.2), ylim=(0.5, 1.01))
b.legend(loc="lower left", frameon=False, handlelength=1.6)
pp.style(b)

pp.panel_labels(fig)
os.makedirs(os.path.dirname(out), exist_ok=True)
pp.save(fig, out)
print("wrote", out)
