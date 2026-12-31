"""Study 2, one interpolation condition (median ensemble MAE of the group), section through the symmetry plane at
t = 1: reference temperature and the signed error of the raw and corrected means (top row); absolute error,
ensemble spread and scaled residual on one logarithmic scale (bottom row). Reads results/fig_field.npz."""
import os
import sys

import numpy as np
from matplotlib.colors import LogNorm, Normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_style as S  # noqa: E402
pp, C = S.pp, S.C

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(S.FIGDIR, "fig_field.pdf")
Z = np.load(os.path.join(S.RESULTS, "fig_field.npz"))
xi, z = Z["x"] - 1.5, Z["z"]                       # t = 1: source centre at x = 1.5 mm
ref = Z["ref"]
err, errc = Z["mean"] - ref, Z["corr"] - ref
EMAX, LOG = 5.0, (0.1, 300.0)

fig, ax = pp.figure(S.PROFILE, span="text", height_cm=5.2, nrows=2, ncols=3, sharex=True, sharey=True)


def show(a, v, cmap, norm, line="black"):
    m = a.pcolormesh(xi, z, v, cmap=cmap, norm=norm, shading="nearest", linewidth=0, rasterized=False)
    a.contour(xi, z, ref, levels=[1345.0], colors=line, linewidths=0.6)
    a.contour(xi, z, ref, levels=[30.0], colors=line, linewidths=0.5, linestyles="dashed")
    a.set_aspect("equal")
    a.set_xlim(xi[0] - 0.01, xi[-1] + 0.01); a.set_ylim(z[0] - 0.01, z[-1] + 0.01)
    return m


m0 = show(ax[0], ref, "inferno", Normalize(25.0, 1700.0), line="white")
m1 = show(ax[1], err, "RdBu_r", Normalize(-EMAX, EMAX))
show(ax[2], errc, "RdBu_r", Normalize(-EMAX, EMAX))
m3 = show(ax[3], np.clip(np.abs(err), *LOG), "viridis", LogNorm(*LOG))
show(ax[4], np.clip(Z["s"], *LOG), "viridis", LogNorm(*LOG))
show(ax[5], np.clip(Z["ures"], *LOG), "viridis", LogNorm(*LOG))

names = ["Reference temperature $T$", r"Error of the mean $\mu-T$", r"Error of the corrected mean $\tilde\mu-T$",
         r"Absolute error $|\mu-T|$", "Ensemble spread $s$", r"Scaled residual $U_{\max}\,\overline{|r|}$"]
for a, n in zip(ax, names):
    a.set_title(n, loc="right", pad=3)
for a in ax[3:]:
    a.set_xlabel(r"$x-1.5\,t$ (mm)")
for a in (ax[0], ax[3]):
    a.set_ylabel(r"$z$ (mm)")

fig.colorbar(m0, ax=ax[0], label="\u00b0C", shrink=0.8, pad=0.02, aspect=12, ticks=[25, 500, 1000, 1500])
fig.colorbar(m1, ax=ax[1:3], label="\u00b0C", shrink=0.8, pad=0.02, aspect=12, ticks=[-5, 0, 5], extend="both")
fig.colorbar(m3, ax=ax[3:6], label="\u00b0C", shrink=0.8, pad=0.02, aspect=12)

pp.panel_labels(fig)
os.makedirs(os.path.dirname(out), exist_ok=True)
pp.save(fig, out)
print("wrote", out)

# values quoted in the text for this section, written beside the data
cool, melt = ref < 30.0, ref > 1345.0
stats = dict(n_cool=int(cool.sum()), n_melt=int(melt.sum()),
             err_cool=round(float(np.mean(err[cool])), 2), errc_cool=round(float(np.mean(errc[cool])), 2),
             err_melt=round(float(np.mean(err[melt])), 2), errc_melt=round(float(np.mean(errc[melt])), 2),
             s_cool_med=round(float(np.median(Z["s"][cool])), 2), ures_cool_med=round(float(np.median(Z["ures"][cool])), 2),
             ures_melt_med=round(float(np.median(Z["ures"][melt])), 1), abs_cool_med=round(float(np.median(np.abs(err[cool]))), 2))
import json  # noqa: E402
json.dump(stats, open(os.path.join(S.RESULTS, "fig_field_stats.json"), "w"), indent=1)
print(stats)
