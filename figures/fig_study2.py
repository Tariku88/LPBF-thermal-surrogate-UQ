"""Study 2 (prospective test of BCC): calibration error by group with its 95% bootstrap interval (a), 95% coverage
by distance quintile on the spatial split (b), and the 95% interval score by group (c). Reads results/p3f_uq.json."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_style as S  # noqa: E402
pp, C = S.pp, S.C

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(S.FIGDIR, "fig_study2.pdf")
R = json.load(open(os.path.join(S.RESULTS, "p3f_uq.json")))["groups"]
groups = ["interp", "extrap", "far", "spatial"]
glab = ["Interp.", "Extrap.", "Far", "Spatial"]
arms = ["c3", "scale", "mond_T", "conf_ens", "db_conf_ens"]
off = {a: (i - (len(arms) - 1) / 2) * 0.14 for i, a in enumerate(arms)}

fig, (a, b, c) = pp.figure(S.PROFILE, span="text", height_cm=5.4, ncols=3)

for arm in arms:
    st = S.style(arm, ms=3.4)
    for gi, g in enumerate(groups):
        v = R[g]["point"][arm]["CE"]
        lo, hi = R[g]["ci"][arm]["CE"]
        a.plot([gi + off[arm]] * 2, [lo, hi], "-", color=st["color"], lw=0.7)
        a.plot(gi + off[arm], v, ls="none", **{k: st[k] for k in st if k != "label"})
    a.plot([], [], ls="none", **st)
a.set(xticks=range(4), xticklabels=glab, ylabel="Calibration error", xlim=(-0.5, 3.5), ylim=(0, 0.2))
a.legend(loc="upper left", frameon=False, handlelength=1.0)
pp.style(a)

q = [1, 2, 3, 4, 5]
for arm in ("c3", "conf_ens", "db_conf_ens"):
    st = S.style(arm)
    b.plot(q, R["spatial"]["point"][arm]["cov95_by_d"], "-", lw=0.8, **st)
b.axhline(0.95, color=C["neutral"], lw=0.6, ls="--")
b.set(xticks=q, xlabel="Distance quintile of the scored half", ylabel="Empirical coverage of the 95% interval",
      xlim=(0.6, 5.4), ylim=(0.80, 1.0))
pp.style(b)

for arm in ("c3", "conf_ens", "db_conf_ens"):
    st = S.style(arm, ms=3.4)
    o = {"c3": -0.16, "conf_ens": 0.0, "db_conf_ens": 0.16}[arm]
    c.plot([gi + o for gi in range(4)], [R[g]["point"][arm]["IS95"] for g in groups], ls="none",
           **{k: st[k] for k in st if k != "label"})
c.set_yscale("log")
c.set(xticks=range(4), xticklabels=glab, ylabel=r"95% interval score ($^\circ$C)", xlim=(-0.5, 3.5), ylim=(8, 150))
pp.style(c)

pp.panel_labels(fig)
pp.save(fig, out)
print("wrote", out)
