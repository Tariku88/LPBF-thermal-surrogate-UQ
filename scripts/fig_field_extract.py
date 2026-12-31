"""Extract the data of the field-map figure (Study 2, descriptive; no test is re-run).

Uses the frozen loaders of p3f_uq.py and the offset fit of p3methods unchanged:
  - regime offsets fitted on the 12 calibration conditions, as in the scored analysis;
  - the interpolation condition whose ensemble-mean MAE is the median of the group (rule fixed here);
  - the section y = first point row (symmetry plane side) at the last snapshot t = 1.
Output: results/fig_field.npz and results/fig_field.json.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import p3f_uq as Q
from riuq3d import p3methods as PM


def main():
    res = json.load(open(Q.OUTF))
    fine = set(res.get("gate_needs_fine", []))
    groups = Q.conditions()
    cal = Q.concat([Q.load_cond(n, fine) for n, _ in groups["calib"]])
    shift = PM.debias_fit(Q.ens_view(cal))

    maes = []
    for n, _ in groups["interp"]:
        c = Q.load_cond(n, fine)
        maes.append((float(np.mean(np.abs(c["pred"][:4].mean(0) - c["ref"]))), n))
    maes.sort()
    mae_sel, name = maes[len(maes) // 2]

    c = Q.load_cond(name, fine)
    pts = np.load("%s/%s.npz" % (Q.CACHE, name))["pts"].astype(np.float64)
    ev = Q.ens_view(c)
    corr = PM.debias_apply(ev, shift)["mean"]
    t, x, y, z = pts.T
    ymin = np.min(y)
    m = (np.abs(t - 1.0) < 1e-6) & (np.abs(y - ymin) < 1e-9)
    xs, zs = np.unique(np.round(x[m], 6)), np.unique(np.round(z[m], 6))
    ix = np.searchsorted(xs, np.round(x[m], 6)); iz = np.searchsorted(zs, np.round(z[m], 6))

    def grid(v):
        g = np.full((len(zs), len(xs)), np.nan); g[iz, ix] = v[m]; return g

    np.savez_compressed(os.path.join(HERE, "..", "results", "fig_field.npz"),
                        x=xs, z=zs, ref=grid(ev["ref"]), mean=grid(ev["mean"]), corr=grid(corr),
                        s=grid(ev["s_epi"]), ures=grid(Q.UMAX * ev["abs_res"]))
    meta = dict(condition=name, params=[float(v) for v in dict(groups["interp"])[name]] if isinstance(dict(groups["interp"])[name], (list, tuple)) else dict(groups["interp"])[name],
                y_section=float(ymin), t=1.0, mae_selected=round(mae_sel, 3),
                mae_interp_sorted=[(n, round(v, 3)) for v, n in maes], shift=[round(float(v), 3) for v in shift],
                ref_file=c["ref_file"], n_section=int(m.sum()))
    json.dump(meta, open(os.path.join(HERE, "..", "results", "fig_field.json"), "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("condition", "params", "y_section", "mae_selected", "shift", "n_section", "ref_file")}))


if __name__ == "__main__":
    main()
