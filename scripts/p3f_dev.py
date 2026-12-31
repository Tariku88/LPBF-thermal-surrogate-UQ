"""DEVELOPMENT run of the floor-term arms on the Phase 2 (3D) data. Not a test.

The Phase 2 data were used to diagnose the failure that motivated the floor term, so every
number here is in-sample with respect to the method's design. It is used only to check that the
fit behaves (no endpoint fits, sensible gamma and c) and to write the Phase 3 predictions. The
claims are tested on newly drawn conditions (PREREG_phase3_floor.md).

Output: results/p3f_dev.json and a printed table.
"""
import json, os, sys, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3d_uq as Q
from p3d_uq import U, UMAX
from riuq3d import floor as F

OLD = ("c3", "scale", "conf_ens")
NEW = ("c3f", "addc", "conf_c3f")


def evaluate(cal, evl, dist=None, edges=None):
    ce_, ev = Q.ens_view(cal), Q.ens_view(evl)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        V = U.build_variants(ce_, ev, UMAX, variants=OLD)
        V.update(F.build(ce_, ev, UMAX, NEW))
        V.update({k + "_s": a for k, a in F.build(ce_, ev, UMAX, NEW, stratified=True).items()})
    res = {"warnings": [str(x.message) for x in w], "arms": {}}
    err = np.abs(ev["ref"] - ev["mean"])
    for a, arm in V.items():
        emp = np.array([np.mean(err <= arm["mult"][j] * arm["w"]) for j in range(len(U.LEVELS))])
        row = dict(CE=round(float(np.mean(np.abs(emp - U.LEVELS))), 4), cov95=round(float(emp[-1]), 4),
                   w95_med=round(float(np.median(2 * arm["mult"][-1] * arm["w"])), 2),
                   theta=arm.get("theta"))
        if dist is not None:
            b = np.clip(np.searchsorted(edges, dist, side="right") - 1, 0, len(edges) - 2)
            row["cov95_by_d"] = [round(float(np.mean(err[b == k] <= arm["mult"][-1] * arm["w"][b == k])), 3)
                                 if np.any(b == k) else None for k in range(len(edges) - 1)]
        res["arms"][a] = row
    return res


def main():
    os.chdir(os.path.join(HERE, ".."))
    CD = Q.conditions()
    fine = set(json.load(open("refs3d/p3d/jobs.json"))["fine"])
    data = {g: [Q.load_cond(n, r, fine) for n, r in CD[g]] for g in CD}
    cal = Q.concat(data["calib"])
    out = {"note": "DEVELOPMENT on Phase 2 data (in-sample for the method design); not a test."}
    alld = np.concatenate([c["d"] for c in data["interp"]])
    edges = np.quantile(alld, np.linspace(0, 1, 6))
    out["d_edges"] = [round(float(x), 3) for x in edges]
    for g in ("interp", "extrap", "far"):
        dg = np.concatenate([c["d"] for c in data[g]])
        out[g] = evaluate(cal, Q.concat(data[g]), dg, edges)
        print(g, "done", flush=True)
    near = Q.concat(data["interp"], lambda c: c["d"] <= np.median(c["d"]))
    far_ = Q.concat(data["interp"], lambda c: c["d"] > np.median(c["d"]))
    df = np.concatenate([c["d"][c["d"] > np.median(c["d"])] for c in data["interp"]])
    out["spatial"] = evaluate(near, far_, df, edges)
    json.dump(out, open("results/p3f_dev.json", "w"), indent=1)
    for g in ("interp", "extrap", "far", "spatial"):
        print("\n==", g, out[g]["warnings"])
        for a, r in out[g]["arms"].items():
            print("  %-9s CE %.4f cov95 %.3f w95med %6.2f theta %s by_d %s" % (a, r["CE"], r["cov95"], r["w95_med"], r["theta"], r.get("cov95_by_d")))


if __name__ == "__main__":
    main()
