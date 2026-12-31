"""DEVELOPMENT comparison of the Phase 3 candidate methods on the Phase 2 (3D) data. Not a test.

The Phase 2 data motivated these methods, so every number here is in-sample with respect to their design.
It is used only to choose the primary method and to write the predictions of PREREG_phase3_3d.md, which
are tested on the new Phase 3 conditions.

Groups as in Phase 2: interp / extrap / far (fit on calib) and spatial (interp: fit d <= median, score d > median).
Metrics: pooled CE, cov95, widths, 95% interval score, and local calibration: CE averaged over distance
quintiles (CE_d) and over |r| quintiles (CE_r) of the scored set, with the worst quintile cov95.
"""
import json, os, sys, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3d_uq as Q
from p3d_uq import U, UMAX
from riuq3d import p3methods as PM

DB = ("conf_ens", "mond_s", "mond_T", "floor_cs")


def qstrata(x):
    return PM.binof(x, PM.qbins(x))


def run_group(calP, evP, d_ev):
    cal, ev = Q.ens_view(calP), Q.ens_view(evP)
    strata = [("d", qstrata(d_ev)), ("r", qstrata(ev["abs_res"]))]
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        arms = PM.build(cal, ev, UMAX)
        g = U.build_variants(cal, ev, UMAX, variants=("c3", "scale"))
        shift = PM.debias_fit(cal)
        cal_d, ev_d = PM.debias_apply(cal, shift), PM.debias_apply(ev, shift)
        arms_d = PM.build(cal_d, ev_d, UMAX, methods=DB)
    res = {"warnings": [str(x.message) for x in wl], "debias_shift": [round(float(x), 3) for x in shift], "arms": {}}
    for n, a in arms.items():
        res["arms"][n] = dict(PM.metrics(a, ev["mean"], ev["ref"], strata), theta=a["theta"])
    for n in ("c3", "scale"):
        res["arms"][n] = dict(PM.metrics(dict(w=g[n]["w"], mult=g[n]["mult"]), ev["mean"], ev["ref"], strata), theta=g[n]["theta"])
    for n, a in arms_d.items():
        res["arms"]["db_" + n] = dict(PM.metrics(a, ev_d["mean"], ev_d["ref"], strata), theta=a["theta"])
    res["rel_l2"] = float(np.linalg.norm(ev["mean"] - ev["ref"]) / np.linalg.norm(ev["ref"]))
    res["rel_l2_db"] = float(np.linalg.norm(ev_d["mean"] - ev_d["ref"]) / np.linalg.norm(ev_d["ref"]))
    res["mae"], res["mae_db"] = float(np.mean(np.abs(ev["mean"] - ev["ref"]))), float(np.mean(np.abs(ev_d["mean"] - ev_d["ref"])))
    return res


def main():
    os.chdir(os.path.join(HERE, ".."))
    CD = Q.conditions()
    fine = set(json.load(open("refs3d/p3d/jobs.json"))["fine"])
    data = {g: [Q.load_cond(n, r, fine) for n, r in CD[g]] for g in CD}
    cal = Q.concat(data["calib"])
    out = {"note": "DEVELOPMENT on Phase 2 data (in-sample for the method design); not a test."}
    for g in ("interp", "extrap", "far"):
        out[g] = run_group(cal, Q.concat(data[g]), np.concatenate([c["d"] for c in data[g]]))
        print(g, "done", flush=True)
    near = Q.concat(data["interp"], lambda c: c["d"] <= np.median(c["d"]))
    far_ = Q.concat(data["interp"], lambda c: c["d"] > np.median(c["d"]))
    out["spatial"] = run_group(near, far_, np.concatenate([c["d"][c["d"] > np.median(c["d"])] for c in data["interp"]]))
    json.dump(out, open("results/p3m_dev.json", "w"), indent=1)
    keys = ("CE", "cov95", "CE_d", "cov95min_d", "CE_r", "cov95min_r", "w95_med", "IS95")
    for g in ("interp", "extrap", "far", "spatial"):
        o = out[g]
        print("\n== %s  warnings=%d  mae %.2f -> %.2f (debiased)  shift %s" % (g, len(o["warnings"]), o["mae"], o["mae_db"], o["debias_shift"]))
        print("%-13s" % "arm" + "".join("%11s" % k for k in keys) + "   theta")
        for n, r in o["arms"].items():
            print("%-13s" % n + "".join("%11.4f" % r[k] for k in keys) + "   %s" % (r["theta"],))
        for w in o["warnings"]:
            print("  WARN", w)


if __name__ == "__main__":
    main()
