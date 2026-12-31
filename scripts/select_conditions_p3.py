"""Select the Phase 3 (3D) condition set (new seeds; same logic as select_conditions3d.py): seeded candidates -> dx=0.02 FD physics screen -> design JSON.

Writes configs/conditions_p3.json (selected + rejected, with screen peaks) and prints a summary.
Also reports, for every selected condition, the nearest warm-start condition (normalised
distance in the 6-D box), so in-box vs out-of-box proximity to training data is on record.
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from riuq3d import fd3d
from riuq3d import conditions_p3 as C


def screen(c):
    # dx=0.02 under-resolves narrow beams (and so under-states their peak): screen those at 0.01.
    P, v, a, b, cf, cr = c
    dx = 0.01 if min(a, cf) < C.FINE_AXIS else 0.02
    return float(fd3d.solve(P, v, a, b, cf, cr, dx=dx)["T"].max())


def main():
    out = {"selected": {}, "rejected": [], "SCREEN_PEAK": C.SCREEN_PEAK,
           "screen": "final-time (t=1) FD peak; dx=0.02, or dx=0.01 if min(a,cf) < FINE_AXIS"}
    t0 = time.time()

    def take(group, direction, n, need_melt):
        got = []
        for c in C.candidates(group, direction):
            pk = screen(c)
            ok = pk <= C.SCREEN_PEAK and (pk >= C.T_MELT or not need_melt)
            rec = {"c": [round(float(x), 6) for x in c], "dir": direction, "peak_dx02": round(pk, 1)}
            (got if ok else out["rejected"]).append(rec if ok else {**rec, "group": group})
            if len(got) == n:
                return got
        raise RuntimeError("not enough candidates pass the screen for %s/%s" % (group, direction))

    out["selected"]["calib"] = take("calib", None, C.N["calib"], False)
    out["selected"]["interp"] = take("interp", None, C.N["interp"], False)
    out["selected"]["extrap"] = sum((take("extrap", d, C.N["extrap_per_dir"], True) for d in sorted(C.EXTRAP_DIRS)), [])
    per = {d: take("far", d, C.N["far_per_dir"], True) for d in sorted(C.FAR_DIRS)}
    # initial draws first (names far_00.. unchanged), then the appended ones
    out["selected"]["far"] = (sum((per[d][:C.FAR_INITIAL] for d in sorted(C.FAR_DIRS)), []) +
                              sum((per[d][C.FAR_INITIAL:] for d in sorted(C.FAR_DIRS)), []))
    out["problems"] = C.check(out["selected"])

    # proximity to warm-start conditions (normalised by box width)
    lo = np.array([C.BOX[k][0] for k in C.NAMES]); wd = np.array([C.BOX[k][1] - C.BOX[k][0] for k in C.NAMES])
    W = []
    for s in range(4):
        z = np.load("warm3d/m%d_dx01.npz" % s)
        cd = z["conds"]                            # (n, 8): k, rc, P/1000, v/1000, a, b, cf, cr
        W.append(np.c_[cd[:, 2] * 1000, cd[:, 3] * 1000, cd[:, 4:]])
    W = (np.concatenate(W) - lo) / wd
    for g, rows in out["selected"].items():
        for r in rows:
            r["nn_warm"] = round(float(np.min(np.linalg.norm(W - (np.array(r["c"]) - lo) / wd, axis=1))), 3)
            r["fine_ref"] = bool(min(r["c"][2], r["c"][4]) < C.FINE_AXIS)
    os.makedirs("configs", exist_ok=True)
    json.dump(out, open("configs/conditions_p3.json", "w"), indent=1)
    for g, rows in out["selected"].items():
        pk = [r["peak_dx02"] for r in rows]; nn = [r["nn_warm"] for r in rows]
        print("%-7s n=%2d  peak %.0f..%.0f  nn_warm %.2f..%.2f  fine_ref %d" % (
            g, len(rows), min(pk), max(pk), min(nn), max(nn), sum(r["fine_ref"] for r in rows)))
    print("rejected:", len(out["rejected"]), [(r["group"], r["dir"], r["peak_dx02"]) for r in out["rejected"]])
    print("problems:", out["problems"] or "none", "| %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
