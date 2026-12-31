"""Phase 3 (3D) FD references; same jobs, points and gate rule as p3d_refs.py (Phase 2), new conditions.

Jobs (deterministic list, see jobs()):
  coarse : every condition with min(a,cf) >= FINE_AXIS, at dx=0.01
  fine   : every condition with min(a,cf) <  FINE_AXIS, at dx=0.005 (restricted 2x2x2 to dx=0.01 cells),
           plus the resolution GATE: the 3 coarse conditions with the smallest min(a,cf), also at dx=0.005
Evaluation points (frozen): snapshots t in SNAPS; dx=0.01 cell centres with even global index on all
three axes, inside the source-relative box xi = x - 1.5 t in [-1.0, 0.3], y <= 0.4, z >= -0.4.
Each job writes refs3d/p3f/<name>_dx<01|005>.npz with pts (n,4) [t,x,y,z] float32, T (n,) float32.
Usage: python p3f_refs.py --kind coarse|fine --worker i --nworkers n
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from riuq3d import fd3d
from riuq3d import conditions_p3 as C

SNAPS = (0.25, 0.5, 0.75, 1.0)
BOX_XI, Y_MAX, Z_MIN = (-1.0, 0.3), 0.4, -0.4
OUT = "refs3d/p3f"


def conditions():
    d = json.load(open("configs/conditions_p3.json"))["selected"]
    return [("%s_%02d" % (g, i), g, r) for g in ("calib", "interp", "extrap", "far") for i, r in enumerate(d[g])]


def jobs():
    conds = conditions()
    fine = [c for c in conds if c[2]["fine_ref"]]
    coarse = [c for c in conds if not c[2]["fine_ref"]]
    gate = sorted(coarse, key=lambda c: (min(c[2]["c"][2], c[2]["c"][4]), c[0]))[:3]
    return {"coarse": [(n, r, 0.01) for n, _, r in coarse],
            "fine": [(n, r, 0.005) for n, _, r in fine] + [(n, r, 0.005) for n, _, r in gate],
            "gate": [n for n, _, _ in gate]}


def eval_points(xs, ys, zs, t):
    """Indices (on the dx=0.01 grid) of the frozen evaluation points at snapshot t."""
    n = np.arange
    ix = n(xs.size)[(n(xs.size) % 2 == 0) & (xs - 1.5 * t >= BOX_XI[0]) & (xs - 1.5 * t <= BOX_XI[1])]
    iy = n(ys.size)[(n(ys.size) % 2 == 0) & (ys <= Y_MAX)]
    iz = n(zs.size)[(n(zs.size) % 2 == 0) & (zs >= Z_MIN)]
    return ix, iy, iz


def restrict(T):
    """2x2x2 cell average: dx=0.005 field -> dx=0.01 cells (grids share the same origin)."""
    a, b, c = (s // 2 for s in T.shape)
    return T[:2 * a, :2 * b, :2 * c].reshape(a, 2, b, 2, c, 2).mean(axis=(1, 3, 5))


def run(name, r, dx):
    f = os.path.join(OUT, "%s_dx%s.npz" % (name, "01" if dx == 0.01 else "005"))
    if os.path.exists(f):
        return
    P, v, a, b, cf, cr = r["c"]
    t0 = time.time()
    res = fd3d.solve(P, v, a, b, cf, cr, dx=dx, snap_t=SNAPS)
    xs, ys, zs = fd3d.grid(0.01)
    pts, T = [], []
    for t in SNAPS:
        F = res["snaps"][round(t, 6)] if round(t, 6) in res["snaps"] else res["T"]
        if dx != 0.01:
            F = restrict(F)
        assert F.shape == (xs.size, ys.size, zs.size), F.shape
        ix, iy, iz = eval_points(xs, ys, zs, t)
        X, Y, Z = np.meshgrid(xs[ix], ys[iy], zs[iz], indexing="ij")
        pts.append(np.stack([np.full(X.size, t), X.ravel(), Y.ravel(), Z.ravel()], 1))
        T.append(F[np.ix_(ix, iy, iz)].ravel())
    np.savez_compressed(f, pts=np.concatenate(pts).astype(np.float32), T=np.concatenate(T).astype(np.float32),
                        c=np.array(r["c"]), dx=dx, peak=float(res["T"].max()))
    print("%s dx=%g  %d pts  peak %.0f  %.0f s" % (name, dx, sum(map(len, T)), res["T"].max(), time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("coarse", "fine"), required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    J = jobs()
    json.dump({"gate": J["gate"], "fine": [n for n, _, d in J["fine"] if n not in J["gate"]]},
              open(os.path.join(OUT, "jobs.json"), "w"), indent=1)
    for i, (n, r, dx) in enumerate(J[a.kind]):
        if i % a.nworkers == a.worker:
            run(n, r, dx)
    print("WORKER DONE", a.kind, a.worker, flush=True)


if __name__ == "__main__":
    main()
