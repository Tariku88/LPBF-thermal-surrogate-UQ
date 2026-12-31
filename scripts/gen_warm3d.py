"""Warm-start data for one 3D ensemble member: FD fields at random process conditions.

Draws n_cond conditions uniformly over the released network's input box (all 8
parameters; k and rho_cp are vestigial in the physics but are network inputs, so
they are drawn too), solves each with fd3d at dx (coarse is fine: this data only
initialises the network, which is then fine-tuned on the physics-only loss), and
samples labelled points (12 inputs, u = T/UMAX) at several snapshot times:
half uniform over the domain, half from hot cells (T > T0 + 50), y mirrored to a
random sign (the field is symmetric), plus t <= 0 points at T0.

Each member uses its own --seed, so members see different conditions.
"""
import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from riuq3d import fd3d

BOX = np.array([[0.005, 0.02], [0.002, 0.005], [0.05, 0.16], [0.5, 1.5],
                [0.02, 0.08], [0.02, 0.2], [0.02, 0.08], [0.02, 0.3]])   # upstream parameters_values
SNAPS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-cond", type=int, default=200)
    ap.add_argument("--dx", type=float, default=0.02)
    ap.add_argument("--pts", type=int, default=4000, help="points per snapshot (half uniform, half hot)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(10_000 + a.seed)
    X_all, U_all, conds = [], [], []
    t0 = time.time()
    for c in range(a.n_cond):
        p = BOX[:, 0] + rng.random(8) * (BOX[:, 1] - BOX[:, 0])
        k_, rc_, P, v, ga, gb, gcf, gcr = p
        r = fd3d.solve(P * 1000, v * 1000, ga, gb, gcf, gcr, dx=a.dx, snap_t=SNAPS)
        xs, ys, zs = r["xs"], r["ys"], r["zs"]
        for tn, T in r["snaps"].items():
            flat = T.ravel()
            hot = np.where(flat > fd3d.T0 + 50)[0]
            nu = a.pts // 2 if hot.size else a.pts
            idx = np.concatenate([rng.integers(0, flat.size, nu),
                                  hot[rng.integers(0, hot.size, a.pts - nu)] if hot.size else np.empty(0, int)])
            ix, iy, iz = np.unravel_index(idx, T.shape)
            n = idx.size
            sgn = np.where(rng.random(n) < 0.5, -1.0, 1.0)
            cols = [np.full(n, tn), xs[ix], sgn * ys[iy], zs[iz]] + [np.full(n, q) for q in p]
            X_all.append(np.stack(cols, 1).astype(np.float32)); U_all.append((flat[idx] / fd3d.UMAX).astype(np.float32))
        # pre-heating points: t in [-0.1, 0], T = T0 everywhere
        n = a.pts // 4
        cols = [rng.uniform(-0.1, 0.0, n), rng.uniform(fd3d.XLIM[0], fd3d.XLIM[1], n), rng.uniform(-1, 1, n),
                rng.uniform(fd3d.ZLIM[0], fd3d.ZLIM[1], n)] + [np.full(n, q) for q in p]
        X_all.append(np.stack(cols, 1).astype(np.float32)); U_all.append(np.full(n, fd3d.T0 / fd3d.UMAX, np.float32))
        conds.append(p)
        if (c + 1) % 20 == 0:
            print("cond %d/%d  %.0f s  last peak %.0f" % (c + 1, a.n_cond, time.time() - t0, float(r["T"].max())), flush=True)
    np.savez(a.out, X=np.concatenate(X_all), u=np.concatenate(U_all), conds=np.array(conds), dx=a.dx, seed=a.seed)
    print("WROTE", a.out, np.concatenate(U_all).size, "points", flush=True)


if __name__ == "__main__":
    main()
