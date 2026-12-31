"""Batched cluster bootstrap, numerically equivalent to p1_c1_c3.boot.

Same RNG, same draw order (uqcore.boot_index, scheme cluster2), same statistics.
The difference is only arithmetic layout: all arms' pointwise hit indicators are
stacked into one (A*L, N) matrix and a chunk of resample-count vectors into an
(N, c) matrix, so each chunk is one GEMM instead of A*c matrix-vector products.
"""
import numpy as np
from . import uqcore as U


def boot(arms, ref, cid, pairs, B, seed=0, chunk=64):
    names = list(arms)
    L = len(U.LEVELS)
    H, Wd, sharp_ok = [], [], []
    for a in names:
        err = np.abs(ref - arms[a]["mean"])
        H.append((err[None, :] <= arms[a]["mult"][:, None] * arms[a]["w"][None, :]).astype(np.float64))
        ok = bool(np.isfinite(arms[a]["mult"][-1]))
        sharp_ok.append(ok)
        Wd.append(2.0 * arms[a]["mult"][-1] * arms[a]["w"] if ok else np.zeros_like(ref, dtype=np.float64))
    H, Wd = np.vstack(H), np.vstack(Wd)
    n = len(ref)
    rng = np.random.default_rng(seed)
    acc = {a: {k: [] for k in ("calib", "cov95", "sharp")} for a in names}
    dif = {"%s__minus__%s" % p: [] for p in pairs}
    ix = {a: i for i, a in enumerate(names)}
    done = 0
    while done < B:
        c = min(chunk, B - done)
        Wm = np.empty((n, c))
        for j in range(c):
            Wm[:, j] = np.bincount(U.boot_index(rng, n, cid, "cluster2"), minlength=n)
        tot = Wm.sum(0)
        E = (H @ Wm) / tot                      # (A*L, c)
        S = (Wd @ Wm) / tot                     # (A, c)
        E = E.reshape(len(names), L, c)
        calib = np.mean(np.abs(E - U.LEVELS[None, :, None]), axis=1)   # (A, c)
        for a in names:
            i = ix[a]
            acc[a]["calib"] += calib[i].tolist()
            acc[a]["cov95"] += E[i, -1].tolist()
            acc[a]["sharp"] += (S[i].tolist() if sharp_ok[i] else [None] * c)
        for p in pairs:
            dif["%s__minus__%s" % p] += (calib[ix[p[0]]] - calib[ix[p[1]]]).tolist()
        done += c
    return ({a: {k: U.ci(acc[a][k]) for k in acc[a]} for a in names},
            {d: dict(ci=U.ci(v), med=U.med(v)) for d, v in dif.items()})
