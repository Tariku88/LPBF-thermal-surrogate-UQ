"""Floor-term variants for Phase 3 (3D). Adds to uqcore without modifying it.

  c3f        sigma = sqrt(s_epi^2 + gamma*(UMAX*|r|)^2 + c^2)    residual-informed with a floor (new)
  addc       sigma = sqrt(s_epi^2 + c^2)                         same floor, no residual (key control)
  conf_c3f   split conformal, score |e| / sigma_c3f              (gamma, c) from the Gaussian c3f fit

The floor c is in deg C and is searched on CGRID, shared by c3f and addc so the control is not
handicapped. gamma is searched on uqcore's c3 grid. Fit criterion as in uqcore: mean |empirical -
nominal| coverage over the 10 central levels on the calibration set. Endpoint fits warn, as in uqcore.
"""
import warnings
import numpy as np
from . import uqcore as U

CGRID = np.concatenate([[0.0], np.logspace(-1.0, 2.0, 46)])      # 0 and 0.1 .. 100 deg C
GGRID = U.GAUSS_GRIDS["c3"]                                     # 0 and 1e-4 .. 1e2
_ZQ = U.ZQ


def sigma(variant, s_epi, abs_res, gamma, c, umax):
    if variant == "c3f":
        return np.sqrt(s_epi ** 2 + gamma * (umax * abs_res) ** 2 + c ** 2)
    if variant == "addc":
        return np.sqrt(s_epi ** 2 + c ** 2)
    raise ValueError(variant)


def _ce_ratio(q):
    """CE of Gaussian intervals given q = |err| / sigma (vectorised over the 10 levels)."""
    cnt = np.bincount(np.searchsorted(_ZQ, q, side="left"), minlength=len(_ZQ) + 1)
    emp = np.cumsum(cnt)[:len(_ZQ)] / q.size            # fraction with q <= ZQ[j]
    return float(np.mean(np.abs(emp - U.LEVELS)))


def _warn_end(name, val, grid):
    g = grid[grid > 0] if grid[0] == 0 else grid
    if val > 0 and (np.isclose(val, g.min()) or np.isclose(val, g.max())):
        warnings.warn("floor.fit(%s)=%g on a grid endpoint [%g, %g]" % (name, val, g.min(), g.max()), RuntimeWarning)


NSTRATA = 5


def strata(abs_res, edges):
    return np.clip(np.searchsorted(edges, abs_res, side="right") - 1, 0, len(edges) - 2)


def fit(variant, cal, umax, stratified=False):
    """Returns (gamma, c) minimising CE on cal (dict mean, s_epi, abs_res, ref).

    stratified=False: CE of the pooled calibration set (uqcore's criterion).
    stratified=True : mean CE over NSTRATA quantile bins of the calibration |r| (edges from cal only),
                      so that miscalibration that cancels in the pool still counts.
    """
    err = np.abs(cal["ref"] - cal["mean"])
    s2 = cal["s_epi"] ** 2
    r2 = (umax * cal["abs_res"]) ** 2
    if stratified:
        edges = np.quantile(cal["abs_res"], np.linspace(0, 1, NSTRATA + 1))
        sb = strata(cal["abs_res"], edges)
        idx = [np.where(sb == k)[0] for k in range(NSTRATA)]
    gammas = GGRID if variant == "c3f" else np.array([0.0])
    best = (np.inf, 0.0, 0.0)
    for g in gammas:
        base = s2 + g * r2
        for c in CGRID:
            q = err / np.maximum(np.sqrt(base + c * c), U.WFLOOR)
            ce = np.mean([_ce_ratio(q[i]) for i in idx]) if stratified else _ce_ratio(q)
            if ce < best[0]:
                best = (ce, float(g), float(c))
    _, g, c = best
    if variant == "c3f":
        _warn_end("c3f.gamma", g, GGRID)
    _warn_end(variant + ".c", c, CGRID)
    return g, c


def build(cal, evl, umax, variants=("c3f", "addc", "conf_c3f"), stratified=False):
    """Same return format as uqcore.build_variants: {name: dict(kind, theta, w, mult)}."""
    out, fitted = {}, {}
    for v in ("c3f", "addc"):
        if v in variants or (v == "c3f" and "conf_c3f" in variants):
            fitted[v] = fit(v, cal, umax, stratified)
    for v in variants:
        if v in ("c3f", "addc"):
            g, c = fitted[v]
            w = np.maximum(sigma(v, evl["s_epi"], evl["abs_res"], g, c, umax), U.WFLOOR)
            out[v] = dict(kind="gauss", theta=[g, c], w=w, mult=_ZQ)
        elif v == "conf_c3f":
            g, c = fitted["c3f"]
            wc = np.maximum(sigma("c3f", cal["s_epi"], cal["abs_res"], g, c, umax), U.WFLOOR)
            mult = U.conformal_mult(np.abs(cal["ref"] - cal["mean"]) / wc)
            w = np.maximum(sigma("c3f", evl["s_epi"], evl["abs_res"], g, c, umax), U.WFLOOR)
            out[v] = dict(kind="conformal", theta=[g, c], w=w, mult=mult)
        else:
            raise ValueError(v)
    return out
