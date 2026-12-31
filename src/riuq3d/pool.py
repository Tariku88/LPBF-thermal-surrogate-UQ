"""Spatially pooled PDE residual for a SINGLE network (paper 4, Phase 1b).

Phase 1 found that what a K-member ensemble adds to the residual signal is
AVERAGING: the ensemble-mean |r| calibrates close to c3, a single member's raw
|r| does not. Raw pointwise |r| from one network is noisy and has near-zero
values (sign changes of r) right next to large ones, which both mis-shapes the
Gaussian res_only and blows up the conformal res-normalised quantile.

Hypothesis: averaging over NEIGHBOURING POINTS of one network substitutes for
averaging over members. The residual needs no reference solution, so it can be
pooled over the full field at deployment at no cost beyond the autodiff pass.

Operators (h = Gaussian kernel std, in grid cells; grid is isotropic, 0.01 mm):
  mean : G_h * |r|              local mean absolute residual
  rms  : sqrt(G_h * r^2)        local RMS residual (weights large values more)
h = 0 returns |r| unchanged, so the pooled variants contain raw res_only /
conf_res as a special case.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

OPS = ("mean", "rms")


def pool_field(abs_r2d, h, op):
    if h <= 0:
        return abs_r2d
    if op == "mean":
        return gaussian_filter(abs_r2d, h, mode="nearest")
    if op == "rms":
        return np.sqrt(gaussian_filter(abs_r2d ** 2, h, mode="nearest"))
    raise ValueError(op)


def pool_flat(abs_r, cid, shape, h, op):
    """Pool a flattened multi-condition |r| array, one 2-D field per condition.

    cid gives each point's condition; points of one condition are contiguous and
    in the reference grid's row-major order (as written by cache2d / uq_param).
    """
    out = np.empty_like(abs_r, dtype=np.float64)
    for c in np.unique(cid):
        ix = np.where(cid == c)[0]
        assert ix.size == shape[0] * shape[1] and np.all(np.diff(ix) == 1), "non-contiguous condition block"
        out[ix] = pool_field(abs_r[ix].reshape(shape).astype(np.float64), h, op).ravel()
    return out
