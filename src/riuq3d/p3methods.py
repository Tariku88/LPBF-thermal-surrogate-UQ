"""Phase 3 interval methods (K=4 ensemble mean, spread s, mean |r|). Adds to uqcore without modifying it.

All intervals are mean +- mult[j] * w, at the 10 central levels of uqcore.LEVELS.

Existing baselines (literature or Phase 2)
  conf        w = 1                         split conformal on |e|
  conf_ens    w = s                         normalised conformal on the ensemble spread
  conf_beta   w = s + beta, beta = median(s_cal)
                                            normalised conformal with the classic additive sensitivity
                                            parameter (Papadopoulos et al.; Johansson et al.), fixed rule
  mond_s      w = s, Mondrian: separate conformal quantiles in NB quantile bins of s (edges from cal)
  mond_r      w = s, Mondrian on NB quantile bins of |r|
  mond_T      w = s, Mondrian on the fixed thermal regimes of the predicted temperature (PRED_EDGES:
              ambient < 30, 30-100, 100-500, 500-1345, melt > 1345 deg C); a regime with fewer than
              MIN_BIN calibration points borrows the pooled quantiles
Floor methods (this study)
  floor_g     w = sqrt(s^2 + c^2), c fitted by the |r|-stratified Gaussian CE (the Phase 3 dev arm)
  floor_cs    w = sqrt(s^2 + c^2), c chosen so that the CONFORMAL interval is best calibrated across NB
              quantile bins of |r| on the calibration set (the criterion is evaluated after the
              conformal step, so it targets exactly the quantity reported)
Bias-corrected variants (prefix db_): the mean is first corrected by the median calibration error in
fixed bins of predicted temperature (PRED_EDGES), then the method is applied to the corrected mean.
"""
import numpy as np
from . import uqcore as U
from . import floor as F

NB = 5
CGRID = F.CGRID
PRED_EDGES = np.array([-np.inf, 30.0, 100.0, 500.0, 1345.0, np.inf])   # deg C, fixed in advance
METHODS = ("conf", "conf_ens", "conf_beta", "mond_s", "mond_r", "mond_T", "floor_g", "floor_cs")
MIN_BIN = 1000


def qbins(x_cal, nb=NB):
    e = np.quantile(x_cal, np.linspace(0, 1, nb + 1)); e[0], e[-1] = -np.inf, np.inf
    return e


def binof(x, edges):
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def emp_cov(err, w, mult):
    return np.array([np.mean(err <= mult[j] * w) for j in range(len(U.LEVELS))])


def strat_ce_conformal(err, w, strata, nst):
    """Mean over strata of the CE of the split-conformal interval fitted on the pooled set (in-sample)."""
    mult = U.conformal_mult(err / w)
    return float(np.mean([np.mean(np.abs(emp_cov(err[strata == k], w[strata == k], mult) - U.LEVELS))
                          for k in range(nst) if np.any(strata == k)]))


def debias_fit(cal):
    b = binof(cal["mean"], PRED_EDGES)
    e = cal["mean"] - cal["ref"]
    return np.array([np.median(e[b == k]) if np.sum(b == k) >= 100 else 0.0 for k in range(len(PRED_EDGES) - 1)])


def debias_apply(v, shift):
    out = dict(v); out["mean"] = v["mean"] - shift[binof(v["mean"], PRED_EDGES)]
    return out


def build(cal, evl, umax, methods=METHODS):
    """cal/evl: dict(mean, s_epi, abs_res, ref). Returns {name: dict(w, mult (L,) or (L, n), theta)}."""
    err_c = np.abs(cal["ref"] - cal["mean"])
    s_c, s_e = np.maximum(cal["s_epi"], U.WFLOOR), np.maximum(evl["s_epi"], U.WFLOOR)
    out = {}
    for m in methods:
        if m == "conf":
            out[m] = dict(w=np.ones_like(s_e), mult=U.conformal_mult(err_c), theta=None)
        elif m == "conf_ens":
            out[m] = dict(w=s_e, mult=U.conformal_mult(err_c / s_c), theta=None)
        elif m == "conf_beta":
            beta = float(np.median(s_c))
            out[m] = dict(w=s_e + beta, mult=U.conformal_mult(err_c / (s_c + beta)), theta=beta)
        elif m in ("mond_s", "mond_r"):
            key_c, key_e = (s_c, s_e) if m == "mond_s" else (cal["abs_res"], evl["abs_res"])
            ed = qbins(key_c); bc, be = binof(key_c, ed), binof(key_e, ed)
            mult = np.empty((len(U.LEVELS), len(s_e)))
            for k in range(NB):
                mult[:, be == k] = U.conformal_mult(err_c[bc == k] / s_c[bc == k])[:, None]
            out[m] = dict(w=s_e, mult=mult, theta=None)
        elif m == "mond_T":
            bc, be = binof(cal["mean"], PRED_EDGES), binof(evl["mean"], PRED_EDGES)
            pooled = U.conformal_mult(err_c / s_c)
            mult = np.empty((len(U.LEVELS), len(s_e)))
            for k in range(len(PRED_EDGES) - 1):
                q = U.conformal_mult(err_c[bc == k] / s_c[bc == k]) if np.sum(bc == k) >= MIN_BIN else pooled
                mult[:, be == k] = q[:, None]
            out[m] = dict(w=s_e, mult=mult, theta=[int(np.sum(bc == k)) for k in range(len(PRED_EDGES) - 1)])
        elif m == "floor_g":
            _, c = F.fit("addc", cal, umax, stratified=True)
            wc, we = np.sqrt(s_c ** 2 + c * c), np.sqrt(s_e ** 2 + c * c)
            out[m] = dict(w=we, mult=U.conformal_mult(err_c / wc), theta=c)
        elif m == "floor_cs":
            st = binof(cal["abs_res"], qbins(cal["abs_res"]))
            best = (np.inf, 0.0)
            for c in CGRID:
                v = strat_ce_conformal(err_c, np.sqrt(s_c ** 2 + c * c), st, NB)
                if v < best[0]:
                    best = (v, float(c))
            c = best[1]
            wc, we = np.sqrt(s_c ** 2 + c * c), np.sqrt(s_e ** 2 + c * c)
            out[m] = dict(w=we, mult=U.conformal_mult(err_c / wc), theta=c)
        else:
            raise ValueError(m)
    return out


def metrics(arm, mean, ref, strata_list=()):
    """Pooled CE, cov95, widths, 95% interval score, and stratified CE / worst cov95 for each strata array."""
    err = np.abs(ref - mean)
    mult = arm["mult"]
    M = mult if mult.ndim == 2 else mult[:, None]
    H = err[None, :] <= M * arm["w"][None, :]                   # (L, n)
    emp = H.mean(1)
    w95 = 2.0 * (M[-1] * arm["w"])
    w95 = np.broadcast_to(w95, err.shape)
    alpha = 0.05
    iscore = w95 + (2.0 / alpha) * np.maximum(err - w95 / 2.0, 0.0)
    out = dict(CE=float(np.mean(np.abs(emp - U.LEVELS))), cov95=float(emp[-1]),
               w95_med=float(np.median(w95)), w95_mean=float(np.mean(w95)), IS95=float(np.mean(iscore)))
    for name, st in strata_list:
        ks = [k for k in np.unique(st)]
        ce_k = [float(np.mean(np.abs(H[:, st == k].mean(1) - U.LEVELS))) for k in ks]
        cv_k = [float(H[-1, st == k].mean()) for k in ks]
        out["CE_" + name] = float(np.mean(ce_k)); out["cov95min_" + name] = float(np.min(cv_k))
    return out
