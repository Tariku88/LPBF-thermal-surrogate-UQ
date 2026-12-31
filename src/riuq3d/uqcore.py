"""Shared core for predictive-interval evaluation: variants, metrics, bootstraps.

Every variant -- parametric (Gaussian inflation of an ensemble std) and
distribution-free (split conformal) -- is expressed through ONE interface:

    half_width(level p) = mult[p] * w

where ``w`` is a per-point scale and ``mult`` is a per-level multiplier. For
Gaussian variants ``w = sigma`` and ``mult[p] = z_p``; for conformal variants
``w`` is the nonconformity normalizer and ``mult[p] = q_p``, the finite-sample
corrected empirical quantile of the calibration scores. Scoring both families
through the same code path makes the comparison exactly apples-to-apples, and
reproduces the original Gaussian numbers bit-for-bit (see tests/test_uqcore.py).

Gaussian variants (one fitted scalar theta, fit by minimizing calibration error):
  ens      sigma = sigma_epi                                (no calibration)
  scale    sigma = beta * sigma_epi                         (global rescale; key control)
  addconst sigma = sqrt(sigma_epi^2 + c^2)                  (homoscedastic inflation)
  c3       sigma = sqrt(sigma_epi^2 + gamma*(UMAX*|r|)^2)   (residual-informed; ours)
  res_only sigma = beta_r * (UMAX*|r|)                      (ENSEMBLE-FREE; paper 4)

``res_only`` is the exact residual analogue of ``scale``: same wrapper, same
functional form, one fitted scalar -- only the difficulty signal differs. That
makes the pair (scale, res_only) a clean signal-vs-signal contrast at fixed
wrapper, and it is the central comparison of paper 4.

Crucially ``res_only`` never touches ``s_epi``, so it runs on a SINGLE network.
Paper 3 found that ensemble agreement degrades as the surrogate converges while
the residual keeps tracking the error; if the residual alone calibrates as well,
the K-member ensemble is the dispensable half of the method. See ENSEMBLE_FREE
below for the variants that remain available when no ensemble exists at all --
which is the situation for the released 3D network, where one checkpoint exists.

Note that single-model-ness is NOT a property of a variant: ``conf_res`` and
``res_only`` are ensemble-free only if the CALLER supplies ``abs_res`` from one
member rather than an ensemble mean. That choice belongs to the adapter.

Conformal variants (split conformal; marginal finite-sample coverage when the
calibration and evaluation points are exchangeable):
  conf      score |e|                     constant-width
  conf_ens  score |e| / sigma_epi         ensemble spread as difficulty
  conf_res  score |e| / (UMAX*|r|)        PDE residual as difficulty
  conf_c3   score |e| / sigma_c3          conformalized version of ours
              (reuses the gamma fitted for the Gaussian c3 variant)
  conf_picp  score |e| / (1 + lam*|r|)           PI-CP, Chin 2026 (arXiv:2609.11935)
  conf_picpn score |e| / ((1+lam*|r|)*sigma_epi) PI-Normalized CP, same paper
              (lam fitted by width minimisation on the calibration set, per that
               paper's stated procedure. Note (1 + lam|r|) tends to 1 as the
               residual vanishes, so PI-CP degrades gracefully to standard
               conformal, whereas our conf_res normalizer collapses toward zero.)

Bootstrap schemes. Field points are strongly spatially correlated, so resampling
them independently ("point") badly understates uncertainty; it is retained only
for comparison with the original analysis. The valid schemes resample whole
clusters -- process conditions in the parametric study, contiguous spatial tiles
in the single-condition 2D study.
"""
import warnings

import numpy as np
from scipy.stats import norm, spearmanr

# Central-interval levels; LEVELS[-1] == 0.95 so cov95 is the last entry.
LEVELS = np.linspace(0.05, 0.95, 10)
ZQ = norm.ppf(0.5 + LEVELS / 2.0)           # Gaussian multipliers
WFLOOR = 1e-6                               # guard against division by zero (deg C)

GAUSS_VARIANTS = ("ens", "scale", "addconst", "c3", "res_only")
CONF_VARIANTS = ("conf", "conf_ens", "conf_res", "conf_c3", "conf_picp", "conf_picpn")

# Variants computable from a SINGLE network, i.e. that never read s_epi.
# Everything else needs a K-member ensemble. The 3D study has one checkpoint,
# so this tuple is exactly the set of methods available there.
ENSEMBLE_FREE = ("res_only", "conf", "conf_res", "conf_picp")

# PI-CP (Chin 2026): w = 1 + lambda*|R|. Paper recommends lambda in [0.5, 2.0];
# we fit over a wider grid so the competitor is not handicapped by our residual
# scaling convention.
PICP_LAMBDAS = np.concatenate([[0.0], np.logspace(-2, 4, 61)])

GAUSS_GRIDS = {
    "ens": np.array([0.0]),
    "scale": np.logspace(-0.3, 2.0, 60),
    "addconst": np.concatenate([[0.0], np.logspace(0, 3, 60)]),
    "c3": np.concatenate([[0.0], np.logspace(-4, 2, 60)]),
    # res_only has no s_epi floor, so theta alone must span the whole range from
    # "residual badly under-predicts the error" to "badly over-predicts it".
    # Six decades, ~16 points per decade. Zero is excluded: it gives a
    # zero-width interval, which is never the calibration-error minimiser.
    "res_only": np.logspace(-3.0, 3.0, 97),
}

# Fitted scalars that land on a grid endpoint are reported, not silently used:
# the grid, not the data, chose them. See fit_gauss_theta.
_ENDPOINT_RTOL = 1e-9


def requires_ensemble(variant):
    """True if ``variant`` reads s_epi and therefore needs K>1 networks."""
    if variant not in GAUSS_VARIANTS and variant not in CONF_VARIANTS:
        raise ValueError(variant)
    return variant not in ENSEMBLE_FREE


# ---------------------------------------------------------------- scales
def gauss_sigma(variant, s_epi, abs_res, theta, umax):
    """Per-point predictive std for a Gaussian variant."""
    if variant == "ens":
        return s_epi
    if variant == "scale":
        return theta * s_epi
    if variant == "addconst":
        return np.sqrt(s_epi ** 2 + theta ** 2)
    if variant == "c3":
        return np.sqrt(s_epi ** 2 + theta * (abs_res * umax) ** 2)
    if variant == "res_only":
        # Ensemble-free: s_epi is deliberately unused, and may be absent.
        return theta * (abs_res * umax)
    raise ValueError(variant)


def conf_weight(variant, s_epi, abs_res, gamma_c3, umax, lam=0.0):
    """Per-point nonconformity normalizer for a conformal variant."""
    if variant == "conf":
        # Keyed off abs_res, not s_epi: constant-width conformal is
        # ensemble-free and must work when no ensemble spread exists.
        return np.ones_like(abs_res)
    if variant == "conf_picp":
        return 1.0 + lam * abs_res
    if variant == "conf_picpn":
        return (1.0 + lam * abs_res) * np.maximum(s_epi, WFLOOR)
    if variant == "conf_ens":
        return np.maximum(s_epi, WFLOOR)
    if variant == "conf_res":
        return np.maximum(abs_res * umax, WFLOOR)
    if variant == "conf_c3":
        return np.maximum(gauss_sigma("c3", s_epi, abs_res, gamma_c3, umax), WFLOOR)
    raise ValueError(variant)


# ---------------------------------------------------------------- fitting
def _calib_err(err, w, mult):
    emp = np.array([np.mean(err <= mult[j] * w) for j in range(len(LEVELS))])
    return float(np.mean(np.abs(emp - LEVELS)))


def fit_gauss_theta(variant, s_epi, abs_res, mean, ref, umax, grid=None,
                    warn_endpoint=True):
    """Scalar minimizing calibration error on the calibration set.

    The grids are hard-coded in field units (deg C), so a field whose magnitude
    differs from the 2D benchmark can drive the minimiser onto a grid endpoint.
    The returned scalar is then an artefact of the search range rather than a
    fit, and every downstream number inherits that. We refuse to let it pass
    silently; ``warn_endpoint=False`` suppresses the warning for callers that
    deliberately pass a one-point grid (e.g. ``ens``).
    """
    err = np.abs(ref - mean)
    grid = GAUSS_GRIDS[variant] if grid is None else np.asarray(grid, float)
    best_t, best_ce = 0.0, np.inf
    for t in grid:
        w = np.maximum(gauss_sigma(variant, s_epi, abs_res, t, umax), WFLOOR)
        ce = _calib_err(err, w, ZQ)
        if ce < best_ce:
            best_ce, best_t = ce, float(t)
    if warn_endpoint and grid.size > 1:
        lo, hi = float(np.min(grid)), float(np.max(grid))
        at = "lower" if np.isclose(best_t, lo, rtol=_ENDPOINT_RTOL) else (
            "upper" if np.isclose(best_t, hi, rtol=_ENDPOINT_RTOL) else None)
        if at is not None:
            warnings.warn(
                "fit_gauss_theta(%r): fitted theta=%g sits on the %s grid "
                "endpoint [%g, %g]. The grid, not the data, chose it -- widen "
                "GAUSS_GRIDS[%r] and refit before trusting any result derived "
                "from it." % (variant, best_t, at, lo, hi, variant),
                RuntimeWarning, stacklevel=2)
    return best_t


def fit_picp_lambda(variant, s_epi, abs_res, mean, ref, umax, level=-1):
    """Choose lambda by minimising mean interval width on the calibration set.

    Split conformal meets the coverage constraint on that set by construction,
    so the paper's "width minimisation subject to coverage" reduces to this.
    Width is invariant to a uniform rescaling of w, so only the shape induced by
    lambda matters.
    """
    err = np.abs(ref - mean)
    best_lam, best_w = 0.0, np.inf
    for lam in PICP_LAMBDAS:
        w = conf_weight(variant, s_epi, abs_res, 0.0, umax, lam)
        q = conformal_mult(err / w)[level]
        if not np.isfinite(q):
            continue
        width = float(np.mean(2.0 * q * w))
        if width < best_w:
            best_w, best_lam = width, float(lam)
    return best_lam


def conformal_mult(scores_cal):
    """Finite-sample split-conformal quantiles of the calibration scores.

    For level p the quantile index is ceil((n+1)p); if it exceeds n the
    conformal interval is unbounded (inf), the honest answer when the
    calibration set is too small to certify that level.
    """
    s = np.sort(np.asarray(scores_cal, float))
    n = s.size
    out = np.empty(len(LEVELS))
    for j, p in enumerate(LEVELS):
        k = int(np.ceil((n + 1) * p))
        out[j] = s[k - 1] if k <= n else np.inf
    return out


# ---------------------------------------------------------------- variants
def build_variants(cal, evl, umax, variants=None):
    """Fit every variant on ``cal`` and return its (w, mult) evaluated on ``evl``.

    cal, evl : dicts with keys mean, s_epi, abs_res, ref (1-D arrays).
    ``s_epi`` may be omitted entirely when every requested variant is in
    ENSEMBLE_FREE -- that is the single-network case, and asking for a variant
    that needs an ensemble is then an error rather than a silent zero.

    Returns {name: dict(kind, theta, w (on evl), mult)}.
    """
    names = (tuple(GAUSS_VARIANTS) + tuple(CONF_VARIANTS)) if variants is None else tuple(variants)
    err_c = np.abs(cal["ref"] - cal["mean"])
    out = {}

    needs_ens = [n for n in names if requires_ensemble(n)]
    if needs_ens and (cal.get("s_epi") is None or evl.get("s_epi") is None):
        raise ValueError(
            "no ensemble spread supplied (s_epi is None), but these variants "
            "require one: %s. Available ensemble-free variants: %s"
            % (", ".join(needs_ens), ", ".join(ENSEMBLE_FREE)))

    # Only fit the c3 scalar if something actually consumes it; the fit reads
    # s_epi and would fail outright in the single-network case.
    gamma_c3 = None
    if any(n in ("c3", "conf_c3") for n in names):
        gamma_c3 = fit_gauss_theta("c3", cal["s_epi"], cal["abs_res"],
                                   cal["mean"], cal["ref"], umax)
    # .get(): ensemble-free variants never read these, and in the single-network
    # case the key is legitimately absent.
    s_cal, s_evl = cal.get("s_epi"), evl.get("s_epi")

    for name in names:
        if name in GAUSS_VARIANTS:
            th = gamma_c3 if name == "c3" else fit_gauss_theta(
                name, s_cal, cal["abs_res"], cal["mean"], cal["ref"], umax)
            w = np.maximum(gauss_sigma(name, s_evl, evl["abs_res"], th, umax), WFLOOR)
            out[name] = dict(kind="gauss", theta=float(th), w=w, mult=ZQ)
        elif name in CONF_VARIANTS:
            lam = 0.0
            if name in ("conf_picp", "conf_picpn"):
                lam = fit_picp_lambda(name, s_cal, cal["abs_res"],
                                      cal["mean"], cal["ref"], umax)
            w_c = conf_weight(name, s_cal, cal["abs_res"], gamma_c3, umax, lam)
            mult = conformal_mult(err_c / w_c)
            w = conf_weight(name, s_evl, evl["abs_res"], gamma_c3, umax, lam)
            theta = lam if name in ("conf_picp", "conf_picpn") else (
                float(gamma_c3) if name == "conf_c3" else None)
            out[name] = dict(kind="conformal", theta=theta, w=w, mult=mult)
        else:
            raise ValueError(name)
    return out


# ---------------------------------------------------------------- metrics
def metrics(var, mean, ref, idx):
    """calib / cov95 / sharpness / Spearman error-uncertainty correlation."""
    err = np.abs(ref[idx] - mean[idx])
    w, mult = var["w"][idx], var["mult"]
    emp = np.array([np.mean(err <= mult[j] * w) for j in range(len(LEVELS))])
    half95 = mult[-1] * w
    corr = spearmanr(err, w).correlation if np.ptp(w) > 0 else np.nan
    sharp = float(np.mean(2 * half95))
    return dict(calib=float(np.mean(np.abs(emp - LEVELS))),
                cov95=float(emp[-1]),
                sharp=sharp if np.isfinite(sharp) else None,
                corr=float(corr) if corr == corr else None)


def nll_gaussian(var, mean, ref, idx):
    """Gaussian NLL; undefined for conformal variants (no density)."""
    if var["kind"] != "gauss":
        return None
    s = np.maximum(var["w"][idx], 1e-6)
    d = ref[idx] - mean[idx]
    return float(np.mean(0.5 * np.log(2 * np.pi * s ** 2) + d ** 2 / (2 * s ** 2)))


# ---------------------------------------------------------------- bootstrap
def boot_index(rng, n, cluster_id=None, scheme="cluster2"):
    """One bootstrap resample of evaluation indices.

    point    : i.i.d. over points -- anticonservative for correlated fields.
    cluster  : resample whole clusters with replacement.
    cluster2 : two-stage -- clusters with replacement, then points within each.
    """
    if scheme == "point" or cluster_id is None:
        return rng.integers(0, n, n)
    members = [np.where(cluster_id == c)[0] for c in np.unique(cluster_id)]
    pick = rng.integers(0, len(members), len(members))
    if scheme == "cluster":
        return np.concatenate([members[i] for i in pick])
    if scheme == "cluster2":
        return np.concatenate([members[i][rng.integers(0, members[i].size, members[i].size)]
                               for i in pick])
    raise ValueError(scheme)


def _finite(arr):
    return np.asarray([x for x in arr if x is not None and np.isfinite(x)], float)


def ci(arr, lo=2.5, hi=97.5, nd=4):
    a = _finite(arr)
    if a.size == 0:
        return None
    return [round(float(np.percentile(a, lo)), nd), round(float(np.percentile(a, hi)), nd)]


def med(arr, nd=4):
    a = _finite(arr)
    return None if a.size == 0 else round(float(np.median(a)), nd)


def bootstrap(vars_, mean, ref, cluster_id, pairs, B=400, seed=0,
              schemes=("point", "cluster2")):
    """Metric CIs per variant and paired differences, under several schemes."""
    n = len(ref)
    keys = ("calib", "cov95", "sharp", "corr")
    out = {}
    for scheme in schemes:
        rng = np.random.default_rng(seed)
        acc = {v: {k: [] for k in keys} for v in vars_}
        dif = {"%s_minus_%s" % (a, b): {k: [] for k in keys} for a, b in pairs}
        for _ in range(B):
            bs = boot_index(rng, n, cluster_id, scheme)
            mv = {v: metrics(vars_[v], mean, ref, bs) for v in vars_}
            for v in vars_:
                for k in keys:
                    acc[v][k].append(mv[v][k])
            for a, b in pairs:
                for k in keys:
                    xa, xb = mv[a][k], mv[b][k]
                    dif["%s_minus_%s" % (a, b)][k].append(
                        None if xa is None or xb is None else xa - xb)
        out[scheme] = dict(
            n_clusters=(None if cluster_id is None else int(np.unique(cluster_id).size)),
            ci={v: {k: ci(acc[v][k]) for k in keys} for v in vars_},
            paired={d: {k: dict(ci=ci(dif[d][k]), med=med(dif[d][k])) for k in keys}
                    for d in dif})
    return out
