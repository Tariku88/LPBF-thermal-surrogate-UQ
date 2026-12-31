"""Self-tests for riuq3d.uqcore.

Two jobs:
  (a) REGRESSION -- prove the edits changed nothing for the ten variants of
      the earlier two-dimensional study. This is checked against that study's
      own uqcore.py, loaded side by side, and must match bit-for-bit. Set
      UQCORE_2D to its path to run this check; it is skipped otherwise.
  (b) NEW BEHAVIOUR -- the ensemble-free variant `res_only`, the single-network
      code path, and the grid-endpoint guard.

Run:  python tests/test_uqcore.py
No trained models or GPU required -- everything here is synthetic.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "riuq3d"))
import uqcore as U                                              # noqa: E402

# Frozen core of the earlier two-dimensional study, loaded under a distinct module name.
CORE2D = os.environ.get("UQCORE_2D", "")

UMAX = 3000.0
PASS, FAIL, SKIP = [], [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("  ok   " if cond else "  FAIL ") + name + (("  " + detail) if detail else ""))


def skip(name, why):
    SKIP.append(name)
    print("  skip " + name + "  " + why)


def load_core2d():
    if not CORE2D or not os.path.exists(CORE2D):
        return None
    spec = importlib.util.spec_from_file_location("uqcore_2d", CORE2D)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synth(n=4000, seed=0):
    """Heteroscedastic field whose true scale is c3-shaped (ensemble + residual)."""
    rng = np.random.default_rng(seed)
    abs_res = np.abs(rng.lognormal(-7.0, 1.0, n))         # normalized PDE residual
    s_epi = 5.0 + 50.0 * rng.random(n)                     # ensemble spread, deg C
    true_scale = np.sqrt(s_epi ** 2 + 30.0 * (abs_res * UMAX) ** 2)
    mean = rng.normal(1000.0, 200.0, n)
    ref = mean + rng.normal(0.0, true_scale)
    return dict(mean=mean, s_epi=s_epi, abs_res=abs_res, ref=ref)


def synth_res_truth(n=6000, seed=0, beta_r=4.0):
    """Field where the RESIDUAL ALONE is the true difficulty signal.

    The ensemble spread is deliberately pure noise, uncorrelated with the error.
    This is the regime the two-dimensional study identified -- well-converged members agreeing
    while remaining wrong -- pushed to its limit, and the one in which an
    ensemble-free estimator should win outright.
    """
    rng = np.random.default_rng(seed)
    abs_res = np.abs(rng.lognormal(-7.0, 1.0, n))
    s_epi = 5.0 + 50.0 * rng.random(n)                     # uninformative by construction
    true_scale = beta_r * (abs_res * UMAX)
    mean = rng.normal(1000.0, 200.0, n)
    ref = mean + rng.normal(0.0, true_scale)
    return dict(mean=mean, s_epi=s_epi, abs_res=abs_res, ref=ref)


# ------------------------------------------------------------------ [1]
print("\n[1] REGRESSION: the edits are a no-op for the ten two-dimensional variants")
P3 = load_core2d()
if P3 is None:
    skip("two-dimensional parity", "UQCORE_2D not set or not found")
else:
    cal3, evl3 = synth(6000, seed=1), synth(6000, seed=2)
    shared = tuple(P3.GAUSS_VARIANTS) + tuple(P3.CONF_VARIANTS)
    check("two-dimensional core exposes 10 variants", len(shared) == 10, "got %d" % len(shared))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        V_new = U.build_variants(cal3, evl3, UMAX, variants=shared)
    V_old = P3.build_variants(cal3, evl3, UMAX, variants=shared)

    idx = np.arange(len(evl3["ref"]))
    for name in shared:
        same_w = np.array_equal(V_new[name]["w"], V_old[name]["w"])
        same_m = np.array_equal(V_new[name]["mult"], V_old[name]["mult"])
        t_new, t_old = V_new[name]["theta"], V_old[name]["theta"]
        same_t = (t_new is None and t_old is None) or (
            t_new is not None and t_old is not None and t_new == t_old)
        check("%-10s w/mult/theta identical" % name, same_w and same_m and same_t,
              "" if (same_w and same_m and same_t) else
              "w=%s mult=%s theta=%s(%r vs %r)" % (same_w, same_m, same_t, t_new, t_old))

        m_new = U.metrics(V_new[name], evl3["mean"], evl3["ref"], idx)
        m_old = P3.metrics(V_old[name], evl3["mean"], evl3["ref"], idx)
        agree = all(
            (m_new[k] is None and m_old[k] is None) or
            (m_new[k] is not None and m_old[k] is not None and abs(m_new[k] - m_old[k]) < 1e-12)
            for k in ("calib", "cov95", "sharp", "corr"))
        check("%-10s metrics identical" % name, agree,
              "" if agree else "new=%r old=%r" % (m_new, m_old))

# ------------------------------------------------------------------ [2]
print("\n[2] split conformal attains nominal coverage on exchangeable data")
cal, evl = synth(6000, seed=1), synth(6000, seed=2)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    V = U.build_variants(cal, evl, UMAX)
idx = np.arange(len(evl["ref"]))
for name in U.CONF_VARIANTS:
    m = U.metrics(V[name], evl["mean"], evl["ref"], idx)
    check("%-10s cov95 within 2pp of 0.95" % name, abs(m["cov95"] - 0.95) < 0.02,
          "cov=%.3f calib=%.4f" % (m["cov95"], m["calib"]))
    check("%-10s calib < 0.02" % name, m["calib"] < 0.02)

# ------------------------------------------------------------------ [3]
print("\n[3] a difficulty-aware score is sharper than constant-width conformal")
m_conf = U.metrics(V["conf"], evl["mean"], evl["ref"], idx)
m_c3 = U.metrics(V["conf_c3"], evl["mean"], evl["ref"], idx)
check("conf_c3 sharper than conf", m_c3["sharp"] < m_conf["sharp"],
      "%.1f vs %.1f degC" % (m_c3["sharp"], m_conf["sharp"]))
check("conf constant width -> corr undefined", m_conf["corr"] is None)

# ------------------------------------------------------------------ [4]
print("\n[4] conformal quantile is finite-sample correct")
small = synth(40, seed=3)
mult = U.conformal_mult(np.abs(small["ref"] - small["mean"]))
check("ceil((n+1)p) indexing, n=40", np.all(np.isfinite(mult)))
tiny = synth(5, seed=4)
mult_t = U.conformal_mult(np.abs(tiny["ref"] - tiny["mean"]))
check("n=5 cannot certify 0.95 -> inf", not np.isfinite(mult_t[-1]),
      "mult=%s" % np.array2string(mult_t, precision=1))

# ------------------------------------------------------------------ [5]
print("\n[5] cluster bootstrap is wider than i.i.d. point bootstrap")
parts, cid = [], []
for c in range(5):
    p = synth(1200, seed=10 + c)
    p["ref"] = p["mean"] + (p["ref"] - p["mean"]) * (0.5 + 0.5 * c)
    parts.append(p); cid.append(np.full(1200, c))
ev = {k: np.concatenate([p[k] for p in parts]) for k in ("mean", "s_epi", "abs_res", "ref")}
cid = np.concatenate(cid)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    Vc = U.build_variants(cal, ev, UMAX, variants=("scale", "c3"))
bt = U.bootstrap(Vc, ev["mean"], ev["ref"], cid, pairs=[("c3", "scale")],
                 B=200, schemes=("point", "cluster", "cluster2"))
wp = bt["point"]["ci"]["c3"]["calib"]
wc = bt["cluster2"]["ci"]["c3"]["calib"]
width = lambda c: c[1] - c[0]                                    # noqa: E731
check("cluster2 CI wider than point CI", width(wc) > width(wp),
      "point=%.4f cluster2=%.4f (x%.1f)" % (width(wp), width(wc), width(wc) / max(width(wp), 1e-12)))
check("n_clusters recorded", bt["cluster2"]["n_clusters"] == 5)
check("paired diff present", bt["cluster2"]["paired"]["c3_minus_scale"]["calib"]["ci"] is not None)

# ------------------------------------------------------------------ [6]
print("\n[6] NEW: res_only calibrates when the residual is the true signal")
cal_r, evl_r = synth_res_truth(6000, seed=21), synth_res_truth(6000, seed=22)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    Vr = U.build_variants(cal_r, evl_r, UMAX, variants=("ens", "scale", "c3", "res_only"))
idx_r = np.arange(len(evl_r["ref"]))
mr = {k: U.metrics(Vr[k], evl_r["mean"], evl_r["ref"], idx_r) for k in Vr}
for k in ("ens", "scale", "c3", "res_only"):
    print("       %-9s calib=%.4f cov95=%.3f theta=%s"
          % (k, mr[k]["calib"], mr[k]["cov95"], Vr[k]["theta"]))
check("res_only recovers the planted scale (theta ~ 4)",
      abs(Vr["res_only"]["theta"] - 4.0) < 0.6, "theta=%.3f" % Vr["res_only"]["theta"])
check("res_only well calibrated", mr["res_only"]["calib"] < 0.02,
      "calib=%.4f" % mr["res_only"]["calib"])
check("res_only beats the ensemble rescale here",
      mr["res_only"]["calib"] < mr["scale"]["calib"],
      "%.4f vs %.4f" % (mr["res_only"]["calib"], mr["scale"]["calib"]))
check("res_only ignores s_epi entirely",
      np.array_equal(
          U.gauss_sigma("res_only", cal_r["s_epi"], cal_r["abs_res"], 1.0, UMAX),
          U.gauss_sigma("res_only", cal_r["s_epi"] * 99.0, cal_r["abs_res"], 1.0, UMAX)))

# ------------------------------------------------------------------ [7]
print("\n[7] NEW: single-network path -- no s_epi supplied at all")
cal_1 = {k: v for k, v in cal_r.items() if k != "s_epi"}
evl_1 = {k: v for k, v in evl_r.items() if k != "s_epi"}
check("ENSEMBLE_FREE members agree with requires_ensemble()",
      all(not U.requires_ensemble(v) for v in U.ENSEMBLE_FREE) and
      all(U.requires_ensemble(v) for v in
          set(U.GAUSS_VARIANTS + U.CONF_VARIANTS) - set(U.ENSEMBLE_FREE)))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        V1 = U.build_variants(cal_1, evl_1, UMAX, variants=U.ENSEMBLE_FREE)
    ok = set(V1) == set(U.ENSEMBLE_FREE)
    check("all ENSEMBLE_FREE variants build without s_epi", ok)
    m1 = U.metrics(V1["res_only"], evl_1["mean"], evl_1["ref"], idx_r)
    check("res_only still calibrated with no ensemble", m1["calib"] < 0.02,
          "calib=%.4f" % m1["calib"])
except Exception as e:                                           # noqa: BLE001
    check("all ENSEMBLE_FREE variants build without s_epi", False, repr(e))

try:
    U.build_variants(cal_1, evl_1, UMAX, variants=("c3",))
    check("asking for c3 without an ensemble raises", False, "no exception raised")
except ValueError as e:
    check("asking for c3 without an ensemble raises", "require" in str(e).lower(),
          "msg=%s" % str(e)[:60])

# ------------------------------------------------------------------ [8]
print("\n[8] NEW: a theta on the grid endpoint is reported, not used silently")
d8 = synth_res_truth(2000, seed=31, beta_r=4.0)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    U.fit_gauss_theta("res_only", d8["s_epi"], d8["abs_res"], d8["mean"], d8["ref"],
                      UMAX, grid=np.logspace(-6, -5, 20))      # far too small -> rails high
    check("endpoint warning fires", any(issubclass(x.category, RuntimeWarning) for x in w),
          "%d warning(s)" % len(w))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    U.fit_gauss_theta("res_only", d8["s_epi"], d8["abs_res"], d8["mean"], d8["ref"], UMAX)
    check("no warning on the default grid (theta is interior)", len(w) == 0,
          "%d warning(s)" % len(w))

print("\n%d passed, %d failed, %d skipped" % (len(PASS), len(FAIL), len(SKIP)))
sys.exit(1 if FAIL else 0)
