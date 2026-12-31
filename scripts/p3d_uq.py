"""Phase 2 (3D) UQ analysis, as frozen in PREREG_phase2_3d.md (sha256 in results/).

Inputs : refs3d/p3d/<name>_dx{01,005}.npz (FD on the frozen points), cache/p3d/<name>.npz (nets).
Output : results/p3d_uq.json (+ printed verdicts). results/RESULTS_phase2_3d.md is written by hand
         from this JSON.

Arms (uqcore unmodified, fitted on calib only):
  ens_{c3,scale,conf,conf_ens,conf_res}, ens_res_only           K=4 ensemble
  m{k}_{res_only,conf,conf_res,conf_picp}                       single member k
  rel_{res_only,conf,conf_res,conf_picp}                        released net (exploratory)
Splits : interp / extrap / far (fit on calib); spatial (interp conditions: fit d<=median, score d>median).
Bootstrap: paired two-stage cluster, conditions then tiles (snapshot x 4 xi-bins x 2 z-bins), B=2000, seed 0.
"""
import json, os, sys, time, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from riuq3d import uqcore as U
from riuq3d import conditions_3d as C

UMAX, MARGIN, GATE_TOL = 3000.0, 0.02, 0.01
B = int(os.environ.get("P3D_B", 2000))          # P3D_B only for smoke tests; the frozen value is 2000
SNAPS = (0.25, 0.5, 0.75, 1.0)
XI, ZR, ZSURF = (-1.0, 0.3), (-0.4, 0.03), 0.03
ENS_ARMS = ("c3", "scale", "conf", "conf_ens", "conf_res")
SINGLE_ARMS = ("res_only", "conf", "conf_res", "conf_picp")
SINGLES = {"m0": 0, "m1": 1, "m2": 2, "m3": 3, "rel": 4}


def conditions():
    d = json.load(open("configs/conditions_3d.json"))["selected"]
    return {g: [("%s_%02d" % (g, i), r) for i, r in enumerate(d[g])] for g in ("calib", "interp", "extrap", "far")}


def resolution_gate():
    jobs = json.load(open("refs3d/p3d/jobs.json"))
    out = {}
    for n in jobs["gate"]:
        a, b = np.load("refs3d/p3d/%s_dx01.npz" % n)["T"].astype(np.float64), np.load("refs3d/p3d/%s_dx005.npz" % n)["T"].astype(np.float64)
        out[n] = round(float(np.linalg.norm(a - b) / np.linalg.norm(b)), 5)
    return out


def load_cond(name, r, fine_names):
    ref_f = "refs3d/p3d/%s_dx%s.npz" % (name, "005" if name in fine_names else "01")
    zr, zc = np.load(ref_f), np.load("cache/p3d/%s.npz" % name)
    assert np.array_equal(zr["pts"], zc["pts"]), name
    pts = zr["pts"].astype(np.float64)
    t, x, z = pts[:, 0], pts[:, 1], pts[:, 3]
    si = np.searchsorted(np.array(SNAPS), np.round(t, 6))
    xi = x - 1.5 * t
    bx = np.clip(((xi - XI[0]) / (XI[1] - XI[0]) * 4).astype(int), 0, 3)
    bz = np.clip(((z - ZR[0]) / (ZR[1] - ZR[0]) * 2).astype(int), 0, 1)
    d = np.sqrt((x - 1.5 * t) ** 2 + pts[:, 2] ** 2 + (z - ZSURF) ** 2)
    return dict(ref=zr["T"].astype(np.float64), pred=zc["pred"].astype(np.float64), ares=zc["ares"].astype(np.float64),
                tile=si * 8 + bx * 2 + bz, d=d, ref_file=os.path.basename(ref_f))


def concat(conds, mask_fn=None):
    """Pool conditions -> arrays + (cond id, tile id)."""
    parts = []
    for ci, c in enumerate(conds):
        m = np.ones(len(c["ref"]), bool) if mask_fn is None else mask_fn(c)
        parts.append((ci, c, m))
    cat = lambda f: np.concatenate([f(c)[..., m] for _, c, m in parts], axis=-1)
    return dict(ref=cat(lambda c: c["ref"]), pred=cat(lambda c: c["pred"]), ares=cat(lambda c: c["ares"]),
                cid=np.concatenate([np.full(m.sum(), ci) for ci, _, m in parts]),
                tid=np.concatenate([c["tile"][m] for _, c, m in parts]))


def ens_view(P):
    A = P["ares"][:4]
    acc = np.zeros(A.shape[1])
    for k in range(4):
        acc += A[k]
    return dict(mean=P["pred"][:4].mean(0), s_epi=P["pred"][:4].std(0), abs_res=acc / 4, ref=P["ref"])


def single_view(P, k):
    return dict(mean=P["pred"][k], abs_res=P["ares"][k], ref=P["ref"])


def fit(cal, evl, names, label, wlog):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        V = U.build_variants(cal, evl, UMAX, variants=names)
    wlog += ["%s: %s" % (label, x.message) for x in w]
    return {n: dict(V[n], mean=evl["mean"]) for n in names}


def build_arms(cal, evl, wlog, label):
    ce, ee = ens_view(cal), ens_view(evl)
    arms = {"ens_" + n: a for n, a in fit(ce, ee, ENS_ARMS, label + "/ens", wlog).items()}
    arms["ens_res_only"] = fit(ce, ee, ("res_only",), label + "/ens", wlog)["res_only"]
    for s, k in SINGLES.items():
        for n, a in fit(single_view(cal, k), single_view(evl, k), SINGLE_ARMS, "%s/%s" % (label, s), wlog).items():
            arms["%s_%s" % (s, n)] = a
    return arms


def boot(arms, ref, cid, tid, pairs, seed=0, chunk=32):
    names = list(arms); L = len(U.LEVELS)
    H = np.vstack([(np.abs(ref - arms[a]["mean"])[None, :] <= arms[a]["mult"][:, None] * arms[a]["w"][None, :]).astype(np.float32)
                   for a in names])
    Wd = np.vstack([2.0 * arms[a]["mult"][-1] * arms[a]["w"] if np.isfinite(arms[a]["mult"][-1]) else np.zeros_like(ref)
                    for a in names]).astype(np.float32)
    # Precompute per-(condition, tile) index lists once: much faster resampling.
    conds = np.unique(cid)
    groups = [[np.where((cid == c) & (tid == t))[0] for t in np.unique(tid[cid == c])] for c in conds]
    rng = np.random.default_rng(seed)
    cal_s = {a: [] for a in names}; cov_s = {a: [] for a in names}; shp_s = {a: [] for a in names}
    dif = {"%s__minus__%s" % p: [] for p in pairs}
    ix = {a: i for i, a in enumerate(names)}
    done = 0
    while done < B:
        c = min(chunk, B - done)
        Wm = np.empty((len(ref), c), np.float32)
        for j in range(c):
            idx = []
            for g in rng.integers(0, len(groups), len(groups)):
                tl = groups[g]
                idx += [tl[t] for t in rng.integers(0, len(tl), len(tl))]
            Wm[:, j] = np.bincount(np.concatenate(idx), minlength=len(ref))
        tot = Wm.sum(0, dtype=np.float64)
        E = ((H @ Wm).astype(np.float64) / tot).reshape(len(names), L, c)
        S = (Wd @ Wm).astype(np.float64) / tot
        calib = np.mean(np.abs(E - U.LEVELS[None, :, None]), axis=1)
        for a in names:
            i = ix[a]; cal_s[a] += calib[i].tolist(); cov_s[a] += E[i, -1].tolist(); shp_s[a] += S[i].tolist()
        for p in pairs:
            dif["%s__minus__%s" % p] += (calib[ix[p[0]]] - calib[ix[p[1]]]).tolist()
        done += c
    ci = {a: dict(calib=U.ci(cal_s[a]), cov95=U.ci(cov_s[a]), sharp=U.ci(shp_s[a])) for a in names}
    return ci, {d: dict(ci=U.ci(v), med=U.med(v)) for d, v in dif.items()}


def point(arm, ref):
    err = np.abs(ref - arm["mean"])
    emp = np.array([np.mean(err <= arm["mult"][j] * arm["w"]) for j in range(len(U.LEVELS))])
    w95 = 2.0 * arm["mult"][-1] * arm["w"]
    return dict(CE=round(float(np.mean(np.abs(emp - U.LEVELS))), 4), cov95=round(float(emp[-1]), 4),
                width95_median=round(float(np.median(w95)), 1), width95_mean=round(float(np.mean(w95)), 1),
                rel_l2=round(float(np.linalg.norm(arm["mean"] - ref) / np.linalg.norm(ref)), 4),
                theta=arm.get("theta"))


PAIRS = [("ens_c3", "ens_scale"), ("ens_c3", "ens_conf_ens"), ("ens_res_only", "ens_c3"),
         ("ens_conf_res", "ens_conf_ens")] + \
        [("%s_res_only" % s, "ens_c3") for s in SINGLES] + [("%s_conf_res" % s, "ens_conf_ens") for s in SINGLES] + \
        [("%s_conf_res" % s, "%s_conf" % s) for s in SINGLES]


def analyse(label, cal, evl, wlog, pairs=PAIRS):
    t0 = time.time()
    arms = build_arms(cal, evl, wlog, label)
    pt = {a: point(arms[a], evl["ref"]) for a in arms}
    ci, paired = boot(arms, evl["ref"], evl["cid"], evl["tid"], pairs)
    hinge = [round(float(np.mean(evl["pred"][k] <= 25.0)), 4) for k in range(5)]
    print("%-14s n=%d conds=%d  %.0f s" % (label, len(evl["ref"]), len(np.unique(evl["cid"])), time.time() - t0), flush=True)
    return dict(n=int(len(evl["ref"])), n_conditions=int(len(np.unique(evl["cid"]))), point=pt, ci=ci,
                paired=paired, hinge_frac_pred_le25=hinge)


def main():
    CD = conditions()
    jobs = json.load(open("refs3d/p3d/jobs.json"))
    gate = resolution_gate()
    out = {"gate": gate, "gate_tol": GATE_TOL, "gate_pass": all(v <= GATE_TOL for v in gate.values())}
    print("resolution gate:", gate, "PASS" if out["gate_pass"] else "FAIL", flush=True)
    if not out["gate_pass"]:
        # Frozen rule: every condition with min(a,cf) <= the largest failing gate condition's needs dx=0.005.
        allc = {n: r for g in CD.values() for n, r in g}
        thr = max(min(allc[n]["c"][2], allc[n]["c"][4]) for n, v in gate.items() if v > GATE_TOL)
        need = sorted(n for n, r in allc.items() if min(r["c"][2], r["c"][4]) <= thr and not r["fine_ref"])
        missing = [n for n in need if not os.path.exists("refs3d/p3d/%s_dx005.npz" % n)]
        out["gate_threshold_axis"], out["gate_needs_fine"] = thr, need
        if missing:
            json.dump(out, open("results/p3d_uq.json", "w"), indent=1)
            print("GATE FAILED: dx=0.005 references still needed for", missing, flush=True)
            sys.exit(2)
        fine_names = set(jobs["fine"]) | set(need)
    else:
        fine_names = set(jobs["fine"])
    data = {g: [load_cond(n, r, fine_names) for n, r in CD[g]] for g in CD}
    out["ref_files"] = {g: [c["ref_file"] for c in data[g]] for g in data}
    out["conditions"] = {g: [n for n, _ in CD[g]] for g in CD}
    wlog = []
    cal = concat(data["calib"])
    out["groups"] = {}
    for g in ("interp", "extrap", "far"):
        out["groups"][g] = analyse(g, cal, concat(data[g]), wlog)
    # spatial: interp conditions, near half (fit) / far half (score), median per condition
    near = concat(data["interp"], lambda c: c["d"] <= np.median(c["d"]))
    far_ = concat(data["interp"], lambda c: c["d"] > np.median(c["d"]))
    out["groups"]["spatial"] = analyse("spatial", near, far_, wlog)
    # extrap per direction (descriptive)
    dirs = [r["dir"] for _, r in CD["extrap"]]
    out["extrap_by_direction"] = {}
    for d in sorted(set(dirs)):
        sel = [c for c, dd in zip(data["extrap"], dirs) if dd == d]
        out["extrap_by_direction"][d] = analyse("extrap/" + d, cal, concat(sel), wlog,
                                                pairs=[("ens_c3", "ens_scale"), ("ens_c3", "ens_conf_ens")])
    # verdicts
    P = lambda g, a, b: out["groups"][g]["paired"]["%s__minus__%s" % (a, b)]["ci"]
    V = {}
    V["H1"] = {g: P(g, "ens_c3", "ens_scale") for g in ("far", "spatial")}
    V["H1"]["pass"] = all(V["H1"][g][1] < 0 for g in ("far", "spatial"))
    V["H2"] = {g: P(g, "ens_c3", "ens_conf_ens") for g in ("far", "spatial")}
    V["H2"]["pass"] = all(V["H2"][g][1] < 0 for g in ("far", "spatial"))
    V["H3"] = {"vs_scale": P("interp", "ens_c3", "ens_scale"), "vs_conf_ens": P("interp", "ens_c3", "ens_conf_ens")}
    V["H3"]["pass"] = V["H3"]["vs_scale"][1] < MARGIN and V["H3"]["vs_conf_ens"][1] < MARGIN
    V["S1"] = {g: {s: P(g, "%s_res_only" % s, "ens_c3") for s in ("m0", "m1", "m2", "m3")} for g in out["groups"]}
    for g in V["S1"]:
        V["S1"][g]["all_NI"] = all(V["S1"][g][s][1] < MARGIN for s in ("m0", "m1", "m2", "m3"))
    V["S2"] = {g: {"ci": P(g, "ens_res_only", "ens_c3")} for g in out["groups"]}
    for g in V["S2"]:
        V["S2"][g]["NI"] = V["S2"][g]["ci"][1] < MARGIN
    V["S3"] = {g: {s: dict(cov95=out["groups"][g]["point"]["%s_conf_res" % s]["cov95"],
                           width_ratio_vs_c3=round(out["groups"][g]["point"]["%s_conf_res" % s]["width95_median"] /
                                                   out["groups"][g]["point"]["ens_c3"]["width95_median"], 2))
                   for s in ("m0", "m1", "m2", "m3")} for g in ("far", "spatial")}
    out["verdicts"] = V
    out["warnings"] = sorted(set(wlog))
    json.dump(out, open("results/p3d_uq.json", "w"), indent=1)
    print(json.dumps(V, indent=1), flush=True)
    print("WROTE results/p3d_uq.json", flush=True)


if __name__ == "__main__":
    main()
