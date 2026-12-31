"""Phase 3 (3D) analysis, as frozen in PREREG_phase3_3d.md (sha256 in results/PREREG_phase3_3d.sha256).

Inputs : refs3d/p3f/<name>_dx{01,005}.npz (FD on the frozen points), cache/p3f/<name>.npz (nets),
         configs/conditions_p3.json. Paths can be redirected by environment variables ONLY for the
         smoke test on Phase 2 data (P3F_REFS, P3F_CACHE, P3F_CONFIG, P3F_OUT, P3F_B).
Output : results/p3f_uq.json.

Primary method (BCC): offset-corrected spread conformal = db_conf_ens. The ensemble mean is corrected by the
median calibration error in five fixed thermal regimes of the predicted temperature, then split
conformal with w = ensemble spread is applied to the corrected mean.

Splits  : interp / extrap / far (fit on calib); spatial (interp conditions: fit d<=median, score d>median).
Metrics : CE (10 central levels), CE_d (mean CE over distance quintiles of the scored set, edges fixed on the
          full scored set), cov95, median width95, IS95 (95% interval score), MAE of the mean used.
Bootstrap: paired two-stage cluster, conditions then tiles (snapshot x 4 xi-bins x 2 z-bins), B=2000, seed 0.
"""
import json, os, sys, time, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from riuq3d import uqcore as U
from riuq3d import p3methods as PM

REFS = os.environ.get("P3F_REFS", "refs3d/p3f")
CACHE = os.environ.get("P3F_CACHE", "cache/p3f")
CONFIG = os.environ.get("P3F_CONFIG", "configs/conditions_p3.json")
OUTF = os.environ.get("P3F_OUT", "results/p3f_uq.json")
B = int(os.environ.get("P3F_B", 2000))            # frozen value 2000; P3F_B only for the smoke test
UMAX, MARGIN, GATE_TOL = 3000.0, 0.02, 0.01
SNAPS = (0.25, 0.5, 0.75, 1.0)
XI, ZR, ZSURF = (-1.0, 0.3), (-0.4, 0.03), 0.03

RAW = PM.METHODS                                   # conf conf_ens conf_beta mond_s mond_r mond_T floor_g floor_cs
DBM = ("conf", "conf_ens", "conf_beta", "mond_s", "mond_T", "floor_cs")   # corrected-mean versions (prefix db_)
GAUSS = ("c3", "scale")
PRIMARY = "db_conf_ens"
PLUGIN = ("conf_ens",)                                        # H2: the correction added to the main baseline
PLUGIN_DESC = ("mond_s", "conf_beta", "conf", "mond_T")       # same contrast, secondary/descriptive
CE_PAIRS = ([(PRIMARY, "conf_ens"), (PRIMARY, "c3"), (PRIMARY, "mond_s"), (PRIMARY, "conf_beta"),
             ("floor_g", "conf_ens"), ("db_mond_T", PRIMARY), ("mond_T", "conf_ens")] +
            [("db_" + x, x) for x in PLUGIN_DESC])
CED_PAIRS = [(PRIMARY, "conf_ens"), (PRIMARY, "mond_s"), (PRIMARY, "c3")]
IS_PAIRS = [("db_" + x, x) for x in PLUGIN + PLUGIN_DESC] + [(PRIMARY, "mond_s"), (PRIMARY, "conf_beta")]


def conditions():
    d = json.load(open(CONFIG))["selected"]
    return {g: [("%s_%02d" % (g, i), r) for i, r in enumerate(d[g])] for g in ("calib", "interp", "extrap", "far")}


def resolution_gate(jobs):
    out = {}
    for n in jobs["gate"]:
        a = np.load("%s/%s_dx01.npz" % (REFS, n))["T"].astype(np.float64)
        b = np.load("%s/%s_dx005.npz" % (REFS, n))["T"].astype(np.float64)
        out[n] = round(float(np.linalg.norm(a - b) / np.linalg.norm(b)), 5)
    return out


def load_cond(name, fine_names):
    ref_f = "%s/%s_dx%s.npz" % (REFS, name, "005" if name in fine_names else "01")
    zr, zc = np.load(ref_f), np.load("%s/%s.npz" % (CACHE, name))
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
    parts = [(ci, c, np.ones(len(c["ref"]), bool) if mask_fn is None else mask_fn(c)) for ci, c in enumerate(conds)]
    cat = lambda f: np.concatenate([f(c)[..., m] for _, c, m in parts], axis=-1)
    return dict(ref=cat(lambda c: c["ref"]), pred=cat(lambda c: c["pred"]), ares=cat(lambda c: c["ares"]),
                d=cat(lambda c: c["d"]),
                cid=np.concatenate([np.full(m.sum(), ci) for ci, _, m in parts]),
                tid=np.concatenate([c["tile"][m] for _, c, m in parts]))


def ens_view(P):
    return dict(mean=P["pred"][:4].mean(0), s_epi=P["pred"][:4].std(0), abs_res=P["ares"][:4].mean(0), ref=P["ref"])


def build_all(calP, evP, wlog, label):
    cal, ev = ens_view(calP), ens_view(evP)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        arms = {n: dict(a, mean=ev["mean"]) for n, a in PM.build(cal, ev, UMAX, RAW).items()}
        g = U.build_variants(cal, ev, UMAX, variants=GAUSS)
        for n in GAUSS:
            arms[n] = dict(w=g[n]["w"], mult=g[n]["mult"], theta=g[n]["theta"], mean=ev["mean"])
        shift = PM.debias_fit(cal)
        cal_d, ev_d = PM.debias_apply(cal, shift), PM.debias_apply(ev, shift)
        for n, a in PM.build(cal_d, ev_d, UMAX, DBM).items():
            arms["db_" + n] = dict(a, mean=ev_d["mean"])
    wlog += ["%s: %s" % (label, x.message) for x in w]
    return arms, ev["ref"], [float(x) for x in shift]


def hit_matrix(arm, ref):
    err = np.abs(ref - arm["mean"])
    M = arm["mult"] if arm["mult"].ndim == 2 else arm["mult"][:, None]
    H = (err[None, :] <= M * arm["w"][None, :])
    w95 = np.broadcast_to(2.0 * M[-1] * arm["w"], err.shape)
    IS = w95 + (2.0 / 0.05) * np.maximum(err - w95 / 2.0, 0.0)
    return H, IS, err, w95


def analyse(label, calP, evP, wlog):
    t0 = time.time()
    arms, ref, shift = build_all(calP, evP, wlog, label)
    names = list(arms)
    L = len(U.LEVELS)
    dq = PM.binof(evP["d"], PM.qbins(evP["d"]))                      # distance quintiles, fixed on the scored set
    Hs, ISs, ERRs, point = [], [], [], {}
    for n in names:
        H, IS, err, w95 = hit_matrix(arms[n], ref)
        Hs.append(H.astype(np.float32)); ISs.append(IS); ERRs.append(err)
        emp = H.mean(1)
        ce_k = [np.mean(np.abs(H[:, dq == k].mean(1) - U.LEVELS)) for k in range(PM.NB)]
        cv_k = [H[-1, dq == k].mean() for k in range(PM.NB)]
        point[n] = dict(CE=round(float(np.mean(np.abs(emp - U.LEVELS))), 4), cov95=round(float(emp[-1]), 4),
                        CE_d=round(float(np.mean(ce_k)), 4), cov95_by_d=[round(float(c), 3) for c in cv_k],
                        w95_med=round(float(np.median(w95)), 2), IS95=round(float(np.mean(IS)), 2),
                        MAE=round(float(np.mean(err)), 3), theta=arms[n].get("theta"))
    H = np.vstack(Hs)                                                  # (A*L, n)
    ISm = np.vstack(ISs).astype(np.float32)
    ERR = np.vstack([ERRs[names.index("conf_ens")], ERRs[names.index(PRIMARY)]]).astype(np.float32)
    ix = {n: i for i, n in enumerate(names)}
    bins = [np.where(dq == k)[0] for k in range(PM.NB)]
    Hb = [H[:, bi] for bi in bins]                                     # per-quintile copies, made once
    conds = np.unique(evP["cid"])
    groups = [[np.where((evP["cid"] == c) & (evP["tid"] == t))[0] for t in np.unique(evP["tid"][evP["cid"] == c])] for c in conds]
    rng = np.random.default_rng(0)
    S = {k: {n: [] for n in names} for k in ("CE", "CE_d", "IS", "cov95")}
    mae = {"raw": [], "db": []}
    done = 0
    while done < B:
        c = min(32, B - done)
        Wm = np.empty((len(ref), c), np.float32)
        for j in range(c):
            idx = []
            for g in rng.integers(0, len(groups), len(groups)):
                tl = groups[g]
                idx += [tl[t] for t in rng.integers(0, len(tl), len(tl))]
            Wm[:, j] = np.bincount(np.concatenate(idx), minlength=len(ref))
        tot = Wm.sum(0, dtype=np.float64)
        E = ((H @ Wm).astype(np.float64) / tot).reshape(len(names), L, c)
        CE = np.mean(np.abs(E - U.LEVELS[None, :, None]), axis=1)
        CEd = np.zeros_like(CE)
        for bi, hb in zip(bins, Hb):
            tb = Wm[bi].sum(0, dtype=np.float64)
            Eb = ((hb @ Wm[bi]).astype(np.float64) / np.maximum(tb, 1)).reshape(len(names), L, c)
            CEd += np.mean(np.abs(Eb - U.LEVELS[None, :, None]), axis=1) / PM.NB
        IS = (ISm @ Wm).astype(np.float64) / tot
        MA = (ERR @ Wm).astype(np.float64) / tot
        for n in names:
            i = ix[n]
            S["CE"][n] += CE[i].tolist(); S["CE_d"][n] += CEd[i].tolist(); S["IS"][n] += IS[i].tolist()
            S["cov95"][n] += E[i, -1].tolist()
        mae["raw"] += MA[0].tolist(); mae["db"] += MA[1].tolist()
        done += c
    A = lambda v: np.asarray(v)
    paired = {}
    for key, pairs in (("CE", CE_PAIRS), ("CE_d", CED_PAIRS), ("IS", IS_PAIRS)):
        for a, b in pairs:
            dif = A(S[key][a]) - A(S[key][b])
            paired["%s:%s__minus__%s" % (key, a, b)] = dict(ci=U.ci(dif), med=U.med(dif))
    dm = A(mae["db"]) - A(mae["raw"])
    paired["MAE:db__minus__raw"] = dict(ci=U.ci(dm), med=U.med(dm))
    ci = {n: dict(CE=U.ci(S["CE"][n]), CE_d=U.ci(S["CE_d"][n]), cov95=U.ci(S["cov95"][n]), IS95=U.ci(S["IS"][n], nd=2))
          for n in names}
    print("%s: %d pts, %d conditions, %.0f s" % (label, len(ref), len(conds), time.time() - t0), flush=True)
    return dict(n=int(len(ref)), n_conditions=int(len(conds)), debias_shift=shift, point=point, ci=ci, paired=paired)


def main():
    CD = conditions()
    jobs = json.load(open("%s/jobs.json" % REFS))
    gate = resolution_gate(jobs)
    out = {"gate": gate, "gate_tol": GATE_TOL, "gate_pass": all(v <= GATE_TOL for v in gate.values()), "B": B}
    print("resolution gate:", gate, "PASS" if out["gate_pass"] else "FAIL", flush=True)
    fine_names = set(jobs["fine"])
    if not out["gate_pass"]:
        # Frozen rule (as Phase 2): every condition with min(a,cf) <= the largest failing gate condition's needs dx=0.005.
        allc = {n: r for g in CD.values() for n, r in g}
        thr = max(min(allc[n]["c"][2], allc[n]["c"][4]) for n, v in gate.items() if v > GATE_TOL)
        need = sorted(n for n, r in allc.items() if min(r["c"][2], r["c"][4]) <= thr and not r["fine_ref"])
        missing = [n for n in need if not os.path.exists("%s/%s_dx005.npz" % (REFS, n))]
        out["gate_threshold_axis"], out["gate_needs_fine"] = thr, need
        if missing:
            json.dump(out, open(OUTF, "w"), indent=1)
            print("GATE FAILED: dx=0.005 references still needed for", missing, flush=True)
            sys.exit(2)
        fine_names |= set(need)
    data = {g: [load_cond(n, fine_names) for n, _ in CD[g]] for g in CD}
    out["ref_files"] = {g: [c["ref_file"] for c in data[g]] for g in data}
    out["conditions"] = {g: [n for n, _ in CD[g]] for g in CD}
    wlog, out["groups"] = [], {}
    cal = concat(data["calib"])
    for g in ("interp", "extrap", "far"):
        out["groups"][g] = analyse(g, cal, concat(data[g]), wlog)
    near = concat(data["interp"], lambda c: c["d"] <= np.median(c["d"]))
    far_ = concat(data["interp"], lambda c: c["d"] > np.median(c["d"]))
    out["groups"]["spatial"] = analyse("spatial", near, far_, wlog)
    out["warnings"] = wlog

    G = out["groups"]
    P = lambda g, key: G[g]["paired"][key]["ci"]
    V = {}
    ALL4 = ("interp", "extrap", "far", "spatial")
    # ---- primary
    V["H1_accuracy"] = {g: P(g, "MAE:db__minus__raw") for g in ALL4}
    V["H1_accuracy"]["pass"] = all(V["H1_accuracy"][g][1] < 0 for g in ALL4)
    V["H2_plugin_IS"] = {x: {g: P(g, "IS:db_%s__minus__%s" % (x, x)) for g in ("interp", "spatial")} for x in PLUGIN}
    V["H2_plugin_IS"]["pass"] = all(V["H2_plugin_IS"][x][g][1] < 0 for x in PLUGIN for g in ("interp", "spatial"))
    V["H3_CE_noninferior"] = {g: P(g, "CE:%s__minus__conf_ens" % PRIMARY) for g in ALL4}
    V["H3_CE_noninferior"]["pass"] = all(V["H3_CE_noninferior"][g][1] < MARGIN for g in ALL4)
    V["H4_spatial_CE"] = {"spatial": P("spatial", "CE:%s__minus__conf_ens" % PRIMARY)}
    V["H4_spatial_CE"]["pass"] = V["H4_spatial_CE"]["spatial"][1] < 0
    # ---- secondary
    V["S1_plugin_IS_shifted"] = {x: {g: P(g, "IS:db_%s__minus__%s" % (x, x)) for g in ("extrap", "far")} for x in PLUGIN}
    V["S1_plugin_IS_shifted"]["pass_by_group"] = {g: all(V["S1_plugin_IS_shifted"][x][g][1] < 0 for x in PLUGIN) for g in ("extrap", "far")}
    V["S9_plugin_other_methods_IS"] = {x: {g: P(g, "IS:db_%s__minus__%s" % (x, x)) for g in ALL4} for x in PLUGIN_DESC}
    V["S10_worst_group"] = {a: dict(CE_max=max(G[g]["point"][a]["CE"] for g in ALL4),
                                    cov95_min=min(G[g]["point"][a]["cov95"] for g in ALL4),
                                    CE_ub_max=max(G[g]["ci"][a]["CE"][1] for g in ALL4))
                            for a in G["interp"]["point"]}
    for k, key in (("S2_vs_c3", "CE:%s__minus__c3"), ("S3a_vs_mond_s", "CE:%s__minus__mond_s"), ("S3b_vs_conf_beta", "CE:%s__minus__conf_beta"),
                   ("S8_CEd_vs_conf_ens", None)):
        if key is None:
            V[k] = {g: P(g, "CE_d:%s__minus__conf_ens" % PRIMARY) for g in ("far", "spatial")}
        else:
            V[k] = {g: P(g, key % PRIMARY) for g in ("far", "spatial")}
        V[k]["pass_by_group"] = {g: V[k][g][1] < 0 for g in ("far", "spatial")}
    V["S3c_IS_vs_literature"] = {o: {g: P(g, "IS:%s__minus__%s" % (PRIMARY, o)) for g in ALL4} for o in ("mond_s", "conf_beta")}
    V["S4_floor"] = {g: P(g, "CE:floor_g__minus__conf_ens") for g in ("far", "spatial")}
    V["S4_floor"]["pass"] = all(V["S4_floor"][g][1] < 0 for g in ("far", "spatial"))
    V["S5_regime_mondrian"] = {g: P(g, "CE:db_mond_T__minus__%s" % PRIMARY) for g in ALL4}
    V["S6_c3_replication"] = {"cov95": G["spatial"]["point"]["c3"]["cov95"], "ci": G["spatial"]["ci"]["c3"]["cov95"]}
    V["S6_c3_replication"]["pass"] = V["S6_c3_replication"]["ci"][1] < 0.93
    V["S7_cov95"] = {g: G[g]["point"][PRIMARY]["cov95"] for g in G}
    V["S7_cov95"]["pass"] = all(G[g]["point"][PRIMARY]["cov95"] >= 0.93 for g in G)
    out["verdicts"] = V
    json.dump(out, open(OUTF, "w"), indent=1)
    print(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
