"""POST-HOC diagnostic of the Phase 2 (3D) spatial-split failure. Not part of the frozen plan.

Question: why do residual-driven intervals (c3, conf_res, res_only) under-cover in the far half of the
spatial split, while spread-driven intervals (scale, conf_ens) hold?

Reuses the frozen loaders of p3d_uq.py (no change to them) and uqcore unmodified. Descriptive only:
nothing here re-tests a pre-registered hypothesis.

D1  Distance profile (interp conditions, deciles of d pooled): error, signed bias, s_epi, UMAX|r|,
    reference T, rank correlations, and coverage of c3/scale/conf_ens fitted on the near half.
D2  Same profile for the 'far' group with the frozen calib fit (where c3 did well), for contrast.
D3  Oracle refit: c3 / scale / res_only fitted on the far half itself. If even the oracle c3 is poorly
    calibrated, the residual has the wrong SHAPE there; if it is fine, only the SCALE did not transfer.
D4  Common bias: per-condition mean signed error in the far half, share of MSE it explains, and the
    correlation of member errors (a bias the ensemble spread cannot see).
D5  Hinge: fraction of far-half points with pred <= 25 or ref <= 25 C (the residual hinge term).
Output: results/p3d_diag.json (+ printed tables).
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3d_uq as Q
from p3d_uq import U, UMAX

ARMS = ("c3", "scale", "conf_ens", "conf_res", "res_only")


def rank(a):
    r = np.empty(len(a)); r[np.argsort(a, kind="stable")] = np.arange(len(a)); return r


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def view(P):
    e = Q.ens_view(P); e["err"] = e["mean"] - e["ref"]; return e


def fit_arms(cal, evl):
    V = U.build_variants(cal, evl, UMAX, variants=ARMS)
    return V


def cover95(V, name, ev, idx):
    a = V[name]
    return float(np.mean(np.abs(ev["err"][idx]) <= a["mult"][-1] * a["w"][idx]))


def ce(V, name, ev, idx=None):
    a = V[name]; idx = np.arange(len(ev["err"])) if idx is None else idx
    emp = np.array([np.mean(np.abs(ev["err"][idx]) <= a["mult"][j] * a["w"][idx]) for j in range(len(U.LEVELS))])
    return float(np.mean(np.abs(emp - U.LEVELS)))


def profile(ev, V, dist, edges):
    rows = []
    b = np.clip(np.searchsorted(edges, dist, side="right") - 1, 0, len(edges) - 2)
    ur = UMAX * ev["abs_res"]
    for k in range(len(edges) - 1):
        i = np.where(b == k)[0]
        if len(i) == 0:
            continue
        e = ev["err"][i]
        row = dict(bin=k, d_lo=round(float(edges[k]), 3), d_hi=round(float(edges[k + 1]), 3), n=int(len(i)),
                   T_ref_med=round(float(np.median(ev["ref"][i])), 1),
                   abs_err_med=round(float(np.median(np.abs(e))), 2), bias=round(float(np.mean(e)), 2),
                   rmse=round(float(np.sqrt(np.mean(e ** 2))), 2),
                   bias_share=round(float(np.mean(e) ** 2 / max(np.mean(e ** 2), 1e-12)), 3),
                   s_epi_med=round(float(np.median(ev["s_epi"][i])), 2), ures_med=round(float(np.median(ur[i])), 2),
                   rho_err_res=round(spearman(np.abs(e), ur[i]), 3), rho_err_sepi=round(spearman(np.abs(e), ev["s_epi"][i]), 3))
        for a in ARMS:
            row["cov95_" + a] = round(cover95(V, a, ev, i), 3)
        row["w95_c3_med"] = round(float(np.median(2 * V["c3"]["mult"][-1] * V["c3"]["w"][i])), 2)
        rows.append(row)
    return rows


def per_condition_bias(P, cid):
    out = []
    for c in np.unique(cid):
        i = cid == c
        e = P["pred"][:4, i].mean(0) - P["ref"][i]
        me = P["pred"][:4, i] - P["ref"][i][None, :]
        C = np.corrcoef(me)
        out.append(dict(cond=int(c), bias=round(float(e.mean()), 2), rmse=round(float(np.sqrt(np.mean(e ** 2))), 2),
                        bias_share=round(float(e.mean() ** 2 / max(np.mean(e ** 2), 1e-12)), 3),
                        member_err_corr_mean=round(float(C[np.triu_indices(4, 1)].mean()), 3),
                        member_bias=[round(float(m.mean()), 2) for m in me]))
    return out


def main():
    os.chdir(os.path.join(HERE, ".."))
    CD = Q.conditions()
    fine = set(json.load(open("refs3d/p3d/jobs.json"))["fine"])
    data = {g: [Q.load_cond(n, r, fine) for n, r in CD[g]] for g in ("calib", "interp", "far")}
    out = {"note": "POST-HOC diagnostic; not part of the frozen Phase 2 plan."}

    # ---- spatial split, as frozen
    nearP = Q.concat(data["interp"], lambda c: c["d"] <= np.median(c["d"]))
    farP = Q.concat(data["interp"], lambda c: c["d"] > np.median(c["d"]))
    dn = np.concatenate([c["d"][c["d"] <= np.median(c["d"])] for c in data["interp"]])
    df = np.concatenate([c["d"][c["d"] > np.median(c["d"])] for c in data["interp"]])
    nv, fv = view(nearP), view(farP)
    Vsp = fit_arms(nv, fv)                       # frozen spatial fit: near -> far
    Vnn = fit_arms(nv, nv)                       # same fit, scored in-sample on near
    out["fitted_theta_near"] = {a: (None if Vsp[a].get("theta") is None else float(Vsp[a]["theta"])) for a in ARMS}
    alld = np.concatenate([dn, df])
    edges = np.quantile(alld, np.linspace(0, 1, 11))
    out["D1_profile_near"] = profile(nv, Vnn, dn, edges)
    out["D1_profile_far"] = profile(fv, Vsp, df, edges)
    out["D1_corr"] = {h: dict(rho_err_res=round(spearman(np.abs(v["err"]), UMAX * v["abs_res"]), 3),
                              rho_err_sepi=round(spearman(np.abs(v["err"]), v["s_epi"]), 3),
                              rho_res_sepi=round(spearman(UMAX * v["abs_res"], v["s_epi"]), 3))
                      for h, v in (("near", nv), ("far", fv))}

    # ---- D3 oracle: fit on the far half itself
    Vor = fit_arms(fv, fv)
    out["D3_oracle_far"] = {a: dict(CE_transfer=round(ce(Vsp, a, fv), 4), CE_oracle=round(ce(Vor, a, fv), 4),
                                    theta_near=out["fitted_theta_near"][a],
                                    theta_far=(None if Vor[a].get("theta") is None else float(Vor[a]["theta"])),
                                    cov95_oracle=round(cover95(Vor, a, fv, np.arange(len(fv["err"]))), 4))
                            for a in ARMS}

    # ---- D2 contrast: far group, frozen calib fit
    calP, fgP = Q.concat(data["calib"]), Q.concat(data["far"])
    cv, gv = view(calP), view(fgP)
    Vfg = fit_arms(cv, gv)
    dg = np.concatenate([c["d"] for c in data["far"]])
    out["D2_profile_fargroup"] = profile(gv, Vfg, dg, edges)
    out["D2_corr"] = dict(rho_err_res=round(spearman(np.abs(gv["err"]), UMAX * gv["abs_res"]), 3),
                          rho_err_sepi=round(spearman(np.abs(gv["err"]), gv["s_epi"]), 3))

    # ---- D4 common bias, D5 hinge
    out["D4_far_half_by_condition"] = per_condition_bias(farP, farP["cid"])
    out["D4_near_half_by_condition"] = per_condition_bias(nearP, nearP["cid"])
    out["D5_hinge_far_half"] = dict(pred_le25=[round(float(np.mean(farP["pred"][k] <= 25)), 4) for k in range(5)],
                                    ref_le25=round(float(np.mean(farP["ref"] <= 25)), 4),
                                    ref_lt26=round(float(np.mean(farP["ref"] < 26)), 4))
    json.dump(out, open("results/p3d_diag.json", "w"), indent=1)

    cols = ["d_lo", "d_hi", "T_ref_med", "abs_err_med", "bias", "bias_share", "s_epi_med", "ures_med",
            "rho_err_res", "rho_err_sepi", "cov95_c3", "cov95_scale", "cov95_conf_ens", "cov95_conf_res", "w95_c3_med"]
    for key in ("D1_profile_near", "D1_profile_far", "D2_profile_fargroup"):
        print("\n" + key); print(" ".join("%11s" % c[:11] for c in cols))
        for r in out[key]:
            print(" ".join("%11s" % r[c] for c in cols))
    for k in ("fitted_theta_near", "D1_corr", "D3_oracle_far", "D2_corr", "D5_hinge_far_half"):
        print("\n" + k, json.dumps(out[k]))
    print("\nD4 far half:"); [print(r) for r in out["D4_far_half_by_condition"]]
    print("D4 near half:"); [print(r) for r in out["D4_near_half_by_condition"]]


if __name__ == "__main__":
    main()
