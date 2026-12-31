"""Accuracy (A1) and offset (A2) of the original and the anchor-ablated ensemble on the Study 2 conditions,
computed by the same code for both. Run once with P3F_CACHE=cache/p3f and once with cache/abl."""
import sys, os, json, numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import p3f_uq as Q
from riuq3d import p3methods as PM
res = json.load(open(Q.OUTF)); fine = set(json.load(open(Q.REFS + "/jobs.json"))["fine"]) | set(res.get("gate_needs_fine", []))
G = Q.conditions()
def view(P):
    return dict(mean=P["pred"][:4].mean(0), ref=P["ref"])
cal = Q.concat([Q.load_cond(n, fine) for n, _ in G["calib"]])
sh = PM.debias_fit(view(cal))
out = dict(shift=[round(float(x), 2) for x in sh])
for grp in ("interp", "extrap", "far"):
    rl, rlc = [], []
    for n, _ in G[grp]:
        P = Q.load_cond(n, fine); v = view(P); c = PM.debias_apply(v, sh)["mean"]
        rl.append(np.linalg.norm(v["mean"] - v["ref"]) / np.linalg.norm(v["ref"]))
        rlc.append(np.linalg.norm(c - v["ref"]) / np.linalg.norm(v["ref"]))
    P = Q.concat([Q.load_cond(n, fine) for n, _ in G[grp]])
    v = view(P); c = PM.debias_apply(v, sh)["mean"]; cool = P["ref"] < 30
    out[grp] = dict(rel_l2_mean=round(float(np.mean(rl)), 4), rel_l2_max=round(float(np.max(rl)), 4),
                    rel_l2_pooled=round(float(np.linalg.norm(v["mean"] - v["ref"]) / np.linalg.norm(v["ref"])), 4),
                    rel_l2_corr_mean=round(float(np.mean(rlc)), 4),
                    mae=round(float(np.mean(np.abs(v["mean"] - v["ref"]))), 3),
                    mae_corr=round(float(np.mean(np.abs(c - v["ref"]))), 3),
                    cool_mean_err=round(float(np.mean(v["mean"][cool] - v["ref"][cool])), 2),
                    cool_mean_err_corr=round(float(np.mean(c[cool] - v["ref"][cool])), 2))
print(json.dumps(out, indent=1))
json.dump(out, open(os.environ["SUM_OUT"], "w"), indent=1)
