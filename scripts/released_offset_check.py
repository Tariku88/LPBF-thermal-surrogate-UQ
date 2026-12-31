import sys, json, numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import p3f_uq as Q
from riuq3d import p3methods as PM
res = json.load(open(Q.OUTF)); fine = set(json.load(open(Q.REFS + "/jobs.json"))["fine"]) | set(res.get("gate_needs_fine", []))
G = Q.conditions()
def view(P, k):
    m = P["pred"][:4].mean(0) if k == "ens" else P["pred"][k]
    return dict(mean=m, ref=P["ref"])
cal = Q.concat([Q.load_cond(n, fine) for n, _ in G["calib"]])
out = {}
for k in ("ens", 4):
    sh = PM.debias_fit(view(cal, k)); out[str(k)] = dict(shift=[round(float(x), 2) for x in sh])
    for grp in ("interp", "extrap", "far"):
        P = Q.concat([Q.load_cond(n, fine) for n, _ in G[grp]])
        v = view(P, k); c = PM.debias_apply(v, sh)["mean"]
        cool = P["ref"] < 30
        out[str(k)][grp] = dict(mae=round(float(np.mean(np.abs(v["mean"] - v["ref"]))), 2),
                                mae_corr=round(float(np.mean(np.abs(c - v["ref"]))), 2),
                                cool_mean_err=round(float(np.mean(v["mean"][cool] - v["ref"][cool])), 2),
                                cool_mean_err_corr=round(float(np.mean(c[cool] - v["ref"][cool])), 2))
print(json.dumps(out, indent=1))
json.dump(out, open("results/released_offset_check.json", "w"), indent=1)
