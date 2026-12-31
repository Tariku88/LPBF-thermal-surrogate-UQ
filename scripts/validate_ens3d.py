"""Validate trained 3D ensemble members against the FD solver (dx=0.01).

For each member (and the released net, for reference):
  nominal condition : rel-L2, hot-region rel-L2 (T>200), cold-region bias (T<50),
                      t=0 mean (must be 25 C), predicted peak vs FD peak.
  held-out conditions: N_VAL random conditions from the upstream input box, drawn with
                      rng(VAL_SEED); disjoint from the warm-start data (seeds 10000+k).
                      rel-L2 at t = 0.5 and 1.0, per member and for the ensemble mean.
Writes results/ens3d_validation.md and .json.  Usage:
  python validate_ens3d.py train3d/ens_m0 train3d/ens_m1 ...
"""
import json, os, sys, time
import numpy as np, torch
from ThermoPINNs import Pinns

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from train3d import nominal_eval_set
from gen_warm3d import BOX
from riuq3d import fd3d

VAL_SEED, N_VAL, TS, DX = 55555, 4, (0.5, 1.0), 0.01
RELEASED = os.path.expanduser("~/fourth_paper/released3d/model_state.pth")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
props = {"hidden_layers": 8, "neurons": 32, "residual_parameter": 5000.0, "kernel_regularizer": 2,
         "regularization_parameter": 0.0, "activation": "sin", "epochs": 1, "max_iter": 1, "batch_size": 1, "optimizer": "LBFGS"}


def load(path):
    m = Pinns(input_dimension=12, output_dimension=1, network_properties=props).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev)); m.eval(); return m


@torch.no_grad()
def predict(m, inp):
    return np.concatenate([(m(inp[s:s + 2 ** 20])[:, 0] * fd3d.UMAX).double().cpu().numpy()
                           for s in range(0, inp.shape[0], 2 ** 20)])


def grid_inputs(xs, ys, zs, t, p):
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij"); n = X.size
    cols = [np.full(n, t), X.ravel(), Y.ravel(), Z.ravel()] + [np.full(n, q) for q in p]
    return torch.tensor(np.stack(cols, 1), dtype=torch.float32, device=dev)


def val_refs():
    os.makedirs("refs3d/val", exist_ok=True)
    rng = np.random.default_rng(VAL_SEED); out = []
    for c in range(N_VAL):
        p = BOX[:, 0] + rng.random(8) * (BOX[:, 1] - BOX[:, 0])
        f = "refs3d/val/val%d_dx01.npz" % c
        if not os.path.exists(f):
            t0 = time.time()
            r = fd3d.solve(p[2] * 1000, p[3] * 1000, *p[4:], dx=DX, snap_t=TS)
            np.savez_compressed(f, p=p, xs=r["xs"], ys=r["ys"], zs=r["zs"], **{"T%.1f" % t: r["snaps"][t] for t in TS})
            print("FD val%d done %.0f s" % (c, time.time() - t0), flush=True)
        out.append(np.load(f))
    return out


def main():
    dirs = sys.argv[1:]
    nets = [(d.rstrip("/").split("/")[-1], load(os.path.join(d, "model_state.pth"))) for d in dirs]
    allnets = nets + [("released", load(RELEASED))]
    res = {}
    inp, Tref = nominal_eval_set(dev)
    i0 = inp.clone(); i0[:, 0] = 0.0
    hot, cold = Tref > 200, Tref < 50
    nom_preds = {}
    for name, m in allnets:
        T = predict(m, inp); T0 = predict(m, i0); e = T - Tref; nom_preds[name] = T
        res[name] = {"nominal": {"rel": float(np.linalg.norm(e) / np.linalg.norm(Tref)),
                                 "hot_rel": float(np.linalg.norm(e[hot]) / np.linalg.norm(Tref[hot])),
                                 "cold_bias": float(e[cold].mean()), "t0_mean": float(T0.mean()),
                                 "peak": float(T.max()), "fd_peak": float(Tref.max())}, "val": {}}
    if nets:
        Tm = np.mean([nom_preds[n] for n, _ in nets], 0)
        res["ens_mean"] = {"nominal": {"rel": float(np.linalg.norm(Tm - Tref) / np.linalg.norm(Tref)), "peak": float(Tm.max()),
                                       "fd_peak": float(Tref.max())}, "val": {}}
    for c, z in enumerate(val_refs()):
        for t in TS:
            Tr = z["T%.1f" % t].ravel().astype(np.float64)
            inp = grid_inputs(z["xs"], z["ys"], z["zs"], t, z["p"]); preds = []
            for name, m in allnets:
                T = predict(m, inp); res[name]["val"]["val%d_t%.1f" % (c, t)] = float(np.linalg.norm(T - Tr) / np.linalg.norm(Tr))
                if name != "released": preds.append(T)
            if nets:
                res["ens_mean"]["val"]["val%d_t%.1f" % (c, t)] = float(np.linalg.norm(np.mean(preds, 0) - Tr) / np.linalg.norm(Tr))
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/ens3d_validation.json", "w"), indent=1)
    keys = sorted(next(iter(res.values()))["val"])
    L = ["# 3D ensemble validation vs FD (dx=0.01)", "",
         "Held-out conditions: rng(%d), %d draws from the upstream box, disjoint from warm data." % (VAL_SEED, N_VAL), "",
         "| net | nominal rel | hot rel | cold bias C | t=0 mean C | peak C (FD %.0f) | held-out rel mean | held-out rel max |" % Tref.max(),
         "|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        n = r["nominal"]; v = np.array([r["val"][k] for k in keys])
        L.append("| %s | %.3f | %s | %s | %s | %.0f | %.3f | %.3f |" % (
            name, n["rel"], "%.3f" % n["hot_rel"] if "hot_rel" in n else "-",
            "%+.1f" % n["cold_bias"] if "cold_bias" in n else "-", "%.1f" % n["t0_mean"] if "t0_mean" in n else "-",
            n["peak"], v.mean(), v.max()))
    L += ["", "Per held-out case (rel-L2):", "", "| net | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, r in res.items():
        L.append("| %s | " % name + " | ".join("%.3f" % r["val"][k] for k in keys) + " |")
    open("results/ens3d_validation.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
