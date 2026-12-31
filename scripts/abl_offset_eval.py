"""Anchor-weight ablation (descriptive): offsets of single networks on the Study 2 calibration conditions.

For each network given on the command line: median error per thermal regime of its own prediction (the BCC
regimes), mean error where the reference is below 30 C, MAE and relative L2 over the 12 calibration conditions.
No interval method is fitted and no pre-registered test is re-run. Output: results/abl_offset_eval.json.
"""
import glob, json, os, sys
import numpy as np, torch
from ThermoPINNs import EquationClass, Pinns

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from riuq3d import conditions_p3 as C
from riuq3d import p3methods as PM

CH = 32768
props = {"hidden_layers": 8, "neurons": 32, "residual_parameter": 5000.0, "kernel_regularizer": 2,
         "regularization_parameter": 0.0, "activation": "sin", "epochs": 1, "max_iter": 1, "batch_size": 1, "optimizer": "LBFGS"}


def main():
    dev = torch.device("cuda")
    Ec = EquationClass(); Ec.device = dev
    files = sorted(glob.glob("refs3d/p3f/calib_*_dx01.npz"))
    data = []
    for f in files:
        z = np.load(f)
        par = np.array(C.to_input(z["c"]), np.float32)
        pts = z["pts"].astype(np.float32)
        data.append((torch.tensor(np.c_[pts, np.repeat(par[None], len(pts), 0)], device=dev), z["T"].astype(np.float64)))
    ref = np.concatenate([T for _, T in data])
    out = json.load(open("results/abl_offset_eval.json")) if os.path.exists("results/abl_offset_eval.json") else {}
    for p in sys.argv[1:]:
        m = Pinns(input_dimension=12, output_dimension=1, network_properties=props).to(dev)
        m.load_state_dict(torch.load(p, map_location=dev)); m.eval()
        pred = []
        with torch.no_grad():
            for X, _ in data:
                pred.append(np.concatenate([(m(X[s:s + CH])[:, 0] * Ec.umax).cpu().numpy() for s in range(0, len(X), CH)]))
        pred = np.concatenate(pred).astype(np.float64)
        e = pred - ref; b = PM.binof(pred, PM.PRED_EDGES); cool = ref < 30.0
        out[p] = dict(regime_median=[round(float(np.median(e[b == k])), 2) if np.sum(b == k) >= 100 else None for k in range(5)],
                      cool_mean_err=round(float(np.mean(e[cool])), 2), mae=round(float(np.mean(np.abs(e))), 2),
                      rel_l2=round(float(np.linalg.norm(e) / np.linalg.norm(ref)), 4), n=int(len(ref)))
        print(p, json.dumps(out[p]), flush=True)
    json.dump(out, open("results/abl_offset_eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
