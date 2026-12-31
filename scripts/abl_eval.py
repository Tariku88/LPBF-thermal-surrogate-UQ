"""Anchor ablation: copy of p3f_eval.py (network list and output folder changed only). Network predictions (copy of p3d_eval.py, Phase 3 paths) and PDE residuals on the frozen evaluation points.

For every condition whose reference exists (refs3d/p3f/<name>_dx*.npz; the points are the same
for dx=0.01 and dx=0.005 files), evaluates the 4 ensemble members and the released net:
  pred  (5, n) float32  temperature in C  (net output * UMAX)
  ares  (5, n) float32  |PDE residual|, the training residual (EquationClass.compute_res)
Writes cache/p3f/<name>.npz. Skips conditions already cached.
"""
import glob, os, sys, time
import numpy as np, torch
from ThermoPINNs import EquationClass, Pinns

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from riuq3d import conditions_p3 as C

NETS = ["train3d/abl_f1e4_m%d/model_state.pth" % k for k in range(4)] + ["released3d/model_state.pth"]
NET_NAMES = ["m0", "m1", "m2", "m3", "released"]
OUT = "cache/abl"
CH = 32768
props = {"hidden_layers": 8, "neurons": 32, "residual_parameter": 5000.0, "kernel_regularizer": 2,
         "regularization_parameter": 0.0, "activation": "sin", "epochs": 1, "max_iter": 1, "batch_size": 1, "optimizer": "LBFGS"}


def main():
    dev = torch.device("cuda")
    Ec = EquationClass(); Ec.device = dev
    nets = []
    for p in NETS:
        m = Pinns(input_dimension=12, output_dimension=1, network_properties=props).to(dev)
        m.load_state_dict(torch.load(p, map_location=dev)); m.eval(); nets.append(m)
    os.makedirs(OUT, exist_ok=True)
    names = sorted({os.path.basename(f).rsplit("_dx", 1)[0] for f in glob.glob("refs3d/p3f/*_dx*.npz")})
    for name in names:
        f = os.path.join(OUT, name + ".npz")
        if os.path.exists(f):
            continue
        src = sorted(glob.glob("refs3d/p3f/%s_dx*.npz" % name))[0]
        z = np.load(src)
        pts = z["pts"].astype(np.float32)
        par = np.array(C.to_input(z["c"]), np.float32)
        X = torch.tensor(np.c_[pts, np.repeat(par[None], len(pts), 0)], device=dev)
        t0 = time.time()
        pred = np.empty((len(nets), len(pts)), np.float32); ares = np.empty_like(pred)
        for k, m in enumerate(nets):
            for s in range(0, len(pts), CH):
                xb = X[s:s + CH].clone()
                with torch.no_grad():
                    pred[k, s:s + CH] = (m(xb)[:, 0] * Ec.umax).cpu().numpy()
                r = Ec.compute_res(m, xb.clone())
                ares[k, s:s + CH] = r.detach().abs().reshape(-1).cpu().numpy()
        np.savez_compressed(f, pred=pred, ares=ares, nets=np.array(NET_NAMES), pts=pts, c=z["c"])
        print("%s  n=%d  %.0f s  mean|r| %s" % (name, len(pts), time.time() - t0,
                                               np.round(ares.mean(1), 5).tolist()), flush=True)
    print("EVAL DONE", flush=True)


if __name__ == "__main__":
    main()
