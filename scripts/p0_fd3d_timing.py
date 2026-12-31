"""Phase 0: measure the real cost of a 3D reference, and check it converges.

Nominal condition (P=105 W, v=1000 mm/s, Goldak 0.05/0.11/0.05/0.16) at
dx = 0.02, 0.01, 0.005 on the GPU (float32). Records wall time, steps, cells,
peak T and melt-pool dimensions, and compares against the RELEASED FEM-validated
3D PINN evaluated on the same grid at t = 1 (vestigial k / rho_cp inputs at the
mid-range values used by paper 3's crosscheck_3d.py).
"""
import json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from riuq3d import fd3d

OUT = os.path.expanduser("~/fourth_paper/refs3d/phase0")
CKPT = os.path.expanduser("~/fourth_paper/released3d/model_state.pth")
NOM = dict(P=105.0, v=1000.0, a=0.05, b=0.11, cf=0.05, cr=0.16)


def released_field(xs, ys, zs, dev="cuda"):
    from ThermoPINNs import Pinns
    props = {"hidden_layers": 8, "neurons": 32, "residual_parameter": 5000.0, "kernel_regularizer": 2,
             "regularization_parameter": 0.0, "activation": "sin", "epochs": 1, "max_iter": 1,
             "batch_size": 1, "optimizer": "LBFGS"}
    net = Pinns(input_dimension=12, output_dimension=1, network_properties=props).to(dev)
    net.load_state_dict(torch.load(CKPT, map_location=dev)); net.eval()
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    n = X.size
    cols = [np.ones(n), X.ravel(), Y.ravel(), Z.ravel(), np.full(n, 0.0125), np.full(n, 0.0035),
            np.full(n, NOM["P"] / 1000), np.full(n, NOM["v"] / 1000),
            np.full(n, NOM["a"]), np.full(n, NOM["b"]), np.full(n, NOM["cf"]), np.full(n, NOM["cr"])]
    inp = np.stack(cols, 1).astype(np.float32)
    out = np.empty(n, np.float32)
    with torch.no_grad():
        for s in range(0, n, 2 ** 20):
            out[s:s + 2 ** 20] = (net(torch.from_numpy(inp[s:s + 2 ** 20]).to(dev))[:, 0] * fd3d.UMAX).cpu().numpy()
    return out.reshape(X.shape)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for dx in [float(x) for x in (sys.argv[1:] or ["0.02", "0.01", "0.005"])]:
        r = fd3d.solve(dx=dx, verbose=True, **NOM)
        T = r["T"]
        cells = T.size
        pd = fd3d.pool_dims(T, r["xs"], r["ys"], r["zs"])
        row = dict(dx=dx, cells=cells, steps=r["steps"], wall_s=round(r["wall_s"], 1),
                   cell_updates_per_s=round(cells * r["steps"] / r["wall_s"] / 1e9, 3),
                   peak=round(float(T.max()), 1), **{k: round(v, 4) for k, v in pd.items()})
        Tn = released_field(r["xs"], r["ys"], r["zs"])
        pn = fd3d.pool_dims(Tn, r["xs"], r["ys"], r["zs"])
        row["released_pinn"] = dict(peak=round(float(Tn.max()), 1), **{k: round(v, 4) for k, v in pn.items()},
                                    rel_l2_vs_fd=round(float(np.linalg.norm(Tn - T) / np.linalg.norm(T)), 4),
                                    rel_l2_hot_vs_fd=round(float(np.linalg.norm((Tn - T)[T > 200]) /
                                                                 np.linalg.norm(T[T > 200])), 4))
        print(json.dumps(row), flush=True)
        rows.append(row)
        np.savez_compressed(os.path.join(OUT, "nominal_dx%g.npz" % dx), T=T.astype(np.float32),
                            xs=r["xs"], ys=r["ys"], zs=r["zs"])
        # One file per dx: a later single-dx run must never overwrite earlier rows.
        json.dump(row, open(os.path.join(OUT, "phase0_timing_dx%g.json" % dx), "w"), indent=1)


if __name__ == "__main__":
    main()
