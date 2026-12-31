"""Measured melt pools (Tang et al. 2024, Hastelloy X single tracks) against the model and the surrogates.

Descriptive comparison; no pre-registered test. For the five process conditions of Tang et al. (2024, Table 2:
P, v, the optimised Goldak parameters and absorptivity eta; absorbed power P*eta is the model input) and the
measured melt-pool depth and width (their calibration data, PINNs_post/goldak_search_assum*.py):
  - FD reference of the same equations at t = 0.9 (dx = 0.01 mm; optionally 0.005 mm),
  - the four ensemble members, their mean, the BCC-corrected mean and its 95% band, and the released network,
melt-pool width (2 x max y) and depth (0.03 - min z) at T >= 1307 C (Tang's definition: mean of solidus and
liquidus), on 1 um grids in the top surface (z = 0.03) and the symmetry plane (y = 0) around the source.
The BCC offsets and the 95% multiplier are those of Study 2 (fitted on its 12 calibration conditions).
Output: results/tang_compare.json.
"""
import json, os, sys, time
import numpy as np, torch
from scipy.interpolate import RegularGridInterpolator
from ThermoPINNs import EquationClass, Pinns

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from riuq3d import fd3d, uqcore as U, p3methods as PM
from riuq3d.conditions_3d import to_input
import p3f_uq as Q

TM, T_SNAP, ZS = 1307.0, 0.9, 0.03
# Tang et al. (2024) Table 2: P (W), v (m/s), a, b, cf, cr (mm), eta; measured depth, width (um)
PROC = [dict(name="Process 1", P=200, v=0.9, b=0.182, eta=0.582, depth=123, width=110),
        dict(name="Process 2", P=175, v=0.8, b=0.178, eta=0.581, depth=122, width=107),
        dict(name="Process 3", P=175, v=0.9, b=0.154, eta=0.568, depth=107, width=101),
        dict(name="Process 4", P=200, v=1.1, b=0.141, eta=0.562, depth=99, width=105),
        dict(name="Process 5", P=125, v=0.7, b=0.138, eta=0.561, depth=98, width=102)]
A, CF, CR = 0.0275, 0.023, 0.107
NETS = ["train3d/ens_m%d/model_state.pth" % k for k in range(4)] + ["released3d/model_state.pth"]
props = {"hidden_layers": 8, "neurons": 32, "residual_parameter": 5000.0, "kernel_regularizer": 2,
         "regularization_parameter": 0.0, "activation": "sin", "epochs": 1, "max_iter": 1, "batch_size": 1, "optimizer": "LBFGS"}
H = 0.001                                       # 1 um
XC = 1.5 * T_SNAP                               # source centre
XG = np.arange(XC - 0.45, XC + 0.10 + 1e-9, H)
YG = np.arange(0.0, 0.12 + 1e-9, H)
ZG = np.arange(ZS - 0.30, ZS + 1e-9, H)


def dims(Ts, Tv):
    """Ts: (nx, ny) on the top surface; Tv: (nx, nz) on y = 0. Width and depth in um."""
    ms, mv = Ts >= TM, Tv >= TM
    w = 2.0 * YG[np.where(ms.any(0))[0]].max() * 1e3 if ms.any() else 0.0
    d = (ZS - ZG[np.where(mv.any(0))[0]].min()) * 1e3 if mv.any() else 0.0
    return round(float(w), 1), round(float(d), 1)


def planes():
    xs, ys = np.meshgrid(XG, YG, indexing="ij"); xv, zv = np.meshgrid(XG, ZG, indexing="ij")
    surf = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, ZS)]
    sym = np.c_[xv.ravel(), np.zeros(xv.size), zv.ravel()]
    return surf, sym, xs.shape, xv.shape


def bcc_fit():
    res = json.load(open(Q.OUTF))
    fine = set(json.load(open(Q.REFS + "/jobs.json"))["fine"]) | set(res.get("gate_needs_fine", []))
    cal = Q.ens_view(Q.concat([Q.load_cond(n, fine) for n, _ in Q.conditions()["calib"]]))
    shift = PM.debias_fit(cal)
    cal_d = PM.debias_apply(cal, shift)
    mult = PM.build(cal_d, cal_d, Q.UMAX, ("conf_ens",))["conf_ens"]["mult"]
    return shift, float(np.asarray(mult)[-1])


def main():
    dx_list = [float(x) for x in os.environ.get("TANG_DX", "0.01").split(",")]
    dev = torch.device("cuda")
    shift, m95 = bcc_fit()
    print("BCC shift", np.round(shift, 2).tolist(), "m95 %.3f" % m95, flush=True)
    nets = []
    for p in NETS:
        m = Pinns(input_dimension=12, output_dimension=1, network_properties=props).to(dev)
        m.load_state_dict(torch.load(p, map_location=dev)); m.eval(); nets.append(m)
    surf, sym, ss, sv = planes()
    out = dict(T_melt=TM, t=T_SNAP, bcc_shift=[float(x) for x in shift], bcc_m95=m95, processes=[])
    for pr in PROC:
        Peff, v = pr["P"] * pr["eta"], pr["v"] * 1000.0
        c = (Peff, v, A, pr["b"], CF, CR)
        rec = dict(pr, P_abs=round(Peff, 1), v_mm_s=v, a=A, cf=CF, cr=CR)
        par = np.array(to_input(c), np.float32)
        preds = []
        for pts in (surf, sym):
            X = torch.tensor(np.c_[np.full(len(pts), T_SNAP), pts, np.repeat(par[None], len(pts), 0)], dtype=torch.float32, device=dev)
            with torch.no_grad():
                preds.append(np.stack([np.concatenate([(m(X[s:s + 65536])[:, 0] * 3000.0).cpu().numpy()
                                                       for s in range(0, len(X), 65536)]) for m in nets]))
        P_s, P_v = preds                                          # (5, n)
        R = lambda a, sh: a.reshape(sh)
        for k in range(4):
            rec["member%d" % k] = dims(R(P_s[k], ss), R(P_v[k], sv))
        rec["released"] = dims(R(P_s[4], ss), R(P_v[4], sv))
        mu_s, mu_v = P_s[:4].mean(0), P_v[:4].mean(0)
        s_s, s_v = np.maximum(P_s[:4].std(0), U.WFLOOR), np.maximum(P_v[:4].std(0), U.WFLOOR)
        rec["ens_mean"] = dims(R(mu_s, ss), R(mu_v, sv))
        cs = mu_s - shift[PM.binof(mu_s, PM.PRED_EDGES)]; cv = mu_v - shift[PM.binof(mu_v, PM.PRED_EDGES)]
        rec["bcc_mean"] = dims(R(cs, ss), R(cv, sv))
        lo, hi = dims(R(cs - m95 * s_s, ss), R(cv - m95 * s_v, sv)), dims(R(cs + m95 * s_s, ss), R(cv + m95 * s_v, sv))
        rec["bcc_band_width"], rec["bcc_band_depth"] = [lo[0], hi[0]], [lo[1], hi[1]]
        for dx in dx_list:
            t0 = time.time()
            F = fd3d.solve(Peff, v, A, pr["b"], CF, CR, dx=dx, t_end=T_SNAP)
            xs, ys, zs = F["xs"], F["ys"], F["zs"]
            it = RegularGridInterpolator((xs, ys, zs), F["T"], bounds_error=False, fill_value=None)
            clip = lambda p: np.c_[np.clip(p[:, 0], xs[0], xs[-1]), np.clip(p[:, 1], ys[0], ys[-1]), np.clip(p[:, 2], zs[0], zs[-1])]
            rec["fd_dx%g" % dx] = dims(it(clip(surf)).reshape(ss), it(clip(sym)).reshape(sv))
            rec["fd_dx%g_wall_s" % dx] = round(time.time() - t0, 1)
        out["processes"].append(rec)
        print(json.dumps({k: rec[k] for k in rec if k in ("name", "width", "depth", "released", "ens_mean", "bcc_mean",
                                                         "bcc_band_width", "bcc_band_depth") or k.startswith("fd_dx")}), flush=True)
        json.dump(out, open(os.environ.get("TANG_OUT", "results/tang_compare.json"), "w"), indent=1)
    print("TANG DONE", flush=True)


if __name__ == "__main__":
    main()
