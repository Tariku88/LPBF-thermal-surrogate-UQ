"""Cache PER-MEMBER predictions and PDE residuals for paper 3's 2D parametric study.

Paper 3's uq_param.py collapses the ensemble on the fly (mean, std, mean |r|) and
never keeps the members. Phase 1 of paper 4 needs them individually: the
single-model variants use ONE member's prediction and ONE member's residual, and
C3 asks how much the choice of member matters. One forward + autograd pass per
member per condition, stored once; every Phase-1 analysis then runs from cache.

dtype discipline (so ensemble aggregates reproduce paper 3 bit-for-bit):
  preds  float32  (exactly what (m(inp)[:,0]*UMAX).cpu().numpy() returns)
  ares   float32  (exactly what residual.abs().cpu().numpy() returns)
Paper 3 forms mean/std by np.stack(float32).mean/std(0) and mean |r| by summing
float32 arrays into a float64 accumulator in sorted-checkpoint order, then /K.
ensemble_view() below repeats those operations in that order.

READ-ONLY with respect to paper 3: imports its modules and loads its checkpoints
and references, writes only to --dest.
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch

RUPINN_SRC = os.path.expanduser("~/rupinn/src/rupinn")


def _import_paper3(src=RUPINN_SRC):
    sys.path.insert(0, src)
    from model import PINN
    from physics_param import residual_2d_param, norm_param, UMAX
    from conditions_param import ALL
    return PINN, residual_2d_param, norm_param, UMAX, ALL


def _subsample(ref, stride):
    # Identical to paper 3 uq_param._subsample (2-D reference arrays).
    out = {k: ref[k] for k in ref.files}
    if stride > 1:
        for k in ("X", "Z", "T"):
            out[k] = ref[k][::stride, ::stride]
    return out


def build(out, tag, refs, stride, dest, device, groups):
    PINN, residual_2d_param, norm_param, UMAX, ALL = _import_paper3()
    paths = sorted(glob.glob(os.path.join(out, "%s_seed*.pth" % tag)))
    models = []
    for p in paths:
        m = PINN(5, 1, 8, 32, "sin", 0.0).to(device)
        m.load_state_dict(torch.load(p, map_location=device)); m.eval()
        models.append(m)
    seeds = [os.path.basename(p).split("_seed")[1].split(".")[0] for p in paths]
    refs_dir = os.path.join(out, refs)
    arrays, meta = {}, dict(tag=tag, seeds=seeds, refs=refs, stride=stride,
                            UMAX=float(UMAX), groups={})
    for group in groups:
        preds, ares, refT, cid, labels = [], [], [], [], []
        for c, (P, v) in enumerate(ALL[group]):
            ref = _subsample(np.load(os.path.join(refs_dir, "%s_P%.0f_v%.0f.npz" % (group, P, v))), stride)
            xs, zs = ref["X"].ravel(), ref["Z"].ravel()
            Pn, vn = norm_param(np.full_like(xs, float(ref["P"])), np.full_like(xs, float(ref["v"])))
            inp = torch.tensor(np.stack([np.ones_like(xs), xs, zs, Pn, vn], 1),
                               dtype=torch.float32, device=device)
            pk, rk = [], []
            for m in models:
                with torch.no_grad():
                    pk.append((m(inp)[:, 0] * UMAX).cpu().numpy())
                rk.append(residual_2d_param(m, inp).detach().abs().cpu().numpy().reshape(-1))
            preds.append(np.stack(pk, 0)); ares.append(np.stack(rk, 0))
            refT.append(ref["T"].ravel()); cid.append(np.full(xs.size, c))
            labels.append("P%.0f_v%.0f" % (P, v))
        arrays[group + "__preds"] = np.concatenate(preds, 1)
        arrays[group + "__ares"] = np.concatenate(ares, 1)
        arrays[group + "__ref"] = np.concatenate(refT)
        arrays[group + "__cid"] = np.concatenate(cid)
        meta["groups"][group] = labels
        print(tag, group, arrays[group + "__preds"].shape, flush=True)
    os.makedirs(dest, exist_ok=True)
    stem = os.path.join(dest, "members_%s_%s_s%d" % (tag, refs, stride))
    np.savez_compressed(stem + ".npz", **arrays)
    json.dump(meta, open(stem + ".json", "w"), indent=2)
    print("WROTE", stem + ".npz", flush=True)


def load(stem):
    z = np.load(stem + ".npz"); meta = json.load(open(stem + ".json"))
    return z, meta


def ensemble_view(z, group):
    """Paper-3 ensemble aggregates, same ops in the same order."""
    P, A = z[group + "__preds"], z[group + "__ares"]
    acc = np.zeros(P.shape[1])
    for k in range(A.shape[0]):
        acc += A[k]
    return dict(mean=P.mean(0), s_epi=P.std(0), abs_res=acc / A.shape[0],
                ref=z[group + "__ref"])


def member_view(z, group, k):
    """Genuinely single-model: member k's prediction AND member k's residual.

    s_epi is deliberately absent -- asking for an ensemble variant on this view
    must fail in uqcore.build_variants, not silently read zero spread.
    """
    return dict(mean=z[group + "__preds"][k].astype(np.float64),
                abs_res=z[group + "__ares"][k].astype(np.float64),
                ref=z[group + "__ref"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/rupinn/results"))
    ap.add_argument("--tags", nargs="+", default=["param_rupinn", "param_baseline"])
    ap.add_argument("--refs", default="refs_param_dx005")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--groups", nargs="+", default=["calib", "interp", "extrap", "far"])
    ap.add_argument("--dest", default=os.path.expanduser("~/fourth_paper/cache"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t0 = time.time()
    for tag in a.tags:
        build(a.out, tag, a.refs, a.stride, a.dest, a.device, a.groups)
    print("elapsed %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
