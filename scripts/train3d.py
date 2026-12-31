"""Train one 3D ensemble member: upstream physics/loss/sampling, our optimisation schedule.

Unchanged from upstream ThermoPINNs (Paper_Equation_param.py, FitClass.CustomLoss):
  PDE residual, IC/BC, loss weights (icbc 5000, reg 0), 8x32 sin network, Xavier
  init, moving_center collocation sampling, input box, UMAX.
Changed (the reason this script exists): the upstream recipe (full-batch LBFGS
from Xavier init) sat on a loss plateau of ~103.8 for 800 evaluations. Here:
  Phase A  Adam, minibatches resampled every step from the full point sets,
           lr exponentially decayed lr0 -> lr1.
  Phase B  full-batch LBFGS with upstream's optimiser settings.
Safety: non-finite loss -> roll back to last good state and skip the step.
Progress: every --eval-every steps, rel-L2 against the dx=0.01 FD reference at the
nominal condition (released net: 0.0304), logged to progress.jsonl.
All members of one ensemble must be trained with the SAME arguments except --seed.
"""
import argparse, copy, json, math, os, sys, time
import numpy as np
import torch
from ThermoPINNs import EquationClass, DefineDataset, Pinns, init_xavier
from ThermoPINNs.FitClass import CustomLoss

FD_NOM = os.path.expanduser("~/fourth_paper/refs3d/phase0/nominal_dx0.01.npz")


class CurriculumEc(EquationClass):
    """Source-sharpness curriculum: Goldak semi-axes (input cols 8-11) inflated by
    self.src_scale inside source() only. Total power is unchanged (the Goldak
    formula divides by a*b*c). src_scale = 1 is exactly the upstream equation."""
    src_scale = 1.0

    def source(self, x):
        if self.src_scale == 1.0:
            return super().source(x)
        x2 = x.clone()
        x2[:, 8:12] = x2[:, 8:12] * self.src_scale
        return super().source(x2)
NOM = (105.0, 1000.0, 0.05, 0.11, 0.05, 0.16)


def nominal_eval_set(dev):
    z = np.load(FD_NOM)
    X, Y, Z = np.meshgrid(z["xs"], z["ys"], z["zs"], indexing="ij")
    n = X.size
    P, v, a, b, cf, cr = NOM
    cols = [np.ones(n), X.ravel(), Y.ravel(), Z.ravel(), np.full(n, 0.0125), np.full(n, 0.0035),
            np.full(n, P / 1000), np.full(n, v / 1000), np.full(n, a), np.full(n, b), np.full(n, cf), np.full(n, cr)]
    return torch.tensor(np.stack(cols, 1), dtype=torch.float32, device=dev), z["T"].ravel().astype(np.float64)


@torch.no_grad()
def rel_l2(model, inp, Tref, umax):
    out = np.concatenate([(model(inp[s:s + 2 ** 20])[:, 0] * umax).cpu().numpy() for s in range(0, inp.shape[0], 2 ** 20)])
    return float(np.linalg.norm(out - Tref) / np.linalg.norm(Tref)), float(out.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-coll", type=int, default=1048576)
    ap.add_argument("--n-u", type=int, default=524288)
    ap.add_argument("--adam-steps", type=int, default=20000)
    ap.add_argument("--batch-coll", type=int, default=65536)
    ap.add_argument("--batch-u", type=int, default=32768)
    ap.add_argument("--lr0", type=float, default=1e-3)
    ap.add_argument("--lr1", type=float, default=1e-5)
    ap.add_argument("--lbfgs-iters", type=int, default=5000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--src-scale0", type=float, default=1.0,
                    help="initial Goldak semi-axis inflation (1 = no curriculum)")
    ap.add_argument("--curriculum-frac", type=float, default=0.6,
                    help="fraction of Adam steps over which the inflation decays geometrically to 1")
    ap.add_argument("--warm", default="", help="warm-start npz from gen_warm3d.py (supervised phase first)")
    ap.add_argument("--warm-steps", type=int, default=20000)
    ap.add_argument("--warm-batch", type=int, default=65536)
    ap.add_argument("--warm-lr0", type=float, default=1e-3)
    ap.add_argument("--warm-lr1", type=float, default=1e-4)
    ap.add_argument("--init", default="", help="start from this state dict (e.g. a warm_state.pth)")
    ap.add_argument("--anchor", type=float, default=0.0, help="initial weight of the data anchor in the physics Adam phase")
    ap.add_argument("--anchor-frac", type=float, default=0.7, help="fraction of Adam steps over which the anchor decays to 0")
    ap.add_argument("--anchor-data", default="", help="npz for the anchor (default: --warm)")
    ap.add_argument("--anchor-floor", type=float, default=0.0,
                    help="permanent minimum anchor weight (Adam and LBFGS); 0 = pure physics after decay")
    ap.add_argument("--anchor-lbfgs-pts", type=int, default=1048576)
    ap.add_argument("--fix-goldak", action="store_true",
                    help="scope option: vary only P and v (pin k, rho_cp and Goldak inputs at nominal)")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    dev = torch.device("cuda")

    Ec = CurriculumEc(); Ec.device = dev; Ec.type_of_points = "moving_center"
    if a.fix_goldak:
        # Scope option: only P and v vary. k, rho_cp (vestigial) and the four Goldak
        # inputs are pinned at the nominal values by collapsing their sampling range;
        # extrema_values is what the upstream point generators read.
        pin = {4: 0.0125, 5: 0.0035, 8: NOM[2], 9: NOM[3], 10: NOM[4], 11: NOM[5]}
        for col, val in pin.items():
            Ec.extrema_values[col, 0] = val; Ec.extrema_values[col, 1] = val
        Ec.square_domain.extrema_values = Ec.extrema_values
    sd = Ec.space_dimensions
    n_b = int(a.n_u / (4 * sd)); n_i = a.n_u - 2 * sd * n_b            # upstream split (PINNS.py)
    cwd = os.getcwd(); os.chdir(a.out)
    ds = DefineDataset(Ec, a.n_coll, n_b, n_i, 0, batches=a.n_coll + a.n_u, random_seed=1000 + a.seed, shuffle=False)
    ds.assemble_dataset(safe=False)
    os.chdir(cwd)
    xc, yc = [t.to(dev) for t in ds.data_coll.dataset.tensors]
    xb, yb = [t.to(dev) for t in ds.data_boundary.dataset.tensors]
    xi, yi = [t.to(dev) for t in ds.data_initial_internal.dataset.tensors]

    props = {"hidden_layers": 8, "neurons": 32, "residual_parameter": 5000.0, "kernel_regularizer": 2,
             "regularization_parameter": 0.0, "activation": "sin", "epochs": 1, "max_iter": a.lbfgs_iters,
             "batch_size": a.n_coll + a.n_u, "optimizer": "LBFGS"}
    model = Pinns(input_dimension=12, output_dimension=1, network_properties=props)
    torch.manual_seed(a.seed); init_xavier(model); model.to(dev).train()
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
    inp_ev, T_ev = nominal_eval_set(dev)
    crit = CustomLoss()
    log = open(os.path.join(a.out, "progress.jsonl"), "a")
    t0 = time.time()
    g = torch.Generator(device=dev); g.manual_seed(a.seed)

    def record(phase, step, loss, lpde):
        model.eval(); r, pk = rel_l2(model, inp_ev, T_ev, Ec.umax); model.train()
        rec = dict(phase=phase, step=step, elapsed_s=round(time.time() - t0, 1), src_scale=round(Ec.src_scale, 3), loss=loss,
                   log10_pde=lpde, rel_l2_nominal=round(r, 4), peak_nominal=round(pk, 1))
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)
        torch.save(model.state_dict(), os.path.join(a.out, "ckpt.pth"))

    # ---------------- Phase 0: supervised warm start on FD fields (optional)
    if a.warm:
        z = np.load(a.warm)
        Xw = torch.tensor(z["X"], device=dev); Uw = torch.tensor(z["u"], device=dev)
        optw = torch.optim.Adam(model.parameters(), lr=a.warm_lr0)
        schw = torch.optim.lr_scheduler.ExponentialLR(optw, (a.warm_lr1 / a.warm_lr0) ** (1.0 / max(a.warm_steps, 1)))
        for step in range(1, a.warm_steps + 1):
            ib = torch.randint(0, Xw.shape[0], (a.warm_batch,), device=dev, generator=g)
            optw.zero_grad()
            lw = torch.mean((model(Xw[ib])[:, 0] - Uw[ib]) ** 2)
            lw.backward(); optw.step(); schw.step()
            if step % a.eval_every == 0 or step == a.warm_steps:
                record("warm", step, float(lw), float("nan"))
        torch.save(model.state_dict(), os.path.join(a.out, "warm_state.pth"))
    if a.anchor > 0:
        z = np.load(a.anchor_data or a.warm)
        Xw = torch.tensor(z["X"], device=dev); Uw = torch.tensor(z["u"], device=dev)

    # ---------------- Phase A: Adam on resampled minibatches
    opt = torch.optim.Adam(model.parameters(), lr=a.lr0)
    gamma = (a.lr1 / a.lr0) ** (1.0 / max(a.adam_steps, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    good = copy.deepcopy(model.state_dict()); skipped = 0
    nu_b, nu_i = int(a.batch_u * xb.shape[0] / (xb.shape[0] + xi.shape[0])), None
    nu_i = a.batch_u - nu_b
    n_cur = int(a.curriculum_frac * a.adam_steps)
    for step in range(1, a.adam_steps + 1):
        Ec.src_scale = (a.src_scale0 ** (1.0 - step / n_cur)) if (a.src_scale0 != 1.0 and step < n_cur) else 1.0
        ic = torch.randint(0, xc.shape[0], (a.batch_coll,), device=dev, generator=g)
        ib = torch.randint(0, xb.shape[0], (nu_b,), device=dev, generator=g)
        ii = torch.randint(0, xi.shape[0], (nu_i,), device=dev, generator=g)
        opt.zero_grad()
        loss, lv, lp = crit.forward(Ec, model, xi[ii], yi[ii], xb[ib], yb[ib], xc[ic].clone(), ds)
        if a.anchor > 0:
            # Data anchor, weight decaying linearly to 0 over the Adam phase: the
            # physics loss takes over gradually instead of dragging the warm start away.
            w = max(a.anchor * max(0.0, 1.0 - step / (a.anchor_frac * a.adam_steps)), a.anchor_floor)
            if w > 0:
                iw = torch.randint(0, Xw.shape[0], (a.warm_batch,), device=dev, generator=g)
                loss = loss + w * torch.mean((model(Xw[iw])[:, 0] - Uw[iw]) ** 2)
        if not torch.isfinite(loss):
            model.load_state_dict(good); skipped += 1; sched.step(); continue
        loss.backward(); opt.step(); sched.step()
        if step % 50 == 0:
            good = copy.deepcopy(model.state_dict())
        if step % a.eval_every == 0 or step == a.adam_steps:
            record("adam", step, float(loss), float(torch.log10(lp)))
    # ---------------- Phase B: full-batch LBFGS, upstream settings
    if a.lbfgs_iters > 0:
        opt = torch.optim.LBFGS(model.parameters(), lr=0.8, max_iter=a.eval_every, max_eval=50000, history_size=100,
                                line_search_fn="strong_wolfe", tolerance_change=1.0 * np.finfo(float).eps)
        state = {"loss": None, "lp": None}
        if a.anchor > 0 and a.anchor_floor > 0:
            # Permanent data anchor in LBFGS: a FIXED subset, so the full-batch
            # objective stays deterministic (LBFGS line search needs that).
            sel = torch.randperm(Xw.shape[0], generator=torch.Generator().manual_seed(a.seed))[:a.anchor_lbfgs_pts].to(dev)
            XwL, UwL = Xw[sel], Uw[sel]

        def closure():
            opt.zero_grad()
            l, lv, lp = crit.forward(Ec, model, xi, yi, xb, yb, xc.clone(), ds)
            if a.anchor > 0 and a.anchor_floor > 0:
                l = l + a.anchor_floor * torch.mean((model(XwL)[:, 0] - UwL) ** 2)
            l.backward(); state["loss"], state["lp"] = float(l), float(torch.log10(lp))
            return l
        done = 0
        while done < a.lbfgs_iters:
            good = copy.deepcopy(model.state_dict())
            opt.step(closure)
            done += a.eval_every
            if not math.isfinite(state["loss"]):
                model.load_state_dict(good); print("LBFGS non-finite; rolled back and stopped", flush=True); break
            record("lbfgs", done, state["loss"], state["lp"])
    torch.save(model.state_dict(), os.path.join(a.out, "model_state.pth"))
    print("DONE skipped=%d" % skipped, flush=True)


if __name__ == "__main__":
    main()
