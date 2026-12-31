"""Train ONE 3D ensemble member with the UNMODIFIED upstream ThermoPINNs protocol.

Run from a member directory containing config.yaml (upstream format). The only
addition is observability: CustomLoss.forward is wrapped to count loss
evaluations, log elapsed wall-clock with the PDE loss, and checkpoint the model
every CKPT_EVERY evaluations (upstream saves only at the very end, so a crash in
a multi-hour LBFGS run would otherwise lose everything). The wrapper calls the
original forward and returns its result unchanged -- no effect on optimisation.
"""
import os, sys, time, json
import torch
import ThermoPINNs
from ThermoPINNs import FitClass

CKPT_EVERY = int(os.environ.get("CKPT_EVERY", "250"))
_orig = FitClass.CustomLoss.forward
_state = {"n": 0, "t0": time.time()}


def _wrapped(self, Ec, network, *a, **k):
    out = _orig(self, Ec, network, *a, **k)
    _state["n"] += 1
    n = _state["n"]
    if n % 25 == 0:
        rec = dict(evals=n, elapsed_s=round(time.time() - _state["t0"], 1),
                   loss=float(out[0].detach()), log10_pde=float(torch.log10(out[2].detach())))
        with open("progress.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    if n % CKPT_EVERY == 0:
        torch.save(network.state_dict(), "ckpt_model_state.tmp")
        os.replace("ckpt_model_state.tmp", "ckpt_model_state.pth")
    return out


FitClass.CustomLoss.forward = _wrapped

if __name__ == "__main__":
    ThermoPINNs.pinns_run()
