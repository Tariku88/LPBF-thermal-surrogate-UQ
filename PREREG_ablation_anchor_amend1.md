# Amendment 1 to PREREG_ablation_anchor.md (written before any ablated member finished)

The first launch (2026-12-27 15:44) ran two L-BFGS jobs at a time. The DGX became unreachable a few hours later,
with the shared GPU also carrying another user's training. No ablated member had finished and no analysis output
existed.

Changes, and only these:
1. The members are trained one at a time (`scripts/queue_abl_seq.sh`), in the order 0, 1, 2, 3, to keep the
   memory load to one full-batch L-BFGS job.
2. Every member restarts from its original Adam-stage state `train3d/ens_mk/ckpt_adam4000.pth`; partial outputs of
   the first launch are moved to `train3d/_abl_first_launch/` and not used.

Unchanged: the manipulation (`--anchor-floor 1e4`, 4000 L-BFGS iterations, seeds, anchor data), the evaluation
(`scripts/abl_eval.py`), the frozen analysis (`scripts/p3f_uq.py` with `P3F_CACHE=cache/abl`), the offset script,
the reported quantities and the predictions of the original file, whose hashes stay valid.
