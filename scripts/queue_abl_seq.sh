#!/bin/bash
# Anchor-weight ablation queue, Amendment 1: one L-BFGS job at a time (PREREG_ablation_anchor.md + _amend1.md).
cd ~/fourth_paper
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src:upstream:pylib
PY=~/rupinn/venv/bin/python
sha256sum -c results/PREREG_ablation_anchor.sha256 && sha256sum -c results/PREREG_ablation_anchor_amend1.sha256 || { echo "PREREG HASH MISMATCH"; exit 1; }
train() {
  k=$1
  $PY scripts/train3d.py --seed $k --init train3d/ens_m$k/ckpt_adam4000.pth --adam-steps 0 --lbfgs-iters 4000 \
     --eval-every 250 --anchor 100000 --anchor-data warm3d/m${k}_dx01.npz --anchor-floor 10000 \
     --out train3d/abl_f1e4_m$k > logs/abl_f1e4_m$k.log 2>&1
  echo "member $k rc=$? $(date)"
}
echo "start $(date)"
for k in 0 1 2 3; do train $k; done
for k in 0 1 2 3; do [ -f train3d/abl_f1e4_m$k/model_state.pth ] || { echo "missing member $k"; exit 1; }; done
$PY scripts/abl_eval.py && \
P3F_CACHE=cache/abl P3F_OUT=results/abl_uq.json $PY scripts/p3f_uq.py > logs/abl_uq.log 2>&1 && \
$PY scripts/abl_offset_eval.py train3d/abl_f1e4_m0/model_state.pth train3d/abl_f1e4_m1/model_state.pth \
    train3d/abl_f1e4_m2/model_state.pth train3d/abl_f1e4_m3/model_state.pth
echo "ABL QUEUE DONE rc=$? $(date)"
