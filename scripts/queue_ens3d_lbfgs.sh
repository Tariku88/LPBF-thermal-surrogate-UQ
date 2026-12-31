#!/bin/bash
# Resume the 4 ensemble members at their LBFGS phase (the Adam phase finished; the
# DGX ran out of shared memory when all 4 entered full-batch LBFGS at once).
# Two members at a time, then FD validation. Status: logs/queue_ens3d.status
cd ~/fourth_paper
ST=logs/queue_ens3d.status
export OMP_NUM_THREADS=4 PYTHONPATH=src:upstream:pylib
PY=~/rupinn/venv/bin/python
run() {  # $1 = seed
  d=train3d/ens_m$1
  [ -f $d/model_state.pth ] && return 0
  [ -f $d/args_adam.json ] || cp $d/args.json $d/args_adam.json
  [ -f $d/ckpt_adam4000.pth ] || cp $d/ckpt.pth $d/ckpt_adam4000.pth
  $PY scripts/train3d.py --seed $1 --init $d/ckpt_adam4000.pth --anchor 1e5 --anchor-floor 1e5 \
      --anchor-data warm3d/m$1_dx01.npz --adam-steps 0 --lbfgs-iters 4000 --eval-every 250 --out $d \
      >> logs/ens_m$1.log 2>&1
}
for pair in "0 1" "2 3"; do
  echo "$(date '+%F %T') LBFGS running: members $pair" > $ST
  for s in $pair; do run $s & done
  wait
done
missing=""
for s in 0 1 2 3; do [ -f train3d/ens_m$s/model_state.pth ] || missing="$missing m$s"; done
if [ -n "$missing" ]; then
  echo "$(date '+%F %T') FAILED: no model_state.pth for$missing (see logs/ens_m*.log); validation not run" > $ST; exit 1
fi
echo "$(date '+%F %T') training done; validating" > $ST
$PY scripts/validate_ens3d.py train3d/ens_m0 train3d/ens_m1 train3d/ens_m2 train3d/ens_m3 > logs/validate_ens3d.log 2>&1
echo "$(date '+%F %T') ALL DONE rc=$? -> results/ens3d_validation.md" > $ST
