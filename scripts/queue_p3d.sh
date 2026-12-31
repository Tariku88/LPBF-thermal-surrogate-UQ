#!/bin/bash
# Phase 2 (3D): wait for the FD reference workers, then evaluate the nets, then run the frozen analysis.
cd ~/fourth_paper
ST=logs/queue_p3d.status
export OMP_NUM_THREADS=4 PYTHONPATH=src:upstream:pylib:scripts
PY=~/rupinn/venv/bin/python
while pgrep -f "scripts/p3d_refs.py" > /dev/null; do
  echo "$(date '+%F %T') FD refs running: $(ls refs3d/p3d/*_dx01.npz 2>/dev/null | wc -l)/48 at dx=0.01, $(ls refs3d/p3d/*_dx005.npz 2>/dev/null | wc -l)/8 at dx=0.005" > $ST
  sleep 300
done
n01=$(ls refs3d/p3d/*_dx01.npz | wc -l); n005=$(ls refs3d/p3d/*_dx005.npz | wc -l)
if [ "$n01" -ne 48 ] || [ "$n005" -ne 8 ]; then
  echo "$(date '+%F %T') FAILED: refs incomplete ($n01/48, $n005/8); see logs/p3d_refs_*.log" > $ST; exit 1
fi
echo "$(date '+%F %T') refs done; evaluating nets" > $ST
$PY scripts/p3d_eval.py > logs/p3d_eval.log 2>&1 || { echo "$(date '+%F %T') FAILED in p3d_eval" > $ST; exit 1; }
echo "$(date '+%F %T') eval done; running frozen analysis (B=2000)" > $ST
$PY scripts/p3d_uq.py > logs/p3d_uq.log 2>&1
echo "$(date '+%F %T') ALL DONE rc=$? -> results/p3d_uq.json" > $ST
