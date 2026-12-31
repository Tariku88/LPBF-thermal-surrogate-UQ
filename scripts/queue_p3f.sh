#!/bin/bash
# Phase 3 (3D): wait for the FD reference workers; then WAIT FOR THE FROZEN PLAN (results/PREREG_phase3_3d.sha256,
# whose hashes must match the files); only then evaluate the nets on the new conditions and run the frozen analysis.
cd ~/fourth_paper
ST=logs/queue_p3f.status
export OMP_NUM_THREADS=8 PYTHONPATH=src:upstream:pylib:scripts
PY=~/rupinn/venv/bin/python
NC=$(python3 -c "import json;d=json.load(open('configs/conditions_p3.json'))['selected'];print(sum(len(v) for v in d.values()))")
NF=$(python3 -c "import json;d=json.load(open('configs/conditions_p3.json'))['selected'];print(sum(r['fine_ref'] for v in d.values() for r in v)+3)")
NCO=$((NC - NF + 3))
while pgrep -f "scripts/p3f_refs.py" > /dev/null; do
  echo "$(date '+%F %T') FD refs running: $(ls refs3d/p3f/*_dx01.npz 2>/dev/null | wc -l)/$NCO at dx=0.01, $(ls refs3d/p3f/*_dx005.npz 2>/dev/null | wc -l)/$NF at dx=0.005" > $ST
  sleep 300
done
n01=$(ls refs3d/p3f/*_dx01.npz | wc -l); n005=$(ls refs3d/p3f/*_dx005.npz | wc -l)
if [ "$n01" -ne "$NCO" ] || [ "$n005" -ne "$NF" ]; then
  echo "$(date '+%F %T') FAILED: refs incomplete ($n01/$NCO, $n005/$NF); see logs/p3f_refs_*.log" > $ST; exit 1
fi
while [ ! -f results/PREREG_phase3_3d.sha256 ]; do
  echo "$(date '+%F %T') refs done ($n01/$NCO, $n005/$NF); WAITING for the frozen plan before any evaluation" > $ST
  sleep 120
done
if ! sha256sum -c results/PREREG_phase3_3d.sha256 > logs/p3f_hashcheck.log 2>&1; then
  echo "$(date '+%F %T') FAILED: frozen files changed since the freeze; see logs/p3f_hashcheck.log" > $ST; exit 1
fi
echo "$(date '+%F %T') plan frozen and verified; evaluating nets" > $ST
$PY scripts/p3f_eval.py > logs/p3f_eval.log 2>&1 || { echo "$(date '+%F %T') FAILED in p3f_eval" > $ST; exit 1; }
echo "$(date '+%F %T') eval done; running frozen analysis" > $ST
$PY scripts/p3f_uq.py > logs/p3f_uq.log 2>&1
echo "$(date '+%F %T') ALL DONE rc=$? -> results/p3f_uq.json" > $ST
