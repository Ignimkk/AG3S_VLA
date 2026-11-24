#!/usr/bin/env bash
# Supplementary B11 / C3 (2026-11-17, user: run new episodes and pick narrow-approach HOLD cases): AG3S-VLA (Tab. 1 frozen
# version, same launcher arguments as tab1_improve_cells.sh) on SafeLIBERO Level I cells with initial states that are in
# the evaluation range, not in the 1/10 split of Tab. 1 and not in the development range 5-14.
# run-id tab1sdm-hold-sl-<suite>-LI.  The launcher takes the exclusive GPU lock itself.
# usage: bash supplyment/tools/supp_hold_queue.sh   (detached: experiments/segmentation/run_detached.sh supphold '...')
set -u
cd /mnt/dev/AG3S_VLA
source scripts/setup/env.sh >/dev/null 2>&1
cd /mnt/dev/AG3S_VLA
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/mnt/dev/AG3S_VLA/.runtime/magickwand/lib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=.venv-ag3s/bin/python
V=AG3S-commonto-att-termsoff-pass-zr-ee-hdp-loose2-obst4-pts-nocarve-fh-t100-pe12345811-to0-om15p10s40-ntc-pt6-pg4-hr150-hb-qs-rs-gh156a-fwd-tro
INITS=${INITS:-30,31,32,33,34}
CELLS=${CELLS:-"goal spatial long"}
OUT=supplyment/work/hold_run
mkdir -p "$OUT"
LOG=$OUT/queue.log
log() { echo "$(date +%Y-%m-%dT%H:%M:%S) $*" | tee -a "$LOG"; }
label() { $PY -c "import sys; from benchmark.runners import suite_registry as r; print(r.split_label(sys.argv[1], None if sys.argv[2] == '-' else sys.argv[2], 'test'))" "$1" "$2"; }
LP="benchmark/runners/launch_libero_paired.py --conversion C"
log "supp hold queue: HEAD $(git rev-parse --short HEAD) V=$V cells=[$CELLS] level I inits $INITS"
for suite in $CELLS; do
  log "start hold safelibero_$suite LI task 0-3 init $INITS"
  $PY $LP --modes vla_v11ab --record-constraints full --ag3s-version "$V" --task-suite-name safelibero_$suite --safety-level I \
    --task-ids 0,1,2,3 --episode-ids "$INITS" --seed 7 --data-split "$(label safelibero_$suite I)" --safelibero-step-budget main_aegis \
    --run-id "tab1sdm-hold-sl-$suite-LI" >> "$LOG.out" 2>&1
  log "done rc=$?"
done
log "supp hold queue end"
