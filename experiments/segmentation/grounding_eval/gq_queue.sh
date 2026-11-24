#!/usr/bin/env bash
# Sec. 4.4 grounding (2026-11-16 23:5x): row B request replay (--identity-memory off) and row C Grounded-SAM-2 masks on
# the same recorded Tab. 1 AG3S calls, both inside ONE hold of the shared GPU lock (both are this session's; nothing
# timing-dependent is reported: A replay keys matched the record bit for bit even where TrajOpt output differed).
set -u
cd /mnt/dev/AG3S_VLA
source scripts/setup/env.sh >/dev/null 2>&1
B=/mnt/dev/AG3S_VLA-storage/results/benchmark
SRC=$(ls -d $B/2026111[45]T*_934788904264_tab1sdm-ag3s-sl-*)
OUT=outputs/2026-11-16_grounding_offline
(
  flock -w 7200 9 || { echo "lock timeout"; exit 1; }
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo "GPU busy"; exit 1; }
  echo "$(date +%F' '%T) lock held; start B replay + C masks"
  ( OPENPI_DATA_HOME=$PWD/.cache/openpi XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_enable_command_buffer= \
      .venv-openpi-live/bin/python benchmark/runners/x_request_replay.py --source-run $SRC --arm B --keep-cloud none \
      > $OUT/logs_B_replay.log 2>&1; echo "$(date +%F' '%T) B rc=$?" ) &
  PB=$!
  sleep 60
  ( source Baseline/paper_baselines/setup/paper_baselines_env.sh >/dev/null 2>&1
    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-baselines/bin/python experiments/segmentation/grounding_eval/extract_gsam2.py \
      --runs $SRC --out $OUT/pred/C_gsam2 > $OUT/logs_C_gsam2.log 2>&1; echo "$(date +%F' '%T) C rc=$?" ) &
  PC=$!
  wait $PB $PC
  echo "$(date +%F' '%T) both done"
) 9>/tmp/ag3s-vla-gpu-validation.lock
