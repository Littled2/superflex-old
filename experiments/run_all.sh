#!/bin/bash
# Run the whole grid unattended: E0+E1+E2 -> pick E2 winner -> E3 -> pick E3 winners -> E4+E5 -> summary.
#
#   bash experiments/run_all.sh <anime> <out_root> [gpus] [per_gpu]
#   e.g. bash experiments/run_all.sh ~/data/DT4D/animals/bearVGG_Jump1/bearVGG_Jump1.anime ~/results/exp 0,1,2,3,4,5,6,7 2
#
# Safe to re-run: finished runs are skipped. Run it inside tmux.
set -uo pipefail
ANIME=$1; OUT=$2; GPUS=${3:-0}; PER=${4:-1}
cd "$(dirname "$0")/.."
grid() { python experiments/run_grid.py --anime "$ANIME" --out-root "$OUT" --gpus "$GPUS" --per-gpu "$PER" --groups "$@" \
           || echo "!! some runs in $* failed (continuing)"; }
stage() { echo; echo "=================== $(date '+%F %T')  $*"; }

stage "E0 E1 E2";  grid E0 E1 E2
stage "pick E2";   python experiments/pick_best.py e2 --root "$OUT" --write || { echo "pick e2 failed, stopping"; exit 1; }
stage "E3";        grid E3
stage "pick E3";   python experiments/pick_best.py e3 --root "$OUT" --write || { echo "pick e3 failed, stopping"; exit 1; }
stage "E4 E5";     grid E4 E5
stage "summary";   cp experiments/grid.yaml "$OUT/grid_used.yaml"; python experiments/summarise.py --root "$OUT"
stage "ALL DONE"
