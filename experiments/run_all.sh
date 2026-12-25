#!/usr/bin/env bash
# Reproduce every experiment of the BD-34 paper (sequential: timings must not overlap).
#   experiments/run_all.sh [phase ...]     phases: data small lj orkut scale extra lfbig (default: all)
# Logs: results/logs/run_all.log ; each command's output in results/logs/<step>.log
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p results/logs
LOG=results/logs/run_all.log
export PYTHONUNBUFFERED=1          # progress lines reach results/logs/<step>.log immediately
# macOS: hold off idle sleep for as long as this script lives (sleep killed earlier overnight runs)
command -v caffeinate >/dev/null && caffeinate -i -w $$ &
PHASES=${*:-"data small lj orkut scale extra lfbig"}

step() {  # step <name> <command...>   (skips if results/logs/<name>.ok exists)
  local name=$1; shift
  [[ -f results/logs/$name.ok ]] && { echo "[skip] $name" >> $LOG; return; }
  local attempt
  for attempt in 1 2; do
    # wait (max 30 min) until >= 2.5 GB disk is free: macOS swap files share the disk
    local w=0
    while (( $(df -m . | tail -1 | awk '{print $4}') < 2500 && w < 60 )); do sleep 30; w=$((w+1)); done
    echo "[$(date +%H:%M:%S)] start $name (attempt $attempt): $*" >> $LOG
    local t0=$(date +%s)
    if "$@" > results/logs/$name.log 2>&1; then
      touch results/logs/$name.ok; echo "[$(date +%H:%M:%S)] ok    $name ($(( $(date +%s)-t0 ))s)" >> $LOG
      return
    fi
    echo "[$(date +%H:%M:%S)] FAIL  $name (attempt $attempt, see results/logs/$name.log)" >> $LOG
    sleep 60
  done
}
B="python -m bd34"
RUN="$B run --engine spark --driver-memory 3g --executor-memory 3g"

if [[ $PHASES == *data* ]]; then
  for d in eu amazon dblp lj orkut; do
    step dl_$d $B download --dataset $d
    [[ -f data/processed/$d/meta.json ]] || step pre_$d $B preprocess --dataset $d --engine spark
    step stats_$d $B stats --dataset $d
  done
fi

if [[ $PHASES == *small* ]]; then
  for d in eu amazon dblp; do
    step part_${d}_ldg8  $B partition --dataset $d --P 8 --partitioner ldg
    step part_${d}_hash8 $B partition --dataset $d --P 8 --partitioner hash
    step part_${d}_ldg8h $B partition --dataset $d --P 8 --partitioner ldg --halo
    step tri_${d}        python experiments/triangle_accuracy.py --dataset $d --P 8 --partitioner ldg
    step trih_${d}       python experiments/triangle_accuracy.py --dataset $d --P 8 --partitioner hash
  done
  step lf_eu     $B lazyfox --dataset eu --threads 1 --queue-size 1
  step lf_amazon $B lazyfox --dataset amazon --threads 8 --rounds 16
  step lf_dblp   $B lazyfox --dataset dblp --threads 8 --rounds 16
  for d in eu amazon dblp; do
    R=16; [[ $d == eu ]] && R=986
    step loc_${d}      $B run --engine local --dataset $d --P 8 --rounds $R --tag local_ldg_P8_R${R}_estimate
    step locx_${d}     $B run --engine local --dataset $d --P 8 --rounds $R --triangles exact --tag local_ldg_P8_R${R}_exact
    step loco_${d}     $B run --engine local --dataset $d --P 8 --rounds $R --triangles oracle --tag local_ldg_P8_R${R}_oracle
    step sp_${d}       $RUN --dataset $d --master "local[4]" --P 8 --rounds 16
  done
  for d in amazon dblp; do for R in 1 4 64 256; do
    step rs_${d}_$R $B run --engine local --dataset $d --P 8 --rounds $R --tag local_ldg_P8_R${R}_estimate
  done; done
fi

# ---- large graphs, in priority order (main results first, variants later)
if [[ $PHASES == *lj* ]]; then
  step part_lj_ldg8  $B partition --dataset lj --P 8 --partitioner ldg
  step part_lj_hash8 $B partition --dataset lj --P 8 --partitioner hash
  step tri_lj  python experiments/triangle_accuracy.py --dataset lj --P 8 --partitioner ldg
  step trih_lj python experiments/triangle_accuracy.py --dataset lj --P 8 --partitioner hash
  step loc_lj     $B run --engine local --dataset lj --P 8 --rounds 16 --tag local_ldg_P8_R16_estimate
  step loco_lj    $B run --engine local --dataset lj --P 8 --rounds 16 --triangles oracle --tag local_ldg_P8_R16_oracle
  step sp_lj_c4   $RUN --dataset lj --master "local[4]" --P 8 --rounds 16
fi
if [[ $PHASES == *orkut* ]]; then
  step part_orkut_ldg8  $B partition --dataset orkut --P 8 --partitioner ldg
  step tri_orkut  python experiments/triangle_accuracy.py --dataset orkut --P 8 --partitioner ldg
  step sp_orkut_c4 $RUN --dataset orkut --master "local[4]" --P 8 --rounds 16
fi
if [[ $PHASES == *small* ]]; then   # re-run anything that failed earlier (cheap)
  step lf_dblp $B lazyfox --dataset dblp --threads 8 --rounds 16
fi
if [[ $PHASES == *scale* ]]; then
  for c in 1 2 8; do step sp_lj_c$c $RUN --dataset lj --master "local[$c]" --P 8 --rounds 16; done
  step sp_lj_hash $RUN --dataset lj --master "local[4]" --P 8 --partitioner hash --rounds 16
  step sp_orkut_c8 $RUN --dataset orkut --master "local[8]" --P 8 --rounds 16
  step sp_orkut_c2 $RUN --dataset orkut --master "local[2]" --P 8 --rounds 16
  step part_orkut_hash8 $B partition --dataset orkut --P 8 --partitioner hash
  step trih_orkut python experiments/triangle_accuracy.py --dataset orkut --P 8 --partitioner hash
  step sp_orkut_hash $RUN --dataset orkut --master "local[4]" --P 8 --partitioner hash --rounds 16
fi
if [[ $PHASES == *extra* ]]; then
  step part_lj_ldg4  $B partition --dataset lj --P 4 --partitioner ldg
  step part_lj_ldg16 $B partition --dataset lj --P 16 --partitioner ldg
  step sp_lj_P4   $RUN --dataset lj --master "local[4]" --P 4 --rounds 16
  step sp_lj_P16  $RUN --dataset lj --master "local[4]" --P 16 --rounds 16
  for R in 4 64; do step rs_lj_$R $B run --engine local --dataset lj --P 8 --rounds $R --tag local_ldg_P8_R${R}_estimate; done
fi
if [[ $PHASES == *lfbig* ]]; then   # official LazyFox on the large graphs (hours)
  step lf_lj    $B lazyfox --dataset lj --threads 8 --rounds 16
  step lf_orkut $B lazyfox --dataset orkut --threads 8 --rounds 16
fi
echo "[$(date +%H:%M:%S)] all done" >> $LOG
