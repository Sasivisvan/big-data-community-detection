#!/usr/bin/env bash
# Run the unfinished large experiments on one machine (Linux, WSL2 or macOS) and log everything.
# Full instructions: docs/BIG_RUNS.md
#
#   experiments/run_big.sh [phase ...]      default: check lj orkut scale baseline
#
#   check     tests + one small Spark run compared with the known answer
#   lj        LiveJournal: local engine, then Spark with 4 cores
#   orkut     Orkut: local engine, then Spark with 4 cores
#   scale     LiveJournal on Spark with 1, 2 and 8 cores, and with hash partitioning
#   baseline  official LazyFox C++ on LiveJournal
#   extra     optional: LiveJournal with P=4 and P=16, Orkut with 2 and 8 cores and with hash
#   report    only rewrite REPORT.md
#
# Everything is written to results/machines/<name>/ (set BD34_MACHINE=<name>, default: hostname).
# Finished steps are skipped, so after a crash or reboot run the same command again.
# Options: BD34_DRIVER_MEM=6g (default 3g), BD34_CHECK_DS=eu (default dblp)
set -uo pipefail
cd "$(dirname "$0")/.."

die() { echo "ERROR: $*" >&2; exit 1; }

PHASES=${*:-"check lj orkut scale baseline"}
for p in $PHASES; do
  case $p in check|lj|orkut|scale|baseline|extra|report) ;; *) die "unknown phase '$p' (see the top of this script)";; esac
done
want() { [[ " $PHASES " == *" $1 "* ]]; }

# ---- preconditions -------------------------------------------------------------------
[[ $PWD != /mnt/* ]] || die "the repo is on the Windows disk ($PWD). Clone it inside WSL (cd ~), it is far faster."
[[ -x .venv/bin/python ]] || die "no .venv: run scripts/setup_env.sh first"
source .venv/bin/activate
export PYTHONUNBUFFERED=1            # progress lines reach the log immediately
NAME=$(printf '%s' "${BD34_MACHINE:-$(hostname)}" | tr -c 'A-Za-z0-9_-' '-')
OUT=results/machines/$NAME
LOGS=$OUT/logs
mkdir -p "$LOGS"
export BD34_RESULTS="$PWD/$OUT"      # never overwrite the committed results of another machine
CORES=$(getconf _NPROCESSORS_ONLN)
MEM=${BD34_DRIVER_MEM:-3g}

report() { python experiments/big_report.py "$OUT"; }
if [[ $PHASES == report ]]; then report; exit; fi

command -v java >/dev/null || die "java not found (Java 17 is needed)"
python -c 'import pyspark' 2>/dev/null || die "pyspark not importable: set SPARK_HOME and rerun scripts/setup_env.sh"
(( CORES >= 4 )) || die "the main runs use 4 cores, this machine has $CORES"

if ! mkdir "$OUT/.lock" 2>/dev/null; then
  old=$(cat "$OUT/.lock/pid" 2>/dev/null || echo 0)
  if [[ $old != 0 ]] && kill -0 "$old" 2>/dev/null; then
    die "run_big.sh is already running (pid $old); two runs at once would spoil the timings"
  fi
fi
echo $$ > "$OUT/.lock/pid"

CHILD=""; MON=""
cleanup() { [[ -n $MON ]] && kill "$MON" 2>/dev/null; rm -rf "$OUT/.lock"; }
stop() { say "stopped by user"; [[ -n $CHILD ]] && kill "$CHILD" 2>/dev/null; report; exit 130; }
trap cleanup EXIT
trap stop INT TERM
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/timeline.log"; }

command -v caffeinate >/dev/null && caffeinate -i -w $$ &   # macOS: no idle sleep while this runs

free_mb() { df -Pm . | tail -1 | awk '{print $4}'; }
(( $(free_mb) >= 15000 )) || say "WARNING: only $(free_mb) MB disk free, 15 GB is recommended"

{ # what exactly was this measured on?
  date; uname -a
  echo "commit: $(git rev-parse HEAD)"
  git status --short -- src experiments | sed 's/^/modified: /'
  echo "cores: $CORES  driver memory: $MEM"
  java -version 2>&1
  python -c 'import sys,pyspark,numba,numpy; print("python",sys.version.split()[0],"pyspark",pyspark.__version__,"numba",numba.__version__,"numpy",numpy.__version__)'
  if command -v lscpu >/dev/null; then lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|L3'; free -m; fi
  if [[ $(uname) == Darwin ]]; then sysctl -n machdep.cpu.brand_string hw.memsize; fi
  df -h .
} > "$LOGS/machine.txt" 2>&1

( # memory and disk once a minute, to explain a crash afterwards
  while sleep 60; do
    m=$(free -m 2>/dev/null | awk '/^Mem/{printf "ram_used=%sMB ram_available=%sMB ",$3,$7} /^Swap/{printf "swap_used=%sMB ",$3}')
    echo "$(date '+%F %T') ${m}disk_free=$(free_mb)MB spark_tmp=$(du -sm data/spark-tmp 2>/dev/null | cut -f1)MB"
  done >> "$LOGS/monitor.log" ) &
MON=$!

# ---- step <name> <command...> : 2 attempts, one log per attempt, skipped once it succeeded -----
step() {
  local name=$1 attempt log t0 secs rc; shift
  if [[ -f $LOGS/$name.ok ]]; then say "skip  $name (already done)"; return 0; fi
  for attempt in 1 2; do
    log=$LOGS/$name.$(date +%m%d-%H%M%S).log
    say "start $name (attempt $attempt): $*"
    t0=$(date +%s)
    "$@" > "$log" 2>&1 & CHILD=$!
    wait $CHILD; rc=$?; CHILD=""
    secs=$(( $(date +%s) - t0 ))
    if (( rc == 0 )); then
      printf '%s\tok\t%s\t%s\n' "$name" "$secs" "$log" >> "$LOGS/steps.tsv"
      touch "$LOGS/$name.ok"; say "ok    $name (${secs}s)"; return 0
    fi
    printf '%s\tFAILED(rc=%s)\t%s\t%s\n' "$name" "$rc" "$secs" "$log" >> "$LOGS/steps.tsv"
    say "FAIL  $name (attempt $attempt, exit code $rc, ${secs}s): $log"
    # leftovers of the crashed Spark run (this script holds the lock, nothing else uses them)
    rm -rf data/spark-tmp/bd34-state-* data/spark-tmp/blockmgr-* data/spark-tmp/spark-*
    sleep 10
  done
  return 1
}
B="python -m bd34"
RUN="$B run --engine spark --driver-memory $MEM --executor-memory $MEM --rounds 16"

prepare() { # prepare <dataset> <partitioner> <P>
  if [[ ! -f data/processed/$1/meta.json ]]; then
    step dl_$1 $B download --dataset $1 && step pre_$1 $B preprocess --dataset $1 --engine spark || return 1
  fi
  if [[ ! -f data/raw/$( [[ $1 == eu ]] && echo email-Eu-core-department-labels.txt.gz || echo com-$1.top5000.cmty.txt.gz ) ]]; then
    rm -f "$LOGS/dl_$1.ok"; step dl_$1 $B download --dataset $1 || return 1     # ground truth
  fi
  if [[ ! -f data/stores/$1_$2_P$3/store.json ]]; then
    rm -f "$LOGS/part_$1_$2$3.ok"; step part_$1_$2$3 $B partition --dataset $1 --P $3 --partitioner $2 || return 1
  fi
}
spark_run() { # spark_run <dataset> <cores> [partitioner] [P]
  local ds=$1 c=$2 part=${3:-ldg} P=${4:-8} name
  name=sp_${ds}_c$c; [[ $part == hash ]] && name+=_hash; [[ $P != 8 ]] && name+=_P$P
  if (( c > CORES )); then say "skip  $name (this machine has only $CORES cores)"; return 0; fi
  prepare $ds $part $P && step $name $RUN --dataset $ds --master "local[$c]" --P $P --partitioner $part
}
local_run() { prepare $1 ldg 8 && step loc_$1 $B run --engine local --dataset $1 --P 8 --rounds 16 --tag local_ldg_P8_R16_estimate; }

say "==== phases: $PHASES | machine: $NAME | commit $(git rev-parse --short HEAD)"
if want check; then
  step tests python -m pytest -q || die "tests fail: fix this first (log in $LOGS)"
  ds=${BD34_CHECK_DS:-dblp}
  spark_run $ds 4 || die "the small Spark run fails: fix this first (log in $LOGS)"
  python experiments/big_report.py "$OUT" --require $ds || die "wrong answer on $ds, see $OUT/REPORT.md"
fi
if want lj; then local_run lj; spark_run lj 4; report; fi
if want orkut; then local_run orkut; spark_run orkut 4; report; fi
if want scale; then
  spark_run lj 8; spark_run lj 2; spark_run lj 4 hash; spark_run lj 1; report
fi
if want baseline; then
  [[ -x bin/LazyFox ]] || step build_lazyfox scripts/build_lazyfox.sh
  prepare lj ldg 8 && step lf_lj $B lazyfox --dataset lj --threads 8 --rounds 16
  report
fi
if want extra; then
  spark_run lj 4 ldg 4; spark_run lj 4 ldg 16
  spark_run orkut 8; spark_run orkut 2; spark_run orkut 4 hash
fi
report
say "==== finished. Now push $OUT (docs/BIG_RUNS.md, step 4)"
