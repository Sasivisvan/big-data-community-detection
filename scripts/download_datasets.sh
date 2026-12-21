#!/usr/bin/env bash
# Download the SNAP datasets used by BD-34 into data/raw.
# Usage: scripts/download_datasets.sh [small|lj|orkut|all]   (default: all)
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
mkdir -p "$RAW"
BASE=https://snap.stanford.edu/data
COM=$BASE/bigdata/communities

fetch() {  # url
  local f="$RAW/$(basename "$1")"
  if [[ -s "$f" ]] && gzip -t "$f" 2>/dev/null; then echo "[skip] $f"; return; fi
  echo "[get ] $1"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$f" "$1"
  gzip -t "$f"
  echo "[ok  ] $f ($(du -h "$f" | cut -f1))"
}

what=${1:-all}
if [[ $what == small || $what == all ]]; then
  fetch $BASE/email-Eu-core.txt.gz
  fetch $BASE/email-Eu-core-department-labels.txt.gz
  fetch $COM/com-amazon.ungraph.txt.gz
  fetch $COM/com-amazon.top5000.cmty.txt.gz
  fetch $COM/com-dblp.ungraph.txt.gz
  fetch $COM/com-dblp.top5000.cmty.txt.gz
fi
if [[ $what == lj || $what == all ]]; then
  fetch $COM/com-lj.ungraph.txt.gz
  fetch $COM/com-lj.top5000.cmty.txt.gz
fi
if [[ $what == orkut || $what == all ]]; then
  fetch $COM/com-orkut.top5000.cmty.txt.gz
  fetch $COM/com-orkut.ungraph.txt.gz
  fetch $COM/com-orkut.all.cmty.txt.gz
fi
echo "done: $what"
