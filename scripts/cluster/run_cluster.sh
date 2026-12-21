#!/usr/bin/env bash
# Run D-LazyFox on the two-machine cluster (Mac = driver + master + worker, Windows = worker).
#   scripts/cluster/run_cluster.sh <MAC_LAN_IP> [dataset] [P] [total_cores]
set -euo pipefail
IP=${1:?usage: run_cluster.sh <MAC_LAN_IP> [dataset] [P] [total_cores]}
DS=${2:-orkut}; P=${3:-8}; CORES=${4:-8}
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export BD34_SHARED_STORE=1          # every worker already has the identical store locally
python -m bd34 run --dataset "$DS" --engine spark --master "spark://$IP:7077" --driver-host "$IP" \
  --P "$P" --partitioner ldg --rounds 16 --tag "cluster2_ldg_P${P}_c${CORES}" \
  --executor-memory 3g --driver-memory 3g
