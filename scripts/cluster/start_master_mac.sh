#!/usr/bin/env bash
# Start the Spark master + a local worker on the Mac (the driver machine).
#   scripts/cluster/start_master_mac.sh <MAC_LAN_IP> [cores] [memory]
# Master UI: http://<MAC_LAN_IP>:8080   Workers join spark://<MAC_LAN_IP>:7077
set -euo pipefail
IP=${1:?usage: start_master_mac.sh <MAC_LAN_IP> [cores] [memory]}
CORES=${2:-4}; MEM=${3:-4g}
cd "$(dirname "$0")/../.."
source .venv/bin/activate                       # executors run `python` from this venv
export BD34_STORE_ROOT="$PWD/data/stores" SPARK_LOCAL_IP=$IP PYSPARK_PYTHON=python
"$SPARK_HOME/sbin/start-master.sh" --host "$IP" --port 7077 --webui-port 8080
"$SPARK_HOME/sbin/start-worker.sh" "spark://$IP:7077" --host "$IP" --cores "$CORES" --memory "$MEM"
echo "master: spark://$IP:7077   UI: http://$IP:8080"
