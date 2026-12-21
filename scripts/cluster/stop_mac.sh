#!/usr/bin/env bash
# Stop the Spark worker and master started by start_master_mac.sh
"$SPARK_HOME/sbin/stop-worker.sh"; "$SPARK_HOME/sbin/stop-master.sh"
