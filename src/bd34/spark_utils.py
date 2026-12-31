"""SparkSession construction for laptop (local[*]) and two-machine standalone clusters."""
from __future__ import annotations

import os
from pathlib import Path

GRAPHFRAMES_PKG = "io.graphframes:graphframes-spark4_2.13:0.12.3"


def get_spark(master: str = "local[*]", app: str = "bd34", driver_memory: str = "3g",
              executor_memory: str = "3g", task_threads: int = 1, local_dir: str | None = None,
              graphframes: bool = False, driver_host: str | None = None, extra: dict | None = None):
    """Create a SparkSession.

    * ``task_threads`` -> NUMBA_NUM_THREADS inside every Python worker, so that
      Spark task slots, not numba threads, provide the parallelism.
    * In cluster mode executors run ``python`` from the PATH of the worker process:
      start each worker from an activated virtualenv (see README, works on Windows too).
    """
    import sys

    from pyspark.sql import SparkSession

    if master.startswith("local"):
        # workers must use the same interpreter (and venv) as the driver
        os.environ["PYSPARK_PYTHON"] = sys.executable
        os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    import re
    m = re.fullmatch(r"local\[(\*|\d+)\]", master)
    if m:
        # local mode does not retry failed tasks by default; transient socket errors
        # (ENOBUFS under memory pressure on macOS) should not kill an hour-long run
        master = f"local[{m.group(1)},4]"
    b = SparkSession.builder
    if m:  # bind to loopback: a Wi-Fi change or sleep (new IP) must not orphan the executors
        b = b.config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
    b = (b.master(master).appName(app)
         .config("spark.driver.memory", driver_memory)
         .config("spark.executor.memory", executor_memory)
         .config("spark.ui.showConsoleProgress", "false")
         .config("spark.python.worker.reuse", "true")
         .config("spark.python.worker.faulthandler.enabled", "true")  # traceback if a worker crashes
         .config("spark.sql.shuffle.partitions", "64")
         .config("spark.rdd.compress", "true")
         .config("spark.cleaner.periodicGC.interval", "2min")
         .config("spark.cleaner.referenceTracking.cleanCheckpoints", "true")
         .config("spark.network.timeout", "600s")
         .config("spark.executor.heartbeatInterval", "60s")
         .config("spark.driver.maxResultSize", "2g")
         .config("spark.executorEnv.NUMBA_NUM_THREADS", str(task_threads)))
    if local_dir:
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        b = b.config("spark.local.dir", str(local_dir))
    if not master.startswith("local"):
        # executors resolve `python` on their own machine (Mac or Windows venv)
        # PySpark sends the driver's PYSPARK_PYTHON to executors; "python" resolves to the
        # venv interpreter on each worker (Mac: .venv/bin, Windows: .venv\\Scripts)
        os.environ["PYSPARK_PYTHON"] = os.environ.get("BD34_EXECUTOR_PYTHON", "python")
        b = (b.config("spark.driver.port", "40000")
             .config("spark.blockManager.port", "40010")
             .config("spark.driver.bindAddress", "0.0.0.0"))
        if driver_host:
            b = b.config("spark.driver.host", driver_host)
        if os.environ.get("BD34_EXECUTOR_CORES"):
            b = b.config("spark.executor.cores", os.environ["BD34_EXECUTOR_CORES"])
        if os.environ.get("BD34_MAX_CORES"):
            b = b.config("spark.cores.max", os.environ["BD34_MAX_CORES"])
    if graphframes:
        b = b.config("spark.jars.packages", GRAPHFRAMES_PKG)
    for k, v in (extra or {}).items():
        b = b.config(k, v)
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
