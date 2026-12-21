"""Spark DataFrame preprocessing of a raw SNAP edge list.

    raw text (gz)  ->  parse  ->  drop self loops  ->  undirected canonical (min, max)
                   ->  distinct  ->  dense relabel (sorted original ids)  ->  Parquet

Output layout is documented in ``graph_io``. The result is bit-identical to
``graph_io.preprocess_local`` (verified in tests), so either path can be used.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def preprocess_spark(spark, raw_path: str, data_root: str, name: str, partitions: int = 64) -> dict:
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    t0 = time.perf_counter()
    out = Path(data_root) / "processed" / name
    out.mkdir(parents=True, exist_ok=True)

    lines = spark.read.text(str(Path(raw_path).resolve()))
    raw = (lines.filter(~F.col("value").startswith("#"))
           .select(F.split(F.trim(F.col("value")), r"\s+").alias("p"))
           .select(F.col("p")[0].cast(T.LongType()).alias("u"), F.col("p")[1].cast(T.LongType()).alias("v"))
           .dropna())
    raw_count = raw.count()
    edges = (raw.filter(F.col("u") != F.col("v"))
             .select(F.least("u", "v").alias("a"), F.greatest("u", "v").alias("b"))
             .repartition(partitions, "a")
             .distinct())
    # dense ids: rank of the original id among all node ids (sorted) -> zipWithIndex
    nodes = edges.select(F.col("a").alias("id")).union(edges.select(F.col("b").alias("id"))).distinct()
    ids_sorted = nodes.rdd.map(lambda r: r[0]).sortBy(lambda x: x, numPartitions=partitions)
    idmap = ids_sorted.zipWithIndex().toDF(["id", "dense"]).cache()
    n = idmap.count()
    m1 = F.broadcast(idmap) if n < 5_000_000 else idmap
    dense = (edges.join(m1.withColumnRenamed("id", "a").withColumnRenamed("dense", "src"), "a")
             .join(m1.withColumnRenamed("id", "b").withColumnRenamed("dense", "dst"), "b")
             .select(F.col("src").cast(T.IntegerType()), F.col("dst").cast(T.IntegerType())))
    dense.write.mode("overwrite").parquet(str(out / "edges.parquet"))
    m = spark.read.parquet(str(out / "edges.parquet")).count()
    node_ids = np.array(idmap.orderBy("dense").select("id").toPandas()["id"].to_numpy(), dtype=np.int64)
    np.save(out / "node_ids.npy", node_ids)
    idmap.unpersist()
    meta = {"name": name, "n": int(n), "m": int(m), "raw_edge_lines": int(raw_count), "engine": "spark",
            "spark_secs": round(time.perf_counter() - t0, 2), "source": str(raw_path)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta
