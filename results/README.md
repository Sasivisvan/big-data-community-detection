# Multi-Machine Cluster Run Results (`cluster-aws-runs`)

This folder contains the results, partition metadata, logs, and plots from running **D-LazyFox** across a **2-machine distributed Spark 4.3.0 cluster** (Windows Laptop + AWS EC2 over Tailscale) on **DBLP**, **Amazon**, and **LiveJournal**.

---

## 1. Cluster Architecture & Hardware
- **Spark Master & Driver:** Windows 11 Laptop (`100.109.240.100`, 15.3 GB RAM)
- **Worker 1 (Laptop WSL2 `Ubuntu-22.04`):** `100.68.184.4` — 4 cores, 4 GiB RAM (DBLP/Amazon) / 6 GiB RAM (LiveJournal)
- **Worker 2 (AWS EC2 `m7i-flex.large`, Ubuntu):** `100.112.32.107` — 2 vCPU, 6 GiB RAM allocated to Spark
- **Networking:** Tailscale private mesh (`BD34_SHARED_STORE=1`, deterministic local LDG partition stores on both workers)

---

## 2. Code Changes Included in This Branch
1. **`src/bd34/spark_utils.py`**:
   - Added optional `BD34_EXECUTOR_CORES` environment variable support (`spark.executor.cores`) for non-local Spark clusters.
   - *(Note: On Windows standalone workers, Spark 4.3.0's `PythonBroadcast.readObject` hits a `Files.move` file-locking bug; running Worker 1 in WSL2 Linux alongside the AWS EC2 Linux worker resolved this cleanly.)*
2. **`experiments/make_cluster_figures.py`**:
   - Standalone plotting script that generates 11 analysis plots into `results/cluster_figures/` comparing the 2-node cluster runs across DBLP, Amazon, and LiveJournal against the single-node Spark (`c4`), Local Engine, and C++ LazyFox baselines—including a dedicated single-machine vs. multi-machine equivalence plot.

---

## 3. Completed Multi-Machine Runs (`ldg`, `rounds=16`, `estimate` triangles)

| Dataset | Tag | P | Wall Time | Stages | Shuffle | Communities | F1 | F1 (T→D / D→T) | ONMI (max) | ONMI (LFK) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DBLP** | `cluster_aws_dblp_P8` | 8 | **28.4 min** (`1702.2 s`) | 284 | 30.8 MB | 76,416 | **0.5081** | 0.8163 / 0.2000 | **0.1844** | **0.3904** |
| **Amazon** | `cluster_aws_amazon_P8` | 8 | **18.6 min** (`1113.1 s`) | 243 | 29.9 MB | 82,125 | **0.7171** | 0.8770 / 0.5572 | **0.3952** | **0.6063** |
| **LiveJournal** | `cluster_aws_lj_P16` | 16 | **3h 49m** (`13767.3 s`) | 847 | 3.32 GB | 912,078 | **0.5738** | 0.8948 / 0.2527 | **0.4060** | **0.5104** |

- **Result files:**
  - `results/runs/dblp/cluster_aws_dblp_P8/{log.json, eval.json}`
  - `results/runs/amazon/cluster_aws_amazon_P8/{log.json, eval.json}`
  - `results/runs/lj/cluster_aws_lj_P16/{log.json, eval.json}`
- **Single-machine vs. multi-machine equivalence:** All three datasets match their single-machine baselines (`ΔF1 < 0.0002`, identical ONMI and community counts), proving distributed correctness across `P=8` and `P=16` partitions.
- **Why wall time is higher than single-machine Spark:** Each run executes 243–847 BSP Spark stages, so WAN/Tailscale round-trip latency between the laptop and AWS EC2 dominates pure Numba CPU compute.

---

## 4. Updated Partition Metadata (`results/partitions/`)
- `results/partitions/dblp_ldg_P8.json`: `n=317,080`, `m=1,049,866`, `cut_fraction=0.2698`, `replication_factor=1.872`, `store_bytes=19,326,784`
- `results/partitions/amazon_ldg_P8.json`: `n=334,863`, `m=925,872`, `cut_fraction=0.2151`, `replication_factor=1.734`, `store_bytes=18,392,300`
- `results/partitions/lj_ldg_P8.json`: `n=3,997,962`, `m=34,681,189`, `cut_fraction=0.3841`, `replication_factor=2.831`, `store_bytes=461,248,828`
- `results/partitions/lj_ldg_P16.json`: `n=3,997,962`, `m=34,681,189`, `cut_fraction=0.4609`, `replication_factor=3.622`, `store_bytes=499,178,304`

---

## 5. Generated Plots (`results/cluster_figures/`)
Run `python experiments/make_cluster_figures.py` to regenerate all 11 plots:
1. `01_wcc_convergence.png` — Total `WCC^` objective progression (`Init` → final iteration)
2. `02_relative_wcc_improvement.png` — Log-scale relative WCC gain vs. `0.01` threshold
3. `03_boundary_messages_per_iter.png` — Boundary-node message volume (`MB`) per iteration
4. `04_node_move_dynamics.png` — `copy`, `leave`, and `transfer` moves per iteration
5. `05_stage_time_vs_compute.png` — Iteration wall time vs. pure Numba CPU compute time
6. `06_quality_metrics_comparison.png` — `F1`, `ONMI (max)`, `ONMI (LFK)` vs. baselines
7. `07_f1_precision_recall_breakdown.png` — Recall (`T→D`) vs. Precision (`D→T`) vs. Average F1
8. `08_runtime_and_shuffle_comparison.png` — Wall time & Spark shuffle volume comparison
9. `09_phase_time_breakdown.png` — End-to-end time share across `Triangles`, `LFMIS Init`, `WCC Iterate`
10. `10_cover_and_overlap_stats.png` — Node coverage, overlap share, memberships, and mean size
11. `11_single_vs_multi_machine_equivalence.png` — Single-machine vs. 2-node cluster parity (`F1`, `ONMI(LFK)`, and community counts)
