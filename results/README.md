# Multi-Machine Cluster Run Results (`cluster-aws-runs`)

This folder contains the results, partition metadata, logs, and plots from running **D-LazyFox** across a **2-machine distributed Spark 4.3.0 cluster** (Windows Laptop + AWS EC2 over Tailscale).

---

## 1. Cluster Architecture & Hardware
- **Spark Master & Driver:** Windows 11 Laptop (`100.109.240.100`, 15.3 GB RAM)
- **Worker 1 (Laptop WSL2 `Ubuntu-22.04`):** `100.68.184.4` — 4 cores, 4 GiB RAM
- **Worker 2 (AWS EC2 `m7i-flex.large`, Ubuntu):** `100.112.32.107` — 2 vCPU, 6 GiB RAM allocated to Spark
- **Networking:** Tailscale private mesh (`BD34_SHARED_STORE=1`, deterministic local `P=8` LDG partition stores on both workers)

---

## 2. Code Changes Included in This Branch
1. **`src/bd34/spark_utils.py`**:
   - Added optional `BD34_EXECUTOR_CORES` environment variable support (`spark.executor.cores`) for non-local Spark clusters.
   - *(Note: On Windows standalone workers, Spark 4.3.0's `PythonBroadcast.readObject` hits a `Files.move` file-locking bug; running Worker 1 in WSL2 Linux alongside the AWS EC2 Linux worker resolved this cleanly.)*
2. **`experiments/make_cluster_figures.py`**:
   - Standalone plotting script that generates 10 analysis plots into `results/cluster_figures/` comparing the 2-node cluster runs against the single-node Spark (`c4`), Local Engine, and C++ LazyFox baselines.

---

## 3. Completed Multi-Machine Runs (`P=8`, LDG, `rounds=16`, `estimate` triangles)

| Dataset | Tag | Wall Time | Stages | Shuffle | Communities | F1 | F1 (T→D / D→T) | ONMI (max) | ONMI (LFK) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DBLP** | `cluster_aws_dblp_P8` | **28.4 min** (`1702.2 s`) | 284 | 32.3 MB | 76,416 | **0.5081** | 0.8163 / 0.2000 | **0.1844** | **0.3904** |
| **Amazon** | `cluster_aws_amazon_P8` | **18.6 min** (`1113.1 s`) | 243 | 31.4 MB | 82,125 | **0.7171** | 0.8770 / 0.5572 | **0.3952** | **0.6063** |

- **Result files:**
  - `results/runs/dblp/cluster_aws_dblp_P8/{log.json, eval.json}`
  - `results/runs/amazon/cluster_aws_amazon_P8/{log.json, eval.json}`
- **Same result as one machine:** `WCC^`, move counts, message bytes and community counts equal the single-machine Spark (`c4`) run in every iteration, and the quality scores are identical. They agree with the official C++ LazyFox baseline to within 0.002.
- **Why wall time is higher than single-machine Spark:** Each run executes 243–284 BSP Spark stages, so WAN/Tailscale round-trip latency between the laptop and AWS EC2 dominates the ~2–4 s/iteration of pure Numba CPU compute.

### Partial Run Note — LiveJournal (`lj`, 34.7M edges)
- Ran cleanly for **2h 33m** across both workers (`triangles`: 29.9 s, `init`: 441 sweeps / 1181 s, and **Iterations 0–3** reaching `912,591` communities and `WCC^ = 3,927,052.01` with `~287–360 MB` boundary messages per iteration).
- Stopped in Iteration 4 when the 4 GiB WSL2 worker missed its 60s heartbeat (`Lost executor 0`), invalidating in-memory `localCheckpoint()` blocks. No `log.json`/`eval.json` was written for `lj`. Recommended settings for retrying `lj`: `--P 16` and `--memory 6g` per worker (or 2 × `m7i-flex.large` EC2 workers).

---

## 4. Updated Partition Metadata (`results/partitions/`)
- `results/partitions/dblp_ldg_P8.json`: `n=317,080`, `m=1,049,866`, `cut_fraction=0.2698`, `replication_factor=1.872`, `store_bytes=19,326,784`
- `results/partitions/amazon_ldg_P8.json`: `n=334,863`, `m=925,872`, `cut_fraction=0.2151`, `replication_factor=1.734`, `store_bytes=18,392,300`
- `results/partitions/lj_ldg_P8.json`: `n=3,997,962`, `m=34,681,189`, `cut_fraction=0.3841`, `replication_factor=2.831`, `store_bytes=461,248,828`

---

## 5. Generated Plots (`results/cluster_figures/`)
Run `python experiments/make_cluster_figures.py` to regenerate all 10 plots:
1. `01_wcc_convergence.png` — Total `WCC^` objective progression (`Init` → `Iter 6`)
2. `02_relative_wcc_improvement.png` — Log-scale relative WCC gain vs. `0.01` threshold
3. `03_boundary_messages_per_iter.png` — Boundary-node message volume (`MB`) per iteration
4. `04_node_move_dynamics.png` — `copy`, `leave`, and `transfer` moves per iteration
5. `05_stage_time_vs_compute.png` — Iteration wall time vs. pure Numba CPU compute time
6. `06_quality_metrics_comparison.png` — `F1`, `ONMI (max)`, `ONMI (LFK)` vs. baselines
7. `07_f1_precision_recall_breakdown.png` — Best-match F1 in each direction (`T→D`, `D→T`) and their average
8. `08_runtime_and_shuffle_comparison.png` — Wall time & Spark shuffle volume comparison
9. `09_phase_time_breakdown.png` — End-to-end time across `Triangles`, `LFMIS Init`, `WCC Iterate`
10. `10_cover_and_overlap_stats.png` — Node coverage, overlap share, memberships, and mean size
