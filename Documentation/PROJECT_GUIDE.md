# Distributed Overlapping Community Detection on Apache Spark (D-LazyFox)
## Detailed Project Report & Study Guide

---

## 1. Introduction & Problem Statement

### 1.1 What is Community Detection?
In large networks (social networks, co-authorship graphs, e-commerce co-purchasing graphs), a **community** is a group of nodes that are much more densely connected to each other than to the rest of the graph.

### 1.2 Why *Overlapping* Community Detection?
Traditional clustering (like Louvain or Leiden) puts every node in **exactly one** community. In real life, nodes belong to **multiple** communities simultaneously:
- A researcher in **DBLP** collaborates with multiple research groups.
- A product on **Amazon** belongs to multiple categories.
- A user on **LiveJournal** joins multiple interest groups.

Finding overlapping communities is computationally much harder than disjoint clustering because a node can join, leave, or belong to several communities at once.

### 1.3 Why Apache Spark (Big Data)?
Real-world graphs like **LiveJournal** (`4.0M` nodes, `34.7M` edges) and **Orkut** (`3.1M` nodes, `117.2M` edges) are too large and compute-intensive for naive single-threaded Python scripts. **Apache Spark** lets us partition the graph across multiple machines, process partitions in parallel, and scale memory and CPU horizontally.

**D-LazyFox** (this project) is a distributed, partition-aware reimplementation of **LazyFox** (Garrels et al., 2023) on **Apache Spark 4.3.0** + **Numba JIT**, designed so that splitting a graph across `P` partitions produces **mathematically identical** communities to running on a single machine.

---

## 2. System Architecture & Multi-Machine Cluster Setup

Instead of only running Spark in `local[*]` mode on one machine, we deployed a **real 2-machine distributed Spark Standalone cluster** combining your **Windows 11 Laptop** and an **AWS EC2 cloud instance**:

```
+-------------------------------------------------------------------+
|               Windows 11 Laptop (15.3 GB RAM, 16 vCPU)            |
|                                                                   |
|  +-----------------------------+   +---------------------------+  |
|  | Spark Master & Driver       |   | Worker 1: WSL2 Ubuntu     |  |
|  | Tailscale IP: 100.109.240.100|  | Tailscale IP: 100.68.184.4|  |
|  | Ports: 7077 (RPC), 8080 (UI)|   | 4 Cores, 6 GiB RAM        |  |
|  +--------------+--------------+   +-------------+-------------+  |
+-----------------|--------------------------------|----------------+
                  |                                |
                  |   Tailscale Private Mesh VPN   |
                  |     (100.x.y.z over HTTPS)     |
                  |                                |
+-----------------|--------------------------------|----------------+
|  +--------------v--------------------------------v-------------+  |
|  | Worker 2: AWS EC2 m7i-flex.large (Ubuntu Linux)             |  |
|  | Tailscale IP: 100.112.32.107 | 2 vCPUs, 6 GiB Spark RAM     |  |
|  +-------------------------------------------------------------+  |
|                     AWS Cloud (ap-south-1)                        |
+-------------------------------------------------------------------+
```

### Key Architectural Decisions
1. **Why Tailscale Mesh VPN?**
   - Your laptop sits behind a home Wi-Fi router (NAT), so AWS EC2 cannot initiate TCP connections to your laptop's `192.168.x.x` address.
   - **Tailscale** creates a private encrypted WireGuard mesh where each machine gets a permanent `100.x.y.z` IP (`100.109.240.100` for Windows, `100.68.184.4` for WSL2, `100.112.32.107` for AWS EC2). Even when AWS changes the EC2 public IP after a stop/start, its Tailscale IP stays `100.112.32.107`.
2. **Why WSL2 Ubuntu for Worker 1?**
   - Spark `4.3.0` has a Windows-specific `Files.move` file-locking race in `PythonBroadcast.readObject` when a Windows standalone worker unpacks Python broadcasts over the network.
   - Running Worker 1 inside **WSL2 Ubuntu-22.04** on your laptop uses Linux's atomic file handling while still utilizing your laptop's CPU cores and RAM.
3. **Why `BD34_SHARED_STORE=1`?**
   - Shipping a 500 MB graph store (`lj_ldg_P16`) from the driver to workers on every run wastes bandwidth. Instead, both workers build the identical deterministic partition store locally, and Spark verifies a SHA-1 `fingerprint` in `store.json` before starting.
4. **Total Cluster Compute:**
   - **6 Executor Cores** (`4` on Laptop WSL2 + `2` on AWS EC2)
   - **12 GiB Executor RAM** (`6 GiB` + `6 GiB`)

---

## 3. Methodology & Algorithms (Step-by-Step)

The pipeline has **6 stages**:

### Stage 1: Download & Preprocessing (`src/bd34/graph_io.py`, `spark_preprocess.py`)
- Downloads SNAP edge lists and top-5000 ground-truth communities into `data/raw/`.
- Drops self-loops (`u == v`) and duplicate edges, converts all edges to undirected (`u < v`), and **densely relabels** node IDs from `0` to `n - 1`.
- Saves the clean graph in **Apache Parquet** format + CSR-ready arrays in `data/processed/<dataset>/`.

### Stage 2: Streaming Graph Partitioning — LDG (`src/bd34/partition.py`)
We split the graph's `n` nodes into `P` partitions (`P = 8` for DBLP/Amazon, `P = 16` for LiveJournal).

> **What does "cutting" (or "losing") an edge mean?**
> No edges are deleted from the graph. An edge `(u, v)` is **cut** when its two endpoints land on **different partitions** (e.g., `u` on Partition 0 on your Laptop, `v` on Partition 3 on AWS EC2). Every cut edge causes: (1) network shuffles when `u` changes community, (2) extra memory for **ghost node** copies, and (3) triangle estimation error when both neighbors of a node are ghosts.

- **Hash Partitioning (Baseline):** Assigns `part[v] = v % P`. Because `v % P` ignores graph connections, two connected nodes `u` and `v` land in the same partition only by chance ($\frac{1}{P} = 12.5\%$ for $P=8$). Thus **$1 - \frac{1}{8} = 87.5\%$ of all edges get cut** across partitions (`87.4%` measured on Amazon, `84.8%` on DBLP, `86.2%` on LiveJournal).
- **LDG (Linear Deterministic Greedy):** Traverses nodes in **BFS order** (so a node's neighbors are usually already placed) and assigns each node `v` to the partition `p` that already contains the most neighbors of `v`, multiplied by a capacity-balance penalty (`cap = 1.05 * total_edges / P` so no partition gets overloaded):
  $$\text{score}(v, p) = \text{neighbors\_of\_v\_in}(p) \times \left(1 - \frac{\text{load}[p]}{\text{capacity}}\right)$$

```python
# src/bd34/partition.py (lines 66-89)
for t in range(n):
    v = order[t]                                  # BFS node order
    for p in range(P):
        cnt[p] = 0.0
    for j in range(indptr[v], indptr[v + 1]):     # CSR neighbor loop
        q = part[indices[j]]
        if q >= 0:
            cnt[q] += 1.0                         # neighbors already in partition q
    best = -1
    best_score = -1.0
    for p in range(P):
        w = 1.0 - load[p] / cap                   # penalty if partition p is near capacity
        if w < 0.0:
            w = 0.0
        sc = cnt[p] * w
        if sc > best_score or (sc == best_score and load[p] < load[best]):
            best_score = sc
            best = p
    part[v] = best
    load[best] += max(1, indptr[v + 1] - indptr[v])
```
- **Partitioning Metrics Glossary (`SUMMARY.md`):**
  - **Cut Fraction (`cut`):** Percentage of edges whose endpoints sit on different partitions (`87.4%` Hash vs `21.5%` LDG on Amazon).
  - **Replication Factor:** $\frac{n + \text{ghosts\_total}}{n}$ — average number of partitions each node appears in (as an owned node or ghost copy). Ideal is `1.0×`; on Amazon `P=8`, Hash is `4.17×` vs LDG `1.73×` (over 2.4× less memory).
  - **Ghost-Pair Share:** Percentage of neighbor pairs `(y, z)` around owned nodes where *both* `y` and `z` are ghosts (`76.4%` Hash vs `14.9%` LDG on Amazon).
  - **Triangle Relative Error (`tri. rel. err.`):** $\frac{|\hat{T} - T_{\text{exact}}|}{T_{\text{exact}}} \times 100\%$ — percentage error of the partition-aware triangle estimate vs. exact global triangles (`14.19%` Hash vs `3.10%` LDG on Amazon).

### Stage 3: Partition-Aware Triangle Counting (`src/bd34/kernels.py`)
WCC depends on how many triangles each node participates in.
- **Owned nodes (`< no`):** Nodes assigned to partition `p` (their full adjacency list is stored locally).
- **Ghost nodes (`>= no`):** Neighbors of owned nodes that belong to another partition.

**How `local_triangles` + `estimate_triangles` work:**
1. For each owned node `x` (degree `d`, with `g` ghost neighbors), stamp all of `x`'s neighbors in a thread-local array `stamp[tid, y] = x + 1` ($O(d)$).
2. Loop over every **owned** neighbor `y < no` of `x` and count how many of `y`'s neighbors `z` are also stamped (`N(x) ∩ N(y)`).
   - If both `y` and `z` are owned, the triangle is seen twice (`x-y-z` and `x-z-y`), so `known = a_own - 0.5 * b_own`.
   - If `y` is owned and `z` is a ghost, it is seen once.
3. Compute **known pairs** `pk = d*(d-1)/2 - g*(g-1)/2` and **unknown ghost–ghost pairs** `gp = g*(g-1)/2`.
4. **Estimate mode (`estimate_triangles`):** Compute `x`'s own observed triangle closure rate `rate = tk / pk` (or the partition-wide fallback rate if `pk == 0`), and estimate total triangles without any 2-hop halo:
   $$\hat{t}(x) = \text{tk}(x) + \text{rate}(x) \times \text{gp}(x)$$
5. **Exact mode (`use_halo=True`):** Also stores a 1-hop `halo` (edges between ghost neighbors) and counts `t[x] = 0.5 * a_all` with 0% error.

### Stage 4: LFMIS Initialization (`src/bd34/kernels.py`)
- Nodes are ranked in **LazyFox order**: descending `(triangles, degree)`.
- **LFMIS (Local-First Maximal Independent Set)** iteratively selects nodes whose priority is higher than all undecided neighbors to form initial seed communities—completely in parallel across partitions.

### Stage 5: Distributed WCC Optimization with Community Sketches (`src/bd34/kernels.py`, `engine.py`)
LazyFox maximizes **Weighted Community Clustering (WCC)** across all communities $C$:
$$W(y, C) = \rho_C \cdot \frac{a_y(k_{yC})}{s_C - 1 + d_y - k_{yC}}, \quad a_y(k) = \frac{k(k-1)}{(d_y - 1) \cdot cc}, \quad \rho_C = \frac{E_C}{\binom{s_C}{2}}$$
where $s_C = |C|$ is community size, $d_y$ is node $y$'s total degree, $k_{yC}$ is $y$'s degree inside $C$, and $cc$ is the global average clustering coefficient.

**The $O(\deg(x))$ Community Sketch Optimization:**
Evaluating whether node $x$ should join or leave community $C$ by re-summing over all members of $C$ costs $O(|C|)$ per candidate—too slow for large communities. D-LazyFox maintains **5 numbers per community**:
`S` (size), `E2` ($2E_C$), and three shifted sums $T_{-1}, T_0, T_{+1}$:

```python
# src/bd34/kernels.py (lines 183-204)
@nb.njit(cache=True)
def sketch_terms(no, deg, m_ptr, m_comm, m_d, S, cc):
    """Per owned membership: (comm, k, T_-1 term, T_0 term, T_+1 term)."""
    ...
    for y in range(no):
        dy = deg[y]
        for q in range(m_ptr[y], m_ptr[y + 1]):
            c = m_comm[q]; k = m_d[q]; s = S[c]; b = dy - k
            av = _a(k, dy, cc)
            if s >= 3: tm[q] = av / (s - 2.0 + b)
            if s >= 2: t0[q] = av / (s - 1.0 + b)
            tp[q] = av / (s + b)
```
Because $x$ joining/leaving $C$ only changes $k_{yC}$ for neighbors of $x$, the exact new WCC $W(C \pm x)$ is computed in **$O(\deg(x))$** time regardless of community size!

In each outer iteration (`rounds = 16` mini-batches per iteration), `decide()` evaluates **Copy (join)**, **Leave**, **Transfer**, or **Stay** for every node in the batch. The algorithm stops when relative WCC gain drops below `threshold = 0.01` (`1%`).

### Stage 6: Evaluation Metrics (`src/bd34/metrics.py`)
1. **`restrict_cover`:** Restricts detected communities to nodes present in the SNAP top-5000 ground truth and drops empty communities.
2. **`f1_truth_to_detected` (Recall):** Average best-match $F_1$ from each ground-truth community to detected communities.
3. **`f1_detected_to_truth` (Precision):** Average best-match $F_1$ from each detected community to ground-truth communities.
4. **`f1` (Average F1):** Symmetric mean $\frac{1}{2}(\text{f1\_truth\_to\_detected} + \text{f1\_detected\_to\_truth})$.
5. **`onmi_max` & `onmi_lfk`:** Overlapping Normalized Mutual Information (McDaid et al., 2011) measuring information-theoretic agreement between overlapping covers.

---

## 4. Big Data Concepts Used in This Project

| Concept | How It Is Used in D-LazyFox |
| :--- | :--- |
| **Partition-Centric BSP (Bulk Synchronous Parallel)** | Static graph topology (`CSR` arrays) stays pinned in each partition. Each superstep computes locally, shuffles only boundary messages, and synchronizes at a barrier. |
| **Data Locality (`BD34_SHARED_STORE=1`)** | Workers read their partitions directly from local disk (`BD34_STORE_ROOT`) instead of transferring hundreds of MBs over the network. |
| **Boundary-Node Shuffling** | Only nodes with edges crossing partition boundaries (`"M"` tuples in `engine.py`) are shuffled between workers via Spark's `partitionBy(P)`. |
| **Lineage Truncation (`localCheckpoint()`)** | Over 243–847 Spark stages, keeping full RDD lineage would crash the driver DAG scheduler. `localCheckpoint()` truncates lineage periodically. |
| **Broadcast Variables (`sc.broadcast`)** | Small read-only stage parameters (`_fingerprint`, `cc`, `rtol`) are broadcast once per stage rather than duplicated per task. |
| **Hybrid Parallelism (Spark + Numba)** | Spark distributes partitions across machines/cores (`mapPartitions`); Numba (`@nb.njit`) compiles tight Python array loops to native machine code inside each core. |
| **WAN vs. LAN Tradeoff** | Across home Wi-Fi ↔ AWS Tailscale, network latency per stage dominates compute time; in a colocated AWS VPC (`<1 ms` latency), multi-node Spark achieves real speedup. |

```python
# src/bd34/engine.py (lines 404-426) — Core Spark BSP stage runner
if cluster:
    root = os.environ.get("BD34_STORE_ROOT")
    store = os.path.join(root, store_ref) if root else SparkFiles.get(store_ref)
st = load_static(store, idx)                      # Load local CSR partition idx
...
state, out, agg = STAGES[name](st, state, inbox, params)
yield ("S", idx, _store_state(state, state_dir, step, idx))  # Keep state co-partitioned
for dest, payload in out.items():
    yield ("M", dest, payload)                    # Shuffle ONLY boundary-node messages
yield ("A", idx, agg)                             # Return global metrics to driver
```

---

## 5. Complete Command Reference

### 5.1 Windows Laptop One-Time Setup
```powershell
# Install Java 17 (required by Spark 4.3.0)
winget install EclipseAdoptium.Temurin.17.JDK

# Install Spark 4.3.0, Hadoop winutils, Python 3.12 .venv, and bd34
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\windows\setup_windows.ps1 -InstallSpark

# Verify installation (6 unit tests)
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```

### 5.2 Data Preparation (Run on Both Laptop & EC2)
```powershell
# Windows Laptop (downloads SNAP data, preprocesses to Parquet, builds LDG store)
.\scripts\windows\prepare_data.ps1 -Dataset dblp -P 8 -Partitioner ldg
.\scripts\windows\prepare_data.ps1 -Dataset amazon -P 8 -Partitioner ldg
.\scripts\windows\prepare_data.ps1 -Dataset lj -P 16 -Partitioner ldg
```
```bash
# AWS EC2 Ubuntu (exact same deterministic store)
cd ~/big-data-community-detection && source .venv/bin/activate
python -m bd34 download   --dataset lj
python -m bd34 preprocess --dataset lj --engine local
python -m bd34 partition  --dataset lj --P 16 --partitioner ldg
```

### 5.3 Starting the 2-Machine Cluster
```powershell
# Terminal 1 (Windows): Start Spark Master (RPC port 7077, Web UI port 8080)
cd "c:\Users\kaart\OneDrive\Desktop\Semester 6\Big Data\Project\big-data-community-detection"
.\.venv\Scripts\Activate.ps1
$env:SPARK_LOCAL_IP = "100.109.240.100"
& "$env:SPARK_HOME\bin\spark-class.cmd" org.apache.spark.deploy.master.Master --host 100.109.240.100 --port 7077 --webui-port 8080

# Terminal 2 (Windows -> WSL2): Start Linux Worker 1 (4 cores, 6 GiB RAM, native disk store)
wsl -d Ubuntu-22.04 -- bash -c "source ~/bd34/.venv/bin/activate && export SPARK_HOME=/mnt/c/Users/kaart/spark && export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 && export SPARK_LOG_DIR=/tmp/spark-logs && export SPARK_WORKER_DIR=/tmp/spark-work && export BD34_STORE_ROOT=/home/ark/bd34/data/stores && export SPARK_LOCAL_IP=100.68.184.4 && export PYSPARK_PYTHON=python && exec /mnt/c/Users/kaart/spark/bin/spark-class org.apache.spark.deploy.worker.Worker spark://100.109.240.100:7077 --host 100.68.184.4 --cores 4 --memory 6g --webui-port 8081"
```
```bash
# AWS EC2 SSH: Start Linux Worker 2 (2 vCPUs, 6 GiB RAM)
ssh -i "C:\Users\kaart\Downloads\big-data-key-pair.pem" ubuntu@100.112.32.107
cd ~/big-data-community-detection && source .venv/bin/activate
export SPARK_HOME=~/spark JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export BD34_STORE_ROOT="$PWD/data/stores" SPARK_LOCAL_IP=100.112.32.107 PYSPARK_PYTHON=python
"$SPARK_HOME/sbin/start-worker.sh" "spark://100.109.240.100:7077" --host "100.112.32.107" --cores 2 --memory 6g
```

### 5.4 Running Jobs & Monitoring
```powershell
# Verify registered workers via Spark Master JSON API
(Invoke-RestMethod http://100.109.240.100:8080/json/).workers | Select-Object host,cores,memory,state

# Terminal 3 (Windows Driver): Run distributed D-LazyFox
$env:BD34_SHARED_STORE = "1"
$env:BD34_STORE_ROOT   = "$PWD\data\stores"
$env:SPARK_LOCAL_IP    = "100.109.240.100"
python -m bd34 run --dataset lj --engine spark --master "spark://100.109.240.100:7077" --driver-host "100.109.240.100" --P 16 --partitioner ldg --rounds 16 --tag "cluster_aws_lj_P16" --executor-memory 4g --driver-memory 4g

# Regenerate all 11 cluster analysis plots
python experiments\make_cluster_figures.py
```

---

## 6. Experimental Results & Analysis

### 6.1 Multi-Machine Cluster Results (Laptop WSL2 + AWS EC2)

| Dataset | Nodes / Edges | P | Wall Time | Stages | Shuffle | Communities | F1 | F1 (T→D / D→T) | ONMI (max) | ONMI (LFK) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DBLP** | 317K / 1.05M | 8 | 28.4 min | 284 | 30.8 MB | 76,416 | **0.5081** | 0.8163 / 0.2000 | 0.1844 | 0.3904 |
| **Amazon** | 335K / 926K | 8 | 18.6 min | 243 | 29.9 MB | 82,125 | **0.7171** | 0.8770 / 0.5572 | 0.3952 | 0.6063 |
| **LiveJournal** | 4.00M / 34.7M | 16 | 3h 49m | 847 | 3.32 GB | 912,078 | **0.5738** | 0.8948 / 0.2527 | 0.4060 | 0.5104 |

### 6.2 Single-Machine vs. Multi-Machine Equivalence

| Dataset | Single-Machine `F1` | 2-Node Cluster `F1` | Single-Machine `ONMI(LFK)` | 2-Node Cluster `ONMI(LFK)` |
| :--- | :--- | :--- | :--- | :--- |
| **DBLP** | 0.5081 | **0.5081** ($\Delta = 0.0000$) | 0.3904 | **0.3904** |
| **Amazon** | 0.7171 | **0.7171** ($\Delta = 0.0000$) | 0.6063 | **0.6063** |
| **LiveJournal** | 0.5739 | **0.5738** ($\Delta = 0.0002$) | 0.5104 | **0.5104** |

### 6.3 Key Observations from the 11 Plots (`results/cluster_figures/`)
- **Monotonic Convergence (`01`, `02`):** WCC increases smoothly every iteration and crosses the `0.01` threshold at Iteration 6 (DBLP/Amazon) and Iteration 10 (LiveJournal).
- **Shrinking Communication (`03`, `04`):** Boundary-node messages drop as nodes settle (e.g., DBLP `8.95 MB → 1.47 MB`; LiveJournal `538 MB → 211 MB`).
- **Compute vs. Network (`05`, `08`, `09`):** Over `90%` of wall time is spent in the `Iterate` phase (`243–847` Spark stages over WAN), while pure Numba CPU compute is only seconds per iteration.
- **Recall vs. Precision (`07`):** `F1 (Truth→Detected)` is `0.82–0.89`, whereas `F1 (Detected→Truth)` is `0.20–0.56` because WCC splits large ground-truth communities into smaller dense cliques.

---

## 7. Real Engineering Challenges Solved

1. **AWS EC2 SSH Timeout:** The default Security Group rule used `Anywhere-IPv6 (::/0)` instead of `Anywhere-IPv4 (0.0.0.0/0)`, blocking IPv4 SSH. Fixed by replacing it with an IPv4 rule.
2. **Python Version Mismatch on EC2:** The Ubuntu EC2 image had Python `3.14` while Spark requires exact minor-version parity (`3.12`) with the laptop driver. Solved in seconds using `uv venv --python 3.12`.
3. **Windows `PythonBroadcast` File-Locking Bug:** Spark `4.3.0` on Windows threw `FileSystemException: The process cannot access the file because it is being used by another process` during `Files.move` on `broadcast_0_python`. Solved by running Worker 1 inside **WSL2 Ubuntu-22.04**.
4. **LiveJournal Executor Heartbeat Timeout (`P=8`):** At `P=8` with `4 GiB` WSL2 RAM, LiveJournal lost executor 0 in Iteration 4 (`Not receiving heartbeat for 60s` → `CHECKPOINT_RDD_BLOCK_ID_NOT_FOUND`). Solved by switching to **`P=16`** (halving per-partition memory), increasing WSL2 worker RAM to **`6 GiB`**, and copying the store to WSL2's native Linux disk.

---

## 8. Exam & Viva Q&A Bank

1. **Q: Why use LDG partitioning instead of Hash partitioning?**
   **A:** Hash partitioning cuts ~85–87% of edges, causing huge boundary-node shuffles and 14% triangle estimation error. LDG keeps cut edges at 21.5–27.0% while keeping partition sizes balanced within 5%.
2. **Q: How does D-LazyFox avoid $O(|C|)$ scoring cost?**
   **A:** It stores a 5-number sketch (`S`, `E2`, `T_{-1}`, `T_0`, `T_{+1}`) per community, reducing candidate move scoring to $O(\deg(x))$.
3. **Q: Why did `bd34` use `localCheckpoint()`?**
   **A:** To truncate the RDD DAG lineage across hundreds of BSP supersteps so the Spark driver doesn't run out of memory or stack depth.
4. **Q: How do you guarantee both machines have the exact same graph partitions?**
   **A:** Both machines run the deterministic LDG partitioner and compare the SHA-1 `fingerprint` in `store.json` at startup.
5. **Q: Why did multi-machine Spark give the same F1/ONMI as single-machine?**
   **A:** Because D-LazyFox preserves exact LazyFox semantics across partitions (`ΔF1 ≤ 0.0002`), proving distributed correctness.
6. **Q: Why was the 2-node run slower than 1 laptop?**
   **A:** Because 243–847 Spark stages shuffled over the internet (home Wi-Fi ↔ AWS Tailscale), adding WAN latency to every stage.
