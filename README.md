# BD-34 · Distributed Overlapping Community Detection on Apache Spark

**D-LazyFox** is a distributed, partition-aware reimplementation of
[LazyFox](https://doi.org/10.7717/peerj-cs.1291) (Garrels et al., 2023), the
WCC-based overlapping community detection algorithm, on **Apache Spark 4**
(PySpark RDDs + DataFrames, GraphFrames for baselines).

* **Exact LazyFox semantics, distributed.** With exact triangle counts, D-LazyFox gives
  *identical* communities on 1, 2, 3, 4 or 8 partitions. It also matches the official
  LazyFox C++ binary: identical communities on Eu-core, and ONMI ≥ 0.998 on
  DBLP and Amazon, where the only differences come from LazyFox's float32 arithmetic.
* **Community sketches.** Each candidate join or leave is scored exactly in
  O(deg(x)), instead of LazyFox's O(|C|) re-summation. Five numbers per community
  (size, 2E, T₋₁, T₀, T₊₁) are enough; see `src/bd34/kernels.py`.
* **Partition-aware triangles.** Triangles are counted exactly inside each
  partition. Only ghost–ghost pairs are estimated, so no 2-hop halo is ever
  replicated.
* **Partition-centric BSP on Spark.** The topology stays in memory-mapped
  per-partition stores (like GraphX edge partitions). Only membership changes of
  boundary nodes are shuffled between supersteps.

The paper, the Review-1 report and the literature survey are in [`paper/`](paper)
and [`docs/`](docs). Measured results are in [`results/`](results), and
[`results/SUMMARY.md`](results/SUMMARY.md) is generated from the JSON logs.

---

## 1. Repository layout

```
src/bd34/
  graph_io.py          SNAP parser (numba), canonicalisation, dense relabel, ground truth
  spark_preprocess.py  the same preprocessing with Spark DataFrames -> Parquet
  graph.py             CSR, exact triangle counting (forward algorithm), LazyFox node order
  partition.py         hash / LDG streaming partitioners, partition metrics, partition stores
  kernels.py           numba kernels: sketch-based move scoring, LFMIS init, triangle estimate
  engine.py            stage functions, LocalEngine, SparkEngine, D-LazyFox driver loop
  metrics.py           overlapping NMI (McDaid; max and LFK), average F1, cover statistics
  spark_utils.py       SparkSession for laptop / two-machine standalone cluster
  cli.py               python -m bd34 {download,preprocess,partition,run,lazyfox,stats}
experiments/           scripts that produce every number and figure in the paper
scripts/               setup (macOS/Linux), Windows PowerShell scripts, cluster scripts
tests/                 pytest: parser, triangles, metrics, distributed == single-partition
results/               JSON logs of every run, figures, SUMMARY.md
paper/                 final paper (.docx) + Review-1 submission (.docx) + generators
docs/                  literature survey, surveyed papers (open-access ones), notes
```

`data/`, `bin/` and `third_party/` are not committed. They are rebuilt by the scripts below.

---

## 2. Quick start (macOS / Linux)

Requirements: Java 17+, [Spark 4.3.0](https://archive.apache.org/dist/spark/spark-4.3.0/spark-4.3.0-bin-hadoop3.tgz)
unpacked with `SPARK_HOME` set, Python 3.12 (`uv` recommended), ~15 GB free disk for Orkut.

```bash
git clone https://github.com/Sasivisvan/big-data-community-detection.git
cd big-data-community-detection
export SPARK_HOME=~/spark
scripts/setup_env.sh                 # .venv (Python 3.12) + package + pyspark from SPARK_HOME
source .venv/bin/activate
pytest -q                            # under a minute

# data: small graphs, LiveJournal, Orkut (the ~3 GB dataset)
python -m bd34 download --dataset dblp
python -m bd34 download --dataset orkut

# pipeline for one dataset
python -m bd34 preprocess --dataset orkut --engine spark        # Spark DataFrames -> Parquet
python -m bd34 stats      --dataset orkut                       # n, m, triangles, ground truth
python -m bd34 partition  --dataset orkut --P 8 --partitioner ldg
python -m bd34 run        --dataset orkut --engine spark --master "local[4]" --P 8 --rounds 16

# baseline: the official LazyFox C++ (needs `brew install libomp` on macOS)
scripts/build_lazyfox.sh
python -m bd34 lazyfox    --dataset dblp --threads 8 --rounds 16
```

Each `run` writes `results/runs/<dataset>/<tag>/log.json` (per-iteration WCC, moves,
message bytes, Spark shuffle bytes, stage times) and `eval.json` (ONMI, F1,
agreement with LazyFox, cover statistics).

**The large runs that are still open** (LiveJournal and Orkut on Spark, scaling) have their own
script and guide: [`docs/BIG_RUNS.md`](docs/BIG_RUNS.md).

To reproduce everything in the paper: `experiments/run_all.sh` (several hours on an
8 GB M1; LiveJournal and Orkut dominate), then `python experiments/make_figures.py`
`(cd paper && npm ci)`, `node paper/build_paper.js` and `node paper/build_review.js`.

---

## 3. Running on two laptops (Mac + Windows)

Both machines clone this repo and run the same versions: **Spark 4.3.0, Java 17,
Python 3.12**. The Mac is the *driver*, the *master* and one *worker*. The Windows
laptop is a second *worker*. Both must be on the same network. A phone hotspot
works well; campus Wi-Fi often blocks laptop-to-laptop traffic.

### 3.1 Windows laptop: one-time setup

Open **PowerShell** (not cmd) and run:

```powershell
winget install EclipseAdoptium.Temurin.17.JDK
winget install Python.Python.3.12
winget install Git.Git
# close and reopen PowerShell so java / py / git are on PATH

git clone https://github.com/Sasivisvan/big-data-community-detection.git
cd big-data-community-detection
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\windows\setup_windows.ps1 -InstallSpark
#   - downloads Spark 4.3.0 to %USERPROFILE%\spark and sets SPARK_HOME
#   - installs winutils.exe + hadoop.dll to %USERPROFILE%\hadoop and sets HADOOP_HOME
#   - creates .venv (Python 3.12) with the bd34 package and pyspark from SPARK_HOME
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```

### 3.2 Build the same partition store on both machines

Each worker reads its partitions from local disk, so the large graph never crosses
Wi-Fi. Run the **same** commands on both machines. The partitioner is
deterministic, and a fingerprint check refuses to run if the stores differ.

```bash
# Mac
python -m bd34 download --dataset orkut
python -m bd34 preprocess --dataset orkut --engine local
python -m bd34 partition --dataset orkut --P 8 --partitioner ldg
```
```powershell
# Windows
.\scripts\windows\prepare_data.ps1 -Dataset orkut -P 8 -Partitioner ldg
```

### 3.3 Find the two IP addresses

* Mac: `ipconfig getifaddr en0`, for example `192.168.1.10`
* Windows: `ipconfig`, then the "IPv4 Address" of the Wi-Fi adapter, for example `192.168.1.11`

### 3.4 Start the cluster and run

```bash
# Mac, terminal 1: master + local worker
scripts/cluster/start_master_mac.sh 192.168.1.10 4 4g
```
```powershell
# Windows: join as a worker (keep the window open; allow Java through the firewall)
.\scripts\windows\start_worker.ps1 -Master spark://192.168.1.10:7077 -MyIp 192.168.1.11 -Cores 4 -Memory 4g
```
Open `http://192.168.1.10:8080` on the Mac. Both workers should be listed as ALIVE.

```bash
# Mac, terminal 2: the driver
scripts/cluster/run_cluster.sh 192.168.1.10 orkut 8 8
# stop afterwards
scripts/cluster/stop_mac.sh
```

The run writes `results/runs/orkut/cluster2_ldg_P8_c8/`. Commit and push that
directory so both of you have it: `git add results && git commit -m "cluster run" && git push`.

### 3.5 How it works / troubleshooting

| Symptom | Fix |
|---|---|
| Windows worker never appears in the master UI | Firewall: allow *OpenJDK Platform binary* on **Private** networks; check both machines can `ping` each other; try a phone hotspot |
| `PYTHON_VERSION_MISMATCH` | Both machines need Python **3.12**, and the worker must be started from the activated `.venv` (the scripts do this) |
| `partition store on this worker ... differs` | Rebuild the store on Windows with the same `--dataset/--P/--partitioner` as the Mac |
| `winutils` / `HADOOP_HOME` errors on Windows | Rerun `setup_windows.ps1`; check `%USERPROFILE%\hadoop\bin\winutils.exe` exists |
| Executors lost / out of memory | Use `-Memory 3g` on the worker and `--P 16` (smaller partitions) |

Why it works: PySpark tells executors to run `python`, which each worker resolves
to its own virtualenv (`.venv/bin/python` on macOS, `.venv\Scripts\python.exe` on
Windows). `BD34_STORE_ROOT` points every executor at its local copy of the
partition store, and `BD34_SHARED_STORE=1` tells the driver not to ship the store.
Without those settings, the driver ships the store with `SparkContext.addFile`. That
also works, but it copies about 1 GB over the network for Orkut.

---

## 4. Datasets (SNAP)

| Name | Nodes | Edges | Ground truth | Link |
|---|---|---|---|---|
| Eu-core | 986 | 16,064 | 42 departments | https://snap.stanford.edu/data/email-Eu-core.html |
| Amazon | 334,863 | 925,872 | top-5000 product categories | https://snap.stanford.edu/data/com-Amazon.html |
| DBLP | 317,080 | 1,049,866 | top-5000 venues | https://snap.stanford.edu/data/com-DBLP.html |
| LiveJournal | 3,997,962 | 34,681,189 | top-5000 user groups | https://snap.stanford.edu/data/com-LiveJournal.html |
| **Orkut** | **3,072,441** | **117,185,083** | top-5000 user groups | https://snap.stanford.edu/data/com-Orkut.html |

Orkut is the "3 GB" dataset: about 1.8 GB of edge text plus about 1.2 GB of
community lists (447 MB and 345 MB gzipped). Preprocessing drops self-loops and
duplicates, makes every edge undirected (u < v) and relabels ids densely. Ground-truth
communities are mapped to the same dense ids. Evaluation follows the SNAP top-5000
protocol: detected communities are restricted to nodes covered by the ground truth.

---

## 5. Tests

`pytest -q` checks:

* the parser
* triangle counts against networkx
* ONMI/F1 sanity
* that D-LazyFox on 2, 3, 4 and 8 partitions (hash and LDG) returns *exactly* the
  single-partition cover
* that the Spark engine returns *exactly* the cover of the in-process engine
* that the sketch-based WCC equals LazyFox's brute-force formula

## 6. Team / course

22AIE312 Big Data — Case study BD-34. See `paper/` for authors.
