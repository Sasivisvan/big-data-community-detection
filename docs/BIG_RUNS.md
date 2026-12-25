# Finishing the large runs: handover guide

For the teammate (or their coding agent) who runs the remaining experiments on another machine.
Branch: `cluster-aws-runs`. Written 2026-12-25.

**In one line:** set up the repo, run `experiments/run_big.sh`, push the folder it creates
(`results/machines/<name>/`). The script does the downloads, runs, retries, checks and logging.

---

## 1. Where the project stands

### Works, nothing to do
| What | Evidence |
|---|---|
| All 11 tests pass | `pytest -q` (macOS, 2026-12-25) |
| Eu-core, Amazon, DBLP: Spark, local engine, LazyFox C++ baseline | `results/SUMMARY.md` |
| Spark and the local engine give identical communities on Amazon and DBLP | same SHA-256 of the output files |
| Two-machine cluster (WSL2 laptop + EC2) on Amazon and DBLP | same WCC, moves and message bytes as one machine in every iteration |
| LiveJournal on the **local** engine (12 min on the Mac) | 912,591 communities, F1 0.574, ONMI 0.406 |
| Orkut download, preprocessing, partitioning, triangle accuracy | `results/partitions/orkut_ldg_P8.json`, `results/triangles/orkut_ldg_P8.json` |

### Was wrong, now fixed
| Problem | Fix |
|---|---|
| Review-1 said "Orkut completes on an 8 GB laptop". It never did. | Claim removed. The documents only report finished runs. |
| The paper promised strong-scaling results that do not exist | Text now depends on which results exist |
| Paper said 76,315 communities for DBLP | 76,416, now read from the data |
| Paper said all numbers came from one laptop | New section on the two-machine cluster |
| Cluster notes and plots: wrong shuffle volume (now 32.3 / 31.4 MB) and compute time, hard-coded stage counts, F1 directions labelled "Recall/Precision", "(Yours)" label, overlapping legend | `results/README.md`, `experiments/make_cluster_figures.py`, plots 06, 07, 08 |
| README named a script that does not exist (`build_paper.py`) | Corrected |
| Local Spark died when the laptop slept or changed Wi-Fi (its IP changed) | Local Spark uses 127.0.0.1; `run_all.sh` and `run_big.sh` prevent idle sleep on macOS |
| A retry overwrote the log of the failed attempt, and progress lines were lost when a run was killed | `run_big.sh` keeps one log file per attempt, written immediately |
| A crashed Python worker left no reason in the log | Spark's Python fault handler is on, so the log has a traceback |
| Few tests of the distributed part | Added P = 4 and 8 with both partitioners, and Spark = local engine |

### Still unproven or risky
* **No Spark run of LiveJournal or Orkut has ever finished.** The sleep/IP fix has not been tested on a full large run.
* Failures so far:
  * LiveJournal, 4 cores, Mac: attempt 1 failed after 10 minutes. The cause is unknown because its log was overwritten.
    Attempt 2 was cut off when the Mac slept and its IP changed.
  * LiveJournal, 1 core, Mac: a Python worker crashed after about 90 s. Memory shortage is likely (8 GB, swapping) but not proven.
    This was an older version that kept the state inside Spark.
  * LiveJournal on the cluster: reached iteration 3 with the correct WCC (3,927,052.01), then the 4 GiB WSL2 worker was lost after 2 h 33 min.
    `localCheckpoint` data exists only on the lost worker, so the job could not recover.
  * Orkut, 4 cores, Mac: stopped by hand after 59 minutes and about 765 Spark stages. It is not known how far it got.
* A run cannot resume in the middle. If a step dies it starts again from its beginning (finished *steps* are kept).

---

## 2. What has to be run

`experiments/run_big.sh` does these in order. All use P = 8, 16 rounds, triangle mode `estimate`.

| Phase | Runs | Why the paper needs it |
|---|---|---|
| `check` | tests, DBLP on Spark (3 min on the Mac) | Proves the setup gives the known answer. The script stops here if it does not. |
| `lj` | LiveJournal, local engine and Spark 4 cores | **Most important.** First large Spark result |
| `orkut` | Orkut, local engine and Spark 4 cores | **Second.** The 3 GB dataset of the case study (117 M edges) |
| `scale` | LiveJournal, Spark with 8, 2 and 1 cores, and hash partitioning with 4 cores | Strong-scaling figure; hash vs LDG |
| `baseline` | LazyFox C++ on LiveJournal, 8 threads | Quality and time against the original algorithm |
| `extra` | LiveJournal P = 4 and 16; Orkut 2 and 8 cores and hash | Optional, not in the default list |

If time is short, `lj` and `orkut` alone are enough to be useful.

**How long?** Not known for these runs, because none has finished. For scale: the LiveJournal local engine took 12 min on
the M1 Mac, and its Spark start-up phase alone took 6.4 min there. Plan for an overnight run, more for the 1-core run and LazyFox.

**Do not run it on the two-machine cluster.** Network delay made that 8 to 10 times slower on DBLP and Amazon, and it is
where the worker was lost. Everything here uses one machine. (If you want a cluster LiveJournal result as well, do it last,
with `--P 16` and 6 GB per worker, see `results/README.md`.)

### Machine
* Linux, **WSL2 (Ubuntu)** or macOS. Not native Windows: Spark 4.3.0 hits a file-locking bug there (`results/README.md`).
* At least 4 cores; 8 to include the 8-core run.
* RAM: 8 GB was not enough on the Mac. 16 GB is recommended, and more is better for Orkut.
* 15 GB free disk.

---

## 3. Set up and run

### 3.1 WSL2 only: give it enough memory and stop Windows sleeping
WSL2 gets only part of the RAM by default. On Windows, put this in `C:\Users\<you>\.wslconfig` (values for a 16 GB laptop):

```ini
[wsl2]
memory=12GB
swap=16GB
```

Then in PowerShell: `wsl --shutdown`, and open Ubuntu again. Check with `free -h`.
Set Windows to **never sleep** while plugged in, and keep the Ubuntu window open. Close other heavy programs, and stop any
Spark worker left from the cluster runs, because they change the timings.

### 3.2 Install (skip what you already have)
```bash
sudo apt update && sudo apt install -y openjdk-17-jdk-headless build-essential git curl tmux time
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env

curl -fLO https://archive.apache.org/dist/spark/spark-4.3.0/spark-4.3.0-bin-hadoop3.tgz
tar xzf spark-4.3.0-bin-hadoop3.tgz && mv spark-4.3.0-bin-hadoop3 ~/spark
echo 'export SPARK_HOME=~/spark' >> ~/.bashrc && export SPARK_HOME=~/spark
```

### 3.3 Get the code
Clone **inside the Linux home folder**, not under `/mnt/c`. The repo is private, so use an account that has access.
```bash
cd ~
git clone git@github.com:Sasivisvan/big-data-community-detection.git   # or: cd into your existing clone
cd big-data-community-detection
git fetch && git switch cluster-aws-runs && git pull
scripts/setup_env.sh
```
An existing `data/` folder is reused: finished downloads, processed graphs and partition stores are not rebuilt.

### 3.4 Run
```bash
tmux new -s bd34                       # keeps running if the terminal closes; reattach: tmux attach -t bd34
export BD34_MACHINE=my-laptop          # any short name; becomes the results folder name
experiments/run_big.sh check           # first: a few minutes
experiments/run_big.sh                 # then everything
```
Leave tmux with `Ctrl-b` then `d`. `Ctrl-c` stops the run cleanly.
**After a crash or reboot, run the same command again** with the same `BD34_MACHINE`: finished steps are skipped.
A failing step is tried twice, then the script goes on with the next one.

One phase only: `experiments/run_big.sh lj`

### 3.5 Watch it
```bash
tail -f results/machines/$BD34_MACHINE/logs/timeline.log              # which step is running
tail -f $(ls -t results/machines/$BD34_MACHINE/logs/sp_*.log | head -1) | grep '^\[' # progress inside a run
tail -3 results/machines/$BD34_MACHINE/logs/monitor.log               # RAM, swap, disk
```
The many `WARN PythonRDD: RDD n was locally checkpointed` lines are normal.

---

## 4. Send the results back

Everything needed is in `results/machines/<name>/`:

| File | Content |
|---|---|
| `REPORT.md` | Results, comparison with the reference, scaling, failures with their error lines |
| `runs/<dataset>/<tag>/log.json`, `eval.json` | All measurements of each run |
| `logs/machine.txt` | CPU, RAM, versions, exact commit |
| `logs/timeline.log`, `logs/steps.tsv` | What ran when, how long, ok or failed |
| `logs/<step>.<time>.log` | Full output of each attempt, **including failed ones** |
| `logs/monitor.log` | RAM, swap and disk every minute |

Push after each big phase, not only at the end:
```bash
git add results/machines && git commit -m "Large runs on $BD34_MACHINE" && git pull --rebase && git push
```
Do not commit `data/`. **Keep `data/outputs/` on your machine** until the paper is submitted: it holds the actual communities.
Nothing outside `results/machines/<name>/` is changed, so this cannot conflict with other people's results.

Also tell Sasi: was anything else running on the machine, was it on battery, and did it sleep?

---

## 5. Is the answer right?

`REPORT.md` checks this by itself. The number of cores and the engine must not change the communities. Expected:

| Dataset | Communities | Final WCC | Iterations | F1 | ONMI max | ONMI LFK |
|---|---|---|---|---|---|---|
| DBLP | 76,416 | 270,260.2138 | 7 | 0.5081 | 0.1844 | 0.3904 |
| LiveJournal | 912,591 | 4,683,173.5172 | 11 | 0.5735 | 0.4058 | 0.5099 |
| Orkut | no reference yet | | | | | |

* The last column of the report should say `identical` for every LDG, P = 8 run. For Orkut, Spark is compared with the
  local engine on the same machine.
* LiveJournal WCC after iterations 0 to 3: 2,339,944.31 / 3,119,194.57 / 3,606,172.14 / 3,927,052.01. A run that shows
  other values is already wrong and can be stopped.
* Runs with hash partitioning, or another P, give slightly different communities. That is expected: the triangle estimate
  depends on the partitions.
* `DIFFERENT` means a real problem. Keep the logs, push them, and do not tune anything to make it match.

## 6. If something fails

| Symptom | Do this |
|---|---|
| `Killed`, exit code 137, or `Python worker exited unexpectedly` with little RAM left in `monitor.log` | Out of memory. Close programs, raise `memory=` in `.wslconfig`, run again |
| `java.lang.OutOfMemoryError` | `BD34_DRIVER_MEM=6g experiments/run_big.sh ...` and mention it: the other runs used 3g |
| `No space left on device` | Free disk. When nothing is running, `data/spark-tmp/*` can be deleted |
| `RpcEndpointNotFoundException`, heartbeat errors after a pause | The machine slept. Disable sleep, run again |
| `run_big.sh is already running` | It is, in another terminal (`tmux attach -t bd34`) |
| `check` fails | Stop. Push the logs and ask; do not start the large runs |
| The same step fails twice for another reason | Leave it, let the other phases run, push the logs |

---

## 7. Instructions for a coding agent

1. Read sections 1 to 6. Work on branch `cluster-aws-runs`.
2. Verify first and report: `free -h`, `nproc`, `df -h .`, `java -version` (17), `$SPARK_HOME` (4.3.0), repo not under `/mnt/`.
   Ask your user before installing packages, editing `.wslconfig`, or restarting WSL.
3. Run `experiments/run_big.sh check`. Continue only if it exits with 0.
4. Start `experiments/run_big.sh` inside tmux, not as a child of your own session. Check `timeline.log` now and then; do not poll constantly.
5. **Do not** change algorithm settings (P, rounds, threshold, triangle mode), edit files in `src/`, run two experiments at
   once, edit anything in `results/` by hand, or fill in missing numbers. A failed run is a valid result: report it as failed.
6. If a code change is truly needed to make a run work, put it in its own commit, say why, and rerun `check` and every earlier
   run whose timing it could affect.
7. Commit only `results/machines/<name>/`, push as in section 4 when your user agrees, and give them: `REPORT.md`, what
   failed and why, and anything that could have disturbed the timings.

## 8. Afterwards (Sasi)

1. `git pull`, read `results/machines/<name>/REPORT.md`.
2. Decide which runs go into the paper and copy those folders to `results/runs/<dataset>/`. Keep the machines apart: timings
   from this machine must not share a chart or a speed-up with timings from the 8 GB Mac. For LiveJournal, use all runs
   (local, Spark, LazyFox) from the same machine.
3. Name the new machine in the setup section (`paper/build_paper.js`), then `python experiments/make_figures.py`,
   `(cd paper && npm ci)`, `node paper/build_paper.js`, `node paper/build_review.js`.
4. Fill in names, registration numbers and emails in `paper/build_paper.js` and `paper/build_review.js`. Edits made in Word are
   lost at the next build.
