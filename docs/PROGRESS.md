# BD-34 progress log

Updated 2026-12-25. Raw step log: `results/logs/run_all.log`. Results table: `results/SUMMARY.md`.

## Done
- Datasets (SNAP): Eu-core, Amazon, DBLP, LiveJournal (34.7 M edges) and Orkut (117.2 M edges,
  1.77 GB uncompressed edge list). Spark and local preprocessing are bit-identical on the small graphs.
- LazyFox C++ baseline built. D-LazyFox reproduces its covers exactly at queue 1 (Eu-core) and agrees with ONMI 0.9999 on DBLP.
- Spark local[4] runs of Eu-core, Amazon and DBLP produce the same cover as the local engine.
- LiveJournal local engine (P=8, LDG, R=16): F1 0.574, ONMI 0.406, 720 s.
- Engine fixes:
  - delta membership messages (about 15-45 % fewer bytes, covers unchanged)
  - file-backed partition state in Spark local mode
  - periodic JVM GC to delete old shuffle files
  - task retries

- Two-machine cluster (Windows/WSL2 laptop + AWS EC2, branch `cluster-aws-runs`): DBLP and Amazon give the same WCC, moves and
  message bytes as the single-laptop Spark runs in every iteration. See `results/README.md`.
- Orkut: preprocessing, LDG partitioning and triangle accuracy.

## Not finished (to be run on another machine: `experiments/run_big.sh`, guide in `docs/BIG_RUNS.md`)
- LiveJournal on Spark local[4]: one attempt crashed, one was orphaned when the Mac slept and its IP changed, and one was stopped
  by hand on 2026-12-25. Local Spark now binds to loopback and `run_all.sh` prevents idle sleep; neither is tested on a full large run.
- Community detection on Orkut (stopped by hand after 1 h).
- Strong scaling (1/2/4/8 cores), hash vs LDG runtime, P = 4/16, LazyFox on LiveJournal.
After any of these: `python experiments/make_figures.py`, then `node paper/build_paper.js` and `node paper/build_review.js`.

## Not planned
- LazyFox C++ on Orkut: it needs far more RAM than 8 GB. (The LiveJournal run in `run_big.sh baseline` will record its peak memory.)
- Friendster (1.8 B edges).
