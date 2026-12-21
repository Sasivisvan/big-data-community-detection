# BD-34 progress log

Updated 2026-12-22 01:36 IST. Raw step log: `results/logs/run_all.log`. Results table: `results/SUMMARY.md`.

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

## Running / queued (experiments/run_all.sh)
- LiveJournal on Spark local[4]. The first attempt ran out of local disk on this 8 GB / 97 %-full laptop.
  The previous superstep's state is now deleted as soon as the next one finishes.
- Orkut: LDG partitioning, triangle accuracy, Spark local[4].
- Scaling (1/2/4/8 cores), hash vs LDG, P = 4/16, round sweeps, LazyFox on LiveJournal.

## Not planned
- LazyFox C++ on Orkut: it needs far more RAM than 8 GB. Its peak memory on LiveJournal is recorded.
- Friendster (1.8 B edges).
