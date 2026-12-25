// Builds paper/BD34_Review1_Submission.docx (22AIE312 Big Data - case study, Review 1).
//   node paper/build_review.js
const path = require("path");
const fs = require("fs");
const L = require("./lib");
const D = require("./data");
const R = require("./results_text");

const { P, H1, H2, bullets, numbered, figure, table, tableCaption, d } = L;
const { ev, lg, f, pct, int, secs, mb, NAMES, ORDER, MAIN } = D;
const FIG = (n) => path.join(D.ROOT, "results", "figures", n);
const has = (n) => fs.existsSync(FIG(n));
const DS = (ds) => D.S.datasets[ds];

function title() {
  return [
    new d.Paragraph({ alignment: d.AlignmentType.CENTER, spacing: { after: 60 }, children: L.runs("22AIE312 Big Data - Case Study Assignment, Review 1", { size: 24, bold: true }) }),
    new d.Paragraph({ alignment: d.AlignmentType.CENTER, spacing: { after: 240 }, children: L.runs(
      "BD-34: Distributed Overlapping Community Detection on Large-Scale Graphs (D-LazyFox on Apache Spark)", { size: 30, bold: true }) }),
    table(["Field", "Details"], [
      ["Problem ID", "BD-34"],
      ["Title", "Distributed Overlapping Community Detection on Large-Scale Graphs - a partition-aware, distributed LazyFox on Apache Spark"],
      ["Team (Name - Register No.)", "[Name 1] - [Reg. No.]\n[Name 2] - [Reg. No.]\n[Name 3] - [Reg. No.]"],
      ["GitHub repository", D.REPO],
      ["Committed version", `${D.COMMIT}\n${D.REPO}/tree/${D.COMMIT}`],
      ["Base paper", "Garrels et al., LazyFox: Fast and parallelized overlapping community detection in large graphs, PeerJ Comput. Sci. 9:e1291 (2023)"],
      ["Main dataset", "SNAP com-Orkut (3.07 M nodes, 117 M edges; ~3 GB uncompressed incl. communities)"],
    ], [2600, 7146], { size: 19 }),
  ];
}

function methodology() {
  const out = [
    H1("1. Methodology"),
    P("**Goal.** Find *overlapping* communities (a person may belong to several groups) in graphs that are too large for the " +
      "single-machine base paper, LazyFox, by distributing its algorithm over Apache Spark without changing what it computes."),
  ];
  if (has("architecture.png")) out.push(...figure(FIG("architecture.png"), 6.7, "Fig. 1. Block diagram of the proposed system."));
  out.push(
    H2("Block-by-block description"),
    ...numbered([
      "**SNAP edge list -> Spark preprocessing (DataFrames).** The gzip edge list is read with `spark.read.text`, comments and " +
        "self-loops are removed, every edge becomes (min, max), duplicates are dropped with `distinct`, node ids are relabelled " +
        "densely (`sortBy` + `zipWithIndex`) and the result is written as Parquet.",
      "**CSR + LDG partitioner -> partition stores.** The driver builds a compressed adjacency (CSR) and splits the nodes into P " +
        "partitions with the Linear Deterministic Greedy streaming partitioner (edge-balanced, BFS order). Each partition store " +
        "holds its owned nodes' adjacency, its ghosts (neighbours owned elsewhere) and its mirrors; executors memory-map it and " +
        "it is never shuffled.",
      "**T - partition-aware triangles.** Each partition counts triangles exactly where it can see both ends of a neighbour " +
        "pair and estimates only ghost-ghost pairs from the node's own closure rate. The driver turns the counts into local " +
        "clustering coefficients and the LazyFox processing order (CC desc, degree desc).",
      "**I - exact parallel initialisation.** LazyFox's greedy seeding equals the lexicographically-first maximal independent " +
        "set of the order; partitions compute it with a few bulk-synchronous sweeps, exchanging decisions of boundary nodes.",
      "**A - decide + apply.** One LazyFox iteration is R = 16 rounds; in each round the nodes of one rank slice score every " +
        "possible join and leave against a snapshot. Community *sketches* (size, 2E, T-1, T0, T+1) make each score exact in " +
        "O(deg) instead of LazyFox's O(|C|). Moves are applied and moved boundary nodes are sent to their mirrors (Spark shuffle).",
      "**B - recompute.** Partitions recompute k(y, C) for their nodes, send changed boundary nodes and return per-community " +
        "partial sums; the driver reduces them into the new sketches and broadcasts them (Pregel-style aggregator).",
      "**Convergence and output.** After each iteration communities with < 2 members are removed; the run stops when WCC-hat " +
        "improves by < 1 % (LazyFox default). The cover is collected, mapped back to SNAP ids and evaluated with ONMI, F1 and " +
        "agreement with the official LazyFox binary.",
    ]),
    P("**Why it is correct.** All decisions of a round use the same snapshot and the sketches are exact rewritings of " +
      "LazyFox's formula, so the result does not depend on how many partitions or machines are used. With exact triangles " +
      "D-LazyFox reproduces the official LazyFox output (identical communities on Eu-core)."),
  );
  return out;
}

function dataset() {
  const o = DS("orkut");
  return [
    H1("2. Dataset"),
    H2("Links"),
    ...bullets(ORDER.filter((ds) => DS(ds)).map((ds) => `**${NAMES[ds]}:** ${DS(ds).url}`)),
    H2("Description"),
    P("All graphs come from the Stanford Large Network Dataset Collection (SNAP) and have ground-truth communities. The main " +
      `dataset is **Orkut**, an online social network: ${o ? int(o.n) : "3,072,441"} users and ${o ? int(o.m) : "117,185,083"} friendships ` +
      `(${o ? int(o.triangles) : "627 M"} triangles, average degree ${o ? f(o.avg_degree, 1) : "76"}). User-created groups ` +
      "form the ground truth; we use the 5,000 best-defined groups (top-5000). The compressed files are 447 MB (edges) and " +
      "345 MB (all communities); uncompressed they are about 3 GB. LiveJournal (35 M edges), DBLP (co-authorship, venues as " +
      "communities), Amazon (co-purchasing, product categories) and Eu-core (e-mail, 42 departments) are used for validation " +
      "and comparison with the base paper."),
    tableCaption("Table 1. Datasets after preprocessing."),
    R.datasetTable(),
    H2("Preprocessing"),
    ...numbered([
      "Download with `python -m bd34 download --dataset orkut` (any OS) or `scripts/download_datasets.sh`.",
      "Spark DataFrame cleaning: drop comment lines, parse ids, remove self-loops, store each undirected edge once as " +
        "(min, max), remove duplicates, relabel ids densely, write Parquet (`python -m bd34 preprocess --engine spark`). On " +
        `the laptop this takes ${secs(o?.preprocess?.spark_secs)} for Orkut and the output is bit-identical to an independent ` +
        "single-machine implementation (checked on three graphs).",
      "Ground-truth communities are mapped to the same dense ids; nodes missing from the graph are dropped.",
      "The cleaned graph is partitioned (`python -m bd34 partition --P 8 --partitioner ldg`) into memory-mapped partition stores.",
    ]),
  ];
}

function setup() {
  const m = D.machine();
  return [
    H1("3. Experimental Setup"),
    table(["Item", "Setting"], [
      ["Hardware", `${m.cpu || "Apple M1"}, 8 cores (4 performance + 4 efficiency), ${m.ram_gb ? m.ram_gb.toFixed(0) : 8} GB RAM, macOS`],
      ["Big-data stack", "Apache Spark 4.3.0 (standalone, local[k]), Java 17, PySpark 4.3.0, GraphFrames 0.12.3, Parquet"],
      ["Language / kernels", "Python 3.12, numba 0.68 (JIT kernels inside Spark executors), NumPy, SciPy"],
      ["Two-machine mode", R.clusterDs().length ? "Windows 11 laptop (driver, master, WSL2 worker) + AWS EC2 m7i-flex.large worker over Tailscale; Mac + Windows scripts in README section 3"
        : "Mac = driver + master + worker, Windows laptop = worker (scripts in repo, README section 3)"],
      ["D-LazyFox parameters", "P = 8 partitions, LDG partitioner, R = 16 rounds per iteration (queue size n/16), WCC-hat threshold 0.01, partition-aware triangles"],
      ["Baseline", "Official LazyFox C++ (OpenMP, 8 threads, same queue size and threshold) on the same processed graphs"],
      ["Quality metrics", "Overlapping NMI (McDaid, max and LFK), average F1 (Yang-Leskovec) vs. top-5000 ground truth; agreement ONMI with LazyFox"],
      ["Cost metrics", "Runtime per phase, Spark shuffle bytes, message bytes, edge cut" + (R.hasScaling() ? ", strong scaling with local[k]" : "")],
      ["Correctness tests", "pytest: parser, triangles vs. networkx, metrics, distributed result == single-partition result"],
    ], [2400, 7346], { size: 18 }),
  ];
}

function results() {
  const rows = [];
  for (const ds of ORDER) {
    const o = ev(ds, MAIN);
    if (!o) continue;
    const l = D.lf(ds);
    const lgm = lg(ds, MAIN) || {};
    rows.push([NAMES[ds], secs(o.total_secs), String((lgm.iterations || []).length), int(o.communities), f(o.f1, 3), f(o.onmi_max, 3),
      l ? f(l.f1, 3) : "n/a", l ? secs(l.total_secs) : "n/a", mb(lgm.shuffle_bytes)]);
  }
  const out = [
    H1("4. Results and Discussion"),
    tableCaption("Table 2. Main results (Spark local[4], P = 8 LDG, R = 16) and the LazyFox C++ baseline."),
    table(["Dataset", "Time", "Iter.", "Communities", "F1", "ONMI", "LazyFox F1", "LazyFox time", "Shuffle"], rows,
      [1250, 1000, 650, 1250, 900, 900, 1150, 1300, 1346], { size: 17, alignRight: [1, 2, 3, 4, 5, 6, 7, 8] }),
    ...R.correctness().slice(1),
  ];
  if (has("quality.png")) out.push(...figure(FIG("quality.png"), 6.2, R.figNo("quality") + ". Quality against the ground truth."));
  const sc = R.scaling();
  if (sc) out.push(P(sc));
  if (has("scaling.png")) out.push(...figure(FIG("scaling.png"), 6.0, R.figNo("scaling") + ". Strong scaling with Spark cores."));
  out.push(...R.cluster().slice(1), ...R.partitioning().slice(1));
  out.push(H2("Discussion"), ...bullets(discussion()));
  return out;
}

function discussion() {
  const b = R.largestRun();
  const items = [
    "**Correct distribution.** The distributed algorithm computes exactly what LazyFox computes; differences only come " +
      "from the optional triangle estimate and from LazyFox's 32-bit arithmetic.",
    "**Big data on commodity hardware.** " + `${NAMES[b.ds]} (${int(DS(b.ds).m)} edges) completes in ${secs(b.e.total_secs)} on an 8 GB laptop ${b.how}. ` +
      (b.ds === "orkut" ? "" : "Orkut was preprocessed, partitioned and its triangles estimated, but its community detection has not finished on this hardware."),
    "**Communication is small.** Only boundary nodes whose memberships changed are shuffled, so the Spark shuffle volume " +
      "stays small (Table 2), and LDG partitioning cuts far fewer edges than hashing.",
    "**Spark overhead.** Each iteration is 32 Spark supersteps; on small graphs this overhead dominates and the C++ LazyFox " +
      "is faster.",
  ];
  return items;
}

async function main() {
  const children = [...title(), ...methodology(), ...dataset(), ...setup(), ...results(),
    H1("5. Limitations"), ...bullets(R.limitations()),
    H1("6. Conclusion"), ...R.conclusion().map((t) => P(t)),
    H1("7. GitHub Repository"),
    P(`**Repository:** ${D.REPO}`),
    P(`**Committed version:** \`${D.COMMIT}\` (${D.REPO}/tree/${D.COMMIT})`),
    P("Setup on macOS/Linux: `scripts/setup_env.sh`; on Windows: `scripts\\windows\\setup_windows.ps1`; full reproduction: " +
      "`experiments/run_all.sh`; two-laptop Spark cluster: README section 3."),
  ];
  const doc = L.documentFor(children, "BD-34 Review 1 Submission");
  const out = path.join(__dirname, "BD34_Review1_Submission.docx");
  const n = await L.save(doc, out);
  console.log(`wrote ${out} (${(n / 1e6).toFixed(2)} MB)`);
}

main();
