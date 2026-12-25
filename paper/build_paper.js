// Builds paper/BD34_Paper_Final.docx from results/summary.json.
//   node paper/build_paper.js
const path = require("path");
const L = require("./lib");
const D = require("./data");
const { TABLE1, REFS } = require("./survey_tables");
const R = require("./results_text");

const { P, H1, H2, bullets, numbered, EQ, figure, table, tableCaption, d } = L;
const FIG = (n) => path.join(D.ROOT, "results", "figures", n);
const fs = require("fs");
const has = (n) => fs.existsSync(FIG(n));

function largest() {
  const b = R.largestRun();
  return { name: D.NAMES[b.ds], m: D.S.datasets[b.ds].m };
}

function front() {
  return [
    new d.Paragraph({ alignment: d.AlignmentType.CENTER, spacing: { after: 160 }, children: L.runs(
      "D-LazyFox: Distributed Overlapping Community Detection on Large-Scale Graphs with Apache Spark", { size: 32, bold: true }) }),
    P("[Author Name 1], [Author Name 2], [Author Name 3]", { align: d.AlignmentType.CENTER, after: 40 }),
    P("[Department], [College / University], [City], India", { align: d.AlignmentType.CENTER, after: 40, run: { italics: true } }),
    P("[email1@college.edu], [email2@college.edu]", { align: d.AlignmentType.CENTER, after: 200 }),
    P(`**Abstract—**${R.abstract()}`, { after: 100 }),
    P("**Keywords—**overlapping community detection, Apache Spark, GraphFrames, LazyFox, weighted community clustering, " +
      "triangle counting, graph partitioning, bulk-synchronous parallel", { after: 200 }),
  ];
}

function introduction() {
  const big = largest();
  return [
    H1("1. Introduction"),
    P("A social network can be drawn as a graph: people are points (nodes) and friendships are lines (edges). A community " +
      "is a group of people who are more connected to each other than to the rest of the network, such as classmates or " +
      "colleagues. In real life a person belongs to several groups at once, so communities overlap [1]. Finding them helps " +
      "in friend suggestion, marketing and biology; user-declared groups give a ground truth to check results [2]."),
    P("The best overlapping methods optimise the *weighted community clustering* (WCC) score, which rewards communities " +
      "that close many triangles [21]. FOX [3] made WCC practical with a mean-field estimate of triangle counts, and " +
      "LazyFox [4] parallelised FOX on one shared-memory server. Both, however, keep the whole graph and all community " +
      "state in the memory of one machine: LazyFox needed a 512 GB server for Friendster. Big-data engines such as Apache " +
      "Spark [26] spread data and work over many machines, but the Spark community-detection studies in the literature " +
      "use simpler, non-overlapping methods (label propagation, Louvain, k-cliques) [11]-[15]."),
    P("This paper closes that gap with **D-LazyFox**, a distributed reimplementation of LazyFox on Apache Spark. " +
      "Our contributions are:"),
    ...bullets([
      "**Exact distributed LazyFox.** A partition-centric bulk-synchronous (BSP) formulation on Spark RDDs whose result is, by construction, " +
        "independent of the number of partitions; with exact triangle counts it reproduces the official LazyFox " +
        "implementation (identical communities on Eu-core, ONMI agreement ≥ 0.998 on Amazon and DBLP).",
      "**Community sketches.** Five numbers per community (size, twice the internal edges and three shifted sums T~-1~, T~0~, " +
        "T~+1~) let every candidate join or leave be scored *exactly* in O(deg(x)) time, instead of LazyFox's O(|C|) " +
        "re-summation over the whole community.",
      "**Partition-aware triangle estimation.** Triangles are counted exactly inside each partition; only neighbour pairs " +
        "whose endpoints are both remote are estimated, so no two-hop halo has to be replicated.",
      "**Parallel exact initialisation.** LazyFox's sequential greedy seeding is shown to be the lexicographically-first " +
        "maximal independent set of the processing order and is computed with a few BSP sweeps.",
      `**Evaluation on SNAP graphs.** Community detection on graphs up to ${big.name} (${D.int(big.m)} edges) for quality (ONMI, F1), ` +
        `agreement with LazyFox, runtime and communication${R.hasScaling() ? ", strong scaling" : ""}` +
        (R.clusterDs().length ? ", a two-machine cluster run" : "") + ", and partitioning and triangle estimation up to Orkut (117 M " +
        "edges, the ~3 GB dataset), with all code and logs released.",
    ]),
    P("Section 2 summarises the literature survey, Section 3 compares the base paper with the proposed system, Sections 4-5 " +
      "state the research gap and problem, Section 6 describes the methodology, Section 7 the experimental setup, Section 8 " +
      "the results, and Sections 9-10 the limitations and conclusions."),
  ];
}

function survey() {
  const rows = TABLE1.map((r) => (r.length === 1 ? [r[0]] : r));
  const section = rows.map((r, i) => (r.length === 1 ? i : -1)).filter((i) => i >= 0);
  const shade = rows.map((r, i) => (r[0] === "4" ? i : -1)).filter((i) => i >= 0);
  return [
    H1("2. Literature Survey"),
    P("Table 1 summarises the 20 surveyed papers in four groups: overlapping methods and their evaluation, distributed and " +
      "parallel community detection, community detection on Spark and big-data frameworks, and triangle counting and graph " +
      "partitioning at scale. The base paper, LazyFox [4], is shaded."),
    tableCaption("Table 1. Summary of the 20 surveyed papers, grouped by category (base paper shaded)."),
    table(["#", "Title [ref.]", "Year", "Methodology", "Research gap", "Results obtained"], rows,
      [380, 2300, 560, 2250, 1900, 2356], { section, shade, size: 16 }),
  ];
}

function comparison() {
  const lfL = R.lazyfoxCompareRow();
  return [
    H1("3. Comparison with the Base Paper"),
    P("LazyFox [4] is the closest prior work: it is overlapping, triangle-based and parallel. Table 2 compares it with the " +
      "proposed system. The *Results* row now reports measured values (Section 8) instead of the targets stated in the survey."),
    tableCaption("Table 2. Base paper (LazyFox) versus the implemented distributed system (D-LazyFox)."),
    table(["Aspect", "LazyFox [4] (base paper)", "D-LazyFox (this work)"], [
      ["Platform", "One shared-memory server; C++ with OpenMP threads.", "Apache Spark 4.3 (PySpark RDDs + DataFrames, GraphFrames for baselines); numba kernels inside executors."],
      ["Objective", "WCC-hat: WCC with the FOX mean-field triangle estimate [3].", "Same WCC-hat objective; identical join/leave decisions."],
      ["Parallel model", "Queue of q nodes scored by threads against one snapshot, then applied.", "R rounds per iteration; each round scores a rank slice of n/R nodes on all partitions against one snapshot (BSP superstep)."],
      ["Move scoring", "Re-sums WCC-hat over the altered community: O(|C|) per candidate.", "Exact O(deg x) from community sketches (s, 2E, T-1, T0, T+1)."],
      ["Triangle handling", "Exact counts on the whole graph (one machine) for the node order.", "Counted inside each partition; ghost-ghost pairs estimated; no halo replicated."],
      ["Memory limit", "Whole graph and state in one machine's RAM (512 GB used for Friendster).", "Topology split into memory-mapped partition stores; state is a small RDD; capacity grows with executors."],
      ["Evaluation", "Eu-core, DBLP, LiveJournal, Friendster; ONMI distance, F1, runtime.", "Eu-core, Amazon, DBLP, LiveJournal, Orkut; ONMI, F1, agreement with LazyFox, runtime, shuffle volume, partitioning."],
      ["Results", "LiveJournal: 262 min single thread on a 512 GB server, ~16 % of that with 256 threads; Friendster 71.6 h.", lfL],
    ], [1700, 3900, 4146], { size: 17 }),
  ];
}

function gapAndProblem() {
  return [
    H1("4. Research Gap"),
    P("The surveyed work leaves four gaps, each addressed by one component of D-LazyFox:"),
    ...numbered([
      "**Good overlapping methods use one computer only.** FOX [3] and LazyFox [4] need the whole graph in one machine's " +
        "memory. *Addressed by* the partition-centric BSP execution on Spark (Section 6.6).",
      "**Methods that use many computers give each person only one group.** Distributed methods [6]-[10] scale well but " +
        "find non-overlapping groups and mostly need supercomputers. *Addressed by* distributing an overlapping, WCC-based " +
        "method on commodity hardware.",
      "**Spark-based studies do not use the triangle-based overlapping approach.** Spark and Hadoop work [11]-[15] uses label " +
        "propagation, Louvain or k-cliques on smaller graphs. *Addressed by* D-LazyFox itself, evaluated on " +
        `graphs up to ${D.int(largest().m)} edges.`,
      "**Fast triangle counting is not yet used for overlapping communities.** Distributed triangle counting and partitioning " +
        "[16]-[20] have not been combined with overlapping detection. *Addressed by* partition-aware triangle estimation " +
        "on an LDG-partitioned graph (Section 6.3).",
    ]),
    H1("5. Problem Statement"),
    P("Overlapping communities matter in social and biological networks, but single-machine tools such as LazyFox hit memory " +
      "limits on large graphs. This project designs and implements a distributed LazyFox-style overlapping community " +
      "detection algorithm on Apache Spark, introduces partition-aware triangle estimation to reduce data exchange between " +
      "machines, and evaluates quality (overlapping NMI, F1, agreement with LazyFox) and scalability (runtime and " +
      "communication) on SNAP graphs, with Orkut (3.07 M nodes, 117 M edges) as the target dataset."),
  ];
}

function methodology() {
  const out = [
    H1("6. Proposed Methodology"),
    H2("6.1 System overview"),
    P("Figure 1 shows the pipeline. Raw SNAP edge lists are cleaned with Spark DataFrames and stored as Parquet (A). The driver " +
      "builds a compressed sparse row (CSR) graph, partitions it with a streaming partitioner and writes one *partition store* " +
      "per partition. D-LazyFox then runs as a sequence of supersteps on Spark executors (B), coordinated by a driver that " +
      "reduces per-community sketches and checks convergence (C)."),
  ];
  if (has("architecture.png")) out.push(...figure(FIG("architecture.png"), 6.7, "Fig. 1. Block diagram of the BD-34 system (A: preprocessing, B: D-LazyFox supersteps on Spark, C: driver aggregation and evaluation)."));
  out.push(
    H2("6.2 Preprocessing with Spark DataFrames"),
    P("Each SNAP file is read with `spark.read.text` (gzip is decompressed transparently). Comment lines are dropped, every " +
      "line is split into two 64-bit ids, self-loops are removed, each edge is written as (min(u,v), max(u,v)) and duplicates " +
      "are removed with `distinct`. Node ids are relabelled densely in sorted order (`sortBy` + `zipWithIndex`) and joined back " +
      "to the edges, which are written as Parquet. The ground-truth communities are mapped to the same dense ids. The Spark " +
      "output is bit-identical to an independent single-machine implementation, which we verified on Eu-core, Amazon and DBLP."),
    H2("6.3 Partitioning and partition stores"),
    P("Nodes are assigned to P partitions either by a multiplicative hash (the GraphX default style) or by Linear " +
      "Deterministic Greedy (LDG) streaming partitioning [24], which visits nodes in BFS order and puts node v in the partition " +
      "p maximising |N(v) ∩ V~p~| · (1 − load~p~/cap), with load measured in edges and cap = 1.05 · 2m/P. Each partition *owns* " +
      "its nodes and stores, as memory-mapped arrays, their full adjacency lists, the list of *ghosts* (neighbours owned " +
      "elsewhere) and, for every owned boundary node, its *mirrors* (the partitions that hold it as a ghost). The stores are " +
      "immutable and never shuffled, like GraphX's edge partitions."),
    H2("6.4 Partition-aware triangle counting and node order"),
    P("LazyFox processes nodes in decreasing local clustering coefficient CC(x) = t(x)/C(d~x~,2), ties broken by degree. " +
      "Partition p sees the adjacency of its owned nodes only, so for an owned node x it can test every neighbour pair (y, z) " +
      "in which y or z is owned, but not pairs of two ghosts. With A = Σ~y owned~ |N(x) ∩ N(y)| and B the part of A in which " +
      "z is also owned, the exactly-known triangles are t~k~(x) = A − B/2 over p~k~ = C(d~x~,2) − C(g~x~,2) known pairs, " +
      "where g~x~ is the number of ghost neighbours. The g~x~ ghost-ghost pairs are assumed to close at the node's own " +
      "observed rate:"),
    EQ("t̂(x) = t~k~(x) + (t~k~(x) / p~k~(x)) · C(g~x~, 2)", 1),
    P("(the partition-wide rate is used when p~k~ = 0). An exact count would require replicating every ghost-ghost edge " +
      "(a halo); we measure that cost and the estimator's accuracy in Section 8.6. The driver collects (x, t̂, d) for all " +
      "nodes - O(n), never O(m) - computes the global order and broadcasts each node's rank position."),
    H2("6.5 Exact parallel initialisation"),
    P("LazyFox initialises by visiting nodes in order; an unassigned node opens a new community and captures all unassigned " +
      "neighbours. A node x therefore becomes a seed exactly when none of its higher-ranked neighbours is a seed, and " +
      "otherwise joins its highest-ranked seed neighbour - the lexicographically-first maximal independent set of the order " +
      "[25]. Each partition sweeps its owned nodes in rank order and decides every node whose higher-ranked neighbours are " +
      "decided; decisions of boundary nodes are sent to their mirrors and the sweep repeats until all nodes are decided. " +
      "Community ids are assigned in seed order, exactly as in LazyFox."),
    H2("6.6 Exact O(deg) move scoring with community sketches"),
    P("For a member y of community C let k~y~ = |N(y) ∩ C|, s = |C|, E the number of internal edges and ρ = E/C(s,2). " +
      "The estimated WCC used by FOX and LazyFox is"),
    EQ("Ŵ(y, C) = ρ · a~y~(k~y~) / (s − 1 + d~y~ − k~y~),    a~y~(k) = k(k − 1) / ((d~y~ − 1) · cc)", 2),
    P("with cc the global average clustering coefficient, and Ŵ(C) = Σ~y∈C~ Ŵ(y, C). LazyFox scores a join (leave) of node " +
      "x by recomputing Ŵ over the whole altered community, O(|C|) work per candidate. We keep for every community the sketch " +
      "(s, 2E, T~−1~, T~0~, T~+1~) with"),
    EQ("T~δ~(C) = Σ~y∈C~ a~y~(k~y~) / (s − 1 + δ + d~y~ − k~y~),    δ ∈ {−1, 0, +1}", 3),
    P("so that Ŵ(C) = ρ·T~0~. A join changes s by +1 and k~y~ by +1 only for neighbours of x; a leave changes s by −1 and " +
      "k~y~ by −1 for neighbours. Writing b~y~ = d~y~ − k~y~ and N~C~(x) = N(x) ∩ C,"),
    EQ("Ŵ(C ∪ x) = ρ′ [ T~+1~ + Σ~y∈N_C(x)~ ( a~y~(k~y~+1)/(s+b~y~−1) − a~y~(k~y~)/(s+b~y~) ) + a~x~(k~x~)/(s+d~x~−k~x~) ]", 4),
    EQ("Ŵ(C ∖ x) = ρ″ [ T~−1~ − a~x~(k~x~)/(s−2+b~x~) + Σ~y∈N_C(x)~ ( a~y~(k~y~−1)/(s−1+b~y~) − a~y~(k~y~)/(s−2+b~y~) ) ]", 5),
    P("with ρ′ = (E + k~x~)/C(s+1, 2) and ρ″ = (E − k~x~)/C(s−1, 2). Both are *exact* rewritings of LazyFox's sums, so " +
      "decisions are unchanged, but a node is scored in O(Σ~y∈N(x)~ |comms(y)|) time, independent of community sizes. The " +
      "gain of a move is Ŵ(C′) − Ŵ(C); like LazyFox, each node picks its best positive leave and its best positive join " +
      "(ties to the smaller community id)."),
    H2("6.7 Distributed iteration as BSP supersteps on Spark"),
    P("The mutable state of partition p - the (community, k) membership lists of its owned and ghost nodes - is one record " +
      "of an RDD keyed and hash-partitioned by p. Messages are a second RDD keyed by destination partition. Because the two " +
      "RDDs share a partitioner, their union is co-partitioned and only messages are shuffled; the state is persisted on its " +
      "executor and its lineage truncated with `localCheckpoint` after every superstep. One LazyFox iteration is R rounds; " +
      "round r processes the nodes whose rank position lies in [rn/R, (r+1)n/R), i.e. LazyFox with queue size n/R:"),
    ...numbered([
      "**Superstep A (decide + apply).** Integrate ghost updates; score the round's owned nodes with Eqs. (4)-(5) against the " +
        "broadcast sketches; apply the moves; send the new community lists of moved boundary nodes to their mirrors; return " +
        "per-community size deltas.",
      "**Driver.** Add the size deltas to s and broadcast s.",
      "**Superstep B (recompute).** Integrate the moved ghosts; recompute k~y~ for owned memberships; send the (community, k) " +
        "lists of changed boundary nodes; return per-community partial sums of 2E, T~−1~, T~0~, T~+1~ (which need the new s).",
      "**Driver.** Reduce the partials into the new sketches (a Pregel-style aggregator [28]) and compute Ŵ of the cover. " +
        "After R rounds, communities with fewer than two members are removed and the iteration stops when the relative gain " +
        "of Ŵ is below the LazyFox threshold of 1 % or no node moved.",
    ]),
    P("The partition state can travel in two ways with identical results. In *rdd* mode (used on a cluster) the state " +
      "dictionary itself is the RDD record. In *files* mode (used when all executors share one disk, as in Spark local mode) " +
      "each task pickles its new state to the local disk and the RDD carries only the file name, which removes hundreds of " +
      "megabytes of JVM-Python socket traffic per superstep on the large graphs; the files of a superstep are deleted only after the " +
      "next one has finished, so failed tasks can be retried."),
    P("Every decision depends only on the snapshot, so the result is independent of P and of the partitioner; with exact " +
      "triangle counts it equals the single-machine result bit for bit, which our test-suite checks. Per round the " +
      "communication is proportional to the number of moved or changed boundary nodes, not to |E|."),
  );
  return out;
}

function setup() {
  const m = D.machine();
  return [
    H1("7. Experimental Setup"),
    H2("7.1 Hardware and software"),
    P(`Unless stated otherwise, experiments ran on one laptop: ${m.cpu || "Apple M1"} (8 cores: 4 performance + 4 efficiency), ${m.ram_gb ? m.ram_gb.toFixed(0) : 8} GB RAM, ` +
      `${(m.platform || "macOS").replace(/-arm64.*$/, "")}. Software: Apache Spark 4.3.0 (Scala 2.13, Hadoop 3) in ` +
      "standalone *local[k]* mode, Java 17, Python 3.12, PySpark 4.3.0, GraphFrames 0.12.3, numba 0.68, NumPy 2.5, SciPy " +
      "1.18; LazyFox C++ (commit of the official repository) compiled with clang -O3 and OpenMP. " +
      (R.clusterDs().length ? "The cluster runs of Section 8.4 used a Windows 11 laptop (15.3 GB RAM; driver, master and a WSL2 worker) " +
        "and an AWS EC2 m7i-flex.large worker, with the same Spark version." : "")),
    H2("7.2 Datasets"),
    P("We use five SNAP graphs [31] with ground-truth communities (Table 3). For Amazon, DBLP, LiveJournal and Orkut we use the " +
      "top-5000 ground-truth communities; for Eu-core the 42 department labels. Orkut is the ~3 GB dataset of the project " +
      "(1.8 GB of edges and 1.2 GB of community lists uncompressed)."),
    tableCaption("Table 3. Datasets after preprocessing (undirected, no self-loops or duplicates)."),
    R.datasetTable(),
    H2("7.3 Parameters, baselines and metrics"),
    ...bullets([
      "**D-LazyFox:** P = 8 partitions, LDG partitioner, R = 16 rounds per iteration (queue size n/16), partition-aware triangle " +
        "estimate, WCC-hat threshold 0.01 (LazyFox default), Spark `local[4]` unless stated (files state mode, up to 4 task " +
        "attempts); 1 numba thread per Spark task.",
      "**LazyFox C++** [4]: official implementation, same processed graph, queue size n/16 and 8 threads (queue size 1, i.e. " +
        "FOX, on Eu-core), threshold 0.01.",
      "**Quality:** overlapping NMI of McDaid et al. [22] (max normalisation, as in the `onmi` tool used by LazyFox) and the " +
        "LFK variant [23]; average F1 of Yang and Leskovec [30]. Detected communities are restricted to nodes covered by the " +
        "ground truth (SNAP top-5000 protocol).",
      "**Agreement:** ONMI between the D-LazyFox and LazyFox covers (1.0 = identical).",
      "**Cost:** wall-clock time per phase, Spark shuffle-write bytes (from the Spark REST API), application-level message " +
        "bytes, partition cut and replication" + (R.hasScaling() ? ", strong scaling over `local[k]`." : "."),
    ]),
  ];
}

function results() {
  const out = [H1("8. Results and Discussion")];
  out.push(...R.correctness(), ...R.quality(), ...R.runtime(), ...R.cluster(), ...R.partitioning(), ...R.triangles(), ...R.rounds(),
    ...R.convergence());
  return out;
}

function limitations() {
  return [H1("9. Limitations"), ...bullets(R.limitations())];
}

function conclusion() {
  return [
    H1("10. Conclusion and Future Work"),
    ...R.conclusion().map((t) => P(t)),
    H1("Reproducibility"),
    P(`Code, scripts, logs and this paper's generator: ${D.REPO} (commit \`${D.COMMIT.slice(0, 12)}\`). ` +
      "`experiments/run_all.sh` reproduces the single-machine numbers, README section 3 describes the cluster setup; `results/SUMMARY.md` lists all runs."),
  ];
}

function references() {
  return [H1("References"), ...REFS.map((r, i) => new d.Paragraph({ spacing: { after: 60 }, indent: { left: 480, hanging: 480 },
    alignment: d.AlignmentType.LEFT, children: L.runs(`[${i + 1}]\t${r}`, { size: 18 }),
    tabStops: [{ type: d.TabStopType.LEFT, position: 480 }] }))];
}

async function main() {
  const parts = { front, introduction, survey, comparison, gapAndProblem, methodology, setup, results, limitations,
    conclusion, references };
  // PREVIEW=survey,results renders only those parts (used to inspect pages with Quick Look)
  const pick = process.env.PREVIEW ? process.env.PREVIEW.split(",") : Object.keys(parts);
  const children = pick.flatMap((k) => parts[k]());
  const doc = L.documentFor(children, "D-LazyFox: Distributed Overlapping Community Detection with Apache Spark");
  const out = process.env.PREVIEW_OUT || path.join(__dirname, "BD34_Paper_Final.docx");
  const n = await L.save(doc, out);
  console.log(`wrote ${out} (${(n / 1e6).toFixed(2)} MB)`);
}

main();
