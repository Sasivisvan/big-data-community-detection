// Result-dependent text, tables and figures (shared by the paper and the Review-1 report).
const fs = require("fs");
const path = require("path");
const L = require("./lib");
const D = require("./data");

const { P, H2, bullets, figure, table, tableCaption } = L;
const { ev, lg, lf, f, pct, int, secs, mb, NAMES, ORDER, MAIN } = D;
const FIG = (n) => path.join(D.ROOT, "results", "figures", n);
const has = (n) => fs.existsSync(FIG(n));
const FIG_ORDER = ["architecture", "quality", "scaling", "partitioning", "rounds", "convergence"];
const figNo = (n) => `Fig. ${FIG_ORDER.filter((x) => has(`${x}.png`)).indexOf(n) + 1}`;
const T = (ds) => D.S.triangles[`${ds}_ldg_P8`];
const TH = (ds) => D.S.triangles[`${ds}_hash_P8`];
const PM = (ds, part = "ldg", P = 8) => D.S.partitions[`${ds}_${part}_P${P}`];
const DS = (ds) => D.S.datasets[ds];
const mainEv = (ds) => ev(ds, MAIN);
const avail = (ds) => !!mainEv(ds);
const scaleTag = (c) => `spark_ldg_P8_R16_estimate_c${c}`;
const clusterTag = (ds) => `cluster_aws_${ds}_P8`;
const clusterDs = () => ORDER.filter((ds) => ev(ds, clusterTag(ds)) && lg(ds, clusterTag(ds)));
const hasScaling = () => ["lj", "orkut"].some((ds) => [1, 2, 4, 8].filter((c) => ev(ds, scaleTag(c))).length >= 2);
const kernelSecs = (l) => (l.iterations || []).reduce((a, i) => a + i.compute_secs_a + i.compute_secs_b, 0);
const kernelShare = (l) => kernelSecs(l) / l.phases.iterate.secs;
// Largest graph with a finished community-detection run: Spark if available, else the in-process engine.
function largestRun() {
  for (const ds of ["orkut", "lj", "dblp"]) {
    if (mainEv(ds)) return { ds, e: mainEv(ds), how: "with Spark local[4]" };
    const e = ev(ds, "local_ldg_P8_R16_estimate");
    if (e) return { ds, e, how: "with the in-process engine" };
  }
  return null;
}
// True when a cluster run took exactly the same decisions as the single-machine Spark run.
function clusterIdentical(ds) {
  const a = (lg(ds, clusterTag(ds)) || {}).iterations || [], b = (lg(ds, MAIN) || {}).iterations || [];
  const keys = ["wcc", "copy", "leave", "transfer", "msg_bytes", "communities"];
  return a.length > 0 && a.length === b.length && a.every((x, i) => keys.every((k) => x[k] === b[i][k]));
}

function abstract() {
  const b = largestRun();
  const big = b ? `On ${NAMES[b.ds]} (${int(DS(b.ds).n)} nodes, ${int(DS(b.ds).m)} edges) a full run takes ${secs(b.e.total_secs)} on a single ` +
    `8 GB laptop ${b.how} and reaches average F1 ${f(b.e.f1, 2)}. ` : "";
  const cl = clusterDs().filter(clusterIdentical);
  const ag = ["amazon", "dblp"].map((ds) => ev(ds, "local_ldg_P8_R16_exact")?.agreement_with_lazyfox?.onmi_max).filter((x) => x !== undefined);
  return "Overlapping community detection reveals the several groups a person belongs to in a social network, but the " +
    "most accurate triangle-based methods such as LazyFox run on a single shared-memory machine. We present D-LazyFox, a " +
    "distributed reimplementation of LazyFox on Apache Spark. The graph is cleaned with Spark DataFrames, split by a " +
    "streaming LDG partitioner into memory-mapped partition stores, and processed as bulk-synchronous supersteps in which " +
    "only membership changes of boundary nodes are shuffled. Two algorithmic ideas make this practical: community sketches " +
    "that score every join or leave exactly in O(deg) time instead of O(|C|), and partition-aware triangle estimation that " +
    "avoids replicating a two-hop halo. With exact triangles the distributed result is independent of the number of " +
    `partitions and matches the official LazyFox implementation (identical on Eu-core${ag.length ? `, ONMI agreement ≥ ${f(Math.floor(1000 * Math.min(...ag)) / 1000, 3)} on Amazon and DBLP` : ""}). ` +
    big + (cl.length ? `A two-machine cluster (a laptop and an AWS EC2 instance) takes exactly the same decisions as one machine on ` +
      `${cl.map((ds) => NAMES[ds]).join(" and ")}. ` : "") +
    `We report quality, communication volume${hasScaling() ? ", strong scaling" : ""} and partitioning results on SNAP graphs and release ` +
    "all code, scripts and logs.";
}

function lazyfoxCompareRow() {
  const parts = [];
  for (const ds of ["dblp", "amazon", "lj", "orkut"]) {
    const o = mainEv(ds), l = lf(ds);
    if (!o) continue;
    parts.push(`${NAMES[ds]}: F1 ${f(o.f1, 2)} in ${secs(o.total_secs)}` + (l ? ` (LazyFox ${f(l.f1, 2)} in ${secs(l.total_secs)})` : ""));
  }
  return (parts.join("; ") || "See Section 8.") + ". Measured on one 8 GB laptop, no 512 GB server needed.";
}

function datasetTable() {
  const rows = ORDER.filter((ds) => DS(ds)).map((ds) => {
    const s = DS(ds);
    return [NAMES[ds], int(s.n), int(s.m), f(s.avg_degree, 1), int(s.max_degree), int(s.triangles), f(s.avg_cc, 3),
      int(s.truth_communities), f(s.truth_size_mean, 1), s.url.replace("https://", "")];
  });
  return table(["Dataset", "Nodes", "Edges", "Avg deg", "Max deg", "Triangles", "Avg CC", "GT comms", "GT size", "Source"],
    rows, [1000, 1000, 1150, 650, 750, 1250, 650, 750, 650, 1896], { size: 15, alignRight: [1, 2, 3, 4, 5, 6, 7, 8] });
}

// ------------------------------------------------------------------ 8.1 correctness
function correctness() {
  const rows = [];
  const add = (ds, tag, label) => {
    const e = ev(ds, tag);
    if (!e || !e.agreement_with_lazyfox) return;
    const a = e.agreement_with_lazyfox;
    rows.push([NAMES[ds], label, int(e.communities), int(lf(ds)?.communities), f(a.onmi_max, 4), f(a.f1, 4), secs(e.total_secs), secs(lf(ds)?.total_secs)]);
  };
  add("eu", "local_ldg_P8_R986_exact", "exact triangles, q = 1");
  add("eu", "local_ldg_P8_R986_estimate", "partition estimate, q = 1");
  for (const ds of ["amazon", "dblp"]) {
    add(ds, "local_ldg_P8_R16_exact", "exact triangles, q = n/16");
    add(ds, "local_ldg_P8_R16_estimate", "partition estimate, q = n/16");
  }
  const sd = D.S.runs.dblp ? ev("dblp", "spark_ldg_P8_R16_estimate_c4") : null;
  return [
    H2("8.1 Correctness: equivalence with LazyFox"),
    P("We first check that distributing LazyFox does not change what it computes. Table 4 compares D-LazyFox (P = 8 LDG " +
      "partitions) with the official LazyFox binary on the same processed graphs and the same queue size. With exact triangle " +
      "counts (halo mode) the covers are identical on Eu-core (where LazyFox with queue size 1 is the original FOX) and agree " +
      "to ONMI ≥ 0.998 on Amazon and DBLP; the remaining differences are near-ties resolved differently by LazyFox's 32-bit " +
      "floating point arithmetic (D-LazyFox uses 64-bit). Independently of LazyFox, the test-suite and our runs confirm that " +
      "the D-LazyFox cover is *bit-identical* for 1, 2, 3, 4 and 8 partitions, for hash and LDG partitioning, and for the " +
      `in-process and the Spark engine (DBLP: ${int(sd?.communities)} identical communities). With the partition-aware triangle estimate the ` +
      "node order changes slightly, so the cover differs from LazyFox's (agreement column) while quality against the ground " +
      "truth stays the same."),
    tableCaption("Table 4. Agreement between D-LazyFox and the official LazyFox C++ implementation."),
    table(["Dataset", "D-LazyFox setting", "Comms (ours)", "Comms (LazyFox)", "ONMI agreement", "F1 agreement", "Time (ours, local)", "Time (LazyFox)"],
      rows, [1000, 2000, 1000, 1000, 1050, 1000, 1150, 1100], { size: 16, alignRight: [2, 3, 4, 5, 6, 7] }),
  ];
}

// ------------------------------------------------------------------- 8.2 quality
function engineNote() {
  const loc = ORDER.filter((ds) => !mainEv(ds) && ev(ds, "local_ldg_P8_R16_estimate"));
  return loc.length ? `The ${loc.map((ds) => NAMES[ds]).join(" and ")} row comes from the in-process engine, which computes the same cover. ` : "";
}

function quality() {
  const rows = [];
  for (const ds of ORDER) {
    const o = mainEv(ds) || ev(ds, "local_ldg_P8_R16_estimate");
    if (!o) continue;
    const l = lf(ds);
    rows.push([NAMES[ds], int(o.communities), f(o.memberships_per_covered_node, 2), pct(o.coverage, 0), f(o.f1, 3), f(o.onmi_max, 3), f(o.onmi_lfk, 3),
      l ? f(l.f1, 3) : "n/a", l ? f(l.onmi_max, 3) : "n/a"]);
  }
  const out = [
    H2("8.2 Quality against ground truth"),
    P(`Table 5 and ${figNo("quality")} report quality of the main configuration (Spark local[4], P = 8 LDG, R = 16, partition-aware ` +
      "triangles) against the SNAP ground truth, next to LazyFox where it was run. " + engineNote() + "D-LazyFox matches LazyFox's quality on " +
      "every graph where both ran, which is expected given Section 8.1. As in the LazyFox and FOX papers, the absolute ONMI " +
      "values are modest on the large social graphs: the top-5000 ground-truth communities cover only a small part of each " +
      "graph and WCC-based methods produce many small, dense, overlapping communities (most covered nodes belong to two or " +
      "more), which F1 rewards more than ONMI."),
    tableCaption("Table 5. Quality of D-LazyFox (main configuration) and of LazyFox C++ against the ground truth."),
    table(["Dataset", "Communities", "Memb./node", "Coverage", "F1", "ONMI max", "ONMI LFK", "LazyFox F1", "LazyFox ONMI"],
      rows, [1200, 1150, 1000, 950, 850, 950, 950, 1100, 1150], { size: 16, alignRight: [1, 2, 3, 4, 5, 6, 7, 8] }),
  ];
  if (has("quality.png")) out.push(...figure(FIG("quality.png"), 6.4, figNo("quality") + ". Average F1 and overlapping NMI against the ground truth (D-LazyFox on Spark vs. LazyFox C++)."));
  return out;
}

// ------------------------------------------------------------------- 8.3 runtime
function runtime() {
  const rows = [];
  for (const ds of ORDER) {
    const e = mainEv(ds), l = lg(ds, MAIN);
    if (!e || !l) continue;
    const ph = l.phases || {};
    const its = l.iterations || [];
    rows.push([NAMES[ds], int(DS(ds)?.m), secs(ph.triangles?.secs), secs(ph.init?.secs) + ` (${ph.init?.sweeps})`,
      secs(ph.iterate?.secs) + ` (${its.length})`, secs(e.total_secs), int(l.stage_count), mb(l.shuffle_bytes),
      secs(ev(ds, "local_ldg_P8_R16_estimate")?.total_secs), secs(lf(ds)?.total_secs)]);
  }
  const out = [
    H2("8.3 Runtime and scalability"),
    P("Table 6 breaks the runtime of the main configuration into phases. *Init* lists the number of LFMIS sweeps and " +
      "*iterate* the number of LazyFox iterations; every iteration is 2R = 32 Spark supersteps. *Local* is the same " +
      "partitioned algorithm executed in one Python process without Spark, which isolates Spark's per-superstep overhead " +
      "(scheduling, serialising the partition state and the broadcast sketches). On the small graphs this overhead " +
      "dominates and LazyFox C++ is faster. The share of the iteration time spent in the numba kernels (slowest partition of " +
      "each superstep) is " + ORDER.filter((ds) => lg(ds, MAIN)).map((ds) => `${pct(kernelShare(lg(ds, MAIN)), 0)} on ${NAMES[ds]}`).join(", ") +
      "; the rest is Spark and state-handling overhead." + missingSpark()),
    tableCaption("Table 6. Runtime breakdown of D-LazyFox (Spark local[4], P = 8 LDG, R = 16)."),
    table(["Dataset", "Edges", "Triangles", "Init (sweeps)", "Iterate (iters)", "Total", "Supersteps", "Shuffle", "Local engine", "LazyFox"],
      rows, [1100, 1150, 850, 1000, 1150, 850, 900, 900, 950, 896], { size: 15, alignRight: [1, 2, 3, 4, 5, 6, 7, 8, 9] }),
  ];
  const sc = scaling();
  if (sc) out.push(P(sc));
  if (has("scaling.png")) out.push(...figure(FIG("scaling.png"), 6.2, figNo("scaling") + ". Strong scaling of D-LazyFox with the number of Spark cores (local[k], P = 8 LDG partitions)."));
  return out;
}

// Says plainly which datasets have no finished Spark run, instead of leaving a silent hole in Table 6.
function missingSpark() {
  const miss = ORDER.filter((ds) => DS(ds) && !mainEv(ds));
  if (!miss.length) return "";
  return ` ${miss.map((ds) => NAMES[ds]).join(" and ")} ${miss.length > 1 ? "are" : "is"} missing from Table 6 because no Spark run of the ` +
    "community detection has finished on the 8 GB laptop (the attempts crashed or were interrupted); only preprocessing, partitioning and " +
    "triangle estimation are reported there" +
    (miss.some((ds) => ev(ds, "local_ldg_P8_R16_estimate")) ? ", plus the in-process engine where Table 5 lists a result" : "") + ".";
}

// ------------------------------------------------------------- 8.4 multi-machine cluster
function cluster() {
  const list = clusterDs();
  if (!list.length) return [];
  const rows = [];
  for (const ds of list) {
    for (const [lab, tag] of [["1 machine, local[4]", MAIN], ["2 machines (WSL2 + EC2)", clusterTag(ds)]]) {
      const e = ev(ds, tag), l = lg(ds, tag);
      if (!e || !l) continue;
      const steps = l.iterations.length * 2 * l.rounds_per_iteration;
      rows.push([NAMES[ds], lab, secs(e.total_secs), f(l.phases.iterate.secs / steps, 2) + " s", pct(kernelShare(l), 1), mb(l.shuffle_bytes),
        int(e.communities), f(e.f1, 4), f(e.onmi_max, 4)]);
    }
  }
  const same = list.filter(clusterIdentical);
  const out = [
    H2("8.4 Two-machine cluster over a wide-area network"),
    P("We also ran D-LazyFox on a Spark standalone cluster of two physical machines: a Windows 11 laptop (driver and master, with a " +
      "4-core, 4 GiB worker in WSL2 Ubuntu) and an AWS EC2 m7i-flex.large instance (2 vCPU, 6 GiB worker), connected by a " +
      "Tailscale mesh network. Both workers built the same partition store locally. " +
      (same.length ? `On ${same.map((ds) => NAMES[ds]).join(" and ")} the cluster reproduces the single-laptop Spark run exactly: WCC-hat, the ` +
        "number of joins, leaves and transfers, the message bytes and the number of communities are equal in every iteration, " +
        "although operating system and processor architecture differ. " : "") +
      "It is not faster. These graphs need only a few seconds of kernel time per iteration, while each of the 32 supersteps per " +
      "iteration waits for scheduling, state handling and a shuffle over the internet (Table 7), so the cluster runs demonstrate " +
      "correctness across machines, not speed-up."),
    tableCaption("Table 7. One machine versus a two-machine cluster (P = 8 LDG, R = 16). The hardware of the two settings differs."),
    table(["Dataset", "Setting", "Total", "Per superstep", "Kernel share", "Shuffle", "Communities", "F1", "ONMI max"],
      rows, [950, 2000, 950, 1050, 1000, 950, 1150, 800, 896], { size: 16, alignRight: [2, 3, 4, 5, 6, 7, 8] }),
    P("A LiveJournal run on the same cluster completed four iterations (2 h 33 min) and then lost the 4 GiB worker to a missed " +
      "heartbeat. Because `localCheckpoint` keeps the state only on its executor, the loss of an executor ends the run; this is a " +
      "limitation of the current implementation."),
  ];
  return out;
}

function scaling() {
  const parts = [];
  for (const ds of ["lj", "orkut"]) {
    const pts = [1, 2, 4, 8].map((c) => [c, ev(ds, scaleTag(c))?.total_secs]).filter((p) => p[1]);
    if (pts.length < 2) continue;
    const [c0, t0] = pts[0];
    parts.push(`${NAMES[ds]}: ` + pts.map(([c, t]) => `${secs(t)} on ${c} core${c > 1 ? "s" : ""}`).join(", ") +
      ` (speed-up ${f((t0 * 1) / pts[pts.length - 1][1], 2)}x from ${c0} to ${pts[pts.length - 1][0]} cores)`);
  }
  if (!parts.length) return null;
  return figNo("scaling") + " shows strong scaling with the number of Spark task slots. " + parts.join("; ") + ". The M1 has four " +
    "performance and four efficiency cores and 8 GB of memory shared by the JVM, eight Python workers and the operating " +
    "system, so speed-up flattens beyond four cores; P = 8 partitions also bounds the useful parallelism of one superstep. " +
    "The same code runs unchanged on a multi-machine standalone cluster (Section 7.1).";
}

// --------------------------------------------------------------- 8.4 partitioning
function partitioning() {
  const rows = [];
  for (const ds of ["amazon", "dblp", "lj", "orkut"]) {
    for (const part of ["hash", "ldg"]) {
      const pm = PM(ds, part);
      if (!pm) continue;
      const tag = `spark_${part}_P8_R16_estimate_c4`;
      const l = lg(ds, tag), e = ev(ds, tag);
      const msg = l ? (l.iterations || []).reduce((a, i) => a + i.msg_bytes, 0) : null;
      rows.push([NAMES[ds], part.toUpperCase(), pct(pm.cut_fraction), f(pm.replication_factor, 2), f(pm.edge_balance, 2),
        mb(pm.halo_bytes_int32), msg !== null ? mb(msg) : "-", l ? mb(l.shuffle_bytes) : "-", e ? secs(e.total_secs) : "-"]);
    }
  }
  const lH = PM("lj", "hash"), lL = PM("lj", "ldg");
  const out = [
    H2("8.5 Partitioning and communication"),
    P("Table 8 compares hash and LDG partitioning with P = 8. *Replication* is (owned + ghost copies)/n, *halo* the data " +
      "an exact distributed triangle count would have to replicate (ghost-ghost adjacencies), *messages* the payload " +
      "D-LazyFox actually exchanged during the iterations and *shuffle* Spark's measured shuffle-write volume for the " +
      "whole run. " + (lH && lL ? `On LiveJournal LDG cuts ${pct(lL.cut_fraction)} of the edges against ${pct(lH.cut_fraction)} for hashing ` +
      `and lowers the replication factor from ${f(lH.replication_factor, 2)} to ${f(lL.replication_factor, 2)}. ` : "") +
      "Because only changed boundary nodes are exchanged, no adjacency list is ever shuffled" +
      "; LDG lowers the replication factor, and with it the number of mirrors that have to be updated."),
    tableCaption("Table 8. Partition quality and communication volume (P = 8)."),
    table(["Dataset", "Partitioner", "Edge cut", "Replication", "Edge balance", "Halo (exact)", "Messages", "Shuffle", "Time"],
      rows, [1150, 1050, 950, 1050, 1050, 1150, 1100, 1100, 1146], { size: 16, alignRight: [2, 3, 4, 5, 6, 7, 8] }),
  ];
  if (has("partitioning.png")) out.push(...figure(FIG("partitioning.png"), 6.4, figNo("partitioning") + ". Hash vs. LDG partitioning: edge cut, Spark shuffle volume and runtime."));
  return out;
}

// ------------------------------------------------------------ 8.5 triangle estimate
function triangles() {
  const rows = [];
  for (const ds of ORDER) {
    for (const [lab, t] of [["LDG", T(ds)], ["hash", TH(ds)]]) {
      if (!t) continue;
      rows.push([NAMES[ds], lab, pct(t.cut_fraction), pct(t.ghost_pair_fraction), pct(t.total_rel_error, 2), f(t.node_median_rel_error, 3),
        f(t.spearman_cc, 4), f(t.spearman_order, 4), mb(t.halo_bytes_exact_mode)]);
    }
  }
  const pairs = [];
  for (const ds of ["eu", "amazon", "dblp", "lj"]) {
    const a = ev(ds, ds === "eu" ? "local_ldg_P8_R986_estimate" : "local_ldg_P8_R16_estimate");
    const b = ev(ds, ds === "eu" ? "local_ldg_P8_R986_oracle" : "local_ldg_P8_R16_oracle");
    if (a && b) pairs.push(`${NAMES[ds]} F1 ${f(a.f1, 3)} vs. ${f(b.f1, 3)}`);
  }
  return [
    H2("8.6 Partition-aware triangle estimation"),
    P("Table 9 compares the partition-local estimate of Eq. (1) with exact counts. *Ghost pairs* is the share of neighbour " +
      "pairs that a partition cannot test locally; the error of the total triangle count, the median per-node relative " +
      "error, and Spearman's rank correlation of the clustering coefficient and of the resulting processing order measure " +
      "accuracy. Because LazyFox uses triangles only to order nodes, the rank correlation is what matters: it stays high " +
      "with LDG partitioning, while the exact alternative would have to replicate the halo listed in the last column. The " +
      "downstream effect on quality is small (estimate vs. exact order, local engine: " + (pairs.join("; ") || "n/a") + ")."),
    tableCaption("Table 9. Accuracy of partition-aware triangle estimation (P = 8) and the halo an exact count would need."),
    table(["Dataset", "Partitioner", "Edge cut", "Ghost pairs", "Total error", "Median node err.", "Spearman CC", "Spearman order", "Halo (exact)"],
      rows, [1150, 1050, 950, 1050, 1050, 1150, 1100, 1100, 1146], { size: 16, alignRight: [2, 3, 4, 5, 6, 7, 8] }),
  ];
}

// --------------------------------------------------------------------- 8.6 rounds
function rounds() {
  const rows = [];
  for (const ds of ["amazon", "dblp", "lj"]) {
    for (const R of [1, 4, 16, 64, 256]) {
      const e = ev(ds, `local_ldg_P8_R${R}_estimate`), l = lg(ds, `local_ldg_P8_R${R}_estimate`);
      if (!e) continue;
      rows.push([NAMES[ds], String(R), int(Math.floor(DS(ds).n / R)), String((l?.iterations || []).length), f(e.f1, 3), f(e.onmi_max, 3), secs(e.total_secs)]);
    }
  }
  if (!rows.length) return [];
  const out = [
    H2("8.7 Synchronisation granularity"),
    P("R, the number of rounds per iteration, sets LazyFox's queue size to n/R: a small R means few supersteps but many " +
      "simultaneous moves against a stale snapshot; a large R approaches sequential FOX. Table 10 and " + figNo("rounds") + " show that quality " +
      "is remarkably insensitive to R - LazyFox's observation that large queues barely hurt quality carries over to queues " +
      "of tens of thousands of nodes - while cost grows with the number of supersteps. R = 16 is a good default."),
    tableCaption("Table 10. Effect of rounds per iteration R (in-process engine, P = 8 LDG)."),
    table(["Dataset", "R", "Queue n/R", "Iterations", "F1", "ONMI max", "Time"], rows,
      [1500, 900, 1500, 1300, 1300, 1300, 1446], { size: 16, alignRight: [1, 2, 3, 4, 5, 6] }),
  ];
  if (has("rounds.png")) out.push(...figure(FIG("rounds.png"), 6.2, figNo("rounds") + ". Quality and runtime versus rounds per iteration R."));
  return out;
}

function convergence() {
  const out = [];
  if (has("convergence.png")) {
    out.push(H2("8.8 Convergence"),
      P(figNo("convergence") + " shows WCC-hat and the number of membership changes per iteration. As in LazyFox, the first iteration makes " +
        "most changes (mainly nodes copying themselves into a second community), and the objective converges within a " +
        "handful of iterations, after which fewer than 1 % of the nodes move."),
      ...figure(FIG("convergence.png"), 6.2, figNo("convergence") + ". WCC-hat (relative to its final value) and membership changes per iteration."));
  }
  return out;
}

function limitations() {
  return [
    "**Small hardware.** " + (clusterDs().length ? "Most measurements come from one 8 GB Apple M1 in Spark local mode; the cluster runs use two machines " +
      "over a wide-area network and only the smaller graphs, so speed-up on a cluster with a fast local network is not measured. "
      : "All measurements come from one 8 GB Apple M1 in Spark local mode. ") +
      (mainEv("orkut") ? "" : "Community detection on Orkut did not finish on Spark with this hardware. ") +
      (hasScaling() ? "" : "Strong scaling is not measured. ") +
      "Friendster (1.8 B edges, ~31 GB raw) does not fit the laptop's disk and memory and was not run.",
    "**No recovery from a lost executor.** `localCheckpoint` truncates the lineage but keeps the state only on its executor, so a " +
      "worker that dies ends a cluster run. Writing the state to reliable storage every few supersteps would fix this.",
    "**Driver-side preprocessing.** CSR construction and LDG partitioning run on the driver and need O(m) memory once; the " +
      "iterations themselves only keep O(n) arrays and the per-community sketches on the driver.",
    "**Spark overhead on small graphs.** Each LazyFox iteration costs 2R Spark supersteps (about 0.4-0.6 s each on the small graphs locally), so " +
      "for graphs below a few million edges the C++ LazyFox or the in-process engine is faster.",
    "**Estimated triangle order.** The partition-aware estimate changes the processing order slightly, so the result is no " +
      "longer identical to LazyFox (quality is unchanged in our tests); exact mode needs the halo.",
    "**Inherited model limits.** D-LazyFox optimises the same WCC-hat as FOX/LazyFox; it produces many small, overlapping " +
      "and sometimes duplicated communities, which limits ONMI on large social graphs, and it handles static, unweighted graphs only.",
  ];
}

function conclusion() {
  const b = largestRun();
  return [
    "We built D-LazyFox, a distributed, partition-aware implementation of the LazyFox overlapping community detection " +
      "algorithm on Apache Spark. Its supersteps reproduce LazyFox's decisions exactly, independently of the number of " +
      "partitions, while community sketches reduce move scoring from O(|C|) to O(deg) and partition-aware triangle " +
      "estimation removes the need to replicate a two-hop halo. " +
      (b ? `The largest graph processed end to end, ${NAMES[b.ds]} (${int(DS(b.ds).m)} edges), takes ${secs(b.e.total_secs)} on a single 8 GB laptop ` +
        `${b.how}, with average F1 ${f(b.e.f1, 2)}. ` : "") +
      (clusterDs().some(clusterIdentical) ? "The same code ran on a two-machine Spark cluster with identical results. " : "") +
      "This answers the research gap of the literature survey: a triangle-based, overlapping method that is not bound to the " +
      "memory of one machine and runs on a commodity big-data stack.",
    "Future work: (i) reliable checkpoints, and larger clusters on a fast network for " + (mainEv("orkut") ? "" : "Orkut and ") + "Friendster; (ii) move CSR construction " +
      "and partitioning into Spark so the driver needs only O(n) memory; (iii) incremental updates of k(y, C) to make late " +
      "iterations proportional to the number of moved nodes; (iv) dynamic graphs and weighted WCC as in FOX.",
  ];
}

module.exports = { abstract, lazyfoxCompareRow, datasetTable, correctness, quality, runtime, partitioning, triangles, rounds,
  convergence, limitations, conclusion, scaling, cluster, clusterDs, hasScaling, largestRun, figNo };
