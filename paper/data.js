// Loads results/summary.json and exposes the numbers the documents quote.
const fs = require("fs");
const path = require("path");
const { execSync } = require("child_process");

const ROOT = path.resolve(__dirname, "..");
const S = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "summary.json"), "utf8"));
const NAMES = { eu: "Eu-core", amazon: "Amazon", dblp: "DBLP", lj: "LiveJournal", orkut: "Orkut" };
const ORDER = ["eu", "amazon", "dblp", "lj", "orkut"];
const MAIN = "spark_ldg_P8_R16_estimate_c4";

const runs = (ds) => (S.runs || {})[ds] || {};
const run = (ds, tag) => runs(ds)[tag];
const ev = (ds, tag) => (run(ds, tag) || {}).eval;
const lg = (ds, tag) => (run(ds, tag) || {}).log;
const lfTag = (ds) => Object.keys(runs(ds)).find((t) => t.startsWith("lazyfox_"));
const lf = (ds) => ev(ds, lfTag(ds));

const f = (x, k = 3) => (x === undefined || x === null || Number.isNaN(x) ? "n/a" : Number(x).toFixed(k));
const pct = (x, k = 1) => (x === undefined || x === null ? "n/a" : (100 * x).toFixed(k) + " %");
const int = (x) => (x === undefined || x === null ? "n/a" : Math.round(x).toLocaleString("en-US"));
const secs = (s) => (s === undefined || s === null ? "n/a" : s >= 3600 ? (s / 3600).toFixed(2) + " h"
  : s >= 120 ? (s / 60).toFixed(1) + " min" : s.toFixed(1) + " s");
const mb = (b) => (b === undefined || b === null || b < 0 ? "n/a" : b >= 1e9 ? (b / 1e9).toFixed(2) + " GB" : (b / 1e6).toFixed(1) + " MB");

function git(cmd) {
  try { return execSync(`git ${cmd}`, { cwd: ROOT }).toString().trim(); } catch (e) { return "n/a"; }
}
const COMMIT = process.env.BD34_COMMIT || git("rev-parse HEAD");
const REPO = "https://github.com/Sasivisvan/big-data-community-detection";

function machine() {
  for (const ds of ORDER) for (const t of Object.keys(runs(ds))) {
    const m = (lg(ds, t) || {}).machine || (ev(ds, t) || {}).machine;
    if (m) return m;
  }
  return {};
}

module.exports = { S, ROOT, NAMES, ORDER, MAIN, runs, run, ev, lg, lfTag, lf, f, pct, int, secs, mb, COMMIT, REPO, machine };
