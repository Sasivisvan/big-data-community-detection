"""Write REPORT.md for one machine's runs (called by run_big.sh, can be run alone).

    python experiments/big_report.py results/machines/<name> [--require dblp]

Compares every run with the reference in experiments/reference.json (measured on the 8 GB
M1 Mac) and with the local engine on the same machine. Communities do not depend on the
engine or the number of cores, so those runs must give identical covers.
With --require the exit code is 1 unless the 4-core Spark run of that dataset is correct.
"""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN, LOCAL = "spark_ldg_P8_R16_estimate_c4", "local_ldg_P8_R16_estimate"


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else {}


def same_answer(log, ref):
    """(ok, text) for a run that has to reproduce ``ref``."""
    if log.get("cover_sha256") and log["cover_sha256"] == ref.get("cover_sha256"):
        return True, "identical"
    dw = abs(log["final_wcc"] - ref["final_wcc"]) / ref["final_wcc"]
    if dw < 1e-9 and log["communities"] == ref["communities"]:
        return True, "same count and WCC" + (" (file hash differs)" if log.get("cover_sha256") else "")
    txt = f"communities {log['communities']:,} vs {ref['communities']:,}, WCC differs by {dw:.1e}"
    return False, "DIFFERENT: " + txt


def add_lazyfox_agreement(out, ds, runs):
    """LazyFox runs last, so the Spark run was evaluated without it: fill that in now."""
    from bd34 import graph_io as io
    from bd34 import metrics as M
    from bd34.cli import DATA
    lf = sorted((DATA / "outputs" / ds).glob("lazyfox_*.cmty.dense.txt"))
    cover = DATA / "outputs" / ds / f"{MAIN}.cmty.txt"
    e = runs.get(MAIN, {}).get("eval")
    if not lf or not cover.exists() or not e or "agreement_with_lazyfox" in e:
        return
    import numpy as np
    ids = np.load(DATA / "processed" / ds / "node_ids.npy")
    a = io.read_communities(cover, ids)
    b = [c for c in io.read_communities(lf[-1]) if len(c) >= 2]
    e["agreement_with_lazyfox"] = dict(M.onmi(a, b).as_dict(), f1=M.avg_f1(a, b)["f1"])
    e["lazyfox_reference"] = lf[-1].name
    (out / "runs" / ds / MAIN / "eval.json").write_text(json.dumps(e, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--require")
    a = ap.parse_args()
    out, ref = a.out, load(HERE / "reference.json")
    runs = {}
    for ev in sorted(out.glob("runs/*/*/eval.json")):
        runs.setdefault(ev.parent.parent.name, {})[ev.parent.name] = {"eval": load(ev), "log": load(ev.parent / "log.json")}
    for ds in runs:
        add_lazyfox_agreement(out, ds, runs[ds])

    L = [f"# Runs on `{out.name}`", "", "Written by `experiments/big_report.py`; do not edit by hand.", ""]
    mt = out / "logs" / "machine.txt"
    if mt.exists():
        L += ["```", mt.read_text().strip(), "```", ""]

    L += ["## Results", "", "| Dataset | Run | Time (min) | Iter | Communities | F1 | ONMI max | ONMI LFK | LazyFox ONMI | Same communities as |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    ok_main = {}
    for ds in ("eu", "amazon", "dblp", "lj", "orkut"):
        for tag, r in runs.get(ds, {}).items():
            e, lg = r["eval"], r["log"]
            check = "not comparable"
            if re.fullmatch(r"(spark|local)_ldg_P8_R16_estimate(_c\d+)?", tag):
                own = runs[ds].get(LOCAL, {}).get("log")
                if ref.get(ds, {}).get("cover_sha256"):
                    good, txt = same_answer(lg, ref[ds])
                    check = f"Mac reference: {txt}"
                    ok_main[(ds, tag)] = good
                elif own and tag != LOCAL:
                    good, txt = same_answer(lg, own)
                    check = f"local engine here: {txt}"
                else:
                    check = "no reference"
            ag = e.get("agreement_with_lazyfox", {}).get("onmi_max")
            L.append(f"| {ds} | `{tag}` | {e['total_secs'] / 60:.1f} | {len(lg.get('iterations', [])) or e.get('iterations', '')} | "
                     f"{e['communities']:,} | {e['f1']:.4f} | {e['onmi_max']:.4f} | {e['onmi_lfk']:.4f} | "
                     f"{'' if ag is None else f'{ag:.4f}'} | {check} |")

    for ds in ("lj", "orkut"):
        pts = sorted((int(t.rsplit("_c", 1)[1]), r["eval"]["total_secs"]) for t, r in runs.get(ds, {}).items()
                     if t.startswith("spark_ldg_P8_R16_estimate_c"))
        if len(pts) > 1:
            c0, t0 = pts[0]
            L += ["", f"## Strong scaling, {ds}", "", f"| Cores | Time (min) | Speed-up vs {c0} core(s) |", "|---|---|---|"]
            L += [f"| {c} | {t / 60:.1f} | {t0 / t:.2f} |" for c, t in pts]

    steps = out / "logs" / "steps.tsv"
    if steps.exists():
        L += ["", "## Steps", "", "| Step | Status | Time (s) | Log |", "|---|---|---|---|"]
        failed = []
        for line in steps.read_text().splitlines():
            name, status, secs, log = line.split("\t")
            L.append(f"| {name} | {status} | {secs} | `{Path(log).name}` |")
            if status != "ok":
                failed.append((name, Path(log)))
        for name, log in failed:
            txt = log.read_text(errors="replace").splitlines() if log.exists() else []
            prog = [l for l in txt if re.match(r"\[(triangles|init|iter)", l)]
            errs = [l for l in txt if re.search(r"ERROR|Error:|Exception:|Killed|Fatal Python|OutOfMemory", l)]
            L += ["", f"### Failure: {name} (`{log.name}`)", "", "Progress before it failed, then the first and last errors:", "", "```"]
            L += [l[:300] for l in (prog[-4:] or ["(no progress lines)"]) + ["..."] + errs[:4] + ["..."] + errs[-3:]] + ["```"]
    (out / "REPORT.md").write_text("\n".join(L) + "\n")
    print("wrote", out / "REPORT.md")
    bad = [f"{d}/{t}" for (d, t), good in ok_main.items() if not good]
    if bad:
        print("WARNING: not the same communities as the reference:", ", ".join(bad))
    if a.require and not ok_main.get((a.require, MAIN)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
