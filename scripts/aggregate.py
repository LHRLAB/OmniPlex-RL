#!/usr/bin/env python3
"""Per-suite token F1 and Avg. All for OmniPlex-RL.

Reads the merged results written by scripts/eval.sh (results/<tag>_<run>__eval__<time>.json, one per
run of eval.sh: main, bcplus, evqa, worldsense, dailyomni, ovbench) and prints the 12 suites in a
fixed order, the group averages and Avg. All. A suite's score is 100 x the mean item F1; every average
is the plain mean over its suites (Avg. All: the 12 suites, not the mean of the three groups).
Several tags (e.g. three evaluation runs) give mean +/- half-range over runs.

Usage: python scripts/aggregate.py <tag> [<tag> ...] [--results results/]
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ("main", "bcplus", "evqa", "worldsense", "dailyomni", "ovbench")  # run names in scripts/eval.sh
# (source in eval.parquet, display name, group), in print order
SUITES = [
    ("bcplus", "BC-Plus", "Text"), ("hotpotqa", "HotpotQA", "Text"), ("musique", "MuSiQue", "Text"),
    ("evqa", "E-VQA", "MM"), ("infoseek", "InfoSeek", "MM"),
    ("longdocurl", "LongDocURL", "MM"), ("mmlongbench", "MMLB-Doc", "MM"),
    ("omnivideobench", "OVBench", "Omni"), ("daily_omni", "Daily-Omni", "Omni"),
    ("finevideo", "FineVideo", "Omni"), ("lvomnibench", "LVOBench", "Omni"),
    ("worldsense", "WorldSense", "Omni"),
]
GROUPS = ("Text", "MM", "Omni")


def load_tag(results: Path, tag: str) -> dict:
    """{source: (score, n)} from the latest merged file of each run of this tag."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", tag).strip("-")  # as Run.write names files
    scores, stamps = {}, {}
    for run in RUNS:
        pat = re.compile(rf"^{re.escape(f'{safe}_{run}')}__eval__(\d{{8}}-\d{{6}})\.json$")
        hits = sorted((m.group(1), p) for p in results.glob("*.json") if (m := pat.match(p.name)))
        if not hits:
            continue
        stamp, path = hits[-1]
        by_src = {}
        for it in json.loads(path.read_text())["items"]:
            by_src.setdefault(it["source"], []).append(float((it.get("score") or {}).get("value", 0.0)))
        for src, v in by_src.items():
            if src not in stamps or stamp > stamps[src]:  # if several runs cover a suite, the most recent is used
                scores[src], stamps[src] = (100 * sum(v) / len(v), len(v)), stamp
    return scores


def fmt(vals: list) -> str:
    if not vals:
        return "n/a"
    m = sum(vals) / len(vals)
    return f"{m:5.1f}" + (f" ± {(max(vals) - min(vals)) / 2:.1f}" if len(vals) > 1 else "")


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniPlex-RL: per-suite scores and Avg. All")
    ap.add_argument("tags", nargs="+", help="eval.sh tag(s); several = several evaluation runs")
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    runs = [load_tag(Path(a.results), t) for t in a.tags]
    if not any(runs):
        print(f"[aggregate] no results for {a.tags} in {a.results}")
        return 1

    print(f"[aggregate] token F1 (%), tags: {', '.join(a.tags)}")
    missing = []
    for src, name, _ in SUITES:
        have = [r[src] for r in runs if src in r]
        ns = sorted({n for _, n in have})
        note = "" if len(have) == len(runs) else f"  ({len(have)}/{len(runs)} runs)"
        if not have:
            missing.append(name)
        print(f"  {name:12s} {fmt([s for s, _ in have]):>12s}  n={','.join(map(str, ns)) or '-'}{note}")

    def avg(group=None) -> str:
        keys = [s for s, _, g in SUITES if group in (None, g)]
        full = [sum(r[k][0] for k in keys) / len(keys) for r in runs if all(k in r for k in keys)]
        if len(full) == len(runs):
            return fmt(full)
        parts = [r[k][0] for r in runs for k in keys if k in r]
        part = f"; mean of available = {sum(parts) / len(parts):.1f}" if parts else ""
        return f"n/a (incomplete: {len(full)}/{len(runs)} runs have all {len(keys)} suites{part})"

    print("  " + "-" * 40)
    for g in GROUPS:
        print(f"  {'Avg. ' + g:12s} {avg(g)}")
    print(f"  {'Avg. All':12s} {avg()}")
    if missing:
        print(f"[aggregate] Avg. All incomplete, missing suites: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
