#!/usr/bin/env python3
from __future__ import annotations
import argparse, collections, glob, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "omniplexrl")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", help="e.g. direct")
    a = ap.parse_args()
    from omniplexrl.eval.record import Run, RESULTS
    files = sorted(glob.glob(str(RESULTS / f"_shard_{a.pattern}_*.json")))
    if not files:
        print(f"no shards for {a.pattern!r}"); return 1
    docs = [json.loads(Path(f).read_text()) for f in files]
    head = dict(docs[0]["run"]); head.pop("shard", None); head["shards"] = len(docs)

    class _I:
        def __init__(s, d): s.__dict__.update(d)
        def to_json(s): return s.__dict__

    run = Run.__new__(Run); run.header = head
    run.items = sorted((_I(x) for d in docs for x in d["items"]), key=lambda x: x.qid)
    p = run.write()
    print(f"[merge] {len(run.items)} rows from {len(docs)} shards -> {p}")

    cap = head.get("decode", {}).get("max_new_tokens")
    items = [x.__dict__ for x in run.items]
    trunc = sum(1 for x in items
                if any(s.get("tokens") == cap for s in x["trace"] if s["actor"] == "assistant"))
    empty = sum(1 for x in items if not str(x["prediction"].get("raw", "")).strip())
    mods = {}
    for x in items:
        seen = set()
        for st in x["trace"]:
            for m in (st.get("context", {}) or {}).get("media", []) or []:
                seen.add(m.get("type"))
        mods.setdefault(x["group"], collections.Counter()).update(seen or {"none"})
    print(f"[check] truncated at cap({cap}): {trunc}/{len(items)} "
          f"({100*trunc/max(len(items),1):.0f}%)" + ("  <-- HIGH" if trunc > 0.1*len(items) else ""))
    print(f"[check] empty answers: {empty}" + ("  <-- NONZERO" if empty else ""))
    for g, c in sorted(mods.items()):
        print(f"[check] {g:5s} modalities in context: {dict(c)}")
    s = json.loads(p.read_text())["summary"]
    for k, v in s["by_suite"].items():
        rc = f"  recall={v['recall']:5.1f}" if v.get("recall") is not None else ""
        print(f"  {k:16s} n={v['n']:4d}  score={v['score']:5.1f}  em={v['em']:5.1f}{rc}"
              + (f"  errors={v['errors']}" if v.get("errors") else ""))
    print("by_group:", s["by_group"], "\nall:", s["all"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
