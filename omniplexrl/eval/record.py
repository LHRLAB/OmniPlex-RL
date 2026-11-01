from __future__ import annotations

import hashlib, json, os, platform, re, socket, subprocess, time
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
SCHEMA_VERSION = 1


def _git() -> dict:
    def run(*a):
        try:
            return subprocess.run(a, cwd=ROOT, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("git", "rev-parse", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain"))}


def file_sha256(p, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def media_desc(m: dict, tokens: int | None = None) -> dict:
    d = {"type": m.get("type", "image")}
    for k in ("mime", "width", "height", "sha1",
              "kind", "ref", "source", "path",
              "t0", "t1", "nframes", "fps", "modality"):
        if m.get(k) is not None:
            d[k] = m[k]
    if m.get("max_pixels"):
        d["tokens"] = int(m["max_pixels"]) // 784
    if tokens is not None:
        d["tokens"] = tokens
    return d


@dataclass
class Step:
    i: int
    actor: str
    text: str = ""
    media: list = field(default_factory=list)
    withheld: list = field(default_factory=list)
    tool: str = ""
    args: dict = field(default_factory=dict)
    ok: bool = True
    tokens: int = 0
    latency_ms: int = 0

    def to_json(self) -> dict:
        d = {"i": self.i, "actor": self.actor, "tokens": self.tokens}
        if self.actor in ("assistant", "memory"):
            d["text"] = self.text
            if self.latency_ms:
                d["latency_ms"] = self.latency_ms
        else:
            d["context"] = {"text": self.text, "media": self.media}
        if self.withheld:
            d["withheld"] = self.withheld
        if self.tool:
            d.update({"tool": self.tool, "args": self.args, "ok": self.ok})
        return d


@dataclass
class Item:
    qid: str
    source: str
    group: str
    in_distribution: bool
    question: str
    question_media: list
    gold: dict
    env: dict
    trace: list = field(default_factory=list)
    prediction: dict = field(default_factory=dict)
    score: dict = field(default_factory=dict)
    interaction: dict = field(default_factory=dict)
    error: str | None = None

    def to_json(self) -> dict:
        d = asdict(self)
        d["trace"] = [s.to_json() if isinstance(s, Step) else s for s in self.trace]
        return d


class Run:
    def __init__(self, method: str, model: dict, decode: dict, budget: dict,
                 split: str, data_path, variant: str | None = None, extra: dict | None = None):
        self.header = {
            "schema_version": SCHEMA_VERSION,
            "method": method, "variant": variant,
            "model": model, "decode": decode, "budget": budget,
            "dataset": {"split": split, "path": str(Path(data_path).resolve().relative_to(ROOT)),
                        "sha256": file_sha256(data_path)},
            "code": {**_git(), "scorer": "omniplexrl.eval.answer_extract.score"},
            "platform": platform.platform(),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **(extra or {}),
        }
        self.items: list = []

    def add(self, item: Item) -> None:
        self.items.append(item)

    def summarise(self) -> dict:
        import collections
        by_suite, by_group = {}, collections.defaultdict(list)
        for it in self.items:
            by_suite.setdefault(it.source, []).append(it)
        out = {"by_suite": {}, "by_group": {}, "all": {}}
        for s, rows in sorted(by_suite.items()):
            v = [r.score.get("value", 0.0) for r in rows]
            em = [1.0 if r.score.get("em") else 0.0 for r in rows]
            rec = [r.interaction.get("recall") for r in rows
                   if r.interaction.get("recall") is not None]
            out["by_suite"][s] = {
                "n": len(rows), "score": round(100 * sum(v) / len(v), 1),
                "em": round(100 * sum(em) / len(em), 1),
                "recall": round(100 * sum(rec) / len(rec), 1) if rec else None,
                "errors": sum(1 for r in rows if r.error),
            }
            by_group[rows[0].group].append(s)
        for g, suites in by_group.items():
            out["by_group"][g] = round(
                sum(out["by_suite"][s]["score"] for s in suites) / len(suites), 1)
        def _m(key, default=0.0):
            vals = [float(r.interaction.get(key, default) or 0.0) for r in self.items]
            return round(sum(vals) / max(len(vals), 1), 2)

        def _frac(key):
            vals = [1.0 for r in self.items if float(r.interaction.get(key, 0) or 0) > 0]
            return round(100 * len(vals) / max(len(self.items), 1), 1)

        out["engagement"] = {
            "calls_mean": _m("calls"), "calls_any_pct": _frac("calls"),
            "folds_mean": _m("folds"), "folds_any_pct": _frac("folds"),
            "segments_mean": _m("segments"),
            "kg_units_mean": _m("kg_units"),
            "reopen_addresses_mean": _m("reopen_addresses"),
            "ctx_tokens_at_answer_mean": _m("ctx_tokens_at_answer"),
            "window_hit_pct": _frac("window_hit"),
            "evidence_notes_mean": _m("evidence_notes"),
        }
        allv = [r.score.get("value", 0.0) for r in self.items]
        out["all"] = {"n": len(self.items),
                      "score": round(100 * sum(allv) / max(len(allv), 1), 1),
                      "suite_mean": round(
                          sum(v["score"] for v in out["by_suite"].values())
                          / max(len(out["by_suite"]), 1), 1)}
        return out

    CONTRACT = {"budget": {"max_calls": 8, "max_turns": 16},
                "decode": {"temperature": 0.7, "max_new_tokens": 320,
                           "max_model_len": 8192}}

    def check_contract(self) -> list:
        bad = []
        contract = {k: dict(v) for k, v in self.CONTRACT.items()}
        if os.environ.get("OMNIPLEXRL_GREEDY_EVAL", "1") == "1":  # greedy default: only the temperature differs
            contract["decode"]["temperature"] = 0.0
        for section, expected in contract.items():
            got = self.header.get(section) or {}
            for k, v in expected.items():
                if k in got and got[k] != v:
                    bad.append(f"{section}.{k}={got[k]!r} (contract: {v!r})")
        return bad

    def write(self, path=None) -> Path:
        bad = self.check_contract()
        if bad and os.environ.get("ALLOW_NONSTANDARD_EVAL", "0") != "1":
            raise SystemExit(
                "[record] refusing to write a row evaluated off-contract: "
                + "; ".join(bad)
                + "\nRe-run under the shared setting, or set ALLOW_NONSTANDARD_EVAL=1 "
                  "and say so in the caption.")
        self.header["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", self.header["method"]).strip("-")
        name = f"{safe}__{self.header['dataset']['split']}__" \
               f"{time.strftime('%Y%m%d-%H%M%S')}.json"
        p = Path(path) if path else RESULTS / name
        p.parent.mkdir(parents=True, exist_ok=True)
        doc = {"run": self.header, "summary": self.summarise(),
               "items": [i.to_json() for i in self.items]}
        p.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
        return p
