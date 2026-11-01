from __future__ import annotations

import gzip, json, math, pickle, re, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
ENV = ROOT / "dataset/env/text_corpus"
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of and or in on at to for is are was were be been by with "
            "as it its this that from which who whom whose what when where how".split())


def toks(s: str) -> list:
    return [w for w in _WORD.findall((s or "").lower()) if w not in _STOP and len(w) > 1]


class BM25Index:

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.post = defaultdict(list)
        self.ids, self.title, self.text, self.len = [], [], [], []
        self.avg = 0.0

    def add(self, uid: str, title: str, body: str) -> None:
        i = len(self.ids)
        self.ids.append(uid); self.title.append(title); self.text.append(body[:600])
        tf = defaultdict(int)
        for w in toks(f"{title} {body}"):
            tf[w] += 1
        for w, c in tf.items():
            self.post[w].append((i, c))
        self.len.append(sum(tf.values()) or 1)

    def finalise(self) -> "BM25Index":
        n = len(self.ids)
        self.avg = sum(self.len) / max(n, 1)
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for w, p in self.post.items()}
        self.post = dict(self.post)
        return self

    def _by_title(self) -> dict:
        m = getattr(self, "_tmap", None)
        if m is None:
            m = defaultdict(list)
            for i, t in enumerate(self.title):
                m[" ".join(toks(t))].append(i)
            self._tmap = m = dict(m)
        return m

    def search(self, query: str, topk: int = 5) -> list:
        q = toks(query)
        if not q:
            return []
        score = defaultdict(float)
        for i in self._by_title().get(" ".join(q), ()):
            score[i] += 1e6
        for w in q:
            p = self.post.get(w)
            if not p:
                continue
            idf = self.idf.get(w, 0.0)
            for i, f in p:
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1))
                score[i] += idf * f * (self.k1 + 1) / denom
        best = sorted(score.items(), key=lambda kv: -kv[1])[:topk]
        return [{"ref": self.ids[i], "title": self.title[i], "text": self.text[i],
                 "score": round(s, 3)} for i, s in best]


def _cache(corpus: str) -> Path:
    return ENV / corpus / f"{corpus}_bm25.pkl"


def build_bcplus() -> BM25Index:
    import pandas as pd
    idx = BM25Index()
    for f in sorted((ENV / "bcplus/bcplus_corpus/data").glob("*.parquet")):
        d = pd.read_parquet(f, columns=["docid", "text"])
        for docid, text in zip(d.docid, d.text):
            t = str(text)
            title = ""
            m = re.search(r"^title:\s*(.+)$", t[:400], re.M)
            if m:
                title = m.group(1).strip()
            idx.add(str(docid), title, t)
        print(f"  [bcplus] {f.name} -> {len(idx.ids)} docs", flush=True)
    return idx.finalise()


def _wiki18_lines():
    import tarfile
    gz = ENV / "wiki18/wiki18_corpus/wiki-18.jsonl.gz"
    if tarfile.is_tarfile(gz):
        tf = tarfile.open(gz, "r:gz")
        m = next(x for x in tf if x.isfile() and x.name.endswith(".jsonl"))
        fh = tf.extractfile(m)
        for line in fh:
            yield line.decode("utf-8", "replace")
        tf.close()
    else:
        with gzip.open(gz, "rt", errors="replace") as fh:
            yield from fh


def build_wiki18(limit: int = 0) -> BM25Index:
    idx = BM25Index()
    seen = {}
    for n, line in enumerate(_wiki18_lines(), 1):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        c = str(r.get("contents") or r.get("text") or "")
        head, _, body = c.partition("\n")
        title = head.strip().strip('"').strip()
        if not title:
            continue
        if title in seen:
            continue
        seen[title] = 1
        idx.add(title, title, body)
        if n % 2000000 == 0:
            print(f"  [wiki18] {n/1e6:.0f}M passages -> {len(idx.ids)} articles", flush=True)
        if limit and n >= limit:
            break
    print(f"  [wiki18] {len(idx.ids)} unique articles", flush=True)
    return idx.finalise()


class _Unpickler(pickle.Unpickler):

    def find_class(self, module, name):
        if name in globals() and (module == "__main__"
                                  or module.split(".")[-1] == __name__.split(".")[-1]
                                  or module.startswith("omniplexrl")):
            return globals()[name]
        return super().find_class(module, name)


def load(corpus: str) -> BM25Index:
    p = _cache(corpus)
    if p.exists():
        with p.open("rb") as fh:
            return _Unpickler(fh).load()
    idx = build_bcplus() if corpus == "bcplus" else build_wiki18()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as fh:
        pickle.dump(idx, fh, protocol=4)
    return idx


if __name__ == "__main__":
    from omniplexrl.retrieval import text_bm25 as _m
    name = sys.argv[1]
    i = _m.load(name)
    print(f"{name}: {len(i.ids)} units, {len(i.post)} terms -> {_m._cache(name)}")
