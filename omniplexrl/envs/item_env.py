from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "dataset"
ENV = DATA / "env"

DOC_PAGE_MAX_PIXELS = 768 * 28 * 28
KB_IMAGE_MAX_PIXELS = 384 * 28 * 28
WATCH_MAX_PIXELS = 384 * 28 * 28
WATCH_MAX_SPAN = 180.0
WATCH_MAX_FRAMES = 16
WATCH_FPS = 1.0
WATCH_FRAME_WIDTH = 896
WATCH_CACHE = Path(os.environ.get("OMNIPLEXRL_WATCH_DIR") or (ROOT / ".cache/watch"))


def resolve(p) -> Path:
    q = Path(str(p))
    return q if q.is_absolute() else (DATA / q)


@dataclass
class Budget:
    max_calls: int = 8
    max_results: int = 5
    max_pages: int = 3
    max_text_chars: int = 1200
    max_pixels: int = DOC_PAGE_MAX_PIXELS


@dataclass
class Obs:
    text: str = ""
    images: list = field(default_factory=list)
    videos: list = field(default_factory=list)
    audios: list = field(default_factory=list)
    ok: bool = True

    @classmethod
    def err(cls, msg: str) -> "Obs":
        return cls(text=msg, ok=False)


_WORD = re.compile(r"[a-z0-9]+")


def _toks(s: str) -> list:
    return _WORD.findall((s or "").lower())


class BM25:

    def __init__(self, docs: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [_toks(d) for d in docs]
        self.n = len(self.docs)
        self.len = [len(d) for d in self.docs]
        self.avg = (sum(self.len) / self.n) if self.n else 0.0
        self.tf, df = [], {}
        for d in self.docs:
            c = {}
            for w in d:
                c[w] = c.get(w, 0) + 1
            self.tf.append(c)
            for w in c:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (self.n - v + 0.5) / (v + 0.5)) for w, v in df.items()}

    def top(self, query: str, k: int) -> list:
        q = _toks(query)
        if not self.n or not q:
            return []
        out = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w in q:
                f = tf.get(w)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1))
                s += self.idf.get(w, 0.0) * f * (self.k1 + 1) / denom
            if s > 0:
                out.append((s, i))
        out.sort(reverse=True)
        return out[:k]


class ItemEnv:

    env_type = ""

    def __init__(self, row: dict, budget: Budget | None = None):
        self.row = row
        self.budget = budget or Budget()
        self.spec = row.get("env_spec") or {}
        self.gold = row.get("evidence") or []
        self.touched: list = []
        self.calls = 0

    def tools(self) -> list:
        raise NotImplementedError

    def tool_names(self) -> list:
        return [t["function"]["name"] for t in self.tools()]

    def call(self, name: str, args: dict) -> Obs:
        if self.calls >= self.budget.max_calls:
            return Obs.err(f"Environment budget spent ({self.budget.max_calls} calls).")
        if name not in self.tool_names():
            return Obs.err(f"No tool named {name!r} in this environment. "
                           f"Available: {', '.join(self.tool_names())}.")
        self.calls += 1
        try:
            return self._call(name, args or {})
        except Exception as e:
            return Obs.err(f"{name} failed: {type(e).__name__}: {e}")

    def _call(self, name: str, args: dict) -> Obs:
        raise NotImplementedError

    def _touch(self, unit: dict) -> None:
        if unit not in self.touched:
            self.touched.append(unit)

    def recall(self) -> float:
        from omniplexrl.data.schema import recall
        return recall(self.touched, self.gold)

    def _clip(self, s: str) -> str:
        s = " ".join((s or "").split())
        n = self.budget.max_text_chars
        return s if len(s) <= n else s[:n] + " ..."


class DocPagesEnv(ItemEnv):

    env_type = "doc_pages"

    def __init__(self, row: dict, budget: Budget | None = None, root: Path | None = None):
        super().__init__(row, budget)
        self.suite = self.spec.get("suite", "")
        self.doc = self.spec.get("doc", "")
        self.root = Path(root or ENV) / "doc_pages" / self.suite / self.doc
        self.surfaced: list = []

        self._page_img = {}
        if self.root.is_dir():
            for f in self.root.glob(f"p*_{DOC_PAGE_MAX_PIXELS // 784}.jpg"):
                try:
                    self._page_img[int(f.stem.split("_")[0][1:])] = f
                except ValueError:
                    continue
            for f in self.root.glob("p*.png"):
                try:
                    n = int(f.stem[1:])
                except ValueError:
                    continue
                self._page_img.setdefault(n, f)
        self.n_pages = len(self._page_img) or int(self.spec.get("n_pages") or 0)

        self._text = {}
        tj = self.root / "text.jsonl"
        if tj.exists():
            for line in tj.open():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("text"):
                    self._text[int(r["page"])] = r["text"]
        self.searchable = len(self._text) > 0
        pages = sorted(self._text)
        self._bm25 = BM25([self._text[p] for p in pages]) if pages else None
        self._bm25_pages = pages

    def tools(self) -> list:
        from omniplexrl.agents.tool_spec import doc_tools
        return doc_tools(self.n_pages, self.searchable)

    def _call(self, name: str, args: dict) -> Obs:
        if name == "search_pages":
            return self._search_pages(str(args.get("query") or ""),
                                      int(args.get("topk") or self.budget.max_results))
        if name == "read_page":
            return self._read_page(args.get("pages"))
        return Obs.err(f"unknown tool {name}")

    def _search_pages(self, query: str, topk: int) -> Obs:
        if not query.strip():
            return Obs.err("search_pages needs a non-empty query.")
        if not self.searchable:
            return Obs.err(
                f"This document has no extractable text layer, so pages cannot be "
                f"searched. Use read_page to look at pages directly (1-{self.n_pages}).")
        topk = max(1, min(topk, self.budget.max_results))
        hits = self._bm25.top(query, topk)
        if not hits:
            return Obs.err(f"No page matched {query!r}. Try other wording, "
                           f"or read_page to look directly.")
        lines = []
        for score, i in hits:
            p = self._bm25_pages[i]
            self.surfaced.append({"kind": "page", "ref": p})
            lines.append(f"[page {p}]")
        lines.append("Use read_page on the pages that look right to see them.")
        return Obs(text="\n".join(lines))

    def _read_page(self, pages) -> Obs:
        if isinstance(pages, (int, str)):
            pages = [pages]
        if not isinstance(pages, (list, tuple)) or not pages:
            return Obs.err("read_page needs `pages`: a list of page numbers, e.g. [12, 13].")
        want, bad = [], []
        for p in pages[: self.budget.max_pages]:
            try:
                n = int(p)
            except (TypeError, ValueError):
                bad.append(str(p)); continue
            (want if n in self._page_img else bad).append(n)
        if not want:
            return Obs.err(f"No such page: {bad}. This document has pages 1-{self.n_pages}.")
        imgs = []
        for n in want:
            self._touch({"kind": "page", "ref": n})
            imgs.append({"type": "image", "path": str(self._page_img[n]),
                         "max_pixels": self.budget.max_pixels, "page": n})
        note = f" (no such page: {bad})" if bad else ""
        return Obs(text=f"Page {', '.join(str(n) for n in want)} of {self.n_pages}.{note}",
                   images=imgs)


class AVStreamEnv(ItemEnv):

    env_type = "av_stream"

    def __init__(self, row: dict, budget: Budget | None = None, workdir=None):
        super().__init__(row, budget)
        self.video = self.audio = None
        self._workdir = Path(workdir) if workdir else None
        self._tmp = None
        self.duration = float(self.spec.get("duration") or 0.0)
        for m in (row.get("env_preview") or []):
            if m.get("type") == "video" and self.video is None:
                v = m.get("video") or m.get("path")
                self.video = str(resolve(v)) if v else None
                self.duration = float(m.get("duration") or self.duration)
            elif m.get("type") == "audio" and self.audio is None:
                a = m.get("path")
                self.audio = str(resolve(a)) if a else None

    def tools(self) -> list:
        from omniplexrl.agents.tool_spec import watch_tool
        return watch_tool()

    def _call(self, name: str, args: dict) -> Obs:
        if name != "watch":
            return Obs.err(f"unknown tool {name}")
        return self._watch(args.get("start"), args.get("end"))

    def _watch(self, start, end) -> Obs:
        if self.video is None and self.audio is None:
            return Obs.err("This episode has no stream to watch.")
        try:
            t0, t1 = float(start), float(end)
        except (TypeError, ValueError):
            return Obs.err("watch needs numeric `start` and `end`, in seconds.")
        if t1 <= t0:
            return Obs.err("watch needs end > start.")
        dur = self.duration or t1
        t0 = max(0.0, min(t0, dur))
        t1 = max(t0 + 0.5, min(t1, dur))
        clamped = ""
        if t1 - t0 > WATCH_MAX_SPAN:
            t1 = t0 + WATCH_MAX_SPAN
            clamped = f" (clamped to {WATCH_MAX_SPAN:.0f}s)"

        obs = Obs(text=f"Watching {t0:.1f}s-{t1:.1f}s of {dur:.1f}s.{clamped}")
        span = t1 - t0
        if self.video:
            fps = min(WATCH_FPS, WATCH_MAX_FRAMES / span) if span > 0 else WATCH_FPS
            fps = max(fps, 2.0 / span) if span > 0 else fps
            frames = self._cut_frames(t0, span, fps)
            if frames:
                obs.videos.append({"type": "video", "video": frames,
                                   "max_pixels": WATCH_MAX_PIXELS,
                                   "t0": t0, "t1": t1})
            else:
                obs.text += " Frames could not be decoded for this interval."
        if self.audio:
            clip = self._cut_audio(t0, span)
            obs.audios.append({"type": "audio", "path": clip or self.audio,
                               "start": 0.0 if clip else t0,
                               "end": span if clip else t1})
        mod = "both" if (self.video and self.audio) else ("video" if self.video else "audio")
        self._touch({"kind": "span", "t0": t0, "t1": t1, "modality": mod})
        return obs

    def _dir(self) -> Path:
        if self._workdir is None:
            import tempfile
            if self._tmp is None:
                WATCH_CACHE.mkdir(parents=True, exist_ok=True)
                self._tmp = tempfile.TemporaryDirectory(prefix="ep_", dir=str(WATCH_CACHE))
            self._workdir = Path(self._tmp.name)
        self._workdir.mkdir(parents=True, exist_ok=True)
        return self._workdir

    def close(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None
            self._workdir = None

    def _cut_frames(self, t0: float, span: float, fps: float) -> list:
        import shutil, subprocess
        if shutil.which("ffmpeg") is None:
            return []
        out = self._dir() / f"w_{int(t0 * 1000)}_{int(span * 1000)}"
        if not out.is_dir() or not any(out.glob("f_*.jpg")):
            out.mkdir(parents=True, exist_ok=True)
            cmd = ["ffmpeg", "-nostdin", "-loglevel", "error",
                   "-ss", f"{t0:.3f}", "-t", f"{span:.3f}", "-i", str(self.video),
                   "-vf", f"fps={fps:.6f},scale='min(iw,{WATCH_FRAME_WIDTH})':-2",
                   "-f", "image2", str(out / "f_%04d.jpg"), "-y"]
            try:
                subprocess.run(cmd, check=True, timeout=180, capture_output=True)
            except Exception:
                return []
        frames = sorted(str(p) for p in out.glob("f_*.jpg"))
        if len(frames) == 1:
            frames = frames * 2
        elif len(frames) % 2:
            frames = frames[:-1]
        return frames

    def _cut_audio(self, t0: float, span: float):
        import shutil, subprocess
        if shutil.which("ffmpeg") is None or not self.audio:
            return None
        out = self._dir() / f"a_{int(t0 * 1000)}_{int(span * 1000)}.wav"
        if out.exists():
            return str(out)
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error",
               "-ss", f"{t0:.3f}", "-t", f"{span:.3f}", "-i", str(self.audio),
               "-ac", "1", "-ar", "16000", str(out), "-y"]
        try:
            subprocess.run(cmd, check=True, timeout=120, capture_output=True)
        except Exception:
            return None
        return str(out) if out.exists() else None


_BACKENDS: dict = {}


def register_backend(env_id: str, backend) -> None:
    _BACKENDS[env_id] = backend


def clear_backends() -> None:
    _BACKENDS.clear()


def get_backend(env_id: str):
    if env_id in _BACKENDS:
        return _BACKENDS[env_id]
    b = _build_backend(env_id)
    _BACKENDS[env_id] = b
    return b


def _build_backend(env_id: str):
    if env_id in ("evqa", "infoseek"):
        from omniplexrl.retrieval.kb_clip import ClipKBRetriever, KBImages
        return KBImages(env_id, ClipKBRetriever(env_id))
    raise RuntimeError(f"No backend for env_id {env_id!r}.")


class _CorpusEnv(ItemEnv):

    hit_kind = ""

    def __init__(self, row: dict, budget: Budget | None = None, backend=None):
        super().__init__(row, budget)
        self.env_id = row.get("env_id") or ""
        self._backend = backend

    @property
    def backend(self):
        if self._backend is None:
            self._backend = get_backend(self.env_id)
        return self._backend

    def _call(self, name: str, args: dict) -> Obs:
        topk = max(1, min(int(args.get("topk") or self.budget.max_results),
                          self.budget.max_results))
        if name == "search_by_image":
            img = self._question_image()
            if img is None:
                return Obs.err("This question carries no image to look up.")
            fn = getattr(self.backend, "search_by_image", None)
            if fn is None:
                return Obs.err("This knowledge base cannot be searched by image.")
            return self._render(fn(img, topk), "<the question's image>")
        if name != "search":
            return Obs.err(f"unknown tool {name}")
        q = str(args.get("query") or "")
        if not q.strip():
            return Obs.err("search needs a non-empty query.")
        return self._render(self.backend.search(q, topk), q)

    def _render(self, hits: list, query: str) -> Obs:
        raise NotImplementedError


class TextCorpusEnv(_CorpusEnv):

    env_type = "text_corpus"
    KIND = {"bcplus": "doc", "wiki18": "passage"}

    def tools(self) -> list:
        from omniplexrl.agents.tool_spec import corpus_search_tool
        return corpus_search_tool(multimodal=False)

    def _render(self, hits: list, query: str) -> Obs:
        if not hits:
            return Obs.err(f"Nothing retrieved for {query!r}.")
        kind = self.KIND.get(self.env_id, "passage")
        lines = []
        for h in hits:
            ref = h.get("ref")
            self._touch({"kind": kind, "ref": str(ref)})
            title = h.get("title") or ""
            lines.append(f"[{ref}] {title}\n{self._clip(h.get('text'))}")
        return Obs(text="\n\n".join(lines))


class MMKBEnv(_CorpusEnv):

    env_type = "mm_kb"

    def __init__(self, row: dict, budget: Budget | None = None, backend=None):
        super().__init__(row, budget, backend)
        self.budget.max_pixels = min(self.budget.max_pixels, KB_IMAGE_MAX_PIXELS)

    def tools(self) -> list:
        from omniplexrl.agents.tool_spec import corpus_search_tool, kb_image_search_tool
        t = corpus_search_tool(multimodal=True)
        if self._question_image() is not None:
            t = kb_image_search_tool() + t
        return t

    def _question_image(self):
        blobs = self.row.get("question_images")
        if blobs is not None and len(blobs):
            if isinstance(blobs[0], int):
                return bytes(blobs)
            return bytes(blobs[0])
        for m in (self.row.get("question_media") or []):
            if m.get("type") == "image" and m.get("path"):
                p = resolve(m["path"])
                if p.exists():
                    return p
        return None

    def _render(self, hits: list, query: str) -> Obs:
        if not hits:
            return Obs.err(f"Nothing retrieved for {query!r}.")
        lines, imgs = [], []
        for h in hits:
            ref = h.get("ref")
            self._touch({"kind": "kb_entry", "ref": str(ref)})
            title = h.get("title") or ""
            img = h.get("image")
            if img and Path(img).exists():
                imgs.append({"type": "image", "path": str(img),
                             "max_pixels": self.budget.max_pixels, "ref": str(ref)})
                lines.append(f"[{title}] (image below)\n{self._clip(h.get('text'))}")
            else:
                lines.append(f"[{title}] (no image on file)\n{self._clip(h.get('text'))}")
        return Obs(text="\n\n".join(lines), images=imgs)


_ENVS = {e.env_type: e for e in (TextCorpusEnv, MMKBEnv, DocPagesEnv, AVStreamEnv)}


def open_env(row, budget: Budget | None = None, **kw) -> ItemEnv:
    r = _as_dict(row)
    et = r.get("env_type") or ""
    cls = _ENVS.get(et)
    if cls is None:
        raise ValueError(f"row {r.get('qid')!r} has env_type {et!r}; "
                         f"expected one of {sorted(_ENVS)}")
    return cls(r, budget, **kw)


def _as_dict(row) -> dict:
    from omniplexrl.data.schema import NESTED_COLUMNS
    r = dict(row) if not isinstance(row, dict) else dict(row)
    for c in NESTED_COLUMNS:
        v = r.get(c)
        if isinstance(v, str):
            try:
                r[c] = json.loads(v)
            except json.JSONDecodeError:
                r[c] = [] if c != "env_spec" else {}
    for c in ("question_images", "answer_aliases", "modalities_required"):
        v = r.get(c)
        if isinstance(v, (bytes, bytearray)):
            r[c] = [bytes(v)]
        elif v is not None and not isinstance(v, (list, tuple)):
            r[c] = list(v)
    return r
