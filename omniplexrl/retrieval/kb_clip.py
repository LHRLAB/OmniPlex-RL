from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent.parent / "dataset"
IDX = BASE / "env/mm_kb"
KB_FILE = {"evqa": "encyclopedic_kb_wiki.json", "infoseek": "wiki_100_dict_v4.json"}


def _idx_dir(which: str) -> Path:
    return IDX / which


def _kb_json(which: str) -> Path:
    return IDX / which / KB_FILE[which]


def pick_device(want: str | None = None, need_bytes: int = 0) -> str:
    if want and want != "auto":
        return want
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                free, _total = torch.cuda.mem_get_info(i)
                if free > need_bytes + (1 << 30):
                    return f"cuda:{i}"
    except Exception:
        pass
    return "cpu"


class ClipKBRetriever:
    @property
    def dtype(self):
        import torch as _t
        return _t.float16 if str(self.device).startswith("cuda") else _t.float32

    def __init__(self, which: str = "evqa", device: str = "auto", load_kb_text: bool = True,
                 scoped: bool = True):
        self.which = which
        idx = _idx_dir(which)
        self.entries = {}
        ent = IDX / which / "entries.jsonl"
        scoped_emb = IDX / which / f"{which}_scoped_emb.npy"
        self.scoped = bool(scoped and scoped_emb.exists() and ent.exists())
        if self.scoped:
            for line in ent.open():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.entries[r["url"]] = r
            self.emb = torch.from_numpy(np.asarray(np.load(scoped_emb)))
            self.ids = json.loads((IDX / which / f"{which}_scoped_ids.json").read_text())
            self.device = pick_device(device, need_bytes=self.emb.numel() * 2)
            try:
                self.emb = self.emb.to(self.device).to(self.dtype)
            except RuntimeError:
                self.device = "cpu"
                self.emb = self.emb.to("cpu").float()
            assert len(self.ids) == self.emb.shape[0], (len(self.ids), self.emb.shape)
            self._kb = None
            self._model = None
            return
        parts = [q for q in sorted(idx.glob(f"{which}_emb*.npy")) if "scoped" not in q.name]
        embs = [np.load(p, mmap_mode="r") for p in parts]
        self.emb = torch.from_numpy(np.concatenate([np.asarray(e) for e in embs]))
        self.device = pick_device(device, need_bytes=self.emb.numel() * 2)
        try:
            self.emb = self.emb.to(self.device).to(self.dtype)
        except RuntimeError:
            self.device = "cpu"
            self.emb = self.emb.to("cpu").float()
        self.ids = []
        for p in sorted(idx.glob(f"{which}_ids*.json")):
            self.ids += json.loads(p.read_text())
        assert len(self.ids) == self.emb.shape[0], (len(self.ids), self.emb.shape)
        self._kb = json.loads(_kb_json(which).read_text()) if load_kb_text else None
        self._model = None

    _pre = None

    def _encoder(self):
        if self._model is None:
            try:
                import open_clip
            except ImportError as e:
                raise RuntimeError(
                    "open_clip is not installed, so knowledge-base queries cannot be "
                    "encoded. The indexes under dataset/env/mm_kb were built with open_clip "
                    "ViT-L-14, so install `open_clip_torch` in an "
                    "environment where changing torch is safe."
                ) from e
            import open_clip
            m, _, pre = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
            self._tok = open_clip.get_tokenizer("ViT-L-14")
            self._pre = pre
            self._model = m.to(self.device).to(self.dtype).eval()
        return self._model

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        m = self._encoder()
        t = self._tok(texts).to(self.device)
        e = m.encode_text(t)
        return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_images(self, images: list) -> torch.Tensor:
        m = self._encoder()
        from PIL import Image as _Image
        batch = []
        for im in images:
            if isinstance(im, (str, Path)):
                im = _Image.open(im)
            elif isinstance(im, (bytes, bytearray)):
                import io
                im = _Image.open(io.BytesIO(bytes(im)))
            batch.append(self._pre(im.convert("RGB")))
        t = torch.stack(batch).to(self.device).to(self.dtype)
        e = m.encode_image(t)
        return e / e.norm(dim=-1, keepdim=True)

    def _rank(self, q: torch.Tensor, topk: int) -> list[dict]:
        scores = (self.emb @ q.to(self.emb.dtype).T).squeeze(1)
        vals, idx = torch.topk(scores.float(), min(topk, scores.numel()))
        out = []
        for s, i in zip(vals.tolist(), idx.tolist()):
            url = self.ids[i]
            item = {"docid": url, "score": round(s, 4)}
            e = self.entries.get(url)
            if e is not None:
                item["title"] = e["title"]
                item["text"] = e["lead"][:800]
                item["image"] = e["image"]
            elif self._kb is not None:
                art = self._kb.get(url, {})
                secs = art.get("section_texts") or []
                item["title"] = art.get("title") or url.rsplit("/", 1)[-1]
                item["text"] = (secs[0] if secs else "")[:800]
            out.append(item)
        return out

    @torch.no_grad()
    def search_by_image(self, image, topk: int = 5) -> list[dict]:
        return self._rank(self.encode_images([image]), topk)

    @torch.no_grad()
    def search(self, query: str, topk: int = 5) -> list[dict]:
        return self._rank(self.encode_texts([query]), topk)


class KBImages:

    def __init__(self, which: str, retriever=None, manifest: Path | None = None):
        self.which = which
        self.r = retriever
        self.img = {}
        for cand in ([manifest] if manifest else
                     [BASE / f"env/mm_kb/{which}/images_manifest.jsonl"]):
            if cand and cand.exists():
                for line in cand.open():
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.img.setdefault(rec["entry"], BASE / rec["path"])
                break

    def search_by_image(self, image, topk: int = 5) -> list:
        return [self._one(h) for h in self.r.search_by_image(image, topk)]

    def search(self, query: str, topk: int = 5) -> list:
        return [self._one(h) for h in self.r.search(query, topk)]

    def _one(self, h: dict) -> dict:
        url = h.get("docid")
        p = h.get("image") or self.img.get(url)
        if p is not None and not Path(p).is_absolute():
            p = BASE / p
        return {"ref": url, "title": h.get("title"), "text": h.get("text"),
                "score": h.get("score"),
                "image": str(p) if p and Path(p).exists() else None}
