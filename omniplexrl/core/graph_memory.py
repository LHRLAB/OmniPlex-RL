from __future__ import annotations

import asyncio
import os
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import httpx
import numpy as np

try:
    import networkx as nx
except ImportError:
    nx = None

from .config import MemoryConfig
from .extractors import extract_triples_async

if TYPE_CHECKING:
    SegmentNode = Any


_embed_clients: Dict[str, httpx.AsyncClient] = {}


def _resolve_embed_url(config: Optional[MemoryConfig] = None) -> Optional[str]:
    if config is not None:
        url = getattr(config, "kg_text_embed_url", "") or ""
        if url.lower() in ("none", "null", "off", "false"):
            return None
        if url:
            return url.rstrip("/")
    env_url = os.getenv("LOCAL_SEARCH_URL")
    return env_url.rstrip("/") if env_url else None


def _get_embed_client(base_url: Optional[str]) -> Optional[httpx.AsyncClient]:
    if not base_url:
        return None
    if base_url not in _embed_clients:
        _embed_clients[base_url] = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(300.0, connect=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=8),
        )
    return _embed_clients[base_url]


async def _embed_texts(texts: List[str], base_url: Optional[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    client = _get_embed_client(base_url)
    if client is None:
        return np.zeros((0, 0), dtype=np.float32)
    try:
        try:
            resp = await client.post("/embed", json={"texts": texts})
        except httpx.ReadTimeout:
            resp = await client.post("/embed", json={"texts": texts})
        resp.raise_for_status()
        embs = resp.json().get("embeddings") or []
        if not embs:
            return np.zeros((0, 0), dtype=np.float32)
        arr = np.asarray(embs, dtype=np.float32)
        return arr if arr.ndim == 2 else np.zeros((0, 0), dtype=np.float32)
    except Exception as e:
        print(f"[GraphMem] /embed failed: {e!r}")
        return np.zeros((0, 0), dtype=np.float32)


async def _embed_images(paths: List[str], base_url: Optional[str]) -> np.ndarray:
    if not paths:
        return np.zeros((0, 0), dtype=np.float32)
    client = _get_embed_client(base_url)
    if client is None:
        return np.zeros((0, 0), dtype=np.float32)
    try:
        resp = await client.post("/embed_image", json={"paths": paths})
        resp.raise_for_status()
        embs = resp.json().get("embeddings") or []
        if not embs:
            return np.zeros((0, 0), dtype=np.float32)
        arr = np.asarray(embs, dtype=np.float32)
        return arr if arr.ndim == 2 else np.zeros((0, 0), dtype=np.float32)
    except Exception as e:
        print(f"[GraphMem] /embed_image failed: {e!r}")
        return np.zeros((0, 0), dtype=np.float32)


ROLE_TEXT_ENT = "text_entity"
ROLE_IMG_ENT = "image_entity"
ROLE_AUD_ENT = "audio_entity"
ROLE_HE_UNIT = "hyperedge_unit"
ROLE_HE_TRIPLE = "hyperedge_triple"

_ENTITY_ROLES = {ROLE_TEXT_ENT, ROLE_IMG_ENT, ROLE_AUD_ENT}
_HE_ROLES = {ROLE_HE_UNIT, ROLE_HE_TRIPLE}

_FINDINGS_RE = re.compile(r"<findings>(.*?)</findings>", re.DOTALL | re.IGNORECASE)


def _call_address(rec: dict) -> str:
    if not isinstance(rec, dict):
        return ""
    name = str(rec.get("type") or "").strip()
    args = rec.get("query") or ""
    try:
        import json as _json
        parsed = _json.loads(args) if isinstance(args, str) else dict(args or {})
    except Exception:
        parsed = {}
    keep = []
    for k in ("docid", "url", "page", "pages", "start", "end", "query", "text"):
        v = parsed.get(k)
        if v in (None, "", [], {}):
            continue
        v = str(v)
        keep.append(f"{k}={v[:120]}")
        if len(keep) >= 3:
            break
    addr = f"{name}({', '.join(keep)})" if name else ", ".join(keep)
    try:
        t0, t1 = parsed.get("start"), parsed.get("end")
        if t0 is not None and t1 is not None:
            addr += f" @{float(t0):.0f}-{float(t1):.0f}s"
    except (TypeError, ValueError):
        pass
    return addr[:200]


def _ent_id(surface: str) -> str:
    return "e:" + surface.lower().strip()


def _img_id(path: str) -> str:
    return "i:" + path


def _aud_id(path: str) -> str:
    return "a:" + path


def _he_id(kind: str) -> str:
    return f"h:{kind}:{uuid.uuid4().hex[:12]}"


def _topk_by_cosine(
    items: List[Tuple[str, np.ndarray]], q_vec: np.ndarray, k: int
) -> List[Tuple[float, str]]:
    if not items or q_vec.size == 0 or k <= 0:
        return []
    mat = np.stack([v for _, v in items], axis=0)
    scores = mat @ q_vec
    if k >= len(items):
        order = np.argsort(-scores)
    else:
        order = np.argpartition(-scores, k - 1)[:k]
        order = order[np.argsort(-scores[order])]
    return [(float(scores[i]), items[i][0]) for i in order]


class GraphMemoryModule:

    def __init__(self, mem_config: MemoryConfig):
        if nx is None:
            raise ImportError(
                "GraphMemoryModule requires networkx (`pip install networkx>=3.0`)"
            )
        self.config = mem_config
        self.enabled = bool(getattr(mem_config, "enable_memory", False))
        self._embed_url = _resolve_embed_url(mem_config)
        self._graphs_by_path: Dict[str, "nx.MultiGraph"] = {}

        self.k_entity_per_anc = int(getattr(mem_config, "graph_k_entity", 6))
        self.k_hyper_per_anc = int(getattr(mem_config, "graph_k_hyperedge", 4))
        self.k_image_per_anc = int(getattr(mem_config, "graph_k_image", 2))
        self.k_audio_per_anc = int(getattr(mem_config, "graph_k_audio", 1))
        self.max_total_images = int(getattr(mem_config, "graph_max_images", 6))
        self.max_total_audios = int(getattr(mem_config, "graph_max_audios", 3))
        self.max_triples_per_unit = int(getattr(mem_config, "graph_hyper_per_text", 6))
        self.max_ents_per_unit = int(getattr(mem_config, "graph_max_ents_per_unit", 24))
        self.k_2hop_per_match = int(getattr(mem_config, "graph_k_2hop", 3))
        self.memory_topk = int(getattr(mem_config, "memory_topk", 8))
        self.render_parent_findings = bool(getattr(mem_config, "graph_render_parent_findings", True))
        self.parent_findings_topk = max(1, int(getattr(mem_config, "graph_parent_findings_topk", 4)))
        self.max_reopen_addresses = max(0, int(getattr(mem_config, "graph_reopen_addresses", 4)))
        self.he_rerank_alpha = float(getattr(mem_config, "graph_rerank_alpha", 0.6))

    async def initialize(self, traj_hash: str = "", llm_client=None, tokenizer=None):
        if self.enabled:
            print(
                f"[GraphMem] init: embed_url={self._embed_url or '<missing>'} "
                f"k=(e:{self.k_entity_per_anc}, h:{self.k_hyper_per_anc}, "
                f"v:{self.k_image_per_anc}, a:{self.k_audio_per_anc}) "
                f"2-hop k={self.k_2hop_per_match}"
            )


    @staticmethod
    def _graph(node: "SegmentNode") -> "nx.MultiGraph":
        g = getattr(node, "_hgraph", None)
        if g is None:
            g = nx.MultiGraph()
            try:
                setattr(node, "_hgraph", g)
            except Exception:
                pass
        return g

    def _graph_for_path(self, node_path: str) -> "nx.MultiGraph":
        g = self._graphs_by_path.get(node_path)
        if g is None:
            g = nx.MultiGraph()
            self._graphs_by_path[node_path] = g
        return g

    @staticmethod
    def _ancestor_paths(node_path: str) -> List[str]:
        if not node_path:
            return []
        sep = "/" if "/" in node_path else "."
        parts = node_path.split(sep)
        return [sep.join(parts[:i]) for i in range(1, len(parts))]


    async def _add_unit(
        self,
        g: "nx.MultiGraph",
        text: str,
        image_paths: Optional[List[str]] = None,
        image_times: Optional[List[Optional[float]]] = None,
        audio_paths: Optional[List[str]] = None,
        audio_transcripts: Optional[List[str]] = None,
        audio_times: Optional[List[Optional[float]]] = None,
        agent_name: str = "",
        parent_finding: Optional[str] = None,
        source: str = "",
        kind: str = "",
    ) -> Dict[str, int]:
        text = (text or "").strip()
        parent_finding = (parent_finding or "").strip()
        image_paths = [p for p in (image_paths or []) if p]
        audio_paths = [p for p in (audio_paths or []) if p]
        image_times = list(image_times or [])
        audio_transcripts = list(audio_transcripts or [])
        audio_times = list(audio_times or [])
        while len(image_times) < len(image_paths):
            image_times.append(None)
        while len(audio_transcripts) < len(audio_paths):
            audio_transcripts.append("")
        while len(audio_times) < len(audio_paths):
            audio_times.append(None)

        if len(text) < 20 and not image_paths and not audio_paths:
            return {"entities": 0, "images": 0, "audios": 0, "triples": 0, "hyperedges": 0}

        if len(text) >= 20:
            extracted = await extract_triples_async(
                text,
                max_entities=self.max_ents_per_unit,
                max_triples=self.max_triples_per_unit,
            )
        else:
            extracted = {"entities": [], "triples": []}
        entities: List[str] = extracted.get("entities") or []
        triples: List[Dict[str, str]] = extracted.get("triples") or []

        ent_task = asyncio.create_task(_embed_texts(entities, self._embed_url)) if entities else None
        unit_text = text[:512] if text else " ".join(
            [f"image:{os.path.basename(p)}" for p in image_paths[:3]]
        )
        unit_task = (
            asyncio.create_task(_embed_texts([unit_text], self._embed_url))
            if unit_text else None
        )
        triple_props = [t["prop"] for t in triples]
        triple_task = (
            asyncio.create_task(_embed_texts(triple_props, self._embed_url))
            if triple_props else None
        )
        img_task = (
            asyncio.create_task(_embed_images(image_paths, self._embed_url))
            if image_paths else None
        )
        aud_proxy_texts = [
            (tr.strip() if tr and tr.strip() else f"audio segment {os.path.basename(p)}")
            for p, tr in zip(audio_paths, audio_transcripts)
        ]
        aud_task = (
            asyncio.create_task(_embed_texts(aud_proxy_texts, self._embed_url))
            if aud_proxy_texts else None
        )

        ent_vecs = await ent_task if ent_task else np.zeros((0, 0), dtype=np.float32)
        unit_vec_arr = await unit_task if unit_task else np.zeros((0, 0), dtype=np.float32)
        triple_vecs = await triple_task if triple_task else np.zeros((0, 0), dtype=np.float32)
        img_vecs = await img_task if img_task else np.zeros((0, 0), dtype=np.float32)
        aud_vecs = await aud_task if aud_task else np.zeros((0, 0), dtype=np.float32)

        added = {"entities": 0, "images": 0, "audios": 0, "triples": 0, "hyperedges": 0}

        ent_node_ids: List[str] = []
        if ent_vecs.size and ent_vecs.shape[0] == len(entities):
            for surf, vec in zip(entities, ent_vecs):
                nid = _ent_id(surf)
                if nid in g:
                    ent_node_ids.append(nid)
                    continue
                g.add_node(nid, role=ROLE_TEXT_ENT, text=surf,
                           vec=vec.astype(np.float32), meta={"agent": agent_name})
                ent_node_ids.append(nid)
                added["entities"] += 1

        img_node_ids: List[str] = []
        if img_vecs.size and img_vecs.shape[0] == len(image_paths):
            for path, t0, vec in zip(image_paths, image_times, img_vecs):
                nid = _img_id(path)
                if nid in g:
                    img_node_ids.append(nid)
                    continue
                g.add_node(nid, role=ROLE_IMG_ENT, text=os.path.basename(path),
                           vec=vec.astype(np.float32),
                           meta={"path": path, "t0": t0, "agent": agent_name})
                img_node_ids.append(nid)
                added["images"] += 1

        aud_node_ids: List[str] = []
        if aud_vecs.size and aud_vecs.shape[0] == len(audio_paths):
            for path, transcript, t0, vec in zip(
                audio_paths, audio_transcripts, audio_times, aud_vecs
            ):
                nid = _aud_id(path)
                if nid in g:
                    aud_node_ids.append(nid)
                    continue
                g.add_node(nid, role=ROLE_AUD_ENT,
                           text=(transcript or "")[:120],
                           vec=vec.astype(np.float32),
                           meta={"path": path, "transcript": transcript, "t0": t0,
                                 "agent": agent_name})
                aud_node_ids.append(nid)
                added["audios"] += 1

        members = ent_node_ids + img_node_ids + aud_node_ids
        if (members or parent_finding) and unit_vec_arr.size and unit_vec_arr.shape[0] == 1:
            he_id = _he_id("u")
            unit_meta = {"unit_text": text[:1500], "agent": agent_name,
                         "arity": len(members), "media": bool(img_node_ids or aud_node_ids)}
            if source:
                unit_meta["source"] = source
            if kind:
                unit_meta["kind"] = kind
            if parent_finding:
                unit_meta["parent_finding"] = parent_finding
            g.add_node(he_id, role=ROLE_HE_UNIT, text=unit_text[:400],
                       vec=unit_vec_arr[0].astype(np.float32),
                       meta=unit_meta)
            for m in members:
                if not g.has_edge(he_id, m):
                    g.add_edge(he_id, m, etype="member")
            added["hyperedges"] += 1

        if triple_vecs.size and triple_vecs.shape[0] == len(triples):
            for triple, vec in zip(triples, triple_vecs):
                subj_id = _ent_id(triple["subj"])
                obj_id = _ent_id(triple["obj"])
                if subj_id not in g:
                    g.add_node(subj_id, role=ROLE_TEXT_ENT, text=triple["subj"],
                               vec=np.zeros(vec.shape, dtype=np.float32),
                               meta={"agent": agent_name})
                if obj_id not in g:
                    g.add_node(obj_id, role=ROLE_TEXT_ENT, text=triple["obj"],
                               vec=np.zeros(vec.shape, dtype=np.float32),
                               meta={"agent": agent_name})
                he_id = _he_id("t")
                triple_meta = {"subj": triple["subj"], "rel": triple["rel"],
                               "obj": triple["obj"], "agent": agent_name}
                if source:
                    triple_meta["source"] = source
                if kind:
                    triple_meta["kind"] = kind
                if parent_finding:
                    triple_meta["parent_finding"] = parent_finding
                g.add_node(he_id, role=ROLE_HE_TRIPLE, text=triple["prop"],
                           vec=vec.astype(np.float32),
                           meta=triple_meta)
                g.add_edge(he_id, subj_id, etype="subj")
                g.add_edge(he_id, obj_id, etype="obj")
                added["triples"] += 1
                added["hyperedges"] += 1

        return added


    async def store_findings(
        self,
        response: str,
        agent_name: str = "main",
        node: Optional["SegmentNode"] = None,
        kind: str = "findings",
    ) -> None:
        if not self.enabled or node is None or not response:
            return
        blocks = [m.strip() for m in _FINDINGS_RE.findall(response) if m and m.strip()]
        if not blocks:
            return
        text = "\n".join(blocks)
        g = self._graph(node)
        info = await self._add_unit(
            g, text, agent_name=agent_name, parent_finding=text,
            kind=kind,
        )
        print(
            f"[GraphMem] findings node={getattr(node, 'agent_name', '?')} "
            f"depth={getattr(node, 'depth', '?')}: "
            f"+{info['entities']}e +{info['triples']}t "
            f"(graph={g.number_of_nodes()}n/{g.number_of_edges()}e)"
        )

    async def store_observation(
        self,
        observation: str,
        query: str = "",
        agent_name: str = "main",
        source: str = "ALL",
        node: Optional["SegmentNode"] = None,
    ) -> None:
        if not self.enabled or node is None:
            return
        obs = (observation or "").strip()
        if len(obs) < 20 or "<function=" in obs:
            return
        cleaned = re.sub(r"</?[a-zA-Z_][^>]*>", "", obs).strip()
        if not (20 <= len(cleaned) <= 2000):
            return
        g = self._graph(node)
        await self._add_unit(g, cleaned, agent_name=agent_name)


    async def build_kg_for_node(
        self,
        node: Optional["SegmentNode"] = None,
        env: Any = None,
    ) -> None:
        if not self.enabled or node is None:
            return
        all_retr = list(getattr(env, "retrievals", []) or []) if env is not None else []
        my_key = str(getattr(node, "node_path", "") or getattr(node, "node_id", ""))
        my_retr = []
        for r in all_retr:
            tag = r.get("node_path") or r.get("node_id") or ""
            if my_key and tag == my_key:
                my_retr.append(r)
        if not my_retr and all_retr:
            start = int(getattr(node, "retrievals_start_idx", 0) or 0)
            my_retr = all_retr[start:]

        g = self._graph(node)
        agent_name = getattr(node, "agent_name", "auto") or "auto"

        total = {"entities": 0, "images": 0, "audios": 0, "triples": 0, "hyperedges": 0}
        for r in my_retr:
            if r.get("__committed_to_kg"):
                continue
            rtype = str(r.get("type", "search") or "search")
            if int(r.get("n_results", 1) or 0) == 0:
                r["__committed_to_kg"] = True
                continue
            if rtype in ("branch", "return", "finish"):
                r["__committed_to_kg"] = True
                continue
            addr = _call_address(r)
            texts: List[str] = []
            for t in (r.get("transcripts") or []):
                t = (t or "").strip()
                if t:
                    texts.append(t)
            for raw in (r.get("raw_results") or []):
                if not isinstance(raw, dict):
                    continue
                inner = raw.get("<knowledge>") or raw.get("knowledge") or raw
                if not isinstance(inner, dict):
                    continue
                sub_text = inner.get("corpus_text") or inner.get("text") or ""
                if sub_text:
                    texts.append(sub_text)
            body = "\n".join(texts).strip()
            note = (r.get("evidence_note") or "").strip()
            media = bool(r.get("image_paths") or r.get("audio_paths"))
            if note and rtype == "search" and not media and "\n\n" in body:
                units = [f"{note} (from {addr})"] + [blk.strip()[:700] for blk in body.split("\n\n") if len(blk.strip()) >= 20][:5]
            elif note:
                units = [f"{note} (from {addr})"]
            elif rtype in ("search", "search_by_image") and not media and "\n\n" in body:
                blks = [blk.strip() for blk in body.split("\n\n") if len(blk.strip()) >= 20][:6]
                units = [blk[:700] for blk in blks]
            else:
                units = [body[:700]] if body else []
            first = True
            for ut in units:
                info = await self._add_unit(
                    g,
                    text=ut,
                    image_paths=list(r.get("image_paths") or []) if first else [],
                    image_times=list(r.get("image_times") or []) if first else [],
                    audio_paths=list(r.get("audio_paths") or []) if first else [],
                    audio_transcripts=list(r.get("transcripts") or []) if first else [],
                    audio_times=list(r.get("audio_times") or []) if first else [],
                    agent_name=agent_name,
                    source=addr,
                    kind="evidence" if (note and first) else None,
                )
                first = False
                for k in total:
                    total[k] += info[k]
            r["__committed_to_kg"] = True

        for mem in (getattr(node, "memories", None) or []):
            if mem.get("__committed_to_kg"):
                continue
            f = (mem.get("findings") or "").strip()
            if len(f) >= 10:
                info = await self._add_unit(
                    g, text=f, agent_name=mem.get("agent") or agent_name,
                    parent_finding=f,
                )
                for k in total:
                    total[k] += info[k]
            mem["__committed_to_kg"] = True

        print(
            f"[GraphMem] build_kg node={agent_name} "
            f"depth={getattr(node, 'depth', '?')}: "
            f"{total['entities']}e {total['triples']}t "
            f"{total['images']}v {total['audios']}a "
            f"(graph={g.number_of_nodes()}n/{g.number_of_edges()}e)"
        )


    def _gather_hyperedge_candidates(
        self,
        g: "nx.MultiGraph",
        q_vec: np.ndarray,
        label: str,
        depth: int,
    ) -> List[dict]:
        if g is None or g.number_of_nodes() == 0:
            return []
        ent_items: List[Tuple[str, np.ndarray]] = []
        he_items: List[Tuple[str, np.ndarray]] = []
        for nid, attrs in g.nodes(data=True):
            role = attrs.get("role")
            vec = attrs.get("vec")
            if not isinstance(vec, np.ndarray) or vec.size == 0:
                continue
            if role == ROLE_TEXT_ENT:
                ent_items.append((nid, vec))
            elif role in _HE_ROLES:
                he_items.append((nid, vec))
        if not he_items:
            return []

        ent_hits_local = _topk_by_cosine(ent_items, q_vec, self.k_entity_per_anc)
        ent_score = {nid: sc for sc, nid in ent_hits_local}

        he_direct = _topk_by_cosine(he_items, q_vec, self.k_hyper_per_anc)
        he_direct_score = {nid: sc for sc, nid in he_direct}

        he_via_entity: set = set()
        for ent_nid in ent_score:
            for nbr in g.neighbors(ent_nid):
                if g.nodes[nbr].get("role") in _HE_ROLES:
                    he_via_entity.add(nbr)

        candidate_ids = set(he_direct_score.keys()) | he_via_entity
        alpha = self.he_rerank_alpha
        candidates: List[dict] = []
        for he_nid in candidate_ids:
            attrs = g.nodes[he_nid]
            he_vec = attrs.get("vec")
            if not isinstance(he_vec, np.ndarray) or he_vec.size == 0:
                continue
            base = he_direct_score.get(he_nid)
            if base is None:
                base = float(he_vec @ q_vec)
            pivot_scores = [
                ent_score[m] for m in g.neighbors(he_nid) if m in ent_score
            ]
            if pivot_scores:
                boost = sum(pivot_scores) / len(pivot_scores)
                final = alpha * base + (1.0 - alpha) * boost
            else:
                final = base
            candidates.append({
                "score": final, "base": base, "n_pivots": len(pivot_scores),
                "label": label, "depth": depth, "attrs": dict(attrs),
                "he_nid": he_nid, "graph": g,
            })
        return candidates

    def _collect_media_from_hyperedges(
        self, finals: List[dict],
    ) -> Tuple[List[str], List[str]]:
        TIME_BUCKET_SEC = float(os.getenv("OMNI_MEM_TIME_BUCKET", "2.0"))
        out_imgs, out_auds = [], []
        seen_p_img, seen_b_img = set(), set()
        seen_p_aud, seen_b_aud = set(), set()
        for c in finals:
            g = c["graph"]
            for member in g.neighbors(c["he_nid"]):
                m_attrs = g.nodes[member]
                m_role = m_attrs.get("role")
                m_meta = m_attrs.get("meta", {}) or {}
                p = m_meta.get("path")
                if not p:
                    continue
                t0 = m_meta.get("t0")
                if m_role == ROLE_IMG_ENT:
                    if p in seen_p_img or len(out_imgs) >= self.max_total_images:
                        continue
                    if isinstance(t0, (int, float)):
                        b = int(t0 / TIME_BUCKET_SEC)
                        if b in seen_b_img:
                            continue
                        seen_b_img.add(b)
                    seen_p_img.add(p)
                    out_imgs.append(p)
                elif m_role == ROLE_AUD_ENT:
                    if p in seen_p_aud or len(out_auds) >= self.max_total_audios:
                        continue
                    if isinstance(t0, (int, float)):
                        b = int(t0 / TIME_BUCKET_SEC)
                        if b in seen_b_aud:
                            continue
                        seen_b_aud.add(b)
                    seen_p_aud.add(p)
                    out_auds.append(p)
        return out_imgs, out_auds

    @staticmethod
    def _render_hyperedge_block(finals: List[dict]) -> str:
        seen, lines = set(), []
        for c in finals:
            attrs = c["attrs"]
            txt = (attrs.get("text") or "").strip()
            if not txt:
                continue
            if (attrs.get("meta") or {}).get("kind") == "handover":
                continue
            if attrs.get("role") == ROLE_HE_TRIPLE:
                continue
            key = txt.lower()[:160]
            if key in seen:
                continue
            seen.add(key)
            src = ((attrs.get("meta") or {}).get("source") or "").strip()
            body = " ".join(txt.split())[:360]
            if src and f"(from {src}" not in body:
                body += f" (from {src})"
            lines.append(f"- {body}")
        return ("[Evidence]\n" + "\n".join(lines)) if lines else ""

    def _select_parent_findings(self, candidates: List[dict]) -> List[dict]:
        selected: List[dict] = []
        seen = set()
        for c in candidates:
            meta = c.get("attrs", {}).get("meta", {}) or {}
            finding = (meta.get("parent_finding") or "").strip()
            if not finding:
                continue
            if meta.get("kind") == "handover":
                continue
            key = " ".join(finding.lower().split())
            if key in seen:
                continue
            seen.add(key)
            item = dict(c)
            item["parent_finding"] = finding
            selected.append(item)
            if len(selected) >= self.parent_findings_topk:
                break
        return selected

    @staticmethod
    def _render_parent_finding_block(selected: List[dict]) -> str:
        if not selected:
            return ""
        lines = []
        for c in selected:
            meta = (c.get("attrs", {}) or {}).get("meta", {}) or {}
            src = (meta.get("source") or "").strip() or f"branch {c.get('label', '?')}"
            body = " ".join(str(c["parent_finding"]).split())[:360]
            lines.append(f"- {body} (from {src})")
        return "[Findings]\n" + "\n".join(lines)


    async def retrieve_context(
        self,
        branch_prompt: str,
        branch_description: str = "",
        source: str = "ALL",
        node: Optional["SegmentNode"] = None,
        original_question: str = "",
    ) -> str:
        if not self.enabled or node is None:
            return ""

        parent = getattr(node, "parent", None)
        if parent is None:
            try:
                setattr(node, "ancestor_media", {"images": [], "audios": []})
            except Exception:
                pass
            return ""

        ancestors: List["SegmentNode"] = []
        cur = parent
        while cur is not None:
            ancestors.insert(0, cur)
            cur = getattr(cur, "parent", None)
        if not ancestors:
            try:
                setattr(node, "ancestor_media", {"images": [], "audios": []})
            except Exception:
                pass
            return ""

        q_lines: List[str] = []
        if original_question:
            q_lines.append(original_question)
        anc_tasks = [
            f"[depth {a.depth}] {a.branch_description}"
            for a in ancestors if getattr(a, "branch_description", "")
        ]
        if anc_tasks:
            q_lines.append("Already-attempted sub-tasks:")
            q_lines.extend(anc_tasks)
        if branch_description:
            q_lines.append(f"Current sub-task: {branch_description}")
        if branch_prompt and len(branch_prompt.strip()) >= 20:
            q_lines.append(branch_prompt.strip()[:600])
        query_text = "\n".join(q_lines).strip() or "relevant findings"
        q_arr = await _embed_texts([query_text], self._embed_url)
        if not q_arr.size:
            try:
                setattr(node, "ancestor_media", {"images": [], "audios": []})
            except Exception:
                pass
            return ""
        q_vec = q_arr[0].astype(np.float32)

        all_candidates: List[dict] = []
        for anc in ancestors:
            g: Optional["nx.MultiGraph"] = getattr(anc, "_hgraph", None)
            label = (
                getattr(anc, "branch_description", None)
                or getattr(anc, "agent_name", None)
                or ("root" if getattr(anc, "is_root", False) else "?")
            )
            depth = getattr(anc, "depth", 0)
            all_candidates.extend(
                self._gather_hyperedge_candidates(g, q_vec, label, depth)
            )

        all_candidates.sort(key=lambda c: -c["score"])
        finals = all_candidates[:self.memory_topk]
        selected_findings = (
            self._select_parent_findings(all_candidates)
            if self.render_parent_findings else []
        )
        context_text = "\n".join(b for b in (self._render_parent_finding_block(selected_findings),
                                             self._render_hyperedge_block(finals)) if b).strip()
        _seen, _lines = set(), []
        for _ln in context_text.split("\n"):
            _k = _ln[:80].lower() if _ln.startswith("- ") else None
            if _k and _k in _seen:
                continue
            if _k:
                _seen.add(_k)
            _lines.append(_ln)
        context_text = "\n".join(_lines)
        _cap = int(os.getenv("OMNIPLEXRL_MEMORY_BLOCK_CHARS", "1200") or 0)
        if _cap and len(context_text) > _cap:
            _kept, _n = [], 0
            for _ln in context_text.split("\n"):
                if _n + len(_ln) + 1 > _cap and _kept:
                    break
                _kept.append(_ln); _n += len(_ln) + 1
            context_text = "\n".join(_kept)
        media_routes = selected_findings + finals
        out_imgs, out_auds = self._collect_media_from_hyperedges(media_routes)

        try:
            setattr(node, "ancestor_media", {"images": out_imgs, "audios": out_auds})
        except Exception:
            pass

        print(
            f"[GraphMem] retrieve node={getattr(node, 'agent_name', '?')} "
            f"depth={getattr(node, 'depth', '?')}: "
            f"top-{len(finals)} hyperedges/{len(selected_findings)} findings "
            f"({len(all_candidates)} cands), "
            f"v={len(out_imgs)} a={len(out_auds)} ({len(context_text)} chars)"
        )

        seen_src, addr = set(), []
        for c in media_routes:
            src = (((c.get("attrs") or {}).get("meta") or {}).get("source") or "").strip()
            if src and src not in seen_src:
                seen_src.add(src)
                addr.append(f"  - {src}")
            if len(addr) >= self.max_reopen_addresses:
                break
        if addr:
            context_text = (context_text + "\n[Re-open (re-issue any of these calls to see the "
                            "original evidence)]\n" + "\n".join(addr)).strip()
        if not context_text:
            return ""
        return f"<prior_findings>\n{context_text}\n</prior_findings>"


    def get_observation_count(self) -> int:
        return 0

    def clear(self) -> None:
        self._graphs_by_path.clear()

    def cleanup(self) -> None:
        self._graphs_by_path.clear()
