from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
import re
from typing import List


_NLP = None
_NLP_FAILED = False
_NLP_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kg-extract")
_CAP_PHRASE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b")
_SUBJ_DEPS = ("nsubj", "nsubjpass")
_OBJ_DEPS = ("dobj", "obj", "attr", "oprd", "dative")


def _get_nlp():
    global _NLP, _NLP_FAILED
    if _NLP is not None or _NLP_FAILED:
        return _NLP
    model = os.getenv("KG_SPACY_MODEL", "en_core_web_sm")
    try:
        import spacy
        _NLP = spacy.load(model, disable=["lemmatizer"])
    except Exception as e:
        _NLP_FAILED = True
        print(f"[extractors] spaCy model {model!r} unavailable ({e!r}); "
              f"falling back to capitalized-phrase entities and no triples. "
              f"Install with: python -m spacy download {model}")
    return _NLP


def _chunk_map(doc) -> dict:
    out = {}
    for chunk in doc.noun_chunks:
        text = chunk.text.strip()
        for i in range(chunk.start, chunk.end):
            out[i] = text
    return out


def _phrase(token, chunks: dict) -> str:
    return chunks.get(token.i) or token.text.strip()


def _svo_triples(doc, max_triples: int) -> List[dict]:
    out, seen = [], set()
    chunks = _chunk_map(doc)
    for token in doc:
        if token.pos_ not in ("VERB", "AUX"):
            continue
        subjects = [c for c in token.children if c.dep_ in _SUBJ_DEPS]
        if not subjects:
            continue
        objects = [(c, "") for c in token.children if c.dep_ in _OBJ_DEPS]
        for prep in (c for c in token.children if c.dep_ == "prep"):
            objects.extend((p, prep.text) for p in prep.children if p.dep_ == "pobj")
        if not objects:
            continue
        for subj_tok in subjects:
            subj = _phrase(subj_tok, chunks)
            for obj_tok, prep_text in objects:
                obj = _phrase(obj_tok, chunks)
                rel = f"{token.text} {prep_text}".strip()
                if not (subj and rel and obj) or subj.lower() == obj.lower():
                    continue
                prop = f"{subj} {rel} {obj}"
                if len(prop) > 200:
                    continue
                key = prop.lower()
                if key in seen:
                    continue
                seen.add(key)
                out.append({"subj": subj, "rel": rel, "obj": obj, "prop": prop})
                if len(out) >= max_triples:
                    return out
    return out


def extract_local(text: str, max_entities: int = 24, max_triples: int = 8) -> dict:
    empty = {"entities": [], "triples": []}
    if not text or not text.strip():
        return empty
    text = text.strip()[:4000]
    nlp = _get_nlp()
    if nlp is None:
        seen, ents = set(), []
        for surface in _CAP_PHRASE.findall(text):
            surface = surface.strip()
            if 2 <= len(surface) <= 80 and surface.lower() not in seen:
                seen.add(surface.lower())
                ents.append(surface)
                if len(ents) >= max_entities:
                    break
        return {"entities": ents, "triples": []}
    try:
        doc = nlp(text)
    except Exception as e:
        print(f"[extractors] spaCy parse failed: {e!r}")
        return empty
    seen, ents = set(), []
    for ent in doc.ents:
        surface = ent.text.strip()
        if not (2 <= len(surface) <= 80) or surface.lower() in seen:
            continue
        seen.add(surface.lower())
        ents.append(surface)
        if len(ents) >= max_entities:
            break
    return {"entities": ents, "triples": _svo_triples(doc, max_triples)}


async def extract_triples_async(
    text: str,
    max_entities: int = 24,
    max_triples: int = 8,
) -> dict:
    empty = {"entities": [], "triples": []}
    if not text or len(text.strip()) < 20:
        return empty
    return await asyncio.get_running_loop().run_in_executor(
        _NLP_POOL, extract_local, text, max_entities, max_triples)
