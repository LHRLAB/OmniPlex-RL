from __future__ import annotations

GROUPS = ("text", "mm", "doc", "omni")
ENV_TYPES = ("text_corpus", "mm_kb", "doc_pages", "av_stream")

EVIDENCE_KINDS = ("doc", "passage", "kb_entry", "source", "page", "span")

COLUMNS = {
    "qid": "str", "source": "str", "group": "str", "role": "str",
    "in_distribution": "bool",
    "question": "str", "question_media": "list[dict]", "question_images": "list[bytes]",
    "answer": "str", "answer_aliases": "list[str]",
    "answer_format": "str", "n_options": "int",
    "env_type": "str", "env_id": "str", "env_spec": "dict",
    "env_preview": "list[dict]",
    "evidence": "list[dict]", "n_hops": "int", "cross_unit": "bool",
    "task_type": "str", "difficulty": "str", "modalities_required": "list[str]",
}

ANSWER_FORMATS = ("choice", "span", "number", "list", "unanswerable")

MODALITIES = ("text", "image", "video", "audio")


def span_overlaps(a: dict, b: dict, iou: float = 0.5) -> bool:
    lo = max(float(a["t0"]), float(b["t0"]))
    hi = min(float(a["t1"]), float(b["t1"]))
    if hi <= lo:
        return False
    inter = hi - lo
    gold = float(b["t1"]) - float(b["t0"])
    return gold <= 0 or (inter / gold) >= iou


def matches(retrieved: dict, gold: dict) -> bool:
    if retrieved.get("kind") != gold.get("kind"):
        return False
    k = gold["kind"]
    if k == "span":
        if gold.get("modality") and retrieved.get("modality") not in (None, gold["modality"], "both"):
            return False
        return span_overlaps(retrieved, gold)
    if str(retrieved.get("ref")) != str(gold.get("ref")):
        return False
    for finer in ("sent", "section"):
        if finer in gold and finer in retrieved and retrieved[finer] != gold[finer]:
            return False
    return True


def recall(retrieved: list, evidence: list) -> float:
    if not evidence:
        return float("nan")
    hit = sum(1 for g in evidence if any(matches(r, g) for r in (retrieved or [])))
    return hit / len(evidence)


NESTED_COLUMNS = ("question_media", "env_spec", "env_preview", "evidence")


ARRAY_COLUMNS = ("answer_aliases", "modalities_required", "question_images")


def decode(df):
    import json as _json
    df = df.copy()
    for c in NESTED_COLUMNS:
        if c in df.columns:
            df[c] = df[c].map(lambda v: _json.loads(v) if isinstance(v, str) else v)
    for c in ARRAY_COLUMNS:
        if c in df.columns:
            df[c] = df[c].map(lambda v: [] if v is None else list(v))
    return df
