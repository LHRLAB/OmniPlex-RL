from __future__ import annotations

import re

_LETTERS = "ABCDEFGH"

_OPTION_LINE = re.compile(r"^\s*\(?([A-H])[).:.]\s*(.+?)\s*$", re.M)
_STATED = re.compile(
    r"\b(?:answer|option|choice|response)\b[^A-H\n]{0,20}\(?\b([A-H])\b\)?", re.I)
_BARE = re.compile(r"^\s*\(?\*{0,2}([A-H])\*{0,2}[).:.]?\s*$")


def parse_options(question: str) -> dict:
    opts = {m.group(1): m.group(2).strip() for m in _OPTION_LINE.finditer(question or "")}
    return opts if len(opts) >= 3 else {}


def is_choice(question: str, golds) -> bool:
    if any(re.fullmatch(r"\(?[A-H]\)?[).]?", str(g).strip()) for g in (golds or [])):
        return True
    return bool(parse_options(question))


def _gold_is_letter(golds) -> bool:
    return any(re.fullmatch(r"\(?[A-H]\)?[).]?", str(g).strip()) for g in (golds or []))


def unwrap_finish(pred: str) -> str:
    if not pred or ("finish" not in pred):
        return pred
    from omniplexrl.envs.episode import parse_calls
    for c in parse_calls(pred):
        if c.get("name") == "finish":
            ans = (c.get("arguments") or {}).get("answer")
            if ans is not None and str(ans).strip():
                return str(ans).strip()
    return pred


def extract(pred: str, question: str = "", golds=None) -> str:
    pred = unwrap_finish((pred or "").strip())
    if not pred:
        return ""
    if not is_choice(question, golds):
        return pred
    opts = parse_options(question)
    letter = _letter_of(pred, opts)
    if _gold_is_letter(golds):
        return letter or pred
    if letter and letter in opts:
        return opts[letter]
    return pred


def _letter_of(pred: str, opts: dict) -> str:
    m = _BARE.match(pred)
    if m:
        return m.group(1)
    m = _STATED.search(pred)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\s*\(?([A-H])\)?[).:.]\s+\S", pred)
    if m:
        return m.group(1)
    if opts:
        flat = re.sub(r"\s+", " ", pred.lower())
        best, best_len = "", 0
        for letter, text in opts.items():
            t = re.sub(r"\s+", " ", text.lower()).strip(" .")
            if t and t in flat and len(t) > best_len:
                best, best_len = letter, len(t)
        if best:
            return best
    if len(pred) <= 40:
        m = re.search(r"\b([A-H])\b", pred)
        if m:
            return m.group(1)
    return ""


def normalise_gold(gold: str) -> str:
    g = str(gold).strip()
    m = re.fullmatch(r"\(?([A-H])\)?[).]?", g)
    return m.group(1) if m else g


def score(pred: str, golds, question: str = "") -> float:
    from omniplexrl.envs.scoring import em_score, token_f1

    p = extract(pred, question, golds)
    gs = [normalise_gold(g) for g in (golds or [])]
    if not gs:
        return 0.0
    return max((token_f1(g, p) for g in gs), default=0.0)
