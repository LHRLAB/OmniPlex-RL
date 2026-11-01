import re
import unicodedata
from collections import Counter


def token_f1(label: str, pred: str) -> float:
    if "&&" in str(label):
        return max((token_f1(a, pred) for a in str(label).split("&&") if a.strip()), default=0.0)

    def _norm(x):
        x = re.sub(r'<[^>]{1,40}>', ' ', str(x))
        x = re.sub(r'(?<=\d),(?=\d{3}\b)', '', x)
        x = unicodedata.normalize('NFKD', x).encode('ascii', 'ignore').decode().lower()
        x = re.sub(r'[“”"\'`]+', '', x)
        x = re.sub(r'[:–—\-_/.,;!()?]+', ' ', x)
        return re.sub(r'\s+', ' ', x).strip().split()

    g, p = _norm(label), _norm(pred)
    if not g or not p:
        return 0.0
    from collections import Counter
    common = sum((Counter(g) & Counter(p)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def em_score(label: str, pred: str) -> bool:
    if "&&" in str(label):
        return any(em_score(alias, pred) for alias in str(label).split("&&") if alias.strip())
    try:
        _g = str(label).strip().upper()
        if len(_g) == 1 and _g in 'ABCDEFGH':
            _m = re.match(r'^\s*[\(\[]?([A-Ha-h])(?:[\)\]\.:,\s]|$)', str(pred))
            if _m:
                return _m.group(1).upper() == _g
    except Exception:
        pass
    ign = {'a', 'an', 'the', 'of', 'on', 'in', 'and', '&', 'for', 'to', 'by', 'with'}
    deacc = lambda s: ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))
    def norm(s: str) -> str:
        s = re.sub(r'<[^>]{1,40}>', ' ', str(s))
        s = deacc(s).lower()
        s = re.sub(r'\s*\([^)]*\)\s*', ' ', s)
        s = re.sub(r'[“”"\'`]+', '', s)
        s = re.sub(r'[:–—\-_/.,;!()?]+', ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()
        return s
    strip = lambda s: re.sub(r'\s+', '', norm(s))
    toks = lambda s: [t for t in norm(s).split() if t not in ign and not re.fullmatch(r'\d{4}', t)]
    if strip(label) == strip(pred): return True
    lt, pt = toks(label), toks(pred)
    if not lt or not pt: return False
    if Counter(lt) == Counter(pt): return True
    if len(lt) >= 2 and len(pt) >= 2 and lt[-1] == pt[-1]:
        f1, f2 = lt[0], pt[0]
        if f1 == f2 or (min(len(f1), len(f2)) >= 4 and (f1.startswith(f2) or f2.startswith(f1))): return True
    head = lambda s: strip(re.split(r'[:–—-]', norm(s), 1)[0])
    if head(label) == head(pred): return True
    return False
