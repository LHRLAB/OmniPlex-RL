from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from omniplexrl.envs.item_env import DATA, KB_IMAGE_MAX_PIXELS, resolve

OUT_DEFAULT = ROOT / "trainer_data"
SPLITS = ("train", "eval")
ABILITY = "ItemEnv"

_EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}

T_PROMPT = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))
T_IMAGES = pa.list_(pa.struct([("image", pa.string()), ("max_pixels", pa.int64())]))
T_VIDEOS = pa.list_(pa.struct([("video", pa.string()), ("nframes", pa.int64()),
                               ("max_pixels", pa.int64()), ("duration", pa.float64())]))
T_AUDIOS = pa.list_(pa.string())
T_EXTRA = pa.struct([("query", pa.string()), ("answer", pa.string()),
                     ("candidate_answers", pa.list_(pa.string())),
                     ("problem_statement", pa.string()), ("modality", pa.string()),
                     ("qid", pa.string()), ("env_type", pa.string())])
T_REWARD = pa.struct([("style", pa.string()), ("ground_truth", pa.string())])


def _loads(v, default):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return default
    return default if v is None else v


def _write_qimg(blob: bytes, meta: dict, qimg_dir: Path) -> Path:
    sha = meta.get("sha1") or hashlib.sha1(blob).hexdigest()
    p = qimg_dir / (sha + _EXT.get(meta.get("mime"), ".jpg"))
    if not p.exists() or p.stat().st_size != len(blob):
        p.write_bytes(blob)
    return p


def to_row(rec: dict, qimg_dir: Path, stats: Counter) -> dict:
    qmedia = _loads(rec.get("question_media"), [])
    preview = _loads(rec.get("env_preview"), [])
    blobs = list(rec.get("question_images") or [])

    images, videos, audios = [], [], []
    i = 0
    for m in qmedia:
        if m.get("type") != "image":
            continue
        if i < len(blobs):
            p = _write_qimg(bytes(blobs[i]), m, qimg_dir)
            i += 1
        elif m.get("path"):
            p = resolve(m["path"])
        else:
            stats["image_unresolved"] += 1
            continue
        images.append({"image": str(p), "max_pixels": int(KB_IMAGE_MAX_PIXELS)})

    markers = "<image>" * len(images)
    for m in preview:
        t = m.get("type")
        if t == "video" and m.get("video"):
            p = resolve(m["video"])
            if not p.exists():
                stats["video_missing"] += 1
            videos.append({"video": str(p), "nframes": int(m["nframes"]),
                           "max_pixels": int(m["max_pixels"]),
                           "duration": float(m.get("duration") or 0.0)})
            markers += "<video>"
        elif t == "audio" and m.get("path"):
            p = resolve(m["path"])
            if not p.exists():
                stats["audio_missing"] += 1
            audios.append(str(p))
            markers += "<audio>"
    if len(videos) > 1:
        raise ValueError(f"row {rec.get('qid')!r} previews {len(videos)} videos; only one is allowed")

    question = str(rec.get("question") or "")
    answer = str(rec.get("answer") or "")
    aliases = [str(a) for a in (rec.get("answer_aliases") or [])]
    return {
        "prompt": [{"role": "user",
                    "content": (markers + "\n" if markers else "") + "Question: " + question}],
        "images": images or None,
        "videos": videos or None,
        "audios": audios or None,
        "data_source": str(rec.get("source") or ""),
        "ability": ABILITY,
        "extra_info": {"query": question, "answer": answer,
                       "candidate_answers": [answer] + [a for a in aliases if a != answer],
                       "problem_statement": question,
                       "modality": str(rec.get("group") or ""),
                       "qid": str(rec.get("qid") or ""),
                       "env_type": str(rec.get("env_type") or "")},
        "reward_model": {"style": "rule", "ground_truth": answer},
    }


def _spread(table: pa.Table, limit: int) -> pa.Table:
    sources = table.column("source").to_pylist()
    per = max(1, limit // max(len(set(sources)), 1))
    seen, keep = Counter(), []
    for i, s in enumerate(sources):
        if seen[s] < per:
            seen[s] += 1
            keep.append(i)
        if len(keep) >= limit:
            break
    return table.take(keep)


def pack_split(split: str, out_dir: Path, limit: int = 0) -> Path:
    src = DATA / f"{split}.parquet"
    table = pq.read_table(src)
    if limit:
        table = _spread(table, limit)
    qimg_dir = out_dir / "qimg"
    qimg_dir.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    derived = [to_row(rec, qimg_dir, stats) for rec in table.to_pylist()]
    cols = {
        "prompt": T_PROMPT, "images": T_IMAGES, "videos": T_VIDEOS, "audios": T_AUDIOS,
        "data_source": pa.string(), "ability": pa.string(),
        "extra_info": T_EXTRA, "reward_model": T_REWARD,
    }
    for name, typ in cols.items():
        table = table.append_column(name, pa.array([d[name] for d in derived], type=typ))

    out = out_dir / f"{split}.parquet"
    pq.write_table(table, out)
    groups = Counter(zip(table.column("group").to_pylist(), table.column("env_type").to_pylist()))
    print(f"[{split}] {table.num_rows} rows -> {out}")
    print(f"    {dict(sorted(groups.items()))}")
    if stats:
        print(f"    {dict(stats)}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--split", choices=SPLITS, action="append",
                    help="pack only this split (repeatable); default both")
    ap.add_argument("--limit", type=int, default=0, help="rows per split, spread across sources")
    a = ap.parse_args(argv)
    for split in (a.split or SPLITS):
        pack_split(split, a.out, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
