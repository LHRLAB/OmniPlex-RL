from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "omniplexrl"))

from omniplexrl.eval.record import Item, Run
from omniplexrl.eval.answer_extract import score as answer_score


class VLLMServerManager:

    def __init__(self, engine, tokenizer):
        self.engine = engine
        self.tokenizer = tokenizer
        self.rejected_too_long = False
        self._ids = {}
        for key, names in (("image", ("<|IMAGE|>", "<|image_pad|>")),
                           ("video", ("<|VIDEO|>", "<|video_pad|>")),
                           ("audio", ("<|AUDIO|>", "<|audio_pad|>"))):
            got = set()
            for n in names:
                i = tokenizer.convert_tokens_to_ids(n)
                if isinstance(i, int) and i != tokenizer.unk_token_id:
                    got.add(i)
            self._ids[key] = got

    def _placeholder_mismatch(self, prompt_ids, mm) -> str:
        for key, ids in self._ids.items():
            if not ids:
                continue
            runs, prev = 0, False
            for t in prompt_ids:
                cur = t in ids
                if cur and not prev:
                    runs += 1
                prev = cur
            have = len(mm.get(key) or [])
            if runs != have:
                return f"{key}: {runs} placeholder run(s) vs {have} item(s)"
        return ""

    async def generate(self, request_id, prompt_ids, sampling_params,
                       image_data=None, video_data=None, audio_data=None):
        from vllm import SamplingParams

        mm = {}
        if image_data:
            mm["image"] = list(image_data)
        if video_data:
            mm["video"] = list(video_data)
        if audio_data:
            mm["audio"] = list(audio_data)
        prompt = {"prompt_token_ids": list(prompt_ids)}
        if mm:
            prompt["multi_modal_data"] = mm
        bad = self._placeholder_mismatch(prompt_ids, mm)
        if bad:
            print(f"[ours] skipping turn: {bad}", flush=True)
            return None

        sp = SamplingParams(
            temperature=float(sampling_params.get("temperature", 0.0)),
            top_p=float(sampling_params.get("top_p", 1.0)),
            max_tokens=int(sampling_params.get("max_tokens") or 320),
            stop_token_ids=list(sampling_params.get("stop_token_ids") or []) or None,
        )
        final = None
        try:
            async for out in self.engine.generate(prompt, sp, str(request_id)):
                final = out
        except ValueError as exc:
            print(f"[ours] prompt rejected by the engine ({len(prompt_ids)} ids + media): "
                  f"{str(exc)[:120]}", flush=True)
            self.rejected_too_long = True
            return None
        if final is None or not final.outputs:
            return None
        return SimpleNamespace(token_ids=list(final.outputs[0].token_ids),
                               logprobs=None)


def build_engine(args):
    from vllm import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    eargs = AsyncEngineArgs(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        dtype="bfloat16",
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 48, "video": 1, "audio": 10},
        enforce_eager=False,
    )
    return AsyncLLM.from_engine_args(eargs)


def load_config(path: str | None):
    from omegaconf import OmegaConf

    if not path:
        cands = sorted(ROOT.glob("omniplexrl/outputs/*/*/.hydra/config.yaml"))
        if not cands:
            raise SystemExit("no hydra config found; pass --config")
        path = str(cands[-1])
    cfg = OmegaConf.load(path)
    roll = cfg.actor_rollout_ref.rollout
    roll.plugin.max_turn = int(os.getenv("MAX_TURN", "16") or 16)
    roll.plugin.val_max_turn = roll.plugin.max_turn
    roll.plugin.max_session = 20
    roll.plugin.val_max_session = 20
    if os.getenv("ENABLE_SUMMARY"):
        roll.plugin.enable_summary = os.environ["ENABLE_SUMMARY"].strip().lower() in ("1", "true", "yes")
    roll.plugin.turn_max_new_tokens = 320
    if os.getenv("OMNIPLEXRL_GREEDY_EVAL", "1") == "1":  # greedy decoding by default (temperature 0, top_p 1); set OMNIPLEXRL_GREEDY_EVAL=0 to sample at 0.7
        roll.temperature = 0.0
        os.environ["OMNIPLEXRL_ROLLOUT_TEMP"] = "0.0"   # per-call default read in agents/utils.py
        os.environ["OMNIPLEXRL_ROLLOUT_TOP_P"] = "1.0"
        print("[ours] greedy decoding (OMNIPLEXRL_GREEDY_EVAL=1)")
    print(f"[ours] config: {path} (contract: {roll.plugin.max_turn} turns, 320 tok/turn, up to 20 segments)")
    return cfg


def load_rows(data_path: Path, shard: int, nshards: int, limit: int | None, sources: str = ""):
    import pandas as pd

    df = pd.read_parquet(data_path)
    if sources:
        keep = {s.strip() for s in sources.split(",") if s.strip()}
        df = df[df["source"].isin(keep)]
    rows = df.to_dict("records")
    rows = [r for i, r in enumerate(rows) if i % nshards == shard]
    if limit:
        rows = rows[:limit]
    return rows


_MEDIA_SPEC: dict = {}


def load_media_specs(path: Path) -> None:
    import pandas as pd
    if not path.exists():
        print(f"[ours] no media packing at {path}; rows carry no prompt media", flush=True)
        return
    df = pd.read_parquet(path, columns=["qid", "images", "videos", "audios"])
    for r in df.to_dict("records"):
        _MEDIA_SPEC[str(r["qid"])] = r
    print(f"[ours] media specs for {len(_MEDIA_SPEC)} rows from {path.name}", flush=True)


def media_for_row(row: dict) -> dict:
    spec = _MEDIA_SPEC.get(str(row.get("qid") or ""))
    if not spec:
        return {}
    from verl.utils.rl_data.vision_utils import process_image, process_video
    from verl.utils.rl_data.rl_dataset import _process_video_retry, _load_audio
    mm = {}
    imgs = as_list(spec.get("images"))
    if imgs:
        try:
            mm["image"] = [process_image(im, image_patch_size=14) for im in imgs]
        except Exception as exc:
            print(f"[ours] image decode failed for {row.get('qid')}: {exc}", flush=True)
    vids = as_list(spec.get("videos"))
    if vids:
        out = []
        for v in vids:
            try:
                video, meta = _process_video_retry(process_video, dict(v), 14)
                out.append((video.numpy(), meta))
            except Exception as exc:
                print(f"[ours] video decode failed for {row.get('qid')}: {exc}", flush=True)
        if out:
            mm["video"] = out
    auds = as_list(spec.get("audios"))
    if auds:
        loaded = [_load_audio(a) for a in auds]
        loaded = [a for a in loaded if a is not None and len(a) >= 8000]
        if loaded:
            mm["audio"] = loaded
    return mm


def item_from_row(row: dict):
    nt = {k: v for k, v in row.items()}
    mm = media_for_row(row)
    if mm:
        nt["multi_modal_data"] = mm
    nt.setdefault("ability", "ItemEnv")
    nt.setdefault("extra_info", {k: v for k, v in row.items()})
    nt["uid"] = str(row.get("qid") or uuid.uuid4().hex)
    nt["gen_uid"] = nt["uid"]
    return SimpleNamespace(non_tensor_batch=nt, batch={}, meta_info={})


def register_backends(rows) -> None:
    import omniplexrl.envs.item_env as IE

    env_ids = {str(r.get("env_id") or "") for r in rows}
    t0 = time.time()
    for eid in sorted(env_ids & {"bcplus", "wiki18"}):
        from omniplexrl.retrieval import text_bm25

        class B:
            def __init__(s, c):
                s.idx = text_bm25.load(c)

            def search(s, q, topk=5):
                return s.idx.search(q, topk)

        IE.register_backend(eid, B(eid))
    for eid in sorted(env_ids & {"evqa", "infoseek"}):
        from omniplexrl.retrieval.kb_clip import ClipKBRetriever, KBImages
        IE.register_backend(eid, KBImages(eid, ClipKBRetriever(eid, device="cpu")))
    print(f"[ours] backends up in {time.time() - t0:.0f}s: "
          f"{sorted(env_ids & {'bcplus', 'wiki18', 'evqa', 'infoseek'})}", flush=True)


async def run_one(row, ctx, sem, process_item):
    async with sem:
        item = await asyncio.get_running_loop().run_in_executor(None, item_from_row, row)
        t0 = time.time()
        try:
            outs = await process_item(item, ctx)
        except Exception as exc:
            import traceback
            tb = traceback.format_exc().strip().splitlines()
            print(f"[ours] episode {row.get('qid')} traceback:\n  " + "\n  ".join(tb[-6:]), flush=True)
            return row, None, f"{type(exc).__name__}: {exc}", time.time() - t0
        out = outs[0] if isinstance(outs, list) else outs
        return row, out, None, time.time() - t0


def as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    if hasattr(v, "tolist"):
        try:
            out = v.tolist()
            return out if isinstance(out, list) else [out]
        except Exception:
            return []
    return [v]


def stats_of(out) -> dict:
    extra = getattr(out, "extra_fields", None) or {}
    return dict(extra.get("env_stats") or {})


def trace_of(out) -> list:
    extra = getattr(out, "extra_fields", None) or {}
    steps = []
    msgs = extra.get("session_messages")
    if msgs is not None:
        head = [m for m in (extra.get("messages") or [])[:2] if isinstance(m, dict) and m.get("role") in ("system", "user")]
        msgs = head + list(msgs)
    for i, m in enumerate(msgs or extra.get("messages") or []):
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if not isinstance(c, str):
            c = json.dumps(c, ensure_ascii=False, default=str) if c is not None else ""
        role = m.get("role") or ""
        cap = 6000 if "<memory>" in c or "You are continuing this task" in c else 1500
        steps.append({"i": i, "actor": "assistant" if role == "assistant" else "env" if role == "user" else role,
                      "text": c[:cap], "tokens": 0})
    return steps


def prediction_of(out) -> str:
    extra = getattr(out, "extra_fields", None) or {}
    fa = extra.get("final_answer")
    if fa is not None and str(fa).strip():
        return str(fa)
    msgs = extra.get("session_messages") or extra.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("content"):
            return str(m["content"])
    return ""


async def main_async(a) -> int:
    os.environ.setdefault("OMNIPLEXRL_NOACTION_RETRIES", "0")
    os.environ["OMNIPLEXRL_WINDOW_TOTAL"] = str(a.max_model_len)
    os.environ.setdefault("OMNIPLEXRL_CONTEXT_TRIM", "0")
    os.environ.setdefault("OMNIPLEXRL_ITEMENV_NOCALL_GRACE", "1")

    from omniplexrl.agents.utils import CallLLM, TaskContext
    from omniplexrl.agents.omniplexrl_agent import process_item
    loop_name = "omniplexrl.agents.omniplexrl_agent.process_item"
    from transformers import AutoTokenizer, AutoProcessor

    cfg = load_config(a.config)
    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    try:
        processor = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    except Exception as exc:
        print(f"[ours] no processor ({exc}); text-only prompts")
        processor = None

    engine = build_engine(a)
    manager = VLLMServerManager(engine, tokenizer)
    loop = asyncio.get_running_loop()
    client = CallLLM(manager, tokenizer, cfg.actor_rollout_ref.rollout, loop)
    ctx = TaskContext(config=cfg, global_step=0, is_train=False,
                      tokenizer=tokenizer, llm_client=client, processor=None)

    rows = load_rows(Path(a.data), a.shard, a.nshards, a.limit, a.sources)
    print(f"[ours {a.shard}/{a.nshards}] {len(rows)} rows", flush=True)
    load_media_specs(Path(a.media))
    register_backends(rows)

    run = Run(method=a.method, variant="ours-loop",
              model={"name": Path(a.model).name, "path": a.model, "dtype": "bfloat16"},
              decode={"temperature": float(os.getenv("OMNIPLEXRL_ROLLOUT_TEMP", "0.7")),
                      "top_p": float(os.getenv("OMNIPLEXRL_ROLLOUT_TOP_P", "0.95")),
                      "max_new_tokens": 320,
                      "max_model_len": a.max_model_len},
              budget={"max_calls": a.max_calls, "max_turns": int(cfg.actor_rollout_ref.rollout.plugin.max_turn)},
              split="eval", data_path=a.data,
              extra={"loop": loop_name})

    sem = asyncio.Semaphore(a.concurrency)
    tasks = [run_one(r, ctx, sem, process_item) for r in rows]
    done = 0
    for fut in asyncio.as_completed(tasks):
        row, out, err, dt = await fut
        st = stats_of(out) if out is not None else {}
        pred = prediction_of(out) if out is not None else ""
        golds = [row.get("answer")] + as_list(row.get("answer_aliases"))
        golds = [str(g) for g in golds if g is not None and str(g).strip()]
        if err:
            print(f"[ours] episode {row.get('qid')} failed: {err}", flush=True)
        val = answer_score(pred, golds, str(row.get("question") or "")) if pred else 0.0
        run.add(Item(
            qid=str(row.get("qid") or ""), source=str(row.get("source") or ""),
            group=str(row.get("group") or ""),
            in_distribution=bool(row.get("in_distribution", True)),
            question=str(row.get("question") or ""), question_media=[],
            gold={"answer": str(row.get("answer") or ""), "aliases": [str(x) for x in as_list(row.get("answer_aliases"))]},
            env={"kind": str(row.get("env") or "")},
            prediction={"raw": pred[:4000]},
            score={"value": float(val), "scorer": "answer_extract.score"},
            error=err,
            trace=trace_of(out) if out is not None else [],
            interaction={
                "calls": int(st.get("env_calls", st.get("action", 0)) or 0),
                "turns": int(st.get("main_turn", 0) or 0),
                "touched": [],
                "recall": None,
                "folds": int(st.get("folds", 0) or 0),
                "segments": int(st.get("segments", 1) or 1),
                "kg_units": int(st.get("kg_units", 0) or 0),
                "memory_reads": int(st.get("memory_reads", 0) or 0),
                "reopen_addresses": int(st.get("reopen_addresses", 0) or 0),
                "ctx_tokens_at_answer": int(st.get("ctx_tokens_at_answer", 0) or 0),
                "window_hit": int(st.get("window_hit", 0) or 0),
                "evidence_notes": int(st.get("evidence_notes", 0) or 0),
                "question_note": int(st.get("question_note", 0) or 0),
                "replayed_media": int(st.get("replayed_media", 0) or 0),
                "handover_drift": int(st.get("handover_drift", 0) or 0),
                "reopen_calls": int(st.get("reopen_calls", 0) or 0),
                "reflections": int(st.get("reflections", 0) or 0),
                "grounded_declined": int(st.get("grounded_declined", 0) or 0),
                "grounded_auto": int(st.get("grounded_auto", 0) or 0),
                "prefetch": int(st.get("prefetch", 0) or 0),
                "choice_vote": int(st.get("choice_vote", 0) or 0),
                "choice_vote_changed": int(st.get("choice_vote_changed", 0) or 0),
                "kb_direct": int(st.get("kb_direct", 0) or 0),
                "seconds": round(dt, 1),
            },
        ))
        done += 1
        if done % 16 == 0 or done == len(rows):
            print(f"[ours {a.shard}/{a.nshards}] {done}/{len(rows)}", flush=True)

    out_p = run.write(a.out)
    eng = run.summarise().get("engagement", {})
    print(f"[ours {a.shard}/{a.nshards}] -> {out_p}")
    print(f"[ours] engagement: {json.dumps(eng)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", default="OmniPlex-RL")
    ap.add_argument("--data", default=str(ROOT / "dataset" / "eval.parquet"))
    ap.add_argument("--media", default=str(ROOT / "trainer_data" / "eval.parquet"),
                    help="the trainer's packing of the same rows: images/videos/audios per qid")
    ap.add_argument("--config", default=str(ROOT / "omniplexrl" / "configs" / "rollout.yaml"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sources", default="", help="comma-separated suites to evaluate")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max_calls", type=int, default=8)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_mem", type=float, default=0.7)
    a = ap.parse_args()
    sh, _, ns = a.shard.partition("/")
    a.shard, a.nshards = int(sh), int(ns or 1)
    return asyncio.run(main_async(a))


if __name__ == "__main__":
    raise SystemExit(main())
