import os
import re
import json
import time
import copy
import asyncio
import random
from uuid import uuid4
from typing import Any, Union
import numpy as np


def _safe_index(val, idx=0):
    if isinstance(val, np.ndarray):
        return val.item() if val.ndim == 0 else val[idx]
    if isinstance(val, (list, tuple)):
        return val[idx]
    return val

from verl import DataProto
from .utils import Agent, select_env, is_weird, TaskContext, run_action, AgentLoopOutput, AgentLoopMetrics
from . import tool_parser
from .prompts import (create_chat, SUMMARY_PROMPT_QA, SUMMARY_PROMPT_QA_OPEN,
                      SUMMARY_PROMPT_QA_SKEL, SUMMARY_PROMPT_QA_OPEN_SKEL, SPAN_HINT)


def _content_to_text(content):
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict):
                if blk.get('type') == 'text':
                    parts.append(str(blk.get('text', '')))
                elif blk.get('type') == 'image':
                    parts.append('<image>')
                elif blk.get('type') == 'video':
                    parts.append('<video>')
                elif blk.get('type') == 'audio':
                    parts.append('<audio>')
                else:
                    parts.append(str(blk))
            else:
                parts.append(str(blk))
        return '\n'.join(parts)
    return str(content) if content is not None else ''


def print_chat(chat):
    chat_str = ""
    for turn in chat:
        text = _content_to_text(turn.get('content'))
        marker = ' **CJK**' if is_weird(str(turn)) else ''
        chat_str += '# ' + turn['role'] + marker + '\n\n' + text + "\n\n---\n\n"
    return chat_str

def extract_fn_call(text):
    return tool_parser.extract_call(text)


def extract_summary(text: str) -> str:
    matches = re.findall(r'<summary>(.*?)</summary>', text, re.DOTALL)
    return matches[-1].strip() if matches else None

class Segment:

    def __init__(self, node_path, parent=None, agent_name="main", branch_description=""):
        self.node_path = node_path
        self.node_id = node_path
        self.parent = parent
        self.depth = (parent.depth + 1) if parent is not None else 0
        self.agent_name = agent_name
        self.branch_description = branch_description
        self.is_root = parent is None
        self.memories = []
        self.kg_chunks = []
        self.retrievals_start_idx = 0
        self.ancestor_media = {"images": [], "audios": []}


def _make_hypergraph_memory():
    try:
        from omniplexrl.core.config import MemoryConfig
        from omniplexrl.core.graph_memory import GraphMemoryModule
    except Exception as exc:
        print(f"[GraphMem] unavailable ({type(exc).__name__}: {exc}); memory off")
        return None
    cfg = MemoryConfig()
    cfg.enable_memory = True
    cfg.use_kg_memory = True
    cfg.kg_text_embed_url = os.getenv("KG_TEXT_EMBED_URL", "") or getattr(cfg, "kg_text_embed_url", "")
    return GraphMemoryModule(cfg)


async def process_item(
        item: DataProto,
        context: TaskContext,
) -> Union[AgentLoopOutput, list[AgentLoopOutput]]:
    os.environ["no_proxy"] = ""
    tokenizer = context.tokenizer

    config = context.config.actor_rollout_ref.rollout
    is_train = context.is_train

    if not is_train:
        if getattr(config.plugin, "val_response_length", None):
            config.response_length = getattr(config.plugin, "val_response_length", None)

    ability = _safe_index(item.non_tensor_batch['ability'])

    uid = item.non_tensor_batch.get('uid', uuid4().hex)
    gen_uid = item.non_tensor_batch.get('gen_uid', None)

    EnvClass = select_env(ability, config, )
    print(is_train, EnvClass)
    env = EnvClass(config, tokenizer, ability)
    env.is_train = bool(is_train)

    try:
        await env.init_env(item)
    except Exception as e:
        print(f"[Error] during environment init: {str(e)}")

    plugin_workflow = getattr(config.plugin, "workflow", None)
    workflow = plugin_workflow or _safe_index(item.non_tensor_batch['extra_info']).get('workflow', None) or "search"
    problem_statement = env.instance_info.get('problem_statement') or _safe_index(item.non_tensor_batch.get('extra_info', {})).get('problem_statement', '')
    user_prompt = create_chat(problem_statement, workflow, item)
    _memfix = os.getenv("OMNIPLEXRL_MEMFIX", "1") == "1"

    if getattr(env, "answer_format", "") == "choice":
        summary_prompt = SUMMARY_PROMPT_QA_SKEL if _memfix else SUMMARY_PROMPT_QA
    else:
        summary_prompt = SUMMARY_PROMPT_QA_OPEN_SKEL if _memfix else SUMMARY_PROMPT_QA_OPEN
    _options = [o.strip() for o in re.findall(r"(?m)^\s*\(?[A-H][.):]\s*(.+?)\s*$", str(problem_statement))] \
        if getattr(env, "answer_format", "") == "choice" else []
    _m_opt = re.search(r"(?:^|\n)\s*\(?A[.):]\s", str(problem_statement)) if _options else None
    question_stem = str(problem_statement)[:_m_opt.start()].strip() if _m_opt else str(problem_statement)

    max_turn = getattr(config.plugin, 'max_turn', 64) if config.plugin else 64
    max_session = getattr(config.plugin, "max_session", 5)
    if not is_train:
        max_session = getattr(config.plugin, "val_max_session", max_session)
    session_timeout = getattr(config.plugin, "session_timeout", 90 * 60)
    max_traj = getattr(config.plugin, "max_traj", None)
    enable_summary = getattr(config.plugin, "enable_summary", False)

    llm_client = context.llm_client

    initial_images = None
    initial_videos = None
    initial_audios = None
    mm = item.non_tensor_batch.get('multi_modal_data', None)
    if isinstance(mm, np.ndarray):
        mm = mm.item() if mm.ndim == 0 else mm[0]
    if isinstance(mm, dict):
        imgs = mm.get('image', None)
        if isinstance(imgs, np.ndarray):
            imgs = list(imgs)
        if imgs:
            initial_images = list(imgs)
        vids = mm.get('video', None)
        if isinstance(vids, np.ndarray):
            vids = list(vids)
        if vids:
            initial_videos = list(vids)
        auds = mm.get('audio', None)
        if isinstance(auds, np.ndarray):
            auds = list(auds)
        if auds:
            initial_audios = list(auds)
    if initial_images is None:
        raw = item.non_tensor_batch.get('images', None)
        if isinstance(raw, np.ndarray):
            raw = raw.tolist() if raw.ndim > 0 else [raw.item()]
        if raw:
            from io import BytesIO
            from PIL import Image
            pils = []
            for img in raw:
                if isinstance(img, dict) and img.get('bytes'):
                    try:
                        pils.append(Image.open(BytesIO(img['bytes'])).convert('RGB'))
                    except Exception as _e:
                        print(f"[omniplexrl_agent] PIL decode error: {_e}")
                elif isinstance(img, Image.Image):
                    pils.append(img.convert('RGB'))
            if pils:
                initial_images = pils
    print(f"[omniplexrl_agent] initial media: "
          f"{len(initial_images or [])} image(s), {len(initial_videos or [])} video(s), "
          f"{len(initial_audios or [])} audio(s)")

    processor = getattr(context, 'processor', None)
    question_note = ""
    if (os.getenv("OMNIPLEXRL_QUESTION_NOTE", "1") == "1" and initial_images
            and not initial_videos and not initial_audios):
        try:
            _parts = ([{"type": "video"} for _ in (initial_videos or [])]
                      + [{"type": "audio"} for _ in (initial_audios or [])]
                      + [{"type": "image"} for _ in (initial_images or [])]
                      + [{"type": "text", "text": f"Question: {problem_statement}\n"
                                                   f"What do you see and hear here that could matter for this question?"}])
            _chat = [{"role": "system", "content":
                      "You are looking at the material a question came with, before answering it. In at most "
                      "four sentences, write what is shown or heard that could matter: the subject's identity if "
                      "you recognise it (a place, a building, a species, a product, a person's role), any text on "
                      "screen, names, numbers, objects, actions, what is said. Only what is actually shown; write "
                      "'unsure' rather than guess."},
                     {"role": "user", "content": _parts}]
            _qa = Agent(llm_client, _chat, tokenizer, config, prompt_turn=2, processor=processor)
            _qa.no_retry = True
            _qa.image_data = list(initial_images) if initial_images else None
            _qa.video_data = list(initial_videos) if initial_videos else None
            _qa.audio_data = list(initial_audios) if initial_audios else None
            _n = await _qa.step(max_new_tokens=200, free_text=True)
            question_note = " ".join((_n or "").split())[:700]
        except Exception as exc:
            print(f"[QUESTION-NOTE] failed: {type(exc).__name__}: {exc}")
            question_note = ""
    if question_note:
        _last = user_prompt[-1]
        _line = f"\nWhat the question's own media show (your first look): {question_note}"
        if isinstance(_last.get("content"), list):
            for _part in reversed(_last["content"]):
                if _part.get("type") == "text":
                    _part["text"] = str(_part.get("text") or "") + _line
                    break
        else:
            _last["content"] = str(_last.get("content") or "") + _line
    prompt_turn = len(user_prompt)
    agent = dict()
    agent['main'] = Agent(llm_client, user_prompt, tokenizer, config, prompt_turn=prompt_turn, processor=processor)
    agent['main'].image_data = (list(initial_images) if initial_images else None)
    agent['main'].video_data = (list(initial_videos) if initial_videos else None)
    agent['main'].audio_data = (list(initial_audios) if initial_audios else None)
    init_len = len(agent['main'].context())

    memory = _make_hypergraph_memory()
    if memory is not None:
        try:
            await memory.initialize(traj_hash=str(uid))
        except Exception as exc:
            print(f"[GraphMem] init failed ({type(exc).__name__}: {exc}); memory off")
            memory = None
    seg_count = [0]

    def _new_segment(parent, agent_name, description=""):
        seg_count[0] += 1
        return Segment(f"{agent_name}/{seg_count[0]}", parent=parent, agent_name=agent_name,
                       branch_description=description)

    _ANSWERISH = re.compile(r"^\s*(the (correct |final |best )?(answer|option)( is|:)|answer\s*:|option\s+[a-d]\b|"
                            r"i (would|will) (choose|answer|go with)|so the answer)", re.I)
    _LETTER = re.compile(r"^\s*\(?[A-Da-d]\)?[.:)]\s*")
    _VERDICT = re.compile(r"(so |therefore,? |thus,? )?(the (correct |final |best )?(answer|option)( is|:)|answer\s*:|"
                          r"i (would|will) (choose|answer|go with))\s*\(?[A-Da-d]?\)?[.:]?\s*[^.!?]*[.!?]?", re.I)

    def _toks(s):
        return set(re.findall(r"[a-z0-9]+", str(s).lower()))

    _opt_toks = [_toks(o) for o in _options if len(_toks(o)) >= 3]
    _STATUS = re.compile(r"Watching \d|showing \d+ of \d+ frames|the interval'?s sound|Page \d+ of \d+|"
                         r"could not be decoded|tool call\(s\) left", re.I)

    def _status_only(entry):
        core = re.sub(r"watch\([^)]*\)|read_page\([^)]*\)|@?\d+(?:\.\d+)?s?\s*-\s*\d+(?:\.\d+)?s|Watching|of \d+(?:\.\d+)?s|"
                      r"\(the interval'?s sound[^)]*\)|modality|both|video|audio", " ", str(entry), flags=re.I)
        return len(re.findall(r"[A-Za-z\u4e00-\u9fff]{2,}", core)) < 3

    def _restates_option(sent):
        st = _toks(sent)
        if not st:
            return False
        for ot in _opt_toks:
            if len(st & ot) >= 0.8 * len(ot):
                return True
        return False

    def _clean_note(text):
        if not text:
            return ""
        keep = []
        body = " ".join(str(text).split())
        body = _VERDICT.sub("", body)
        body = _LETTER.sub("", body)
        for sent in re.split(r"(?<=[.!?])\s+", body):
            sent = _LETTER.sub("", sent)
            if sent and not _ANSWERISH.match(sent) and not (_memfix and (_restates_option(sent) or _STATUS.search(sent))):
                keep.append(sent)
        out = " ".join(keep).strip(" .")
        return (out + ".") if out and not out.endswith((".", "!", "?")) else (out if out else "nothing relevant")

    def _sanitize_handover(text):
        body = " ".join(str(text or "").split())
        lines = [l.strip() for l in re.split(r"(?=(?:Question|Seen|Best answer so far|Still missing)\s*:)", body) if l.strip()]
        parts = {}
        for l in lines:
            m = re.match(r"(Question|Seen|Best answer so far|Still missing)\s*:\s*(.*)", l, re.I | re.S)
            if m:
                parts[m.group(1).lower()] = m.group(2).strip()
        q_model = parts.get("question", "")
        if q_model and q_model[:60].lower() != str(problem_statement)[:60].lower():
            mech["handover_drift"] += 1
        missing = parts.get("still missing", "")
        best = parts.get("best answer so far", "undecided")
        if missing and not re.match(r"^(nothing|none|no\b|n/a|-)", missing, re.I):
            best = "undecided"
        seen = parts.get("seen", "") or "nothing recorded"
        if _memfix:
            _copied = re.compile(r"Sydney Harbour|opened 1932|watch 40-60s|red mug|narrator lifts|^\W*\.\.\.|\(where\)|"
                                 r"^\W*(nothing|none)\W*$", re.I)
            ents = [e.strip(" -") for e in re.split(r"(?:^|\s)-\s+(?=\S)", " " + seen) if e.strip(" -")]
            kept = [e for e in ents if not _copied.search(e) and not _restates_option(e) and not _status_only(e)]
            if len(kept) < len(ents):
                mech["handover_drift"] += 1
            seen = " - ".join(kept) if kept else "nothing recorded"
            if best.lower() != "undecided":
                if getattr(env, "answer_format", "") == "choice":
                    m_b = re.match(r"^\W*(?:[Oo]ption\s+)?([A-H])(?![A-Za-z])", best)
                    best = m_b.group(1) if m_b else "undecided"
                elif re.match(r"^\W*(a short answer|one letter|\.\.\.)", best, re.I):
                    best = "undecided"
            if re.match(r"^\W*(\.\.\.|,?\s*or nothing)", missing or "", re.I):
                missing = "unknown"
        out = (f"Question: {problem_statement}\nSeen: {seen[:700]}\nBest answer so far: {best[:200]}\n"
               f"Still missing: {(missing or 'unknown')[:300]}")
        return out

    async def _evidence_notes(seg):
        if memory is None or seg is None or os.getenv("OMNIPLEXRL_EVIDENCE_NOTES", "1") == "0":
            return
        from verl.utils.rl_data.rl_dataset import _load_audio
        from omniplexrl.core.graph_memory import _call_address
        recs = [r for r in (getattr(env, "retrievals", []) or [])
                if str(r.get("node_path") or "") == seg.node_path and not r.get("evidence_note")
                and (r.get("image_paths") or r.get("audio_paths"))
                and str(r.get("type") or "") not in ("branch", "return", "finish")
                and not (_memfix and int(r.get("n_results", 1) or 0) == 0)]
        for r in recs[:int(os.getenv("OMNIPLEXRL_EVIDENCE_NOTES_MAX", "6") or 6)]:
            imgs, auds = [], []
            for pth in (r.get("image_paths") or [])[:6]:
                cap = 768 * 784 if "_768" in os.path.basename(str(pth)) else 384 * 784
                im = env._load_image(pth, cap) if hasattr(env, "_load_image") else None
                if im is not None:
                    imgs.append(im)
            for pth in (r.get("audio_paths") or [])[:1]:
                w = _load_audio(pth)
                if w is not None and len(w) >= 8000:
                    auds.append(w)
            if not imgs and not auds:
                continue
            addr = _call_address(r)
            obs_text = " ".join(str(((r.get("raw_results") or [{}])[0] or {}).get("text", "")).split())[:500]
            if _memfix and str(r.get("type") or "") in ("watch", "read_page"):
                obs_text = "the frames and sound above" if r.get("audio_paths") else "the images above"
            qimgs = []
            if str(r.get("type") or "") in ("search", "search_by_image") and initial_images:
                qimgs = list(initial_images)[:1]
            lead = "The first image is the question's own photograph; the rest are what the tool returned.\n" if qimgs else ""
            parts = ([{"type": "image"} for _ in qimgs] + [{"type": "image"} for _ in imgs] + [{"type": "audio"} for _ in auds]
                     + [{"type": "text", "text": f"{lead}Question: {question_stem if _memfix else problem_statement}\n"
                                                  f"Tool result ({addr}): {obs_text}\n"
                                                  f"What here bears on the question?"}])
            imgs = qimgs + imgs
            chat = [{"role": "system", "content":
                     "You are recording evidence for a question. Look at what a tool returned and write, in at "
                     "most three sentences, what in it bears on the question: quote the exact words, numbers, "
                     "names, captions or timestamps you see. If nothing bears on it, write 'nothing relevant'. "
                     "Do not answer the question and do not name an option or a letter: record what is shown, "
                     "nothing more; do not guess."},
                    {"role": "user", "content": parts}]
            try:
                na = Agent(llm_client, chat, tokenizer, config, prompt_turn=2, processor=processor)
                na.no_retry = True
                na.image_data = imgs or None
                na.audio_data = auds or None
                note = await na.step(max_new_tokens=160, free_text=True)
            except Exception as exc:
                print(f"[EVIDENCE] note failed on {addr}: {type(exc).__name__}: {exc}")
                note = None
            note = _clean_note(note)
            if note:
                r["evidence_note"] = note[:500]
                mech["notes"] += 1

    async def _fold_segment(seg, findings_text=None):
        if memory is None or seg is None:
            return
        await _evidence_notes(seg)
        try:
            if findings_text and len(str(findings_text).strip()) >= 10:
                await memory.store_findings(f"<findings>{findings_text}</findings>",
                                            agent_name=seg.agent_name, node=seg,
                                            kind="handover")
            before = getattr(seg, "_hgraph", None)
            before_n = before.number_of_nodes() if before is not None else 0
            await memory.build_kg_for_node(node=seg, env=env)
            after = getattr(seg, "_hgraph", None)
            mech["kg_units"] += max(0, (after.number_of_nodes() if after is not None else 0) - before_n)
        except Exception as exc:
            print(f"[GraphMem] fold failed on {seg.node_path}: {type(exc).__name__}: {exc}")

    async def _memory_block(seg, description, prompt_text):
        if memory is None:
            return ""
        try:
            ctx = await memory.retrieve_context(branch_prompt=prompt_text or "",
                                                branch_description=description or "",
                                                node=seg, original_question=problem_statement)
        except Exception as exc:
            print(f"[GraphMem] retrieve failed on {seg.node_path}: {type(exc).__name__}: {exc}")
            return ""
        ctx = (ctx or "").strip()
        if ctx:
            mech["retrievals"] += 1
            tail = ctx.split("[Re-open", 1)[1] if "[Re-open" in ctx else ""
            tail = tail.split("[Searched already", 1)[0]
            mech["reopen_addresses"] += sum(
                1 for ln in tail.splitlines() if ln.strip().startswith("- "))
        if ctx and os.getenv("OMNIPLEXRL_DEBUG_MEMORY") == "1":
            print(f"[MEMORY-BLOCK] handed to {seg.node_path}:\n{ctx}\n[/MEMORY-BLOCK]", flush=True)
        return ("\n\n<memory>\n" + ctx + "\n</memory>") if ctx else ""

    mech = {"folds": 0, "kg_units": 0, "retrievals": 0, "reopen_addresses": 0, "notes": 0, "replayed": 0,
            "handover_drift": 0, "reflections": 0}
    cur_seg = _new_segment(None, "main")
    segment_calls = int(os.getenv("SEGMENT_CALLS", "0") or 0)
    seg_calls_start = 0
    window_total = int(os.getenv("OMNIPLEXRL_WINDOW_TOTAL", "0") or 0)

    def _ctx_used(ag):
        try:
            return len(ag.context()) + ag._media_token_estimate()
        except Exception:
            return len(ag.context())
    init_used = _ctx_used(agent['main'])

    def _env_calls():
        return int(getattr(getattr(env, "env", None), "calls", 0) or 0)

    def _env_max_calls():
        return int(getattr(env, "max_calls", 8) or 8)
    current = 'main'
    session_start_time = time.time()
    iteration = 0
    seg_turns = 0
    force_fold = False
    _mgr = getattr(llm_client, 'server_manager', None)
    mask_rollout = True
    session_message = []

    _grounded_on = os.getenv("OMNIPLEXRL_GROUNDED_FINISH", "0") == "1"
    _GROUND = {"doc_pages": ("read_page",), "av_stream": ("watch",),
               "mm_kb": ("search", "search_by_image"), "text_corpus": ("search",)}
    _gtypes = {t.strip() for t in os.getenv("OMNIPLEXRL_GROUNDED_TYPES", "doc_pages,mm_kb,av_stream,text_corpus").split(",") if t.strip()}
    _GROUND = {k: v for k, v in _GROUND.items() if k in _gtypes}
    _grounded_n = [0]
    _gmin = {}
    for _kv in os.getenv("OMNIPLEXRL_GROUNDED_MIN", "").split(","):
        if ":" in _kv:
            _k, _v = _kv.split(":", 1)
            try:
                _gmin[_k.strip()] = int(_v)
            except ValueError:
                pass
    _gmax_declines = int(os.getenv("OMNIPLEXRL_GROUNDED_MAX_DECLINES", "2") or 2)
    _grounded_auto = os.getenv("OMNIPLEXRL_GROUNDED_AUTO", "0") == "1"
    _auto_pages = int(os.getenv("OMNIPLEXRL_AUTOREAD_PAGES", "3") or 3)

    def _grounded_decline(resp):
        if not _grounded_on or _grounded_n[0] >= _gmax_declines or _env_calls() >= _env_max_calls():
            return None
        _et = getattr(getattr(env, "env", None), "env_type", "")
        need = _GROUND.get(_et)
        if not need:
            return None
        _done = sum(1 for s in (getattr(env, "_action_prefix", None) or []) if s[0] in need)
        if _done >= _gmin.get(_et, 1):
            return None
        try:
            calls = env._parse(resp or "")
        except Exception:
            calls = []
        s = (resp or "").strip()
        bare = (not calls and getattr(env, "answer_format", "") == "choice" and len(s) <= 12
                and re.fullmatch(r"\W*(?:answer\s*[:：]?\s*)?\(?[A-H]\)?[.。]?\W*", s, re.I))
        if not (bare or (calls and all(c.get("name") == "finish" for c in calls))):
            return None
        _grounded_n[0] += 1
        env.stats["grounded_declined"] = env.stats.get("grounded_declined", 0) + 1
        tools = " or ".join(f"`{n}`" for n in need)
        if _done:
            return (f"Not submitted: one look is rarely enough for this question. Use {tools} once more "
                    f"for the fact your answer still relies on, then submit with `finish`."
                    f"\n[{_env_max_calls() - _env_calls()} tool call(s) left]")
        return (f"Not submitted: nothing in this episode has looked at the evidence yet. Use {tools} "
                f"first, then submit with `finish`.\n[{_env_max_calls() - _env_calls()} tool call(s) left]")

    async def _grounded_auto_action(resp):
        _e = getattr(env, "env", None)
        _et = getattr(_e, "env_type", "")
        try:
            _calls = env._parse(resp or "")
        except Exception:
            _calls = []
        _ans = ""
        for _c in _calls:
            if _c.get("name") == "finish":
                _ans = str((_c.get("arguments") or {}).get("answer") or "").strip()
        _name, _args, _note = None, None, ""
        if _et == "doc_pages":
            _read = set()
            for _u in getattr(_e, "touched", []) or []:
                if _u.get("kind") == "page":
                    try:
                        _read.add(int(_u.get("ref")))
                    except (TypeError, ValueError):
                        pass
            _cand = []
            for _u in getattr(_e, "surfaced", []) or []:
                try:
                    _pg = int(_u.get("ref"))
                except (TypeError, ValueError):
                    continue
                if _pg not in _read and _pg not in _cand:
                    _cand.append(_pg)
            _cand = _cand[:max(1, _auto_pages)]
            if _cand:
                _name, _args = "read_page", {"pages": _cand}
                _note = (f"Not submitted: the answer must rest on a page this episode has looked at. "
                         f"The pages your search ranked highest are opened below (read_page {_cand}); "
                         f"read them, then submit with `finish`, or look further.")
            elif getattr(_e, "searchable", False):
                _name, _args = "search_pages", {"query": " ".join(str(problem_statement).split())[:200], "topk": 5}
                _note = ("Not submitted: nothing in this episode has looked at the document. Its pages were "
                         "searched with the question below; open the likely ones with `read_page`, then finish.")
        elif _et == "text_corpus":
            _q = " ".join(_ans.split())
            if _q and len(_q.split()) <= 12 and _q.lower().strip(" .") not in (
                    "none", "unknown", "unsure", "not applicable", "n/a", "no", "yes", "not mentioned"):
                _name, _args = "search", {"query": _q, "topk": 5}
                _note = (f"Not submitted: one search rarely settles this kind of question. To check your "
                         f"proposed answer {_q!r}, the corpus was searched for it; the passages are below. "
                         f"Confirm it, revise it, or search once more for the fact still missing, then finish.")
        elif _et == "mm_kb":
            try:
                _tn = env.tool_names() or []
            except Exception:
                _tn = []
            if "search_by_image" in _tn:
                _name, _args = "search_by_image", {"topk": 5}
                _note = ("Not submitted: the question points at its picture, and nothing has looked it up "
                         "yet. The knowledge base was searched by that image below; identify the subject "
                         "from the matching entry, then submit with `finish`.")
        if _name is None:
            return None
        _sig = (_name, json.dumps(_args or {}, sort_keys=True, default=str))
        if _sig in (getattr(env, "_seen_calls", None) or set()):
            return None
        _synthetic = "<tool_call>\n" + json.dumps({"name": _name, "arguments": _args}) + "\n</tool_call>"
        _obs = await run_action(env, _synthetic, node_path=cur_seg.node_path)
        if not isinstance(_obs, dict):
            _obs = {"observation": str(_obs) if _obs is not None else "Empty", "media": None, "tool": _name}
        _obs["observation"] = _note + "\n\n" + str(_obs.get("observation") or "")
        _obs["declined"] = True
        _obs["tool"] = _obs.get("tool") or _name
        env.stats["grounded_auto"] = env.stats.get("grounded_auto", 0) + 1
        print(f"[GROUNDED-AUTO] {_et}: {_name} {json.dumps(_args)[:80]}", flush=True)
        return _obs

    async def _text_reflect(_obs_text):
        if os.getenv("OMNIPLEXRL_REFLECT_TEXT", "0") != "1" or not isinstance(_obs_text, str) or len(_obs_text) <= 300:
            return ""
        _hop = os.getenv("OMNIPLEXRL_REFLECT_HOP", "0") == "1"
        try:
            _sys = ("You are reading search results for a question. In at most two sentences, say what in "
                    "them bears on the question -- quote the exact names, dates or numbers -- or say that "
                    "nothing does. Do not answer the question; do not choose.")
            if _hop:
                _sys += (" Then, in one more sentence starting with 'Still to look up:', name the single fact "
                         "or entity that must still be searched for before the question can be answered, "
                         "or write 'Still to look up: nothing'.")
            _rc = [{"role": "system", "content": _sys},
                   {"role": "user", "content": f"Question: {problem_statement}\n\nResults:\n{_obs_text[:2500]}"}]
            _ra = Agent(llm_client, _rc, tokenizer, config, prompt_turn=2, processor=processor)
            _ra.no_retry = True
            _raw = await _ra.step(max_new_tokens=(150 if _hop else 120), free_text=True)
            _rn = _clean_note(_raw)
            print(f"[REFLECT] raw={'None' if _raw is None else len(_raw)} note={len(_rn)}", flush=True)
            return _rn if _rn and _rn != "nothing relevant" else ""
        except Exception as exc:
            print(f"[REFLECT] failed: {type(exc).__name__}: {exc}")
            return ""

    _prefetch = {t.strip() for t in os.getenv("OMNIPLEXRL_PREFETCH", "").split(",") if t.strip()}
    _pf_et = getattr(getattr(env, "env", None), "env_type", "")
    if _prefetch and _pf_et in _prefetch and agent[current].chat and agent[current].chat[-1]['role'] == 'user':
        _pf_name, _pf_args, _pf_note = None, None, ""
        try:
            _pf_tools = env.tool_names() or []
        except Exception:
            _pf_tools = []
        if _pf_et == "mm_kb" and "search_by_image" in _pf_tools and initial_images:
            _pf_name = "search_by_image"
            _pf_args = {"topk": int(os.getenv("OMNIPLEXRL_PREFETCH_TOPK_KB", "5") or 5)}
            _pf_note = ("Before your first call, the knowledge base was searched by the question's own photograph; "
                        "the best-matching entries are below (this counted as one call). Identify the subject from "
                        "them, look further if none of them is it, then submit with `finish`.")
        elif _pf_et == "text_corpus" and "search" in _pf_tools:
            _pf_name = "search"
            _pf_args = {"query": " ".join(str(problem_statement).split())[:1000],
                        "topk": int(os.getenv("OMNIPLEXRL_PREFETCH_TOPK_TEXT", "5") or 5)}
            _pf_note = ("Before your first call, the corpus was searched with the question itself; the passages are "
                        "below (this counted as one call). Search once more for the fact they do not settle, "
                        "then submit with `finish`.")
        if _pf_name is not None:
            try:
                _synthetic = "<tool_call>\n" + json.dumps({"name": _pf_name, "arguments": _pf_args}) + "\n</tool_call>"
                _obs = await run_action(env, _synthetic, node_path=cur_seg.node_path)
                if _obs is not None:
                    if not isinstance(_obs, dict):
                        _obs = {"observation": str(_obs), "media": None, "tool": _pf_name}
                    _text = _pf_note + "\n\n" + str(_obs.get("observation") or "")
                    if _pf_et == "text_corpus" and os.getenv("OMNIPLEXRL_REFLECT_PREFETCH", "1") == "1":
                        _rn0 = await _text_reflect(str(_obs.get("observation") or ""))
                        if _rn0:
                            _text += f"\n[What bears on the question: {_rn0}]"
                            mech["reflections"] += 1
                    agent[current].append({'role': 'assistant', 'content': ""})
                    session_message.append({'role': 'assistant', 'content': ""})
                    _pf_media = _obs.get("media")
                    agent[current].append_observation(
                        {'observation': _text, 'media': _pf_media} if _pf_media else _text)
                    session_message.append(agent[current].chat[-1])
                    env.stats["prefetch"] = 1
                    print(f"[PREFETCH] {_pf_et}: {_pf_name} {json.dumps(_pf_args)[:80]}", flush=True)
            except Exception as exc:
                print(f"[PREFETCH] failed: {type(exc).__name__}: {exc}", flush=True)

    while iteration < max_turn:
        if time.time() - session_start_time > session_timeout:
            print('[SESSION] Session Timeout')
            break

        iteration += 1

        if window_total > 0:
            context_full = enable_summary and _ctx_used(agent[current]) > window_total * 0.9
        else:
            context_full = enable_summary and _ctx_used(agent[current]) - init_used > config.response_length * 0.95
        if force_fold:
            context_full = enable_summary
            force_fold = False
        if context_full:
            env.stats['window_hit'] = 1
        budget_fold = (segment_calls > 0 and _env_calls() - seg_calls_start >= segment_calls
                       and seg_turns >= 2
                       and _env_calls() < _env_max_calls() and agent[current].chat[-1]['role'] == 'user')
        if context_full or budget_fold:
            if len(agent) >= max_session:
                print('[SESSION] Session OOC after session', len(agent))
                break
            if context_full:
                agent[current].rollback(k=2)
            else:
                print(f'[FOLD] segment {cur_seg.node_path} spent {_env_calls() - seg_calls_start} calls; handing over')
            agent[current].append({'role': 'assistant', 'content': "", })
            agent[current].append({'role': 'user', 'content': summary_prompt})
            session_message.append({'role': 'user', 'content': summary_prompt})
            response = await agent[current].step(free_text=True)
            session_message.append({'role': 'assistant', 'content': response})
            if response is None:
                break
            summary = extract_summary(response) or response
            summary = _sanitize_handover(summary)
            await _fold_segment(cur_seg, summary)
            mech["folds"] += 1
            cur_seg = _new_segment(cur_seg, current + '+')
            seg_calls_start = _env_calls()
            seg_turns = 0
            mem_block = await _memory_block(cur_seg, "continue the task", summary)
            _left = max(0, _env_max_calls() - _env_calls())
            next_session_prompt = (
                f"You are continuing this task in a fresh context. A previous session of yours made "
                f"the progress below; read it, then act.\n\n<previous_progress>\n{summary}\n"
                f"</previous_progress>" + mem_block
                + "\n\nDo not write another summary. Your reply must be exactly one tool call inside "
                  "<tool_call></tool_call> -- a tool from the list to look further, or `finish` "
                  "with the answer."
                + (f"\n[{_left} tool call(s) left. Use them if the summary is not enough to answer; "
                   f"otherwise submit with `finish`.]" if _left else
                   "\n[No tool calls left. Answer now with the `finish` tool, using what you have seen.]"))
            _am = getattr(cur_seg, "ancestor_media", None) or {}
            _n_img = int(os.getenv("OMNIPLEXRL_REPLAY_MEDIA", "0") or 0)
            _rimgs, _rauds = [], []
            if _n_img > 0 and hasattr(env, "_load_image"):
                for _pth in list(_am.get("images") or [])[:_n_img]:
                    _cap = 768 * 784 if "_768" in os.path.basename(str(_pth)) else 384 * 784
                    _im = env._load_image(_pth, _cap)
                    if _im is not None:
                        _rimgs.append(_im)
                if not initial_audios:
                    from verl.utils.rl_data.rl_dataset import _load_audio as _la
                    for _pth in list(_am.get("audios") or [])[:1]:
                        _w = _la(_pth)
                        if _w is not None and len(_w) >= 8000:
                            _rauds.append(_w)
            current = current + '+'
            agent[current] = Agent(llm_client, user_prompt, tokenizer, config, prompt_turn=prompt_turn, processor=processor)
            agent[current].image_data = (list(initial_images or []) + _rimgs) or None
            agent[current].video_data = (list(initial_videos) if initial_videos else None)
            agent[current].audio_data = (list(initial_audios or []) + _rauds) or None
            agent[current].append({'role': 'assistant', 'content': ""})
            if _rimgs or _rauds:
                mech["replayed"] += len(_rimgs) + len(_rauds)
                agent[current].append({'role': 'user', 'content':
                    [{"type": "image"} for _ in _rimgs] + [{"type": "audio"} for _ in _rauds]
                    + [{"type": "text", "text": "The evidence the memory retrieved, shown again above.\n" + next_session_prompt}]})
            else:
                agent[current].append({'role': 'user', 'content': next_session_prompt})
            session_message.append({'role': 'user', 'content': next_session_prompt})

        response = await agent[current].step()

        if response is None:
            if getattr(_mgr, 'rejected_too_long', False):
                env.stats['window_hit'] = 1
            if (getattr(_mgr, 'rejected_too_long', False) and enable_summary
                    and len(agent) < max_session and agent[current].chat[-1]['role'] == 'user'):
                _mgr.rejected_too_long = False
                force_fold = True
                print('[CONTEXT-FULL] engine refused the prompt; handing over instead of ending')
                continue
            break

        session_message.append({'role': 'assistant', 'content': response})
        seg_turns += 1
        _declined = _grounded_decline(response)
        if _declined:
            observation = {"observation": _declined, "declined": True}
            if _grounded_auto:
                _auto = await _grounded_auto_action(response)
                if _auto is not None:
                    observation = _auto
        else:
            observation = await run_action(env, response, node_path=cur_seg.node_path)
        if observation is None:
            mask_rollout = False
            break

        if agent[current].chat[-1]['role'] == 'user':
            print('[ROLE ERROR]')
            print(agent[current].chat[-1])
            agent[current].append({'role': 'assistant', 'content': str(response)})

        media = None
        _tool = None
        if isinstance(observation, dict):
            media = observation.get('media', None)
            _tool = observation.get('tool')
            if observation.get('declined'):
                agent[current].mask_last_response()
            anchor = observation.get('anchor', None)
            if anchor is not None:
                try:
                    for k in range(len(agent[current].additional_info) - 1, -1, -1):
                        if agent[current].chat[k].get('role') == 'assistant':
                            info = agent[current].additional_info[k]
                            if not isinstance(info, dict):
                                info = agent[current].additional_info[k] = {}
                            info['anchor'] = anchor
                            break
                except Exception:
                    pass
            observation = observation.get('observation', 'Empty')

        _has_media = bool(media and any(media.get(k) for k in ("images", "videos", "audios")))
        if (os.getenv("OMNIPLEXRL_REFLECT_TEXT", "0") == "1" and not _has_media
                and isinstance(observation, str) and len(observation) > 300
                and _tool == 'search'):
            try:
                _rn = await _text_reflect(observation)
                if _rn:
                    observation = observation + f"\n[What bears on the question: {_rn}]"
                    mech["reflections"] += 1
                    for _rec in reversed(getattr(env, "retrievals", []) or []):
                        if (str(_rec.get("node_path") or "") == cur_seg.node_path and str(_rec.get("type") or "") == "search"
                                and not _rec.get("evidence_note")):
                            _rec["evidence_note"] = _rn[:500]
                            break
            except Exception as exc:
                print(f"[REFLECT] failed: {type(exc).__name__}: {exc}")

        agent[current].append_observation(
            {'observation': observation, 'media': media} if media else observation)
        session_message.append(agent[current].chat[-1])

    _done = getattr(env, 'is_finish', False) or getattr(env, 'finish', False)
    if not _done and agent[current].chat and agent[current].chat[-1]['role'] == 'user':
        _ask = "[No tool calls left. Answer now with the `finish` tool, using what you have seen.]"
        if os.getenv("OMNIPLEXRL_ANSWER_FORMAT_HINT", "0") == "1":
            if getattr(env, "answer_format", "") == "choice":
                _ask += " Reply with the option letter only."
            elif (getattr(getattr(env, "env", None), "env_type", "") in
                  {t.strip() for t in os.getenv("OMNIPLEXRL_SPAN_HINT_TYPES", "").split(",") if t.strip()}):
                _ask += SPAN_HINT
        try:
            agent[current].append({'role': 'assistant', 'content': ""})
            agent[current].append({'role': 'user', 'content': _ask})
            session_message.append({'role': 'user', 'content': _ask})
            response = await agent[current].step()
            if response:
                session_message.append({'role': 'assistant', 'content': response})
                await run_action(env, response, node_path=cur_seg.node_path)
                if not (getattr(env, 'is_finish', False) or getattr(env, 'finish', False)) \
                        and hasattr(env, '_record_answer') and hasattr(env, '_clean'):
                    env._record_answer(env._clean(response), finished=False)
                env.stats['forced_answer'] = 1
        except Exception as exc:
            print(f"[FORCED-ANSWER] failed: {type(exc).__name__}: {exc}")

    env.stats['session_time'] = time.time() - session_start_time
    env.stats['folds'] = mech["folds"]
    env.stats['segments'] = seg_count[0]
    env.stats['kg_units'] = mech["kg_units"]
    env.stats['memory_reads'] = mech["retrievals"]
    env.stats['reopen_addresses'] = mech["reopen_addresses"]
    env.stats['evidence_notes'] = mech["notes"]
    env.stats['replayed_media'] = mech["replayed"]
    env.stats['handover_drift'] = mech["handover_drift"]
    env.stats['reflections'] = mech["reflections"]
    env.stats['question_note'] = 1 if question_note else 0
    env.stats['ctx_tokens_at_answer'] = max(0, len(agent[current].context()) - init_len)

    print('[TASK] Task Finish, Start Reward')
    reward_timeout_sec = getattr(config.plugin, 'reward_timeout_sec', 60 * 10) if config.plugin else 60 * 10
    try:
        score_msg, reward, reward_dict = await asyncio.wait_for(
            env.get_reward(item, agent[current].messages(), context), timeout=reward_timeout_sec)
        score = (score_msg, reward)
        print(score)
    except Exception as e:
        print(f"[Error] Getting reward: {e}")
        score, reward_dict = ("", 0), {"ans_reward": 0.0, "format_reward": 0.0, "ref_reward": 0.0}

    outs = []
    env.stats['get_final_score'] = score[1]
    if isinstance(reward_dict, dict):
        env.stats.update({k: v for k, v in reward_dict.items() if isinstance(v, (int, float, bool))})
    env.stats['traj_num'] = len(agent)
    env.stats['main_len'] = min(len(agent[current].context()) - init_len, config.response_length)
    env.stats['total_token'] = len(tokenizer.encode(print_chat(user_prompt + session_message)))
    env.stats['main_turn'] = len(agent[current].messages())

    if getattr(env, 'is_finish', False) or getattr(env, 'finish', False):
        mask_rollout = False
    if score[1] > 0:
        mask_rollout = False
    if getattr(config.plugin, 'force_unmask', False):
        mask_rollout = False

    is_finish = getattr(env, 'is_finish', False) or getattr(env, 'finish', False)
    if getattr(config.plugin, "must_finish", None):
        if not is_finish:
            score = ('', 0)

    if (not is_train and os.getenv("OMNIPLEXRL_CHOICE_VOTE", "0") in ("1", "all")
            and getattr(env, "answer_format", "") == "choice"):
        try:
            _pa = getattr(env, "predicted_answer", None)
            _optl = re.findall(r"(?m)^\s*\(?([A-H])[.):]\s*(.+?)\s*$", str(problem_statement))
            _labels = [l for l, _ in _optl]
            _raw = str(_pa[0]).strip() if _pa and _pa[0] is not None else ""
            _mo = re.match(r"^\W*([A-H])\b", _raw)
            _orig = _mo.group(1) if _mo else next(
                (l for l, t in _optl if _raw.lower().strip(" .") == t.lower().strip(" .")), "")
            if _orig in _labels and 2 <= len(_optl) <= 8:
                _stem = "\n".join(l for l in str(problem_statement).split("\n")
                                  if not re.match(r"^\s*\(?[A-H][.):]\s*", l)).strip()
                _n = len(_optl)
                _perms = [list(range(_n))[::-1], list(range(1, _n)) + [0]]
                if os.getenv("OMNIPLEXRL_CHOICE_VOTE", "0") == "all":
                    _perms = [list(range(_n))[::-1]] + [list(range(k, _n)) + list(range(k)) for k in range(1, _n)]
                _auds = list(getattr(agent[current], "audio_data", None) or initial_audios or [])[:3]
                _vas = float(os.getenv("OMNIPLEXRL_VOTE_AUDIO_SECONDS", "0") or 0)
                _wav = getattr(getattr(env, "env", None), "audio", None)
                if _vas > 0 and _wav:
                    try:
                        import numpy as _np, soundfile as _sf
                        _w, _sr = _sf.read(str(_wav), dtype="float32", always_2d=False)
                        if getattr(_w, "ndim", 1) > 1:
                            _w = _w.mean(axis=1)
                        _k = max(1, int(os.getenv("OMNIPLEXRL_VOTE_AUDIO_CHUNKS", "3") or 3))
                        _cl = int(_vas / _k * _sr)
                        if len(_w) > _k * _cl:
                            _starts = [int(i * (len(_w) - _cl) / max(_k - 1, 1)) for i in range(_k)]
                            _w = _np.concatenate([_w[t:t + _cl] for t in _starts])
                        _auds = [_w.astype("float32")]
                    except Exception as _exc:
                        print(f"[VOTE] audio load failed: {_exc}", flush=True)
                _vids = list(initial_videos or [])[:1]
                _imgs = list(initial_images or [])
                _votes = [_orig]
                for _perm in _perms:
                    _lines = "\n".join(f"{chr(65 + i)}. {_optl[j][1]}" for i, j in enumerate(_perm))
                    _parts = ([{"type": "video"} for _ in _vids] + [{"type": "audio"} for _ in _auds]
                              + [{"type": "image"} for _ in _imgs]
                              + [{"type": "text", "text": f"Question: {_stem}\n{_lines}\nReply with the option letter only."}])
                    _vc = [{"role": "system", "content": "You answer a multiple-choice question about the material "
                            "shown and heard. Reply with the option letter only."},
                           {"role": "user", "content": _parts}]
                    _va = Agent(llm_client, _vc, tokenizer, config, prompt_turn=2, processor=processor)
                    _va.no_retry = True
                    _va.video_data = _vids or None
                    _va.audio_data = _auds or None
                    _va.image_data = _imgs or None
                    _r = await _va.step(max_new_tokens=16, free_text=True)
                    _m = re.search(r"\b([A-H])\b", str(_r or ""))
                    if _m and ord(_m.group(1)) - 65 < _n:
                        _votes.append(_labels[_perm[ord(_m.group(1)) - 65]])
                import collections as _collections
                _top, _cnt = _collections.Counter(_votes).most_common(1)[0]
                if _cnt >= 2 and _top != _orig:
                    env.predicted_answer = (_top,) + tuple(_pa[1:])
                    env.stats["choice_vote_changed"] = 1
                env.stats["choice_vote"] = 1
                print(f"[VOTE] {_votes} -> {_top if _cnt >= 2 else _orig}", flush=True)
        except Exception as exc:
            print(f"[VOTE] failed: {type(exc).__name__}: {exc}", flush=True)

    if (not is_train and os.getenv("OMNIPLEXRL_KB_DIRECT", "0") == "all"
            and getattr(getattr(env, "env", None), "env_type", "") == "mm_kb" and initial_images):
        try:
            _pa = getattr(env, "predicted_answer", None)
            _ans = str(_pa[0]).strip() if _pa and _pa[0] is not None else ""
            _q = str(problem_statement)
            _imgs = list(initial_images)[:1]
            _dc = [{"role": "system", "content": "You answer a question about a photograph from what you can see "
                    "and what you know. Answer with a word or a short phrase, not a sentence."},
                   {"role": "user", "content": [{"type": "image"} for _ in _imgs]
                    + [{"type": "text", "text": f"Question: {_q}"}]}]
            if os.getenv("OMNIPLEXRL_KB_DIRECT_CONTEXT", "0") == "1":
                _blk = None
                for _nm in agent:
                    for _m in getattr(agent[_nm], "chat", []) or []:
                        if _blk or _m.get("role") == "assistant":
                            continue
                        _c = _m.get("content")
                        _t = _c if isinstance(_c, str) else "\n".join(str(x.get("text") or "") for x in (_c or []) if isinstance(x, dict))
                        _mm = re.search(r"\[([^\]\n]{2,60})\] \((?:image below|no image on file)\)\n(.{0,600})", _t, re.S)
                        if _mm:
                            _blk = f"[{_mm.group(1)}] {' '.join(_mm.group(2).split())}"
                if _blk:
                    _dc[-1]["content"][-1]["text"] = (f"A knowledge-base entry that may be the photograph's subject "
                                                      f"(it may also be wrong):\n{_blk}\n\nQuestion: {_q}")
                    env.stats["kb_direct_context"] = 1
            _da = Agent(llm_client, _dc, tokenizer, config, prompt_turn=2, processor=processor)
            _da.no_retry = True
            _da.image_data = _imgs or None
            _raw = await _da.step(max_new_tokens=32, free_text=True)
            _new = " ".join(str(_raw or "").split()).strip().strip('"\'').rstrip(".")
            if _new:
                env.predicted_answer = (_new,) + tuple(_pa[1:])
                env.stats["kb_direct"] = 1
                print(f"[KBDIRECT] {_ans[:40]!r} -> {_new[:60]!r}", flush=True)
        except Exception as exc:
            print(f"[KBDIRECT] failed: {type(exc).__name__}: {exc}", flush=True)

    _emit = list(agent) if is_train else [current]
    for name in _emit:
        out = await agent[name].get_data()
        agent_reward = score[1]
        out = AgentLoopOutput(
            prompt_ids=out['prompt_ids'],
            response_ids=out['response_ids'],
            response_mask=out['response_mask'],
            response_logprobs=out['response_logprobs'],
            multi_modal_data=(out.get('multi_modal_data') or ({'image': initial_images} if initial_images else {})) if out.get('media_in_prompt', True) else {},
            reward_score=agent_reward,
            num_turns=out['num_turns'],
            metrics=AgentLoopMetrics(),
            extra_fields={
                'messages': out['messages'],
                'env_stats': copy.deepcopy(env.stats) if hasattr(env, 'stats') else {},
                'num_branches': 0,
                'branch_names': [],
                'mask_rollout': mask_rollout,
                'is_finish': is_finish,
                'agent_name': name,
                'message_str': print_chat(session_message),
                'final_answer': (getattr(env, 'predicted_answer', None) or (None,))[0],
                'session_messages': None if is_train else list(session_message),
                'meta_info': f"N: {len(agent)} | {name}",
                'process_reward_mask': out['process_reward_mask'],
                'uid': uid,
                'gen_uid': gen_uid,
            }
        )

        outs.append(copy.deepcopy(out))

    if max_traj is not None and len(outs) > max_traj:
        idx = [0] + sorted(random.sample(range(1, len(outs)), k=max_traj - 1))
        outs = [outs[i] for i in idx]
    return outs
