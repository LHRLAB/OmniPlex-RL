from __future__ import annotations

import collections
import copy
import json
import math
import os
import re
import sys
import threading
import weakref
from pathlib import Path
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omniplexrl.data import schema
from omniplexrl.envs import item_env as IE
from omniplexrl.envs.episode import FINISH, parse_calls
from omniplexrl.envs.item_env import Budget, Obs, open_env

_PATCH = 28


def _first(val):
    if isinstance(val, np.ndarray):
        return val.item() if val.ndim == 0 else (val[0] if len(val) else None)
    if isinstance(val, (list, tuple)):
        return val[0] if len(val) else None
    return val


def row_from_item(item) -> dict:
    nt = getattr(item, "non_tensor_batch", None) or {}
    extra = _first(nt.get("extra_info")) or {}
    if not isinstance(extra, dict):
        extra = {}
    row = {}
    for col in schema.COLUMNS:
        if col in nt:
            row[col] = _first(nt[col])
        elif col in extra:
            row[col] = extra[col]
    return IE._as_dict(row)


_BACKEND_LOCK = threading.Lock()
_BACKEND_TRIED: set = set()


def ensure_backend(env_id: str) -> bool:
    if not env_id or env_id in IE._BACKENDS or env_id in _BACKEND_TRIED:
        return env_id in IE._BACKENDS
    with _BACKEND_LOCK:
        if env_id in IE._BACKENDS or env_id in _BACKEND_TRIED:
            return env_id in IE._BACKENDS
        _BACKEND_TRIED.add(env_id)
        try:
            if env_id in ("bcplus", "wiki18"):
                from omniplexrl.retrieval import text_bm25

                class _BM25Backend:
                    def __init__(self, corpus):
                        self.idx = text_bm25.load(corpus)

                    def search(self, query, topk=5):
                        return self.idx.search(query, topk)

                IE.register_backend(env_id, _BM25Backend(env_id))
            elif env_id in ("evqa", "infoseek"):
                from omniplexrl.retrieval.kb_clip import ClipKBRetriever, KBImages
                IE.register_backend(env_id, KBImages(env_id, ClipKBRetriever(env_id, device="cpu")))
            else:
                return False
        except Exception as exc:
            print(f"[ItemEnv] no backend for {env_id!r}: {type(exc).__name__}: {exc}")
            return False
    return env_id in IE._BACKENDS


_ENV_BY_KEY: "weakref.WeakValueDictionary[str, ItemEnvAdapter]" = weakref.WeakValueDictionary()


def _item_key(item) -> str:
    nt = getattr(item, "non_tensor_batch", None) or {}
    return str(_first(nt.get("qid")) or _first(nt.get("index")) or "")


def env_for_item(item):
    try:
        return _ENV_BY_KEY.get(_item_key(item))
    except Exception:
        return None


class ItemEnvAdapter:

    def __init__(self, config, tokenizer, ability):
        self.config = config
        self.tokenizer = tokenizer
        self.ability = ability
        plugin = getattr(config, "plugin", None)
        self.max_calls = int(getattr(plugin, "max_calls", None) or 8)
        self.max_images = int(os.getenv("OMNIPLEXRL_ITEMENV_MAX_IMAGES", "") or
                              getattr(plugin, "max_images_per_obs", None) or 4)
        self.max_frames = int(os.getenv("OMNIPLEXRL_ITEMENV_MAX_FRAMES", "") or 4)
        self.nocall_grace = int(os.getenv("OMNIPLEXRL_ITEMENV_NOCALL_GRACE", "0") or 0)
        self.must_search = bool(getattr(plugin, "must_search", True))

        self.stats = collections.Counter()
        for k in ("action", "tool_calls", "tool_errors", "repeat_calls", "is_finish",
                  "is_search", "change_answer", "images", "frames", "audios", "bounced", "empty_finish", "finish"):
            self.stats[k] = 0
        self.env_fail = False
        self.is_finish = False
        self.env = None
        self.row = {}
        self.question = ""
        self.label_answer = ""
        self.candidate_answers: list = []
        self.predicted_answer = None
        self.instance_info: dict = {}
        self.traj_hash = uuid4().hex
        self.last_response = ""
        self._seen_calls: set = set()
        self._seen_first: dict = {}
        self._action_prefix: list = []
        self._nocall_turns = 0
        self._audio_used = False
        self._prompt_has_audio = False
        self.has_perceptual_media = False

    async def init_env(self, item):
        row = row_from_item(item)
        self.row = row
        self.question = str(row.get("question") or "")
        self.label_answer = str(row.get("answer") or "")
        aliases = row.get("answer_aliases") or []
        self.candidate_answers = [str(a) for a in aliases if str(a).strip()]
        self.answer_format = str(row.get("answer_format") or "")
        self.instance_info = {
            "problem_statement": self.question,
            "query": self.question,
            "answer": self.label_answer,
            "candidate_answers": list(self.candidate_answers),
            "qid": str(row.get("qid") or ""),
            "source": str(row.get("source") or ""),
        }
        self.traj_hash = f"{row.get('qid') or 'item'}_{uuid4().hex[:12]}"

        try:
            from omniplexrl.agents.prompts import _count_media
            n_img, n_vid, n_aud = _count_media(item)
        except Exception:
            n_img = n_vid = n_aud = 0
        self._prompt_has_audio = bool(n_aud)
        self.has_perceptual_media = bool(n_img or n_vid or n_aud)

        env_id = str(row.get("env_id") or "")
        if row.get("env_type") in ("text_corpus", "mm_kb"):
            import asyncio
            await asyncio.get_running_loop().run_in_executor(None, ensure_backend, env_id)
        self.env = open_env(row, Budget(max_calls=self.max_calls))
        self.retrievals = []
        self.stats["max_calls"] = self.max_calls
        _ENV_BY_KEY[_item_key(item)] = self
        return self.env

    def tools(self) -> list:
        return self.env.tools() if self.env is not None else []

    def tool_names(self) -> list:
        return self.env.tool_names() if self.env is not None else []

    async def run_action(self, response, node_path=None):
        self.stats["action"] += 1
        self.last_response = str(response or "")
        anchor = self.anchor_key()
        calls = self._parse(self.last_response)

        if not calls:
            _bare = re.fullmatch(r"\W*(?:answer\s*[:：]?\s*)?\(?([A-H])\)?[.。]?\W*", self.last_response.strip(), re.I)
            if (os.getenv("OMNIPLEXRL_BARE_LETTER_ANSWER", "1") == "1" and self.answer_format == "choice"
                    and _bare and len(self.last_response.strip()) <= 12
                    and getattr(self, "is_train", False) and self._nocall_turns == 0
                    and os.getenv("OMNIPLEXRL_BARE_LETTER_TRAIN_DECLINE", "0") == "1"):
                self._nocall_turns += 1
                self.stats["bare_letter_declined"] += 1
                return {"observation": "No tool call found. Emit one inside <tool_call></tool_call>, "
                                       "or submit with the `finish` tool.", "declined": True}
            if (os.getenv("OMNIPLEXRL_BARE_LETTER_ANSWER", "1") == "1" and self.answer_format == "choice"
                    and _bare and len(self.last_response.strip()) <= 12):
                self.stats["bare_letter_finish"] = self.stats.get("bare_letter_finish", 0) + 1
                done = self._finish({"answer": _bare.group(1).upper()})
                if done is not None:
                    return done
                return {"action": "finish"}
            self._nocall_turns += 1
            if self._nocall_turns <= self.nocall_grace:
                return {"observation": "No tool call found. Emit one inside "
                                       "<tool_call></tool_call>, or submit with the "
                                       "`finish` tool."}
            self._record_answer(self._clean(self.last_response), finished=False)
            return {"action": "finish"}

        observation = ""
        media = {"images": [], "videos": [], "audios": []}
        first_env_call = next((i for i, c in enumerate(calls) if c["name"] != FINISH), None)
        if first_env_call is not None and any(c["name"] == FINISH for c in calls[first_env_call:]):
            calls = [c for c in calls if c["name"] != FINISH]
            observation += ("Your `finish` in this turn was not taken because you also called "
                            "tools: read their results below, then call `finish` alone.\n")
        if len(calls) > 1 and os.getenv("OMNIPLEXRL_ONE_CALL_PER_TURN", "1") == "1":
            calls = calls[:1]
            observation += ("Only your first call was executed: read its result below, then decide "
                            "the next call.\n")
        for call in calls:
            name, args = call["name"], call["arguments"]
            if name == FINISH:
                done = self._finish(args)
                if done is not None:
                    return done
                return {"action": "finish"}
            if not name:
                observation += "That tool call is not valid json.\n"
                continue
            if self.env is None:
                self.env_fail = True
                return {"observation": "This episode has no environment; answer from "
                                       "what you already know and call `finish`."}
            sig = (name, json.dumps(args or {}, sort_keys=True, default=str))
            _first = self._seen_first.get(sig)
            _reopen = (_first is not None and str(node_path or "") != _first[0] and _first[1]
                       and os.getenv("OMNIPLEXRL_REOPEN_MEDIA", "1") == "1")
            if sig in self._seen_calls and not _reopen:
                self.env.calls += 1
                self.stats["repeat_calls"] += 1
                observation += (f"You already called {name} with these exact arguments and "
                                f"got the result above. Repeating it returns the same thing. "
                                f"Use different arguments, open one of the results, or finish.\n")
                continue
            self._seen_calls.add(sig)
            self._action_prefix.append(sig)
            import asyncio
            obs = await asyncio.get_running_loop().run_in_executor(None, self.env.call, name, args)
            self.stats[f"call_{name}"] += 1
            if obs.ok:
                self.stats["tool_calls"] += 1
                self.stats["is_search"] = 1
            else:
                self.stats["tool_errors"] += 1
                if str(obs.text or "").startswith("No tool named"):
                    self.stats["unknown_tool"] += 1
            text, part = self._ingest(obs)
            if sig not in self._seen_first:
                self._seen_first[sig] = (str(node_path or ""), bool(part["images"] or part["audios"] or media.get("audio_replace")))
            if _reopen:
                self.stats["reopen_calls"] += 1
            self.retrievals.append(self._retrieval_record(name, args, obs, node_path))
            for k in media:
                media[k].extend(part[k])
            observation += text + "\n"

        left = max(0, self.max_calls - (self.env.calls if self.env else self.max_calls))
        observation += (f"\n[{left} tool call(s) left]" if left else
                        "\n[No tool calls left. Answer now with the `finish` tool, "
                        "using what you have seen.]")
        out = {"observation": observation.strip(), "anchor": anchor,
               "tool": next((c["name"] for c in calls if c["name"] != FINISH), None)}
        if any(media.values()):
            out["media"] = media
        return out

    @staticmethod
    def _retrieval_record(name, args, obs, node_path) -> dict:
        image_paths, image_times = [], []
        for m in obs.images:
            if m.get("path"):
                image_paths.append(str(m["path"]))
                image_times.append(None)
        for m in obs.videos:
            frames = m.get("video")
            frames = list(frames) if isinstance(frames, (list, tuple)) else []
            t0 = float(m.get("t0") or 0.0)
            span = max(float(m.get("t1") or t0) - t0, 0.0)
            for i, f in enumerate(frames):
                image_paths.append(str(f))
                image_times.append(t0 + (span * i / len(frames) if frames else 0.0))
        audio_paths, audio_times = [], []
        for m in obs.audios:
            if m.get("path"):
                audio_paths.append(str(m["path"]))
                try:
                    audio_times.append(float((args or {}).get("start", m.get("start")) or 0.0))
                except (TypeError, ValueError):
                    audio_times.append(float(m.get("start") or 0.0))
        ok = bool(obs.ok)
        if ok and os.getenv("OMNIPLEXRL_MEMFIX", "1") == "1" and name == "watch":
            _m = re.search(r"Watching (\d+(?:\.\d+)?)s-(\d+(?:\.\d+)?)s of (\d+(?:\.\d+)?)s", obs.text or "")
            if _m and (float(_m.group(2)) - float(_m.group(1)) < 1.0 or float(_m.group(1)) >= float(_m.group(3))):
                ok = False
            if "could not be decoded" in (obs.text or "") and not audio_paths:
                ok = False
        return {
            "type": name,
            "query": json.dumps(args or {}, ensure_ascii=False, default=str),
            "node_path": str(node_path or ""),
            "raw_results": [{"text": obs.text or ""}],
            "n_results": 1 if ok else 0,
            "image_paths": image_paths,
            "image_times": image_times,
            "audio_paths": audio_paths,
            "audio_times": audio_times,
            "transcripts": [],
        }

    def anchor_key(self) -> str:
        import hashlib
        return hashlib.sha1(json.dumps(self._action_prefix, default=str).encode()).hexdigest()[:12]

    def _parse(self, text: str) -> list:
        calls = parse_calls(text)
        if calls:
            return calls
        try:
            from omniplexrl.agents import tool_parser
        except Exception:
            return []
        return [{"name": c["function"], "arguments": c.get("arguments") or {}}
                for c in tool_parser.extract_calls(text)]

    def _finish(self, args: dict):
        answer = str(args.get("answer") or "").strip()
        if not answer:
            if not self.stats["empty_finish"]:
                self.stats["empty_finish"] += 1
                return {"observation": 'Fail to parse answer. Resubmit with the answer '
                                       'filled in, e.g. <tool_call>\n'
                                       '{"name": "finish", "arguments": {"answer": "..."}}\n'
                                       '</tool_call>'}
            answer = self._clean(self.last_response)
        if (self.must_search and not self.stats["tool_calls"]
                and not self.has_perceptual_media and not self.stats["bounced"]):
            self.stats["bounced"] += 1
            return {"observation": "Answer submission failed. Use the environment's tools "
                                   "to find evidence for the answer before submitting."}
        self._record_answer(answer, finished=True,
                            explanation=str(args.get("explanation") or ""),
                            confidence=str(args.get("confidence") or ""))
        return None

    def _record_answer(self, answer, finished: bool, explanation="", confidence="") -> None:
        if self.predicted_answer is not None and self.predicted_answer[0] != answer:
            self.stats["change_answer"] += 1
        self.predicted_answer = (answer, explanation, confidence)
        if finished:
            self.is_finish = True
            self.stats["is_finish"] = 1
            self.stats["finish"] += 1

    def _ingest(self, obs: Obs) -> tuple:
        media = {"images": [], "videos": [], "audios": []}
        notes = []
        room = self.max_images

        for m in obs.images:
            if room <= 0:
                break
            img = self._load_image(m.get("path"), m.get("max_pixels"))
            if img is not None:
                media["images"].append(img)
                room -= 1
        dropped = len(obs.images) - len(media["images"])
        if dropped > 0:
            notes.append(f"[{dropped} image(s) not shown: prompt budget]")

        for m in obs.videos:
            frames = m.get("video")
            frames = list(frames) if isinstance(frames, (list, tuple)) else []
            if not frames:
                notes.append("[the requested interval could not be cut into frames]")
                continue
            take = min(self.max_frames, room)
            for f in frames[:take]:
                img = self._load_image(f, m.get("max_pixels"))
                if img is not None:
                    media["images"].append(img)
                    self.stats["frames"] += 1
                    room -= 1
            if take < len(frames):
                notes.append(f"[showing {take} of {len(frames)} frames from this interval]")

        audio = self._audio_for(obs)
        if audio is not None:
            media["audios"].append(audio)
        elif obs.audios and obs.audios[0].get("path"):
            media["audio_replace"] = str(obs.audios[0]["path"])
            notes.append("[the interval's sound is now the audio you hear]")

        self.stats["images"] += len(media["images"])
        self.stats["audios"] += len(media["audios"])
        text = obs.text or ""
        if notes:
            text = (text + "\n" + " ".join(notes)).strip()
        return text, media

    def _audio_for(self, obs: Obs):
        if not obs.audios or self._prompt_has_audio or self._audio_used:
            return None
        path = obs.audios[0].get("path")
        if not path:
            return None
        self._audio_used = True
        return str(path)

    def _load_image(self, path, max_pixels=None):
        if not path:
            return None
        try:
            from PIL import Image
            with Image.open(str(path)) as fh:
                img = fh.convert("RGB")
        except Exception as exc:
            print(f"[ItemEnv] unreadable image {path!r}: {type(exc).__name__}: {exc}")
            return None
        cap = int(max_pixels or 0)
        w, h = img.size
        if cap and w * h > cap:
            s = math.sqrt(cap / float(w * h))
            nw = max(_PATCH, int(w * s) // _PATCH * _PATCH)
            nh = max(_PATCH, int(h * s) // _PATCH * _PATCH)
            img = img.resize((nw, nh))
        return img

    def _clean(self, text: str) -> str:
        import re
        t = re.sub(r"<tool_call>.*?</tool_call>", " ", text or "", flags=re.DOTALL)
        t = re.sub(r"<function=.*?</function>", " ", t, flags=re.DOTALL)
        t = re.sub(r"<(think|reason|summary)>.*?</\1>", " ", t, flags=re.DOTALL)
        return " ".join(t.split())

    async def get_reward(self, item, messages, context, predicted_answer=None):
        from omniplexrl.eval.answer_extract import score as answer_score

        if self.env_fail:
            return "", 0.0, {}
        state = self.predicted_answer if predicted_answer is None else predicted_answer
        pred = str(state[0]) if state else self._last_assistant_text(messages)
        golds = [self.label_answer] + list(self.candidate_answers)
        ans = answer_score(pred, golds, self.question) if pred else 0.0
        reward = self._shape_reward(ans)

        info = {"ans_reward": float(ans), "format_reward": float(self._format_score()),
                "ref_reward": 0.0, "calls": int(self.env.calls if self.env else 0),
                "touched": list(self.env.touched) if self.env else []}
        rec = self._recall()
        if rec is not None:
            info["interaction_recall"] = rec
            self.stats["recall"] = rec
        return "", reward, info

    def _recall(self):
        if self.env is None or not self.env.gold:
            return None
        try:
            r = float(self.env.recall())
        except Exception:
            return None
        return None if math.isnan(r) else r

    def _format_score(self) -> float:
        steps = int(self.stats.get("tool_calls", 0))
        return float(min(1.0, 0.5 * steps + 0.5 * int(self.stats.get("is_finish", 0))))

    def _shape_reward(self, answer_score: float) -> float:
        w_f = float(os.environ.get("REWARD_FORMAT_W", "1.0") or 0)
        w_a = float(os.environ.get("REWARD_ANSWER_W", "1.0") or 0)
        gate = os.environ.get("REWARD_GATE_ON_FORMAT", "1") == "1"
        fmt = self._format_score()
        gate_at = float(os.environ.get("REWARD_GATE_THRESHOLD", "1.0") or 1.0)
        ans = float(answer_score) if (not gate or fmt >= gate_at) else 0.0
        reward = w_f * fmt + w_a * ans
        _interacted = (int(self.stats.get("tool_calls", 0)) + int(self.stats.get("tool_errors", 0))
                       - int(self.stats.get("unknown_tool", 0))
                       + int(self.stats.get("repeat_calls", 0))
                       + int(getattr(self.env, "calls", 0) or 0)) > 0
        self.stats["r_no_call_zeroed"] = 0
        self.stats["r_no_call"] = 0 if _interacted else 1
        rep_w = float(os.environ.get("REWARD_REPEAT_PENALTY", "0") or 0)
        if rep_w > 0:
            rep_cap = float(os.environ.get("REWARD_REPEAT_CAP", "0.3") or 0.3)
            pen = min(rep_w * int(self.stats.get("repeat_calls", 0)), rep_cap)
            reward -= pen
            self.stats["r_repeat_penalty"] = pen
        if (getattr(self, "is_train", False) and os.environ.get("REWARD_REQUIRE_CALL", "0") == "1"
                and int(self.stats.get("r_no_call", 0) or 0) == 1
                and os.environ.get("REWARD_NO_CALL_MODE", "zero") == "zero"):
            reward = 0.0
            self.stats["r_no_call_zeroed"] = 1
        self.stats["r_format"] = fmt
        self.stats["r_answer"] = float(answer_score)
        return float(reward)

    @staticmethod
    def _last_assistant_text(messages) -> str:
        for msg in reversed(list(messages or [])):
            if msg.get("role") != "assistant":
                continue
            c = msg.get("content")
            if isinstance(c, list):
                c = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
            if str(c).strip():
                return str(c).strip()
        return ""

    async def update_dataproto(self, out, item, messages, score, reward_dict, tag="main",
                               metrics=None):
        final_score = score[1]
        out.meta_info["inference_metrics"] = metrics
        out.meta_info["generation_kwargs"] = (item.meta_info or {}).get("generation_kwargs")
        out.non_tensor_batch = copy.deepcopy(item.non_tensor_batch)
        out.non_tensor_batch["num_of_turns"] = np.array([len(messages)], dtype=object)
        out.non_tensor_batch["turn_clipped"] = np.array([False], dtype=object)
        out.non_tensor_batch["tag"] = np.array([tag, ], dtype=object)
        out.non_tensor_batch["is_summary"] = np.array([int("summary" in tag), ], dtype=object)
        out.non_tensor_batch["traj_cnt"] = np.array([1, ], dtype=object)
        stats = dict(self.stats)
        stats["score"] = final_score
        extra_data = {"score": score, "call_fail": self.env_fail, "action_fail": 0,
                      "answer_reached": True, "stats": stats,
                      "touched": list(self.env.touched) if self.env else []}
        out.non_tensor_batch["extra_data"] = np.array([extra_data, ], dtype=object)
        return out
