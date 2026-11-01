import os
import time
import copy
import uuid
from unittest.mock import patch
from itertools import groupby
import re, unicodedata
from dataclasses import dataclass
from typing import Callable, Dict, Optional
from omegaconf import DictConfig
from transformers import PreTrainedTokenizer, AutoTokenizer
import aiohttp
import torch
from pydantic import BaseModel
from typing import Any, Optional
import asyncio
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput


def select_env(ability, config, extra_info=None):
    workflow = None
    try:
        workflow = getattr(getattr(config, "plugin", None), "workflow", None)
    except Exception:
        workflow = None
    if 'ItemEnv' in ability:
        from omniplexrl.envs.item_env_adapter import ItemEnvAdapter
        EnvClass = ItemEnvAdapter
    else:
        raise ValueError(
            f"Unsupported ability in the main-experiment release: {ability!r}"
        )
    return EnvClass


def decode_conversation(input_ids: list[int], tokenizer) -> tuple[list[dict[str, str]], str]:
    decoded_str = tokenizer.decode(input_ids, skip_special_tokens=False)
    pattern = re.compile(
        re.escape(tokenizer.bos_token)
        + r'(system|user|assistant|tool)\n'
        + r'(.*?)'
        + r'(?=' + re.escape(tokenizer.eos_token) + r')',
        re.DOTALL,
    )
    matches = pattern.findall(decoded_str)
    conversation = [{'role': role, 'content': content} for role, content in matches]
    return conversation, decoded_str

def truncate_text(
        text: str,
        max_lines: int | None = None,
        max_length: int | None = None,
        merge_repeat: bool = False,
        merge_num: int = 128,
        keep_tail_lines: int = 5,
) -> str:
    lines = text.splitlines()

    if merge_repeat:
        merged: list[str] = []
        for line, group in groupby(lines):
            grp = list(group)
            cnt = len(grp)
            if cnt > merge_num:
                merged += [line] * 2
                merged.append(f"[This line repeated {cnt - 4} more times]")
                merged += [line] * 2
            else:
                merged += grp
        lines = merged

    if max_lines is not None and len(lines) > max_lines:
        total = len(lines)
        if max_lines <= keep_tail_lines + 1:
            lines = lines[:max_lines]
        else:
            head_count = max_lines - keep_tail_lines - 1
            head = lines[:head_count]
            tail = lines[-keep_tail_lines:]
            omitted = total - head_count - keep_tail_lines
            lines = head + [f"… {omitted} lines omitted …"] + tail

    if max_length is not None:
        truncated_lines: list[str] = []
        for line in lines:
            if len(line) > max_length:
                truncated_lines.append(line[:max_length] + "… (truncated)")
            else:
                truncated_lines.append(line)
        lines = truncated_lines
    return "\n".join(lines)


def is_weird(text, repeat_n=128, cjk_limit=128):
    s = unicodedata.normalize('NFKC', text)
    if re.search(rf'(.)\1{{{repeat_n - 1},}}|(.{{2,12}})\2{{{repeat_n - 1},}}', s):
        return True
    CJK = ((0x4E00, 0x9FFF), (0x3040, 0x309F), (0x30A0, 0x30FF), (0xAC00, 0xD7AF))
    cjk_count = sum(any(a <= ord(c) <= b for a, b in CJK) for c in s)
    return cjk_count >= cjk_limit or (len(s) > 0 and cjk_count / len(s) > 0.8)

class LLMClass:
    async def create_completion(self, input_ids, **kwargs):
        raise NotImplemented

class CallLLM(LLMClass):
    def __init__(self, url, tokenizer, config, loop, **kwargs):
        self.server_manager = url
        self.tokenizer = tokenizer
        self.config = config
        self.loop = loop

    async def _create_completion(self, input_ids, **kwargs):
        from uuid import uuid4

        max_len = kwargs.pop('max_len', None) or self.config.prompt_length + self.config.response_length
        max_len = min(max_len, self.config.prompt_length + self.config.response_length)
        max_new_tokens = max_len - len(input_ids)
        if hasattr(self.config, 'plugin') and getattr(self.config.plugin, 'turn_max_new_tokens', -1) > 0:
            max_new_tokens = min(max_new_tokens, self.config.plugin.turn_max_new_tokens)
        if 'max_new_tokens' in kwargs:
            max_new_tokens = min(max_new_tokens, kwargs['max_new_tokens'])

        if max_new_tokens < 10:
            print(f"[info] max_new_tokens {max_new_tokens}, skip rollout (max_len={max_len}, input_len={len(input_ids)}, cfg_prompt={self.config.prompt_length}, cfg_resp={self.config.response_length})")
            return None

        uid = kwargs.pop('uid', None) or uuid4().hex

        sampling_params = kwargs.pop('sampling_params', None) or {}
        sampling_params = {
            'temperature': sampling_params.get('temperature', float(os.getenv('OMNIPLEXRL_ROLLOUT_TEMP', '0.7'))),
            'top_p': sampling_params.get('top_p', float(os.getenv('OMNIPLEXRL_ROLLOUT_TOP_P', '0.95'))),
            'max_tokens': max_new_tokens,
            'logprobs': sampling_params.get('logprobs', True),
        }
        free_text = bool(kwargs.pop('free_text', False))
        if (not free_text and os.getenv("OMNIPLEXRL_MEMFIX", "1") == "1"
                and os.getenv("OMNIPLEXRL_STOP_AT_CALL", "1") == "1"):
            _close = getattr(self, "_tool_close_id", None)
            if _close is None:
                try:
                    ids = self.tokenizer.encode("</tool_call>", add_special_tokens=False)
                    _close = ids[0] if len(ids) == 1 else -1
                except Exception:
                    _close = -1
                self._tool_close_id = _close
            if _close is not None and _close >= 0:
                sampling_params['stop_token_ids'] = [int(_close)]

        image_data = kwargs.pop('image_data', None)
        video_data = kwargs.pop('video_data', None)
        audio_data = kwargs.pop('audio_data', None)
        try:
            _img_pad_id = getattr(self.tokenizer, 'image_token_id', None)
            if _img_pad_id is None:
                _img_pad_id = self.tokenizer.convert_tokens_to_ids('<|image_pad|>')
            _n_pad = sum(1 for t in input_ids if t == _img_pad_id) if _img_pad_id is not None else 0
            if _n_pad > 0 and not image_data:
                print(f"[CallLLM] WARNING: prompt has {_n_pad} <|image_pad|> tokens but image_data is empty/None. uid={uid[:20]}")
        except Exception:
            pass
        _t_req = time.time()
        output = await self.server_manager.generate(
            request_id=uid,
            prompt_ids=input_ids,
            sampling_params=sampling_params,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
        )
        if os.getenv('OMNIPLEXRL_DEBUG_RESP'):
            _dt = time.time() - _t_req
            _n_out = len(output.token_ids) if output is not None else 0
            print(f"[LLM-REQ] uid={str(uid)[:28]} prompt={len(input_ids)} "
                  f"img={len(image_data or [])} vid={len(video_data or [])} "
                  f"aud={len(audio_data or [])} max_tokens={max_new_tokens} "
                  f"out={_n_out} dt={_dt:.1f}s tok/s={_n_out / max(_dt, 1e-6):.1f}")

        if output is None or len(output.token_ids) == 0:
            return None

        response_text = await self.loop.run_in_executor( None, lambda: self.tokenizer.decode(output.token_ids, skip_special_tokens=True))

        return {
            "choices": [{
                "message": {
                    "content": response_text,
                    "raw_output_ids": output.token_ids,
                    "response_log_probs": output.log_probs if hasattr(output, 'log_probs') else [0.0] * len(
                        output.token_ids),
                    "extra_data": {"input_ids": input_ids},
                    "metrics": {}
                }
            }]
        }

    async def create_completion(self, input_ids, **kwargs):
        completion = await self._create_completion(input_ids, **kwargs)
        return completion


def truncate_prompt(chat, prompt_length, tokenizer, prompt_turn):
    exceed_len = len(tokenizer.apply_chat_template(chat[:prompt_turn])) + 8 - prompt_length
    _cut_idx = 1
    while exceed_len > 0:
        print('[PROMPT] now exceed', exceed_len, 'work on cut turn', _cut_idx)
        if _cut_idx >= len(chat):
            break
        chat[_cut_idx]['content'] = tokenizer.decode(
            tokenizer.encode(chat[_cut_idx]['content'], add_special_tokens=False)[
                exceed_len + 4:], add_special_tokens=False)
        exceed_len = len(tokenizer.apply_chat_template(chat[:prompt_turn])) + 8 - prompt_length
        _cut_idx = _cut_idx + 1
        if _cut_idx >= prompt_turn:
            break
    return chat


def budget_reminder(turns_left: int, max_turn: int = 0) -> str:
    override = os.getenv("OMNIPLEXRL_FINISH_PRESSURE_TURNS", "")
    limit = int(override) if override else (max(3, round(max_turn / 3)) if max_turn else 4)
    if not limit or not 0 < turns_left <= limit:
        return ""
    return (
        f"\n\n[BUDGET] {turns_left} turn(s) left. You MUST call <function=finish> "
        "with your best answer before the budget runs out — commit to the most "
        "probable answer even if the evidence is incomplete."
    )


class AgentContext:
    def __init__(self, chat, tokenizer, config, prompt_turn=2):
        self.tokenizer = tokenizer
        self.config = config
        self.init_len = len(chat)
        self.prompt_turn = prompt_turn

        if hasattr(config, 'actor_rollout_ref'):
            self.prompt_length = config.actor_rollout_ref.rollout.prompt_length
            self.response_length = config.actor_rollout_ref.rollout.response_length
        else:
            self.prompt_length = config.prompt_length
            self.response_length = config.response_length

        self.context_uid = str(uuid.uuid4())

        self.image_data: list | None = None
        self.video_data: list | None = None
        self.audio_data: list | None = None

        self.chat = copy.deepcopy([turn for turn in chat])
        self.chat = truncate_prompt(self.chat, config.prompt_length, tokenizer, prompt_turn)
        self.chat_completions = [None for _ in range(len(self.chat))]
        self.chat_ids = [self.get_turn_context(i) for i in range(len(self.chat))]
        self.log_probs = [[0.0] * len(turn) for turn in self.chat_ids]
        self.token_mask = [[False] * len(turn) for turn in self.chat_ids]
        self.additional_info = [None for _ in self.chat_ids]
        self.generation_prompt = None
        self.metrics = None
        self.prompt_ids_len = len(sum(self.chat_ids[:prompt_turn], []))

    def get_turn_context(self, i):
        tokens = self.tokenizer.apply_chat_template(self.chat[:i + 1], add_generation_prompt=False, tokenize=True)
        prev = self.tokenizer.apply_chat_template(self.chat[:i], add_generation_prompt=False,
                                                  tokenize=True) if i > 0 else []
        turn_tokens = tokens[len(prev):]
        return turn_tokens

    def get_generation_prompt(self):
        if self.generation_prompt is None:
            tokens = self.tokenizer.apply_chat_template(self.chat, add_generation_prompt=False, tokenize=True)
            add_tokens = self.tokenizer.apply_chat_template(self.chat, add_generation_prompt=True,
                                                            tokenize=True)
            self.generation_prompt = add_tokens[len(tokens):]
        return self.generation_prompt

    def messages(self):
        return self.chat

    def context_ids(self, messages=None):
        return sum(self.chat_ids, []) + self.get_generation_prompt()

    def context(self, turn_cut: int=None):
        if turn_cut is not None:
            return sum(self.chat_ids[:turn_cut], []) + self.get_generation_prompt()
        return sum(self.chat_ids, []) + self.get_generation_prompt()

    def append(self, turn, completion=None, additional_info=None):
        self.chat.append(turn)
        self.chat_completions.append(completion)
        self.additional_info.append(additional_info)
        if completion is None:
            self.chat_ids.append(self.get_turn_context(len(self.chat) - 1))
            self.log_probs.append([0.0] * len(self.chat_ids[-1]))
            self.token_mask.append([False] * len(self.chat_ids[-1]))
        else:
            completion_tokens = completion["choices"][0]["message"]["raw_output_ids"]
            completion_log_probs = completion["choices"][0]["message"]["response_log_probs"]
            if completion_log_probs is None:
                completion_log_probs = [0.0] * len(completion_tokens)
            self.chat_ids.append(self.get_generation_prompt() + completion_tokens)
            self.log_probs.append([0.0] * len(self.get_generation_prompt()) + completion_log_probs)
            self.token_mask.append([False] * len(self.get_generation_prompt()) + [True] * len(completion_tokens))
            if len(completion_tokens) == 0 or completion_tokens[-1] != self.tokenizer.eos_token_id:
                self.chat_ids[-1].append(self.tokenizer.eos_token_id)
                self.log_probs[-1].append(0.0)
                self.token_mask[-1].append(False)

    def ingest_media(self, media) -> list:
        if not media:
            return []
        parts = []
        for item in (media.get("images") or []):
            img = None
            try:
                if hasattr(item, "convert"):
                    img = item.convert("RGB")
                else:
                    from PIL import Image
                    with Image.open(str(item)) as fh:
                        img = fh.convert("RGB")
            except Exception as exc:
                print(f"[MEDIA] unreadable image {item!r}: {type(exc).__name__}: {exc}")
                continue
            if self.image_data is None:
                self.image_data = []
            self.image_data.append(img)
            parts.append({"type": "image"})
        for item in (media.get("videos") or []):
            if not isinstance(item, (tuple, list)) or not len(item):
                print(f"[MEDIA] video must arrive decoded as (frames, meta), got {type(item).__name__}")
                continue
            if self.video_data is None:
                self.video_data = []
            self.video_data.append(item)
            parts.append({"type": "video"})
        rp = media.get("audio_replace")
        if rp:
            from verl.utils.rl_data.rl_dataset import _load_audio as _la
            wav = _la(rp)
            if wav is not None and len(wav) >= 8000 and self.audio_data:
                self.audio_data[0] = wav
        for item in (media.get("audios") or []):
            from verl.utils.rl_data.rl_dataset import _load_audio
            wav = item if hasattr(item, "dtype") else _load_audio(item)
            if wav is None:
                continue
            if len(wav) < 8000:
                print(f"[MEDIA] audio clip of {len(wav)} samples dropped (too short to encode)")
                continue
            if self.audio_data is None:
                self.audio_data = []
            self.audio_data.append(wav)
            parts.append({"type": "audio"})
        return parts

    def append_observation(self, observation, suffix: str = "") -> None:
        media = None
        if isinstance(observation, dict):
            media = observation.get("media")
            observation = observation.get("observation", "Empty")
        parts = self.ingest_media(media)
        text = str(observation) + suffix
        content = parts + [{"type": "text", "text": text}] if parts else text
        self.append({"role": "user", "content": content})
        if parts:
            self.purge_old_media()

    _MEDIA_KINDS = (("image", "image_data"), ("video", "video_data"), ("audio", "audio_data"))

    def _media_turns(self):
        out = []
        for i, msg in enumerate(self.chat):
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            counts = {}
            for part in content:
                kind = part.get("type")
                if kind in ("image", "video", "audio"):
                    counts[kind] = counts.get(kind, 0) + 1
            if counts:
                out.append((i, counts))
        return out

    def purge_old_media(self, keep_recent: int = None) -> int:
        if keep_recent is None:
            keep_recent = int(os.getenv("OMNIPLEXRL_KEEP_RECENT_MEDIA", "2"))
        turns = [(i, c) for i, c in self._media_turns() if i >= self.prompt_turn]
        victims = turns[:-keep_recent] if keep_recent > 0 else turns
        if not victims:
            return 0
        victim_ids = {i for i, _ in victims}

        for kind, attr in self._MEDIA_KINDS:
            data = getattr(self, attr, None)
            if not data:
                continue
            keep, cursor = [], 0
            for i, counts in self._media_turns():
                n = counts.get(kind, 0)
                if n and i not in victim_ids:
                    keep.extend(data[cursor:cursor + n])
                cursor += n
            keep.extend(data[cursor:])
            setattr(self, attr, keep or None)

        for i, counts in victims:
            texts = [p.get("text", "") for p in self.chat[i]["content"] if p.get("type") == "text"]
            dropped = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
            note = f"[{dropped} shown earlier, no longer in view]"
            self.chat[i] = {**self.chat[i], "content": (note + " " + " ".join(texts)).strip()}
            ids = self.get_turn_context(i)
            self.chat_ids[i] = ids
            self.log_probs[i] = [0.0] * len(ids)
            self.token_mask[i] = [False] * len(ids)

        self._media_expanded = False
        self._media_mismatch = False
        self.prompt_ids_len = len(sum(self.chat_ids[:self.prompt_turn], []))
        return len(victims)

    def mask_last_response(self):
        if self.token_mask:
            self.token_mask[-1] = [False] * len(self.token_mask[-1])

    def rollback(self, k=1):
        for i, counts in self._media_turns():
            if i >= len(self.chat) - k:
                for kind, attr in self._MEDIA_KINDS:
                    n = counts.get(kind, 0)
                    data = getattr(self, attr, None)
                    if n and data:
                        setattr(self, attr, list(data)[:max(len(data) - n, 0)] or None)
        self._media_expanded = False
        self.chat = self.chat[:-k]
        self.chat_completions = self.chat_completions[:-k]
        self.chat_ids = self.chat_ids[:-k]
        self.log_probs = self.log_probs[:-k]
        self.token_mask = self.token_mask[:-k]
        self.additional_info = self.additional_info[:-k]

    def get_metrics(self):
        if self.metrics is None:
            return {}
        return self.metrics

    def _media_pad_counts(self, model_inputs=None):
        if model_inputs is None:
            try:
                model_inputs = self._processor_outputs()
            except Exception as exc:
                print(f"[MEDIA-EXPAND] processor failed ({type(exc).__name__}: {exc}); "
                      f"leaving ids unexpanded")
                return {}
        counts = {}
        ms = getattr(getattr(self.processor, "image_processor", None), "merge_size", 2) or 2
        for key, ph in (("image_grid_thw", "<|IMAGE|>"), ("video_grid_thw", "<|VIDEO|>")):
            grid = model_inputs.get(key)
            if grid is None:
                continue
            counts[ph] = [int(t * h * w) // (ms * ms) for t, h, w in grid.tolist()]
        mask = model_inputs.get("feature_attention_mask")
        if mask is not None:
            counts["<|AUDIO|>"] = [((int(n) - 1) // 2 + 1 - 2) // 2 + 1
                                   for n in mask.sum(-1).tolist()]
        return counts

    def _expand_media_placeholders(self):
        if getattr(self, "_media_expanded", False):
            return
        if self.processor is None or not (getattr(self, 'image_data', None) or getattr(self, 'video_data', None)
                                          or getattr(self, 'audio_data', None)):
            return
        counts = self._media_pad_counts()
        if not counts:
            return
        tk = self.tokenizer
        changed = False
        for ph, pad in (("<|VIDEO|>", "<|video_pad|>"),
                        ("<|IMAGE|>", "<|image_pad|>"),
                        ("<|AUDIO|>", "<|AUDIO|>")):
            seq = counts.get(ph)
            if not seq:
                continue
            ph_id = tk.convert_tokens_to_ids(ph)
            if ph_id is None or ph_id == tk.unk_token_id:
                continue
            pad_id = tk.convert_tokens_to_ids(pad)
            if not isinstance(pad_id, int) or pad_id == tk.unk_token_id:
                pad_id = ph_id
            slots = [i for i in range(len(self.chat_ids))
                     if self.chat_completions[i] is None and ph_id in self.chat_ids[i]]
            n_ph = sum(self.chat_ids[i].count(ph_id) for i in slots)
            if n_ph != len(seq):
                print(f"[MEDIA-EXPAND] {ph}: {n_ph} placeholder(s) vs {len(seq)} item(s); skipped")
                self._media_mismatch = True
                continue
            k = 0
            for i in slots:
                new_turn = []
                for t in self.chat_ids[i]:
                    if t == ph_id:
                        new_turn.extend([pad_id] * seq[k])
                        k += 1
                    else:
                        new_turn.append(t)
                self.chat_ids[i] = new_turn
                self.log_probs[i] = [0.0] * len(new_turn)
                self.token_mask[i] = [False] * len(new_turn)
                changed = True
        if changed:
            self._media_expanded = True
        self.prompt_ids_len = len(sum(self.chat_ids[:self.prompt_turn], []))

    def _media_for_ids(self, ids):
        out = {}
        for key, pad, data in (('image', 151655, self.image_data),
                               ('video', 151656, self.video_data),
                               ('audio', 151646, self.audio_data)):
            if not data:
                continue
            n = count_media_runs(ids, pad)
            if n < len(data):
                print(f"[MEDIA-TRIM] {key}: {len(data)} listed, {n} runs kept after the response cut")
            if n > 0:
                out[key] = list(data)[:n]
        return out

    async def get_data(self):
        prompt_turn = self.prompt_turn
        prompt_length = self.prompt_length
        response_length = self.response_length

        self._expand_media_placeholders()
        prompt_turns = list(self.chat_ids[:prompt_turn])
        prompt_ids = sum(prompt_turns, [])
        if len(prompt_ids) > prompt_length:
            keep_head = min(2, len(prompt_turns))
            head, tail = prompt_turns[:keep_head], prompt_turns[keep_head:]
            while tail and len(sum(head, [])) + len(sum(tail, [])) > prompt_length:
                tail.pop(0)
            prompt_ids = sum(head + tail, [])
            if len(prompt_ids) > prompt_length:
                print('[PROMPT] prompt truncated (head too long)')
                prompt_ids = prompt_ids[-prompt_length:]
            else:
                print(f'[PROMPT] dropped {len(prompt_turns) - keep_head - len(tail)} intermediate prompt turns')

        full_response = sum(self.chat_ids[prompt_turn:], [])
        response_length = media_safe_cut(full_response, response_length)
        response_ids = full_response[:response_length]
        response_logprobs = sum(self.log_probs[prompt_turn:], [])[:response_length]
        response_mask = [1 if m else 0 for turn in self.token_mask[self.prompt_turn:] for m in turn][:response_length]
        process_reward_mask = sum([[info.get('process_reward', 0) if isinstance(info, dict) else 0] * len(turn)
                                   for turn, info in zip(self.chat_ids, self.additional_info)][prompt_turn:], [])
        process_reward_mask = [p * m for p, m in zip(process_reward_mask, response_mask)][:response_length]
        step_ids, anchor_keys, k = [], [], 0
        for turn, msg, info in list(zip(self.chat_ids, self.chat, self.additional_info))[prompt_turn:]:
            if msg.get('role') == 'assistant':
                k += 1
                anchor_keys.append(str(info.get('anchor', '')) if isinstance(info, dict) else '')
                step_ids += [k] * len(turn)
            else:
                step_ids += [0] * len(turn)
        step_ids = [s * m for s, m in zip(step_ids, response_mask)][:response_length]
        media_ids = [self.tokenizer.convert_tokens_to_ids(t) for t in
                     ("<|VIDEO|>", "<|IMAGE|>", "<|AUDIO|>", "<|video_pad|>", "<|image_pad|>", "<|audio_pad|>")]
        media_ids = {i for i in media_ids if isinstance(i, int) and i != self.tokenizer.unk_token_id}
        return {
            'prompt_ids': prompt_ids,
            'response_ids': response_ids,
            'response_logprobs': response_logprobs,
            'response_mask': response_mask,
            'process_reward_mask': process_reward_mask,
            'step_ids': step_ids,
            'anchor_keys': anchor_keys,
            'num_turns': len(self.chat_ids),
            'messages': self.chat,
            'media_in_prompt': (any(t in media_ids for t in prompt_ids)
                                and not getattr(self, "_media_mismatch", False)),
            'multi_modal_data': self._media_for_ids(prompt_ids + response_ids),
        }


_OMNI_MEDIA_PAD = {151655, 151656, 151646}
_OMNI_MEDIA_BOS = {151652, 151647}
_OMNI_MEDIA_EOS = {151653, 151648}


def media_safe_cut(ids, limit, pad_ids=_OMNI_MEDIA_PAD, bos_ids=_OMNI_MEDIA_BOS, eos_ids=_OMNI_MEDIA_EOS):
    if len(ids) <= limit:
        return len(ids)
    cut = limit
    if cut > 0 and (ids[cut - 1] in pad_ids or ids[cut - 1] in bos_ids):
        while cut > 0 and ids[cut - 1] in pad_ids:
            cut -= 1
        if cut > 0 and ids[cut - 1] in bos_ids:
            cut -= 1
    elif cut < len(ids) and ids[cut] in eos_ids:
        while cut > 0 and ids[cut - 1] in pad_ids:
            cut -= 1
        if cut > 0 and ids[cut - 1] in bos_ids:
            cut -= 1
    return cut


def count_media_runs(ids, pad_id):
    n, prev = 0, False
    for t in ids:
        cur = t == pad_id
        if cur and not prev:
            n += 1
        prev = cur
    return n


def chat_as_parts(chat):
    out = []
    for m in chat:
        c = m.get('content')
        if isinstance(c, str):
            m = {**m, 'content': [{'type': 'text', 'text': c}]}
        out.append(m)
    return out


class Agent(AgentContext):
    def __init__(self, llm_client, conversations, tokenizer, config, prompt_turn=2, processor=None):
        super().__init__(conversations, tokenizer, config, prompt_turn=prompt_turn)
        self.llm_client = llm_client
        self.retry_cjk = getattr(config.plugin, "retry_cjk", 0)
        self.info_cache = {}
        self.processor = processor

    def _processor_outputs(self):
        raw_prompt = self.processor.apply_chat_template(
            chat_as_parts(self.chat), add_generation_prompt=True, tokenize=False
        )
        proc_kwargs = {}
        if self.video_data:
            proc_kwargs["videos"] = [v[0] if isinstance(v, (tuple, list)) else v for v in self.video_data]
            metas = [v[1] for v in self.video_data if isinstance(v, (tuple, list)) and len(v) > 1]
            if metas and len(metas) == len(proc_kwargs["videos"]):
                proc_kwargs["videos_kwargs"] = {"video_metadata": metas, "do_sample_frames": False}
        if self.audio_data:
            proc_kwargs["audio"] = list(self.audio_data)
        return self.processor(
            text=[raw_prompt], images=(self.image_data or None), return_tensors="pt", **proc_kwargs
        )

    def _build_multimodal_prompt(self):
        return self._processor_outputs()["input_ids"][0].tolist()

    async def step(self, max_new_tokens=None, retry_cjk=0, free_text=False):
        if (self.image_data or self.video_data or self.audio_data) and self.processor is not None:
            try:
                prompt = self._build_multimodal_prompt()
            except Exception as _e:
                ph = {}
                for _i, _c in self._media_turns():
                    for _k, _n in _c.items():
                        ph[_k] = ph.get(_k, 0) + _n
                print(f"[MEDIA-EXPAND] {type(_e).__name__}: {str(_e)[:120]} -- placeholders={ph} "
                      f"media=img:{len(self.image_data or [])} vid:{len(self.video_data or [])} "
                      f"aud:{len(self.audio_data or [])}; ending episode", flush=True)
                return None
        else:
            prompt = self.context()
        max_len = self.prompt_length + self.config.response_length
        _wt = int(os.getenv("OMNIPLEXRL_WINDOW_TOTAL", "0") or 0)
        if _wt > 0:
            max_len = min(max_len, _wt)

        media_tokens = self._media_token_estimate()
        effective = len(prompt) + media_tokens

        trim_ok = os.getenv("OMNIPLEXRL_CONTEXT_TRIM", "1") != "0"
        if trim_ok and effective >= max_len - 64 and len(self.chat_ids) > self.prompt_turn + 1:
            gen_prompt = self.get_generation_prompt()
            head = sum(self.chat_ids[:self.prompt_turn], [])
            tail_start = self.prompt_turn + 1
            while tail_start < len(self.chat_ids):
                tail = sum(self.chat_ids[tail_start:], [])
                if len(head) + len(tail) + len(gen_prompt) + media_tokens < max_len - 64:
                    break
                tail_start += 1
            if tail_start < len(self.chat_ids):
                prompt = head + tail + gen_prompt
                print(f"[CONTEXT-TRIM] Dropped turns {self.prompt_turn}..{tail_start-1}, "
                      f"context {len(head)+len(sum(self.chat_ids[self.prompt_turn:],[]))+len(gen_prompt)}"
                      f" -> {len(prompt)} (max_len={max_len})")

        if max_new_tokens is not None:
            max_len = min(len(prompt) + max_new_tokens, 131072)
        retries = 0 if getattr(self, "no_retry", False) else int(os.getenv("OMNIPLEXRL_NOACTION_RETRIES", "2"))
        retry_temp = float(os.getenv("OMNIPLEXRL_NOACTION_RETRY_TEMP", "0.6"))
        completion, response = None, None
        for attempt in range(retries + 1):
            kw = {} if attempt == 0 else {"sampling_params": {"temperature": retry_temp, "top_p": 0.95, "logprobs": True}}
            kw["free_text"] = free_text
            try:
                completion = await self.llm_client.create_completion(
                    prompt, uid=self.context_uid, max_len=max_len, messages=self.chat,
                    image_data=self.image_data, video_data=self.video_data,
                    audio_data=self.audio_data, **kw)
            except Exception as _e:
                if "longer than the maximum model length" in str(_e):
                    print(f"[CONTEXT-FULL] ending episode: {str(_e)[:120]}")
                    return None
                raise
            if completion is None:
                return None
            response = completion["choices"][0]["message"]["content"]
            if attempt == retries or self._has_action(response):
                break
            print(f"[NOACTION-RETRY] turn parsed to no tool call (attempt {attempt + 1}/{retries}); resampling at T={retry_temp}")
        self.append({'role': 'assistant', 'content': response}, completion)
        return response

    def _media_token_estimate(self) -> int:
        n = 0
        for img in (self.image_data or []):
            w, h = getattr(img, "size", (448, 448))
            n += (w * h) // 784
        for vid in (self.video_data or []):
            frames = vid[0] if isinstance(vid, (tuple, list)) else vid
            try:
                shp = tuple(getattr(frames, "shape", ()) or ())
                if len(shp) == 4 and shp[1] in (1, 3):
                    cnt, hh, ww = shp[0], shp[2], shp[3]
                elif len(shp) == 4:
                    cnt, hh, ww = shp[0], shp[1], shp[2]
                else:
                    cnt, hh, ww = len(frames), frames[0].shape[0], frames[0].shape[1]
            except Exception:
                cnt, hh, ww = 8, 448, 448
            n += ((cnt + 1) // 2) * (hh * ww) // 784
        for wav in (self.audio_data or []):
            try:
                n += int(len(wav) / 16000 * 25)
            except Exception:
                n += 750
        return n

    @staticmethod
    def _has_action(response) -> bool:
        if not response:
            return False
        try:
            from agents.omniplexrl_agent import extract_fn_call
            if extract_fn_call(response) is not None:
                return True
        except Exception:
            pass
        return bool(re.search(r"<(answer|summary|tool_call)>", response))

    def set_cache(self, key, value):
        self.info_cache[key] = value


@dataclass
class TaskContext:
    config: DictConfig
    global_step: int
    is_train: bool
    tokenizer: PreTrainedTokenizer | AutoTokenizer | None = None
    llm_client: LLMClass = None
    processor: object = None


async def run_action(env, response, node_path=None):
    try:
        try:
            act = time.time()
            try:
                env_return = await asyncio.wait_for(
                    env.run_action(response, node_path=node_path), timeout=120.0
                )
            except TypeError as exc:
                if "node_path" not in str(exc):
                    raise
                env_return = await asyncio.wait_for(env.run_action(response), timeout=120.0)
            if time.time() - act > 10:
                print('Action Cost', time.time() - act)
        except asyncio.TimeoutError:
            print('[ACTION] Action timed out after 120 seconds')
            env_return = {'observation': 'Action timed out after 120 seconds'}
        if 'action' in env_return:
            action, arguments = env_return['action'], env_return.get('arguments', {})
            if action == 'finish':
                return None
        elif env_return.get('observation', None) == 'finish':
            return None
        media = env_return.pop('media', None)
        observation = env_return.pop('observation', 'Empty')
        tool = env_return.get('tool')
        declined = bool(env_return.get('declined'))
    except Exception as e:
        observation = f"Error: {e}"
        media = None
        tool = None
        declined = False
    if media or tool or declined:
        return {'observation': observation, 'media': media, 'tool': tool, 'declined': declined}
    return observation
