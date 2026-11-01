import os
from .tool_spec import convert_tools_to_description, search_tool


def _count_media(item) -> tuple[int, int, int]:
    if item is None:
        return 0, 0, 0
    try:
        import numpy as _np
        mm = item.non_tensor_batch.get('multi_modal_data', None)
        if isinstance(mm, _np.ndarray):
            mm = mm.item() if mm.ndim == 0 else mm[0]
        if not isinstance(mm, dict):
            return 0, 0, 0
        imgs = mm.get('image') or []
        vids = mm.get('video') or []
        auds = mm.get('audio') or []
        return len(list(imgs)), len(list(vids)), len(list(auds))
    except Exception:
        return 0, 0, 0


ITEM_ENV_SYSTEM = (
    "You answer a question by looking things up in the environment you are given. "
    "You cannot see the environment until you ask.\n\n"
    "{tools}\n"
    "{how}"
    "You may make at most {budget} tool calls, so make each one count; submit as soon as "
    "you can support an answer. Give the answer only, with no explanation; if the question "
    "lists options, answer with the letter."
)

ITEM_ENV_JSON_FORMAT = (
    "For each call, emit a json object inside <tool_call></tool_call> tags:\n"
    "<tool_call>\n{\"name\": <name>, \"arguments\": <args>}\n</tool_call>\n"
    "Submit with: <tool_call>\n{\"name\": \"finish\", \"arguments\": {\"answer\": \"...\"}}\n"
    "</tool_call>\n"
)


SPAN_HINT = ("\nAnswer with a word or a short phrase, not a sentence; if the question offers "
             "alternatives, answer with one of them verbatim.")


def _SPAN_HINT_TYPES() -> set:
    return {x.strip() for x in os.getenv("OMNIPLEXRL_SPAN_HINT_TYPES", "").split(",") if x.strip()}


def _env_type_of(item) -> str:
    try:
        v = item.non_tensor_batch.get("env_type")
        if hasattr(v, "ndim"):
            v = v.item() if v.ndim == 0 else v[0]
        return str(v or "")
    except Exception:
        return ""


def _item_env_chat(problem_statement, workflow, item):
    if item is None:
        return None
    try:
        from omniplexrl.envs.item_env_adapter import env_for_item
    except Exception:
        return None
    env = env_for_item(item)
    tools = env.tools() if env is not None else None
    if not tools:
        return None
    finish = [t for t in search_tool() if t['function']['name'] == 'finish']
    spec = list(tools) + finish
    body = convert_tools_to_description(spec)
    system_prompt = ITEM_ENV_SYSTEM.format(
        tools=body, how=ITEM_ENV_JSON_FORMAT, budget=getattr(env, 'max_calls', 8))
    user_prompt = f"Question: {problem_statement}"
    if os.getenv("OMNIPLEXRL_ANSWER_FORMAT_HINT", "0") == "1":
        fmt = ""
        try:
            v = item.non_tensor_batch.get("answer_format")
            if hasattr(v, "ndim"):
                v = v.item() if v.ndim == 0 else v[0]
            fmt = str(v or "")
        except Exception:
            fmt = ""
        if fmt == "choice":
            user_prompt += "\nReply with the option letter only."
        elif fmt and _env_type_of(item) in _SPAN_HINT_TYPES():
            user_prompt += SPAN_HINT
    n_img, n_vid, n_aud = _count_media(item)
    if n_img or n_vid or n_aud:
        content = ([{'type': 'video'} for _ in range(n_vid)]
                   + [{'type': 'audio'} for _ in range(n_aud)]
                   + [{'type': 'image'} for _ in range(n_img)]
                   + [{'type': 'text', 'text': user_prompt}])
        return [{'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': content}]
    return [{'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt}]


def create_chat(problem_statement, workflow=None, item=None):
    chat = _item_env_chat(problem_statement, workflow, item)
    if chat is None:
        raise ValueError("create_chat expects an ItemEnv row")
    return chat


SUMMARY_PROMPT_QA = '''Your context is full and will be cleared. Write a short hand-over for yourself, inside <summary></summary>, with exactly these four parts:

1. Question: copy the question exactly, including its options if it lists any.
2. Seen: what you actually observed that bears on the question, one line each, each with where it came from (a page number, a time range in seconds, an entry name or docid). Only what you saw; nothing guessed.
3. Best answer so far: only if nothing is still missing (part 4 says "nothing"), the option letter you would give now; otherwise write "undecided".
4. Still missing: what one more look would have to show, if anything.

For example:
<summary>
Question: Which year did the bridge in the picture open? A. 1932 B. 1955 C. 1973 D. 1998
Seen: - search_by_image: top entry "Sydney Harbour Bridge", lead says opened 1932
      - watch 40-60s: nothing about a year
Best answer so far: A
Still missing: nothing
</summary>

Be brief and literal. Put nothing outside the tags.'''

SUMMARY_PROMPT_QA_SKEL = '''Your context is full and will be cleared. Write a short hand-over for yourself, inside <summary></summary>, with exactly these four parts:

1. Question: copy the question exactly, including its options if it lists any.
2. Seen: what you actually observed that bears on the question, one line each, each with where it came from (a page number, a time range in seconds, an entry name or docid). Only what you saw; nothing guessed.
3. Best answer so far: only if nothing is still missing (part 4 says "nothing"), the option letter you would give now; otherwise write "undecided".
4. Still missing: what one more look would have to show, if anything.

Shape:
<summary>
Question: ...
Seen: - ... (where)
      - ... (where)
Best answer so far: one letter, or undecided
Still missing: ..., or nothing
</summary>

Be brief and literal. Put nothing outside the tags.'''

SUMMARY_PROMPT_QA_OPEN_SKEL = '''Your context is full and will be cleared. Write a short hand-over for yourself, inside <summary></summary>, with exactly these four parts:

1. Question: copy the question exactly as it was asked.
2. Seen: what you actually observed that bears on the question, one line each, each with where it came from (a page number, a time range in seconds, an entry name or docid). Only what you saw; nothing guessed.
3. Best answer so far: only if nothing is still missing (part 4 says "nothing"), a short answer (a name, a number, a phrase); otherwise write "undecided".
4. Still missing: what one more look would have to show, if anything.

Shape:
<summary>
Question: ...
Seen: - ... (where)
      - ... (where)
Best answer so far: a short answer, or undecided
Still missing: ..., or nothing
</summary>

Be brief and literal. Put nothing outside the tags.'''

SUMMARY_PROMPT_QA_OPEN = '''Your context is full and will be cleared. Write a short hand-over for yourself, inside <summary></summary>, with exactly these four parts:

1. Question: copy the question exactly as it was asked.
2. Seen: what you actually observed that bears on the question, one line each, each with where it came from (a page number, a time range in seconds, an entry name or docid). Only what you saw; nothing guessed.
3. Best answer so far: only if nothing is still missing (part 4 says "nothing"), a short answer (a name, a number, a phrase); otherwise write "undecided".
4. Still missing: what one more look would have to show, if anything.

For example:
<summary>
Question: What is the narrator holding when the music starts?
Seen: - watch 12-18s: narrator lifts a red mug with "1998" printed on it; music starts at 15s
      - watch 30-40s: nothing about the mug
Best answer so far: a red mug
Still missing: nothing
</summary>

Be brief and literal. Put nothing outside the tags.'''
