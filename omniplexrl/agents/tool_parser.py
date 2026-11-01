from __future__ import annotations

import ast
import json
import re

PRIMARY_ARG = {'search': 'query', 'open_page': 'docid', 'finish': 'answer',
               'branch': 'sub_task', 'image_search': 'query', 'return': 'answer'}

_TOOL_CALL_RE = re.compile(r"<(tool_call|answer)>\s*(.*?)\s*</\1>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_STRICT_FN_RE = re.compile(r'(?m)^[ \t]*<function=([^>]+)>\s*(.*?)\s*</function>', re.DOTALL)
_LOOSE_FN_RE = re.compile(r'<function[=\s]+"?([\w-]+)"?\s*>')
_STRICT_PARAM_RE = re.compile(r'<parameter=([^>]+)>(.*?)</parameter>', re.DOTALL)
_LOOSE_PARAM_RE = re.compile(
    r'<parameter(?:[=\s]+"?([\w-]*)"?)?\s*>(.*?)(?=</parameter>|<parameter|</function>|<function=|$)',
    re.DOTALL)


def _parse_obj(text: str):
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(text)
        except Exception:
            pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        for parse in (json.loads, ast.literal_eval):
            try:
                return parse(m.group(0))
            except Exception:
                pass
    return None


def _as_list(value):
    if value is None or value == "":
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def lenient_params(fn: str, body: str) -> dict:
    params = {}
    for m in _LOOSE_PARAM_RE.finditer(body):
        name = (m.group(1) or '').strip() or PRIMARY_ARG.get(fn, 'query')
        value = m.group(2).strip()
        if value and name not in params:
            params[name] = value
    return params


def _json_calls(text: str) -> list:
    calls = []
    for kind, body in _TOOL_CALL_RE.findall(text):
        body = body.strip()
        if kind == "answer":
            calls.append({"function": "finish", "arguments": {"answer": body}})
            continue
        if body.startswith("```") and body.endswith("```"):
            body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body, flags=re.DOTALL).strip()
        obj = _parse_obj(body)
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", obj.get("parameters", {}))
            calls.append({"function": obj["name"],
                          "arguments": args if isinstance(args, dict) else {}})
    if calls:
        return calls
    for frag in _FENCE_RE.findall(text):
        obj = _parse_obj(frag)
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", obj.get("parameters", {}))
            calls.append({"function": obj["name"],
                          "arguments": args if isinstance(args, dict) else {}})
    return calls


def _xml_calls(text: str) -> list:
    text = re.split(r'<\[[^\]]+\]>', text)[-1].strip()
    matches = list(_STRICT_FN_RE.finditer(text))
    if matches:
        groups = [[matches[0]]]
        for m in matches[1:]:
            prev = groups[-1][-1]
            if text.count('\n', prev.end(), m.start()) < 4:
                groups[-1].append(m)
            else:
                groups.append([m])
        last = groups[-1]
        return [{'function': m.group(1).strip().strip('"\''),
                 'arguments': dict(_STRICT_PARAM_RE.findall(m.group(2))) or
                              lenient_params(m.group(1), m.group(2))}
                for m in last]
    loose = list(_LOOSE_FN_RE.finditer(text))
    if not loose:
        return []
    m = loose[-1]
    fn = m.group(1).strip().strip('"\'')
    body = re.split(r'</function>', text[m.end():], 1)[0]
    params = lenient_params(fn, body)
    return [{'function': fn, 'arguments': params}] if params else []


def _align(calls: list) -> list:
    aligned = []
    for call in calls:
        args = call['arguments']
        if call['function'] == "search":
            queries = _as_list(args.get('query'))
            topk = args.get('topk') or max(10 // (len(queries) + 1), 2)
            aligned.extend({"function": "search", "arguments": {"query": q, "topk": topk}}
                           for q in queries)
        elif call['function'] == "visit":
            aligned.extend({"function": "open_page", "arguments": {"url": u}}
                           for u in _as_list(args.get('url')))
        else:
            aligned.append(call)
    return aligned


def extract_calls(text: str) -> list:
    if not text:
        return []
    json_calls = _json_calls(text)
    if json_calls:
        return _align(json_calls)
    return _xml_calls(text)


def extract_call(text: str):
    calls = extract_calls(text)
    return calls[-1] if calls else None
