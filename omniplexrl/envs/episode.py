from __future__ import annotations

import json
import re

_BARE_CALL = re.compile(r'(\{\s*"(?:name|tool|function)"\s*:.*\})', re.DOTALL)
_TOOL_CALL = re.compile(r"<\s*tool_call\s*>\s*(\{.*?\})\s*<\s*/\s*tool_call\s*>",
                        re.DOTALL | re.IGNORECASE)

FINISH = "finish"


def parse_calls(reply: str) -> list:
    out = []
    text = reply or ""
    if not _TOOL_CALL.search(text):
        m = _BARE_CALL.search(text)
        if m:
            text = f"<tool_call>{m.group(1)}</tool_call>"
    for m in _TOOL_CALL.finditer(text):
        try:
            c = json.loads(m.group(1))
        except json.JSONDecodeError:
            c = None
        if c is None:
            out.append({"name": "", "arguments": {}, "_raw": m.group(1)})
            continue
        if isinstance(c, dict) and (c.get("name") or c.get("tool") or c.get("function")):
            c.setdefault("name", c.get("tool") or c.get("function"))
            args = c.get("arguments", c.get("args"))
            out.append({"name": str(c["name"]),
                        "arguments": args if isinstance(args, dict) else {}})
    return out
