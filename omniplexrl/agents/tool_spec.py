def convert_tools_to_description(tools: list[dict]) -> str:
    ret = ''
    for i, tool in enumerate(tools):
        assert tool['type'] == 'function'
        fn = tool['function']
        if i > 0:
            ret += '\n'
        ret += f'---- BEGIN FUNCTION #{i + 1}: {fn["name"]} ----\n'
        ret += f'Description: {fn["description"]}\n'

        if 'parameters' in fn:
            ret += 'Parameters:\n'
            properties = fn['parameters'].get('properties', {})
            required_params = set(fn['parameters'].get('required', []))

            for j, (param_name, param_info) in enumerate(properties.items()):
                is_required = param_name in required_params
                param_status = 'required' if is_required else 'optional'
                param_type = param_info.get('type', 'string')

                desc = param_info.get('description', 'No description provided')

                if 'enum' in param_info:
                    enum_values = ', '.join(f'`{v}`' for v in param_info['enum'])
                    desc += f'\nAllowed values: [{enum_values}]'

                ret += (
                    f'  ({j + 1}) {param_name} ({param_type}, {param_status}): {desc}\n'
                )
        else:
            ret += 'No parameters are required for this function.\n'

        ret += f'---- END FUNCTION #{i + 1} ----\n'
    return ret


def search_tool():
    search = {
        'type': 'function',
        'function': {
            "name": "search",
            "description": "Performs a web search: supply a string 'query' and optional 'topk'. The tool retrieves the top 'topk' results (default 10) for the query, returning their docid, url, and document content (may be truncated based on token limits).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The query string for the search."
                    },
                    "topk": {
                        "type": "integer",
                        "description": "Return the top k pages.",
                    }
                },
                "required": [
                    "query"
                ]
            }
        }
    }
    open_page = {
        'type': 'function',
        'function': {
            'name': 'open_page',
            'description': (
                "Open a page by docid or URL and return the complete content. "
                "Provide either 'docid' or 'url'; if both are provided, prefer 'docid'. "
                "The docid or URL must come from prior search tool results."
            ),
            'parameters': {
                'type': 'object',
                'properties': {
                    'docid': {
                        'type': 'string',
                        'description': 'Document ID from search results to resolve and fetch.',
                    },
                    'url': {
                        'type': 'string',
                        'description': 'Absolute URL from search results to fetch.',
                    },
                },
                'required': [],
            },
        },
    }
    finish = {
        'type': 'function',
        'function': {
            'name': 'finish',
            'description': """Return the final result when you have a definitive answer or cannot progress further. Provide a concise answer plus a brief, evidence-grounded explanation.""",
            'parameters': {
                'type': 'object',
                'properties': {
                    'answer': {
                        'type': 'string',
                        'description': 'A succinct, final answer.',
                    },
                    'explanation': {
                        'type': 'string',
                        'description': 'A brief explanation for your final answer. For this section only, cite evidence documents inline by placing their docids in square brackets at the end of sentences (e.g., [20]). Do not include citations anywhere else.',
                    },
                    'confidence': {
                        'type': 'string',
                        'description': 'Confidence: your confidence score between 0% and 100% for your answer',
                    },
                },
                'required': ['answer', 'explanation'],
            },
        },
    }
    return [search, open_page, finish]


def watch_tool():
    watch = {
        'type': 'function',
        'function': {
            "name": "watch",
            "description": (
                "Re-watch a time range of the video at higher temporal and spatial detail, "
                "and re-hear its audio. The opening view of the video is a coarse preview: "
                "long videos are sampled to a handful of frames, so brief events fall between "
                "them. Call watch with the interval you need (seconds from the start) and the "
                "segment comes back as real frames and sound, not a description. Prefer short "
                "intervals -- a tight window returns finer detail than a wide one for the same "
                "budget, and each call consumes context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {
                        "type": "number",
                        "description": "Start of the interval, in seconds from the beginning of the video."
                    },
                    "end": {
                        "type": "number",
                        "description": "End of the interval, in seconds. Keep the span under a few minutes."
                    },
                    "modality": {
                        "type": "string",
                        "description": "What to return: 'both' (default), 'video' for frames only, or 'audio' for sound only."
                    }
                },
                "required": ["start", "end"]
            }
        }
    }
    return [watch]


PARALLEL_TOOL_PROMPT = """
You have access to the following functions:

{description}

If you choose to call a function ONLY reply in the following format with NO suffix:

<function=example_function_name>
<parameter=example_parameter_1>value_1</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format, start with <function= and end with </function>
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after.
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>
"""


def corpus_search_tool(multimodal: bool = False):
    if multimodal:
        desc = (
            "Search the knowledge base for entries about an entity. Each hit comes back "
            "as the entry's text together with its image, because the base is multimodal "
            "and the picture often carries what the text does not. Query with what you "
            "are trying to identify -- a species, a landmark, a model -- not with the "
            "question itself. Each call consumes context, so prefer a sharper query over "
            "a second call."
        )
    else:
        desc = (
            "Search the corpus and get back the top passages with their identifiers. "
            "Query with the fact you are missing rather than the whole question; a "
            "multi-hop question usually needs one search per hop, using what the "
            "previous hit told you. Each call consumes context."
        )
    return [{
        'type': 'function',
        'function': {
            "name": "search",
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for."},
                    "topk": {"type": "integer",
                             "description": "How many results to return (default 5)."},
                },
                "required": ["query"],
            },
        },
    }]


def kb_image_search_tool():
    return [{
        'type': 'function',
        'function': {
            "name": "search_by_image",
            "description": (
                "Look up the image attached to the question in the knowledge base, and "
                "get back the entries whose subject looks like it, each with its text and "
                "its own picture. Start here when the question points at something in the "
                "image ('this lake', 'this bird') rather than naming it -- a text search "
                "cannot find an entity the question never names. Once an entry tells you "
                "the name, `search` can follow up on it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topk": {"type": "integer",
                             "description": "How many entries to return (default 5)."},
                },
                "required": [],
            },
        },
    }]


def doc_tools(n_pages: int, searchable: bool = True):
    read = {
        'type': 'function',
        'function': {
            "name": "read_page",
            "description": (
                f"Look at pages of this document as images. It has {n_pages} pages, "
                f"numbered 1 to {n_pages}. Pass the page numbers you want, at most 3 per "
                "call. Use this once you know roughly where to look -- the page image is "
                "the only way to read a chart, a table, or anything the layout carries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pages": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": f"Page numbers to look at, between 1 and {n_pages}.",
                    },
                },
                "required": ["pages"],
            },
        },
    }
    if not searchable:
        return [read]
    search = {
        'type': 'function',
        'function': {
            "name": "search_pages",
            "description": (
                f"Find which of this document's {n_pages} pages mention something. Returns "
                "page numbers with a text snippet, ranked. The snippet is extracted text "
                "only -- figures, charts and table layout are not in it, so follow a hit "
                "with read_page to actually look at the page."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "Words expected to appear on the page."},
                    "topk": {"type": "integer",
                             "description": "How many pages to return (default 5)."},
                },
                "required": ["query"],
            },
        },
    }
    return [search, read]
