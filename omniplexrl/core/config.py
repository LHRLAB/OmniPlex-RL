from dataclasses import dataclass


@dataclass
class MemoryConfig:
    enable_memory: bool = False
    use_kg_memory: bool = True
    memory_topk: int = 30
    graph_render_parent_findings: bool = True
    graph_parent_findings_topk: int = 4
    kg_text_embed_url: str = ""
