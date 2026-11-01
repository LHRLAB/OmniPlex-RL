#!/usr/bin/env python3
from __future__ import annotations

import argparse, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "Qwen/Qwen2.5-Omni-3B"


def resolve_step(p: Path) -> Path:
    if (p / "actor" / "lora_adapter").is_dir():
        return p
    steps = sorted(p.glob("global_step_*"), key=lambda d: int(d.name.split("_")[-1]))
    if not steps:
        raise SystemExit(f"no global_step_* under {p}")
    return steps[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="")
    ap.add_argument("--step", type=int, default=0)
    a = ap.parse_args()

    p = Path(a.ckpt)
    if a.step:
        p = p / f"global_step_{a.step}"
    step = resolve_step(p)
    adapter = step / "actor" / "lora_adapter"
    if not adapter.is_dir():
        raise SystemExit(f"no lora_adapter under {step}")
    out = Path(a.out) if a.out else ROOT / "checkpoints" / "merged" / f"{step.parent.name}_{step.name}"
    if (out / "config.json").exists():
        print(f"[merge] {out} already exists; reusing"); print(out); return 0

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration

    print(f"[merge] base   {a.base}\n[merge] adapter {adapter}\n[merge] out    {out}", flush=True)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        a.base, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    from safetensors import safe_open
    with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as h:
        keys = list(h.keys())
    if not keys:
        raise SystemExit(f"[merge] adapter has no tensors: {adapter}")
    on_full = any(".thinker." in k for k in keys)
    target = model if on_full else getattr(model, "thinker", model)
    probe_name, probe_before = None, None
    import re as _re
    for n, prm in target.named_parameters():
        if _re.search(r"(^|\.)model\.layers\.0\.self_attn\.q_proj\.weight$", n):
            probe_name, probe_before = n, prm.detach().float().clone()
            break
    print(f"[merge] {len(keys)} adapter tensors, applied to {'full model' if on_full else 'thinker'}", flush=True)
    merged = PeftModel.from_pretrained(target, str(adapter), is_trainable=False).merge_and_unload()
    if probe_name is not None:
        after = dict(merged.named_parameters())[probe_name].detach().float()
        delta = (after - probe_before).abs().max().item()
        print(f"[merge] max |delta| on {probe_name}: {delta:.6f}", flush=True)
        if delta == 0.0:
            raise SystemExit("[merge] the merge changed nothing: adapter keys did not match the model")
    if target is not model:
        model.thinker = merged
    else:
        model = merged
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    AutoProcessor.from_pretrained(a.base, trust_remote_code=True).save_pretrained(str(out))
    for extra in ("spk_dict.pt",):
        src = Path(a.base) / extra
        if src.exists():
            shutil.copy2(src, out / extra)
    print(f"[merge] wrote {out}")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
