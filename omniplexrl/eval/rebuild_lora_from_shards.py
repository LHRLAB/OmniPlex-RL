import argparse, glob, json, os, re, sys
import torch
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step_dir")
    ap.add_argument("--force", action="store_true", help="rebuild even if the adapter already has tensors")
    a = ap.parse_args()
    actor = os.path.join(a.step_dir, "actor")
    out_dir = os.path.join(actor, "lora_adapter")
    out = os.path.join(out_dir, "adapter_model.safetensors")
    if os.path.exists(out) and not a.force:
        from safetensors import safe_open
        with safe_open(out, "pt") as h:
            n = len(list(h.keys()))
        if n > 0:
            print(f"[rebuild] adapter already has {n} tensors; nothing to do")
            return
    shards = sorted(glob.glob(os.path.join(actor, "model_world_size_*_rank_*.pt")),
                    key=lambda p: int(re.search(r"rank_(\d+)", p).group(1)))
    if not shards:
        sys.exit(f"[rebuild] no model shards under {actor}")
    print(f"[rebuild] {len(shards)} shards")
    states = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in shards]
    keys = [k for k in states[0].keys() if ".lora_" in k]
    if not keys:
        sys.exit("[rebuild] the shards carry no lora_ keys")
    full = {}
    for k in keys:
        parts = [sd[k] for sd in states]
        locals_ = []
        dim = 0
        for t in parts:
            if hasattr(t, "_local_tensor"):
                pl = getattr(t, "placements", None)
                if pl and hasattr(pl[0], "dim"):
                    dim = int(pl[0].dim)
                locals_.append(t._local_tensor)
            elif hasattr(t, "local_shards"):
                locals_.append(t.local_shards()[0].tensor)
            else:
                locals_.append(t)
        is_replicated = all(l.shape == locals_[0].shape for l in locals_) and \
            getattr(parts[0], "placements", None) and not hasattr(parts[0].placements[0], "dim")
        tensor = locals_[0] if is_replicated else torch.cat(locals_, dim=dim)
        nk = k.replace("base_model.model.thinker.", "base_model.model.")
        full[nk] = tensor.detach().to(torch.bfloat16).contiguous()
    os.makedirs(out_dir, exist_ok=True)
    save_file(full, out)
    cfg_path = os.path.join(out_dir, "adapter_config.json")
    if not os.path.exists(cfg_path):
        sys.exit(f"[rebuild] adapter_config.json missing under {out_dir}")
    shapes = {k: tuple(v.shape) for k, v in list(full.items())[:2]}
    print(f"[rebuild] wrote {len(full)} tensors -> {out}; e.g. {shapes}")


if __name__ == "__main__":
    main()
