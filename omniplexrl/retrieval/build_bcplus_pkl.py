#!/usr/bin/env python3
import glob
import os
import pickle
import sys

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

OUT = sys.argv[1] if len(sys.argv) > 1 else "dataset/_processed/bcplus_corpus_embeddings_qwen06b.pkl"
MODEL = "Qwen/Qwen3-Embedding-0.6B"
CORPUS = "Tevatron/browsecomp-plus-corpus"

files = sorted(glob.glob("dataset/env/text_corpus/bcplus/bcplus_corpus/data/*.parquet"))
if files:
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
else:
    from datasets import load_dataset
    df = load_dataset(CORPUS, split="train").to_pandas()
print("corpus rows:", len(df), "cols:", list(df.columns), flush=True)
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
docids = df["docid"].astype(str).tolist()
texts = df["text"].astype(str).str.slice(0, 4000).tolist()

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()


def last_token_pool(h, mask):
    seq_len = mask.sum(dim=1) - 1
    return h[torch.arange(h.shape[0], device=h.device), seq_len]


embs = []
BS = 64
with torch.no_grad():
    for i in range(0, len(texts), BS):
        b = tok(texts[i:i + BS], padding=True, truncation=True,
                max_length=1024, return_tensors="pt").to("cuda")
        h = model(**b).last_hidden_state
        e = last_token_pool(h, b["attention_mask"])
        embs.append(F.normalize(e, p=2, dim=1).cpu())
        if (i // BS) % 100 == 0:
            print(f"{i}/{len(texts)}", flush=True)
emb = torch.cat(embs).half()
with open(OUT, "wb") as f:
    pickle.dump({"embeddings": emb, "docids": docids}, f)
print("BCPLUS PKL DONE", emb.shape, "->", OUT, flush=True)
