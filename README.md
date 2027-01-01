# OmniPlex-RL

Official resources of **"OmniPlex-RL: Context Compaction for Native Omni-Modal Agentic Reinforcement Learning"**. Haoran Luo, Shangyang Wu, Ziyue Zhu, Qika Lin, Jiapu Wang, Siqiang Luo, Luu Anh Tuan. **ICLR 2027** \[[paper](https://arxiv.org/abs/2612.50992)\].

## Overview

![](./assets/overview.png)

## Quick Start

### 1. Environment Setup

```bash
conda create -n omniplexrl python=3.10 -y
conda activate omniplexrl

pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation   # needs CUDA 12 (tested: torch 2.7.1+cu126)
python -m spacy download en_core_web_sm
conda install -c conda-forge ffmpeg -y  # Linux; used by the `watch` tool
```

No API key is needed: the agent, the hypergraph memory and the scorer all run locally. On the first run, `Qwen/Qwen2.5-Omni-3B`, `Qwen/Qwen3-Embedding-0.6B` and the CLIP ViT-L/14 weights download from Hugging Face. If your network requires it, set a [Hugging Face token](https://huggingface.co/settings/tokens):

```bash
export HF_TOKEN="your_hf_token_here"  # optional
```

### 2. Data Preparation

The dataset is available on [Hugging Face](https://huggingface.co/datasets/LHRLAB/OmniPlex-RL). We use 12 benchmarks in three groups:

| Group | Benchmarks |
|:---|:---|
| Text | BC-Plus, HotpotQA, MuSiQue† |
| MM | E-VQA, InfoSeek†, LongDocURL, MMLB-Doc† |
| Omni | OVBench, Daily-Omni, FineVideo, LVOBench†, WorldSense† |

† Held out of training.

Download it into `dataset/`:

```bash
hf download LHRLAB/OmniPlex-RL --repo-type dataset --local-dir dataset
```

Expected layout:

```text
dataset/
├── train.parquet   # 2,400 training prompts from the 7 in-distribution benchmarks
├── eval.parquet    # 1,536 evaluation items (12 benchmarks x 128)
├── _processed/     # BC-Plus corpus embeddings for the embedding service
└── env/            # Tool environments
    ├── text_corpus/  # bcplus/, wiki18/
    ├── mm_kb/        # evqa/, infoseek/
    ├── doc_pages/    # longdocurl/, mmlongbench/
    └── av_stream/    # videos/, audio16k/
```

`text_corpus/*/<x>_bm25.pkl` is the search index; the raw corpora are only rebuild inputs (`bcplus_corpus/` is also loaded by the embedding service).

### 3. Implementation

Run from the repository root (Qwen2.5-Omni-3B, single-rollout RL on 4x NVIDIA RTX 6000 Ada 48GB: 8 prompts per step, one rollout each, up to 80 steps):

```bash
bash scripts/run.sh
```

This packs the data, starts the embedding service (port 8010), trains and merges the model, runs the evaluation three times, and prints the per-benchmark scores and averages.

## BibTeX

If you find this work is helpful for your research, please cite:

```bibtex
@misc{luo2026omniplexrl,
      title={OmniPlex-RL: Context Compaction for Native Omni-Modal Agentic Reinforcement Learning}, 
      author={Haoran Luo and Shangyang Wu and Ziyue Zhu and Qika Lin and Jiapu Wang and Siqiang Luo and Luu Anh Tuan},
      year={2026},
      eprint={2612.50992},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.50992}, 
}
```

For further questions, please contact: haoran.luo@ntu.edu.sg.

## Acknowledgment

This repo benefits from [OmniAgent](https://github.com/HarryHsing/OmniAgent), [OmniRAG-Agent](https://github.com/jackefn/OmniRAG-Agent), and [HyperGraphRAG](https://github.com/LHRLAB/HyperGraphRAG). Thanks for their wonderful works.
