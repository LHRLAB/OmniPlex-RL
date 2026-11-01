#!/usr/bin/env bash
# Embedding service on :8010 used by the hypergraph memory (text and image embeddings).
# Usage: EMBEDDING_GPU=3 bash scripts/start_server.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PKL="${BCPLUS_EMB_PKL:-$ROOT/dataset/_processed/bcplus_corpus_embeddings_qwen06b.pkl}"
export PYTHONNOUSERSITE=1

if [ ! -f "$PKL" ]; then
  (cd "$ROOT" && CUDA_VISIBLE_DEVICES="${EMBEDDING_GPU:-0}" python omniplexrl/retrieval/build_bcplus_pkl.py "$PKL")
fi

cd "$ROOT/omniplexrl"
SEARCH_DEVICE="${SEARCH_DEVICE:-cuda}" NUM_GPUS="${NUM_GPUS:-1}" EMBED_MAX_TEXTS="${EMBED_MAX_TEXTS:-32}" \
CUDA_VISIBLE_DEVICES="${EMBEDDING_GPU:-0}" exec python envs/search_server.py \
  --model Qwen/Qwen3-Embedding-0.6B \
  --corpus "${BCPLUS_CORPUS:-$ROOT/dataset/env/text_corpus/bcplus/bcplus_corpus}" \
  --corpus-format hf \
  --corpus-embedding-file "$PKL" \
  --port "${PORT:-8010}"
