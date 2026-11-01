#!/usr/bin/env bash
# Runs the full OmniPlex-RL pipeline and prints per-suite scores and Avg. All:
# prepare data -> embedding service -> train (80 steps) + merge -> 3 evaluation runs -> aggregate.
# Usage: [GPUS=0,1,2,3] [EMBEDDING_GPU=0] bash scripts/run.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PORT="${PORT:-8010}"

bash scripts/prepare_data.sh

mkdir -p results
bash scripts/start_server.sh > results/embed_server.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "embedding service failed, see results/embed_server.log"; exit 1; }
  sleep 10
done

bash scripts/train.sh

MODEL=checkpoints/merged/omniplexrl_qwen2.5_omni_3b
for r in 1 2 3; do
  bash scripts/eval.sh "$MODEL" "omniplexrl_run$r"
done
python scripts/aggregate.py omniplexrl_run1 omniplexrl_run2 omniplexrl_run3
