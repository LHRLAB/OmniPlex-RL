#!/usr/bin/env bash
# Evaluate a merged OmniPlex-RL model on the 12 suites (128 items each), one shard per GPU,
# with the evaluation-time rules below. Results: results/<tag>__eval__<time>.json
# Usage: [GPUS=0,1,2,3] bash scripts/eval.sh <merged_model_dir> [tag]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${1:?merged model dir}"; TAG="${2:-omniplexrl}"
GPUS="${GPUS:-0,1,2,3}"
read -r -a G <<< "$(echo "$GPUS" | tr ',' ' ')"; NG=${#G[@]}

export PYTHONPATH="$ROOT:$ROOT/omniplexrl:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export no_proxy="localhost,127.0.0.1,0.0.0.0,::1" NO_PROXY="localhost,127.0.0.1,0.0.0.0,::1"
export KG_TEXT_EMBED_URL="${KG_TEXT_EMBED_URL:-http://127.0.0.1:8010}"

export ENABLE_SUMMARY=True SEGMENT_CALLS=4 MAX_TURN=16
export OMNIPLEXRL_WINDOW_TOTAL=8192 OMNIPLEXRL_CONTEXT_TRIM=0 OMNIPLEXRL_KEEP_RECENT_MEDIA=999
export OMNIPLEXRL_ITEMENV_MAX_IMAGES=12 OMNIPLEXRL_ITEMENV_MAX_FRAMES=4 OMNIPLEXRL_ITEMENV_NOCALL_GRACE=1
export OMNIPLEXRL_MEMFIX=1 OMNIPLEXRL_REPLAY_MEDIA=0
export OMNIPLEXRL_ANSWER_FORMAT_HINT=1 OMNIPLEXRL_BARE_LETTER_ANSWER=1
export REWARD_FORMAT_W=0 REWARD_ANSWER_W=1 REWARD_GATE_ON_FORMAT=0
export REWARD_REQUIRE_CALL=1 REWARD_NO_CALL_MODE=zero REWARD_REPEAT_PENALTY=0.02 REWARD_REPEAT_CAP=0.1
# evaluation-time rules shared by all suites: look-up, grounded finish, short answer
export OMNIPLEXRL_PREFETCH=mm_kb,text_corpus
export OMNIPLEXRL_GROUNDED_FINISH=1 OMNIPLEXRL_GROUNDED_TYPES=doc_pages,mm_kb,text_corpus
export OMNIPLEXRL_GROUNDED_MIN=text_corpus:2,doc_pages:2 OMNIPLEXRL_GROUNDED_AUTO=1
export OMNIPLEXRL_AUTOREAD_PAGES=3 OMNIPLEXRL_GROUNDED_MAX_DECLINES=3
export OMNIPLEXRL_SPAN_HINT_TYPES=mm_kb

run () {  # $1 run name, $2 comma-separated suites, remaining args: suite-specific rules
  local name="$1" suites="$2"; shift 2
  local pids=() i
  rm -f "$ROOT"/results/_shard_${name}_*of*.json
  for i in "${!G[@]}"; do
    env "$@" CUDA_VISIBLE_DEVICES=${G[$i]} python -u -m omniplexrl.eval.run_ours \
      --model "$MODEL" --method "$name" --shard $i/$NG --gpu_mem 0.78 --concurrency 4 \
      --sources "$suites" --out "$ROOT/results/_shard_${name}_${i}of${NG}.json" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  python omniplexrl/eval/merge_shards.py "$name"
}

cd "$ROOT"; mkdir -p results
# reading notes on corpus searches
run "${TAG}_main" hotpotqa,musique,infoseek,longdocurl,mmlongbench,finevideo,lvomnibench \
  OMNIPLEXRL_REFLECT_TEXT=1 OMNIPLEXRL_REFLECT_PREFETCH=1 OMNIPLEXRL_REFLECT_HOP=1
run "${TAG}_bcplus" bcplus OMNIPLEXRL_REFLECT_TEXT=0
# photograph answer
run "${TAG}_evqa" evqa OMNIPLEXRL_KB_DIRECT=all OMNIPLEXRL_KB_DIRECT_CONTEXT=1
# option votes
run "${TAG}_worldsense" worldsense OMNIPLEXRL_CHOICE_VOTE=1
run "${TAG}_dailyomni" daily_omni OMNIPLEXRL_CHOICE_VOTE=all
run "${TAG}_ovbench" omnivideobench OMNIPLEXRL_CHOICE_VOTE=all OMNIPLEXRL_VOTE_AUDIO_SECONDS=90 OMNIPLEXRL_VOTE_AUDIO_CHUNKS=3
# per-suite scores and Avg. All
python scripts/aggregate.py "$TAG"
