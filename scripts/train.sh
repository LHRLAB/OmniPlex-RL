#!/usr/bin/env bash
# OmniPlex-RL training (Qwen2.5-Omni-3B, LoRA, single rollout per prompt, 80 steps),
# followed by merging the LoRA adapter into the backbone.
# Usage: [GPUS=0,1,2,3] [MODEL=Qwen/Qwen2.5-Omni-3B] bash scripts/train.sh
# Requires the retrieval service (scripts/start_server.sh) and trainer_data/ (scripts/prepare_data.sh).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${MODEL:-Qwen/Qwen2.5-Omni-3B}"
GPUS="${GPUS:-0,1,2,3}"
NG=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
EXP="${EXP:-omniplexrl_qwen2.5_omni_3b}"
CKPT="$ROOT/checkpoints/$EXP"
BATCH=$((2 * NG))

export PYTHONPATH="$ROOT:$ROOT/omniplexrl:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1 HYDRA_FULL_ERROR=1 WANDB_MODE="${WANDB_MODE:-offline}"
export CUDA_VISIBLE_DEVICES="$GPUS"
export VLLM_USE_FLASHINFER_SAMPLER=0 FORCE_QWENVL_VIDEO_READER=decord
export RAY_memory_monitor_refresh_ms=0 RAY_object_store_memory=8000000000 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=8
export no_proxy="localhost,127.0.0.1,0.0.0.0,::1" NO_PROXY="localhost,127.0.0.1,0.0.0.0,::1"
export LOCAL_SEARCH_URL="${LOCAL_SEARCH_URL:-http://127.0.0.1:8010}" KG_TEXT_EMBED_URL="${KG_TEXT_EMBED_URL:-http://127.0.0.1:8010}"

# agent loop: segments folded every 4 calls or at 90% of an 8K window, linked by the hypergraph memory
export ENABLE_SUMMARY=True SEGMENT_CALLS=4 MAX_TURN=16 PROMPT_LENGTH=20480
export OMNIPLEXRL_WINDOW_TOTAL=8192 OMNIPLEXRL_CONTEXT_TRIM=0 OMNIPLEXRL_KEEP_RECENT_MEDIA=999
export OMNIPLEXRL_ITEMENV_MAX_IMAGES=12 OMNIPLEXRL_ITEMENV_MAX_FRAMES=4 OMNIPLEXRL_ITEMENV_NOCALL_GRACE=1
export OMNIPLEXRL_MEMFIX=1 OMNIPLEXRL_REPLAY_MEDIA=0
export OMNIPLEXRL_ANSWER_FORMAT_HINT=1 OMNIPLEXRL_BARE_LETTER_ANSWER=1 OMNIPLEXRL_BARE_LETTER_TRAIN_DECLINE=1
export OMNIPLEXRL_ROLLOUT_TEMP=0.5 OMNIPLEXRL_NOACTION_RETRIES=2 OMNIPLEXRL_NOACTION_RETRY_TEMP=0.6
# reward: answer F1, interaction floor, repeat penalty
export REWARD_FORMAT_W=0 REWARD_ANSWER_W=1 REWARD_GATE_ON_FORMAT=0
export REWARD_REQUIRE_CALL=1 REWARD_NO_CALL_MODE=zero REWARD_REPEAT_PENALTY=0.02 REWARD_REPEAT_CAP=0.1
# advantage: per-segment samples, per-modality moving batch baseline
export FOLDGRPO_BATCH_BASELINE=1 FOLDGRPO_EMA_PER_MODALITY=1
export OMNIPLEXRL_EARLY_STOP_WINDOW=16 OMNIPLEXRL_EARLY_STOP_PATIENCE=20 OMNIPLEXRL_EARLY_STOP_MIN_DELTA=0.005

LORA_TARGET='^(.*[.])?model[.]layers[.][0-9]+[.](self_attn[.][qkvo]_proj|mlp[.](gate|up|down)_proj)$'
WRAP=Qwen2_5OmniDecoderLayer

cd "$ROOT/omniplexrl"
python -m train_fold \
  algorithm.adv_estimator=foldgrpo \
  actor_rollout_ref.rollout.agent.default_agent_loop=omniplexrl_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path=configs/agent_loops.yaml \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.model.path="$MODEL" \
  actor_rollout_ref.rollout.prompt_length=20480 \
  actor_rollout_ref.rollout.response_length=8192 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=40960 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.50 \
  actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
  actor_rollout_ref.rollout.max_num_seqs=64 \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.agent.num_workers=2 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  data.train_files="$ROOT/trainer_data/train.parquet" \
  data.val_files="$ROOT/trainer_data/eval.parquet" \
  data.train_batch_size=$BATCH \
  data.max_prompt_length=20480 \
  data.max_response_length=8192 \
  data.return_raw_chat=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=$BATCH \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=2e-5 \
  actor_rollout_ref.model.lora_rank=64 \
  actor_rollout_ref.model.lora_alpha=128 \
  "actor_rollout_ref.model.target_modules='$LORA_TARGET'" \
  "++actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[$WRAP]" \
  "++actor_rollout_ref.ref.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[$WRAP]" \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
  actor_rollout_ref.actor.ppo_infer_max_token_len_per_gpu=16384 \
  +actor_rollout_ref.rollout.plugin.workflow=search_branch \
  +actor_rollout_ref.rollout.plugin.max_turn=16 \
  +actor_rollout_ref.rollout.plugin.retry_cjk=10 \
  +actor_rollout_ref.rollout.plugin.turn_max_new_tokens=320 \
  +actor_rollout_ref.rollout.plugin.max_session=20 \
  +actor_rollout_ref.rollout.plugin.val_max_session=20 \
  +actor_rollout_ref.rollout.plugin.session_timeout=7200 \
  +actor_rollout_ref.rollout.plugin.enable_summary=True \
  +actor_rollout_ref.rollout.plugin.branch_len=8192 \
  +actor_rollout_ref.rollout.plugin.process_reward=none \
  +actor_rollout_ref.rollout.plugin.max_traj=64 \
  +actor_rollout_ref.rollout.plugin.must_finish=False \
  +actor_rollout_ref.rollout.plugin.double_check=False \
  +actor_rollout_ref.rollout.plugin.must_search=True \
  +actor_rollout_ref.rollout.plugin.val_max_turn=16 \
  +actor_rollout_ref.rollout.plugin.val_response_length=8192 \
  +actor_rollout_ref.rollout.plugin.force_unmask=True \
  "++actor_rollout_ref.rollout.limit_mm={image:48,video:1,audio:10}" \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.layered_summon=True \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.rollout.temperature=0.5 \
  actor_rollout_ref.rollout.disable_log_stats=False \
  trainer.val_before_train=False \
  trainer.val_only=False \
  data.dataloader_num_workers=2 \
  trainer.n_gpus_per_node=$NG \
  trainer.nnodes=1 \
  trainer.total_training_steps=80 \
  trainer.test_freq=-1 \
  trainer.save_freq=4 \
  trainer.max_actor_ckpt_to_keep=1 \
  trainer.project_name=omniplexrl \
  trainer.experiment_name="$EXP" \
  trainer.default_local_dir="$CKPT" \
  trainer.resume_mode=auto \
  "$@"

cd "$ROOT"
STEP=$(cat "$CKPT/latest_checkpointed_iteration.txt")
CUDA_VISIBLE_DEVICES="" python omniplexrl/eval/rebuild_lora_from_shards.py "$CKPT/global_step_$STEP"
CUDA_VISIBLE_DEVICES="" python omniplexrl/eval/merge_lora.py "$CKPT" --base "$MODEL" --out "$ROOT/checkpoints/merged/$EXP"
echo "merged model: $ROOT/checkpoints/merged/$EXP"
