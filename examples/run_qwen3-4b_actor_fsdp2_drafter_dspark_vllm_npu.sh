#!/usr/bin/env bash
set -ex
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$( dirname -- $( dirname -- "${SCRIPT_DIR}" ))

# 1. CANN ===========================================================
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
#====================================================================

# 2.Experiment info =================================================
PROJECT_NAME='verl_speco_grpo_qwen3_4b_actor_fsdp2_drafter_dspark_vllm_npu'
EXP_NAME='fsdp_backend'
DATA_PATH=$( dirname -- "${ROOT_DIR}" )/data
#====================================================================

# 3. Environment variables ==========================================
export TRANSFORMERS_VERBOSITY=error
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export TORCH_COMPILE_DISABLE=1
export MALLOC_CONF="${MALLOC_CONF:-narenas:8,thp:never,metadata_thp:disabled,dirty_decay_ms:0,muzzy_decay_ms:0}"
export SPECO_JEMALLOC_RECLAIM_MODE="${SPECO_JEMALLOC_RECLAIM_MODE:-purge}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export STREAMS_PER_DEVICE=32
export HCCL_OP_EXPANSION_MOD=AIV
case "${LD_PRELOAD:-}" in
    *libjemalloc*) ;;
    *)
        if [ -f /usr/lib/aarch64-linux-gnu/libjemalloc.so.2 ]; then
            export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
        elif [ -f /usr/lib64/libjemalloc.so.2 ]; then
            export LD_PRELOAD="/usr/lib64/libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
        fi
        ;;
esac
#====================================================================

# 4. Megatron-Brindge patch =========================================
export PYTHONPATH="${ROOT_DIR}/Megatron-Bridge/src":"${PYTHONPATH}":"${ROOT_DIR}/Megatron-Bridge"
export MEGATRON_BRIDGE_ROOT="${ROOT_DIR}/Megatron-Bridge/"
PYTHONPATH="${ROOT_DIR}/Megatron-Bridge/src":"${ROOT_DIR}" python3 ${ROOT_DIR}/verl-SpeCo/patch/megatron_bridge_patch.py
#====================================================================

# 5. Models and data parameters =====================================
MODEL_PATH="${DATA_PATH}/models/qwen3_4b"
CKPTS_DIR="${DATA_PATH}/models/qwen3_4b/checkpoint"
TRAIN_FILE="${DATA_PATH}/datasets/gsm8k/train.parquet"
TEST_FILE="${DATA_PATH}/datasets/gsm8k/test.parquet"
DRAFTER_PATH="${DATA_PATH}/models/qwen3-4b-drafter"
#====================================================================

# 6. Algorithm parameters ===========================================
GEN_TP=2
TRAIN_SP=2
PPO_GPUS_PER_NODE=${SPECO_ACCELERATOR_COUNT:-4}
RAY_NUM_CPUS=${SPECO_RAY_NUM_CPUS:-64}
RAY_WORKER_SOFT_LIMIT=${SPECO_RAY_WORKER_SOFT_LIMIT:-4}


TRAIN_BATCH_SIZE=16
MAX_PROMPT_LENGTH=512
MAX_RESPONSE_LENGTH=1024

ROLLOUT_N=4
GPU_MEM_UTIL=0.5

MINI_BATCH_SIZE=16
MICRO_BATCH_SIZE_PER_GPU=2
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2
BATCH_SIZE_PER_GPU=2

DRAFTER_STEPS=1
DRAFTER_COLLECT_INTERVAL=1
DRAFTER_TRAIN_INTERVAL=1
DRAFTER_SAVE_FULL_CHECKPOINT=False
NUM_SPECULATIVE_TOKENS=7

DATA_FILTER_WORKERS=64
#====================================================================

PYTHONUNBUFFERED=1 python3 -m verl_speco.main --config-name=speco_v1_trainer \
    algorithm.adv_estimator=grpo \
    transfer_queue.enable=True \
    ray_kwargs.ray_init.num_cpus=${RAY_NUM_CPUS} \
    +ray_kwargs.ray_init._system_config.prestart_worker_first_driver=false \
    +ray_kwargs.ray_init._system_config.num_workers_soft_limit=${RAY_WORKER_SOFT_LIMIT} \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${TEST_FILE} \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=${DATA_FILTER_WORKERS} \
    data.truncation='error' \
    +actor_rollout_ref.rollout.enable_sleep_mode=True \
    ++actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.calculate_entropy=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${TRAIN_SP} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${TRAIN_SP} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="[1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size=64 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.method="dspark" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.num_speculative_tokens=${NUM_SPECULATIVE_TOKENS} \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.draft_sample_method="greedy" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.model=${DRAFTER_PATH} \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=true \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.max_num_seqs=32 \
    actor_rollout_ref.rollout.max_num_batched_tokens=1024 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    actor_rollout_ref.rollout.drafter.model_path=${DRAFTER_PATH} \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_old_logprob=True \
    actor_rollout_ref.rollout.drafter.training.old_logprob_hidden_capture_impl=forward_hook \
    actor_rollout_ref.rollout.drafter.training.dspark_block_size=${NUM_SPECULATIVE_TOKENS} \
    actor_rollout_ref.rollout.drafter.training.dspark_num_anchors=32 \
    actor_rollout_ref.rollout.drafter.training.dspark_max_window=512 \
    actor_rollout_ref.rollout.drafter.training.dspark_loss_mode=restricted_ce \
    actor_rollout_ref.rollout.drafter.training.dspark_loss_decay_gamma=7 \
    actor_rollout_ref.rollout.drafter.training.dspark_num_target_layers=5 \
    actor_rollout_ref.rollout.drafter.training.dspark_num_hidden_layers=5 \
    actor_rollout_ref.rollout.drafter.training.dspark_markov_rank=256 \
    actor_rollout_ref.rollout.drafter.training.dspark_markov_head_type=vanilla \
    actor_rollout_ref.rollout.drafter.training.target_lm_head_row_restricted_sync=False \
    actor_rollout_ref.rollout.drafter.training.dspark_ce_loss_alpha=0.1 \
    actor_rollout_ref.rollout.drafter.training.dspark_l1_loss_alpha=0.9 \
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_loss_alpha=0.0 \
    actor_rollout_ref.rollout.drafter.rollout.spec_steps=1 \
    actor_rollout_ref.rollout.drafter.rollout.spec_topk=1 \
    actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens=7 \
    actor_rollout_ref.rollout.drafter.training.step=${DRAFTER_STEPS} \
    actor_rollout_ref.rollout.drafter.training.max_collect_samples_per_step_per_replica=16 \
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_tokens_per_sample=64 \
    actor_rollout_ref.rollout.drafter.training.max_collect_tokens_per_step_per_replica=16384 \
    actor_rollout_ref.rollout.drafter.training.collect_interval_steps=${DRAFTER_COLLECT_INTERVAL} \
    actor_rollout_ref.rollout.drafter.training.training_interval_steps=${DRAFTER_TRAIN_INTERVAL} \
    actor_rollout_ref.rollout.drafter.training.publish_async=True \
    actor_rollout_ref.rollout.drafter.training.publish_dtype=bf16 \
    actor_rollout_ref.rollout.drafter.training.save_full_drafter_checkpoint=${DRAFTER_SAVE_FULL_CHECKPOINT} \
    actor_rollout_ref.rollout.drafter.training.draft_update_weights_bucket_megabytes=512 \
    actor_rollout_ref.rollout.drafter.training.draft_update_pause_generation=True \
    actor_rollout_ref.rollout.drafter.training.draft_update_flush_before=False \
    actor_rollout_ref.rollout.drafter.training.draft_update_flush_after=True \
    actor_rollout_ref.rollout.load_format="auto" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    algorithm.use_kl_in_reward=False \
    trainer.val_before_train=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXP_NAME} \
    trainer.n_gpus_per_node=${PPO_GPUS_PER_NODE} \
    trainer.nnodes=1 \
    trainer.default_local_dir=${CKPTS_DIR} \
    trainer.total_training_steps=200 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    +ray_kwargs.ray_init.runtime_env.env_vars.TRANSFER_QUEUE_ENABLE=1 \
    trainer.total_epochs=6 $@
