#!/usr/bin/env bash
set -ex
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$( dirname -- $( dirname -- "${SCRIPT_DIR}" ))

# 1. CANN ===========================================================
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
#====================================================================

# 2.Experiment info =================================================
PROJECT_NAME='verl_speco_grpo_qwen3_4b_actor_megatron_drafter_dspark_vllm_npu'
EXP_NAME='megatron_backend'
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
export PYTHONPATH="${ROOT_DIR}/Megatron-Bridge/src":"${PYTHONPATH}":"${ROOT_DIR}/Megatron-Bridge":"$(pwd)"
export MEGATRON_BRIDGE_ROOT="${ROOT_DIR}/Megatron-Bridge/"
PYTHONPATH="/home/Verl-speco/Megatron-LM:/home/Verl-speco/Megatron-Bridge/src:${PYTHONPATH}" python /home/Verl-speco/verl-SpeCo/patch/megatron_bridge_patch.py
python3 ${ROOT_DIR}/verl-SpeCo/patch/megatron_bridge_patch.py
export PYTHONPATH=/home/Verl-speco/Megatron-LM:$PYTHONPATH
#====================================================================\

# 5. Models and data parameters =====================================
MODEL_PATH="${DATA_PATH}/models/qwen3_4b"
CKPTS_DIR="${DATA_PATH}/ckpts/qwen3_4b"
TRAIN_FILE="${DATA_PATH}/datasets/gsm8k_parquet/train.parquet"
TEST_FILE="${DATA_PATH}/datasets/gsm8k_parquet/test.parquet"
DRAFTER_PATH="${DATA_PATH}/models/qwen3-4b-drafter"
#====================================================================

# 6. Drafter model parameters =======================================
DRAFTER_VIEW=$(mktemp -d "${TMPDIR:-/tmp}/speco-dspark-megatron.XXXXXXXX")
cleanup_dspark_megatron_view() {
    rm -rf -- "${DRAFTER_VIEW}"
}
trap cleanup_dspark_megatron_view EXIT
python3 "${ROOT_DIR}/verl-SpeCo/verl_speco/integration/dspark_checkpoint_view.py" \
    --source "${DRAFTER_PATH}" \
    --destination "${DRAFTER_VIEW}"


#====================================================================

# 7. Algorithm parameters ===========================================
PPO_GPUS_PER_NODE=${SPECO_ACCELERATOR_COUNT:-8}
GEN_TP=${GEN_TP:-8}
ACTOR_TP=${SPECO_MEGATRON_TENSOR_PARALLEL_SIZE:-${PPO_GPUS_PER_NODE}}
ACTOR_PP=${SPECO_MEGATRON_PIPELINE_PARALLEL_SIZE:-1}
RAY_NUM_CPUS=${SPECO_RAY_NUM_CPUS:-64}
RAY_WORKER_SOFT_LIMIT=${SPECO_RAY_WORKER_SOFT_LIMIT:-8}

TRAIN_BATCH_SIZE=16
MAX_PROMPT_LENGTH=512
MAX_RESPONSE_LENGTH=1024

ROLLOUT_N=4
GPU_MEM_UTIL=0.5

MINI_BATCH_SIZE=16
MICRO_BATCH_SIZE_PER_GPU=2
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2

DRAFTER_STEPS=1
DRAFTER_COLLECT_INTERVAL=1
DRAFTER_TRAIN_INTERVAL=1
DRAFTER_BATCH_SIZE=2
DRAFTER_SAVE_FULL_CHECKPOINT=False
NUM_SPECULATIVE_TOKENS=7
DATA_FILTER_WORKERS=1
#====================================================================

PYTHONUNBUFFERED=1 python3 -m verl_speco.main --config-name=speco_v1_trainer \
    algorithm.adv_estimator=grpo \
    transfer_queue.enable=False \
    ray_kwargs.ray_init.num_cpus=${RAY_NUM_CPUS} \
    +ray_kwargs.ray_init._system_config.prestart_worker_first_driver=false \
    +ray_kwargs.ray_init._system_config.num_workers_soft_limit=${RAY_WORKER_SOFT_LIMIT} \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${TEST_FILE} \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.truncation='error' \
    +actor_rollout_ref.rollout.enable_sleep_mode=True \
    ++actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=${DATA_FILTER_WORKERS} \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.calculate_entropy=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP} \
    actor_rollout_ref.rollout.data_parallel_size=1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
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
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.ref.strategy=megatron \
    actor_rollout_ref.ref.megatron.param_offload=True \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    actor_rollout_ref.rollout.drafter.model_path=${DRAFTER_PATH} \
    actor_rollout_ref.rollout.drafter.training.megatron.hf_model_path=${DRAFTER_VIEW} \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK \
    actor_rollout_ref.rollout.drafter.training.engine=megatron \
    actor_rollout_ref.rollout.drafter.training.megatron.use_dist_checkpointing=True \
    actor_rollout_ref.rollout.drafter.training.megatron.tensor_model_parallel_size=${GEN_TP} \
    actor_rollout_ref.rollout.drafter.training.megatron.pipeline_model_parallel_size=1 \
    actor_rollout_ref.rollout.drafter.training.megatron.context_parallel_size=1 \
    actor_rollout_ref.rollout.drafter.training.megatron.sequence_parallel=False \
    actor_rollout_ref.rollout.drafter.training.megatron.use_dynamic_bsz=False \
    actor_rollout_ref.rollout.drafter.training.megatron.use_remove_padding=False \
    actor_rollout_ref.rollout.drafter.training.megatron.dtype=bfloat16 \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_old_logprob=True \
    actor_rollout_ref.rollout.drafter.training.old_logprob_hidden_capture_impl=forward_hook \
    actor_rollout_ref.rollout.drafter.training.use_logits=False \
    actor_rollout_ref.rollout.drafter.training.dspark_block_size=${NUM_SPECULATIVE_TOKENS} \
    actor_rollout_ref.rollout.drafter.training.dspark_num_anchors=32 \
    actor_rollout_ref.rollout.drafter.training.dspark_max_window=512 \
    actor_rollout_ref.rollout.drafter.training.dspark_loss_mode=full_vocab \
    actor_rollout_ref.rollout.drafter.training.dspark_loss_decay_gamma=7 \
    actor_rollout_ref.rollout.drafter.training.dspark_num_target_layers=5 \
    actor_rollout_ref.rollout.drafter.training.dspark_num_hidden_layers=5 \
    actor_rollout_ref.rollout.drafter.training.dspark_hidden_size=2560 \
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
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_tokens_per_sample=512 \
    actor_rollout_ref.rollout.drafter.training.max_collect_tokens_per_step_per_replica=16384 \
    actor_rollout_ref.rollout.drafter.training.collect_interval_steps=${DRAFTER_COLLECT_INTERVAL} \
    actor_rollout_ref.rollout.drafter.training.training_interval_steps=${DRAFTER_TRAIN_INTERVAL} \
    actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=${DRAFTER_BATCH_SIZE} \
    actor_rollout_ref.rollout.drafter.training.publish_async=False \
    actor_rollout_ref.rollout.drafter.training.publish_dtype=bf16 \
    actor_rollout_ref.rollout.drafter.training.save_full_drafter_checkpoint=${DRAFTER_SAVE_FULL_CHECKPOINT} \
    actor_rollout_ref.rollout.drafter.training.draft_update_weights_bucket_megabytes=512 \
    actor_rollout_ref.rollout.drafter.training.draft_update_pause_generation=True \
    actor_rollout_ref.rollout.drafter.training.draft_update_flush_before=False \
    actor_rollout_ref.rollout.drafter.training.draft_update_flush_after=True \
    actor_rollout_ref.rollout.load_format=auto \
    model_engine=megatron \
    actor_rollout_ref.actor.strategy=megatron \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${ACTOR_TP} \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${ACTOR_PP} \
    actor_rollout_ref.actor.megatron.sequence_parallel=True \
    +actor_rollout_ref.ref.megatron.override_transformer_config.gradient_accumulation_fusion=False \
    +actor_rollout_ref.rollout.drafter.training.megatron.override_transformer_config.gradient_accumulation_fusion=False \
    +actor_rollout_ref.rollout.drafter.training.megatron.gradient_accumulation_fusion=False \
    +actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=False \
    +actor_rollout_ref.ref.megatron.override_transformer_config.use_flash_attn=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.sequence_parallel=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True \
    actor_rollout_ref.actor.megatron.param_offload=True \
    actor_rollout_ref.actor.megatron.grad_offload=True \
    actor_rollout_ref.actor.megatron.optimizer_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.val_before_train=False \
    trainer.resume_mode=disable \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXP_NAME} \
    trainer.n_gpus_per_node=${PPO_GPUS_PER_NODE} \
    trainer.nnodes=1 \
    trainer.default_local_dir=${CKPTS_DIR} \
    trainer.save_freq=1 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@
