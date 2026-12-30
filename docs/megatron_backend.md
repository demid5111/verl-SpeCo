# Megatron-based DSpark co-training in verl-SpeCo

Last updated: 12/30/2026

## Overview

This backend adds Megatron-Core training for the DSpark speculative decoding drafter on Ascend NPUs. It supports online drafter distillation alongside Megatron-based GRPO training of the target model, with vLLM-Ascend used for speculative rollout generation. The actor and drafter are optimized independently.

The main components are:

- **`MCoreDSparkDraftModel`** — tensor-parallel DSpark model with context projection, dual-source attention, SwiGLU MLP, vocabulary-parallel token embeddings, and a Markov head.
- **`DSparkModelProvider`** — builds the model from checkpoint architecture settings.
- **`DSparkModelBridge`** — converts checkpoint configuration, registers the model, maps and loads tensor-parallel weights, and exports them in the inference-compatible format.
- **`MegatronDSparkEngine`** — runs DSpark-specific forward and loss computation using Megatron distributed execution, backward propagation, and optimizer infrastructure.
- **`MegatronDrafterTrainer`** — integrates the engine into the existing SpeCo lifecycle for batch preparation, teacher LM-head synchronization, activation, memory management, checkpointing, and weight publication.

Megatron uses tensor parallelism within the drafter. Q/K/V and MLP gate/up projections are column-parallel; attention output and MLP down projections are row-parallel. Token embeddings and the frozen target LM-head weights are split into contiguous vocabulary shards. Vocabulary-parallel cross-entropy and globally normalized L1 distillation are computed without gathering full-vocabulary logits.

A temporary Megatron-specific checkpoint view preserves compatibility with the original vLLM checkpoint. Only the configuration is transformed; the remaining checkpoint files are accessed through symbolic links without modifying the source weights.

## Architecture and training cycle

The diagram shows one complete collect → train → publish cycle: vLLM generates rollouts, target features are collected, the actor and DSpark drafter are updated independently, and their updated weights are published back to vLLM for the next rollout.

![DSpark collect, train, and publish cycle](imgs/megatron_backend_scheme.png)

The stages are:

1. **Speculative rollout.** vLLM generates responses using the target model and DSpark drafter; the target model verifies proposed tokens.
2. **Feature collection and old-logprob computation.** `PolicyWorker` computes old log probabilities and collects auxiliary and final target hidden states.
3. **Actor update.** `PolicyWorker` synchronizes the target LM head, computes the policy loss, and updates the target model.
4. **Drafter batch preparation.** `SpecoWorker` aligns rollout responses and target hidden states into DSpark prediction blocks using the existing SpeCo sampling and label-generation semantics.
5. **Drafter update.** `SpecoWorker` computes vocabulary-parallel cross-entropy and L1 distillation losses and updates the drafter.
6. **Weight publication.** Updated actor and drafter weights are exported and loaded back into vLLM-Ascend for the next rollout.

The cycle repeats with the updated models.

## Supported configuration

- Qwen3-compatible DSpark drafters.
- Synchronous online training with full-world tensor parallelism.
- Full-vocabulary distillation and a vanilla Markov head.
- DP=1, PP=1, and CP=1.
- Configurable TP size, subject to the model's partitioning constraints; TP is not hardcoded to eight devices.

## Main hyperparameters

- `engine` — selects `fsdp` or `megatron` for drafter training.
- `hf_model_path` — points to the Megatron-adapted checkpoint view.
- `tensor_model_parallel_size` — sets the drafter's tensor-parallel degree.
- `pipeline_model_parallel_size` — currently fixed at 1.

## Limitations

- Only Qwen3-compatible DSpark drafters are supported.
- Only tensor-parallel sharding is supported.
- Pipeline parallelism and replica-local idle training are not implemented for this backend.

## Reported results

| Model | Method | Rollout acceleration, x | Step acceleration, x | Accuracy average, % | Accuracy peak, % |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B | GRPO Baseline | - | - | 82.5 | 88.2 |
|  | DSpark Megatron | 3.68 | 2.24 | 87.5 | 91.2 |
| Qwen3-8B | GRPO Baseline | - | - | 77.4 | 83.8 |
|  | DSpark Megatron | 5.12 | 2.84 | 80.4 | 87.1 |

## Installation

See the [Megatron installation guide](instructions/installation.md). The Ascend Dockerfile is available at `docker/ascend/Dockerfile.ascend_9.0.0_a3`.

## Run experiments

Run the desired backend from the repository root.

FSDP baseline:

```bash
bash examples/run_qwen3-4b_actor_fsdp2_drafter_dspark_vllm_npu.sh
```

Megatron backend:

```bash
bash examples/run_qwen3-4b_actor_megatron_drafter_dspark_vllm_npu.sh
```
