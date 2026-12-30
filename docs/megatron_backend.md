# Megatron-based DSpark co-training in verl-SpeCo

Last updated: 12/24/2026

## Description of the project

This development extends verl-SpeCo with a Megatron-Core training backend for the DSpark speculative decoding drafter. It enables online drafter distillation alongside Megatron-based GRPO training of the target model on Ascend NPUs,while using vLLM-Ascend for speculative rollout generation.

The implementation preserves the existing verl-SpeCo V1 co-training lifecycle and introduces a tensor-parallel DSpark model without relying on FSDP for drafter training. The actor and drafter are optimized independently.

The main components of the implementation are:

- **`MCoreDSparkDraftModel`** — a tensor-parallel DSpark model with context
  projection, dual-source attention, SwiGLU MLP, vocabulary-parallel token
  embeddings and a Markov head.
- **`DSparkModelProvider`** — constructs the Megatron model using the
  architectural parameters obtained from the checkpoint configuration.
- **`DSparkModelBridge`** — handles checkpoint configuration conversion,
  model registration, parameter mapping, tensor-parallel weight loading
  and export back to the inference-compatible parameter format.
- **`MegatronDSparkEngine`** — extends Verl's Megatron engine with DSpark-specific
  forward and loss computation, while reusing Megatron's distributed execution,
  backward pass and optimizer infrastructure.
- **`MegatronDrafterTrainer`** — integrates the engine into the existing SpeCo
  training lifecycle, including batch preparation, teacher LM-head synchronization,
  model activation, memory management, checkpointing and weight publication.

Unlike FSDP, which shards model states across data-parallel workers, Megatron uses tensor parallelism within the DSpark drafter. Q/K/V and MLP gate/up projections are column-parallel, while attention (o_proj) and MLP (down_proj) projections are row-parallel, with partial outputs combined across TP ranks. Token embeddings and the frozen target LM-head weights used by the drafter are split into contiguous vocabulary shards, so each rank computes only its local slice of draft and teacher logits. Cross-entropy uses vocabulary-parallel computation, while the L1 distillation term compares globally normalized draft and teacher probabilities. TP reductions provide the global softmax normalization and combine shard-local loss contributions and gradients without gathering the full-vocabulary logits. Pipeline parallelism (PP) is currently set to 1 because the DFlash layer stack is still constructed as a single pipeline stage, and stage-wise layer partitioning and activation transfer between stages have not yet been implemented.
The current implementation supports synchronous online DSpark training with Qwen3-compatible drafters, full-vocabulary distillation, and a vanilla Markov head. Drafter training uses a full-world tensor-parallel group.

To maintain checkpoint compatibility, a temporary Megatron-specific checkpoint view is created from the original vLLM-compatible checkpoint. Only the configuration is transformed; the remaining checkpoint files are accessed through symbolic links without modifying the original weights.

The current implementation supports synchronous online DSpark training with Qwen3-compatible drafters, full-vocabulary distillation and a vanilla Markov head. Drafter training uses a full-world tensor-parallel group with DP, PP and CP set to one. The TP size is configurable within the model's partitioning constraints and is not hardcoded to eight devices.

## Block-scheme
The following diagram illustrates the complete DSpark training cycle based on the verl-SpeCo overlay.

![Block-scheme of the backend](imgs/megatron_backend_scheme.png)

The co-training process consists of the following stages:

1. Speculative Rollout. `vLLM inference engine` generates rollout sequences using the main (target) model and the DSpark drafter, where the target model verifies tokens proposed by the drafter.
2. Target Hidden States Collection & Old-Logprob Computation. The Megatron-based `PolicyWorker` receives the generated responses and computes old_log_probs, simultaneously collecting auxiliary and final hidden states from the target model.
3. Main Model Training (Actor Update). PolicyWorker synchronizes the target LM head, calculates the GRPO policy loss, and updates the main model weights.
4. Drafter Batch Preparation. The Megatron-based `SpecoWorker` takes the rollout responses and collected target hidden states to construct aligned DSpark prediction blocks using the original SpeCo sampling and label-generation semantics.
5. Drafter Training. `SpecoWorker` trains the DSpark drafter using vocabulary-parallel cross-entropy and L1 distillation loss over the teacher and drafter probability distributions, updating the drafter weights.
6. Weight Synchronization (`Refit to vLLM`). The updated weights of both the main model and the trainable drafter are exported (via Megatron-Bridge for the drafter) and published back to vLLM-Ascend for subsequent speculative rollouts.

The cycle then repeats using the updated models.

Key idea: verl-SpeCo orchestrates a joint generation and training workflow in which the main model and the DSpark drafter are trained in parallel, and their updated weights are used in the next rollout.

## Main hyperparameters
- `engine` - choosing the trainer engine between `fsdp` and `megatron`.
- `hf_model_path` - using directory with megatron-adapted view.
- `tensor_model_parallel_size` - parameter of the tensor parallelism.
- `pipeline_model_parallel_size` - freezed to 1 yet, supporting of pipeline parallelism in process..


## Limitations
- Megatron backend for DSpark training supports only Qwen3-compatible drafters. New model will supports in a near future.
- The project supports only tensor-parallel sharding.


## Results

|   Model  |     Method    | Rollout acceleration, x | Step acceleration, x | Accuracy average, % | Accuracy peak, % |
|----------|---------------|-------------------------|----------------------|---------------------|------------------|
| Qwen3-4B | GRPO Baseline |            -            |            -         |        82.5         |       88.2       |
|          |DSpark Megatron|           3.68          |         2.24         |        87.5         |       91.2       |
| Qwen3-8B | GRPO Baseline |            -            |            -         |        77.4         |       83.8       |
|          |DSpark Megatron|           5.12          |         2.84         |        80.4         |       87.1       |

## Installation
Detailed instructions for installing the environment and the necessary dependencies can be found at the following location:
```
verl-SpeCo/docs/instructions/installation.md
```

For installation all project requirements use Dockerfile for Ascend:
```
verl-SpeCo/docker/ascend/Dockerfile.ascend_9.0.0_a3
```


## Run experiments

Run experiment using the follow bash script:
- if you need to use FSDP backend:
```bash
bash examples/run_qwen3-4b_actor_fsdp2_drafter_dspark_vllm_npu.sh
```
- if you need to use Megatron backend:
```bash
bash examples/run_qwen3-4b_actor_megatron_drafter_dspark_vllm_npu.sh
```
