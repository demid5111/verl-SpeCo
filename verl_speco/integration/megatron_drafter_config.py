from dataclasses import dataclass
from typing import Any, Optional

import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from transformers import AutoConfig

from verl.trainer.config import CheckpointConfig
from verl.workers.config import (
    HFModelConfig,
    McoreEngineConfig,
    McoreOptimizerConfig
)
from verl_speco.models.dspark import DSparkConfig


@dataclass(frozen=True)
class MegatronDrafterConfigBundle:
    """Bundle the typed Verl configurations requires for Megatron DSpark training.

    Provide model, engine, optimizer, and checkpoint configurations to the
    MegatronDrafterTrainer.

    Attributes:
        model (HFModelConfig): Configuration for the DSpark model.
        engine (MCoreEngineConfig): Configuration for MEgatron execution
            and parallelism.
        optimizer (MCoreOptimizerConfig): Configuration for the optimizer
            and learning rate scheduler.
        checkpoint (CheckpointConfig): Configuration for Megatron checkpointing.
    """

    model: HFModelConfig
    engine: McoreEngineConfig
    optimizer: McoreOptimizerConfig
    checkpoint: CheckpointConfig


def _to_plain_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}

    if isinstance(value, DictConfig):
        resolved = OmegaConf.to_container(
            value,
            resolve=True,
        )
        return dict(resolved or {})

    if isinstance(value, dict):
        return dict(value)

    try:
        return dict(value)
    except (TypeError, ValueError):
        return {}

def _non_null(
    mapping,
    key,
    default
):
    value = mapping.get(key, None)
    return default if value is None else value

def _register_dspark_autoconfig():
    try:
        AutoConfig.register(
            DSparkConfig.model_type,
            DSparkConfig,
            exist_ok=True
        )
    except TypeError:
        try:
            AutoConfig.register(
                DSparkConfig.model_type,
                DSparkConfig
            )
        except ValueError:
            pass


def _validate_worker_topology(
        config,
        *,
        training_group_world_size
):
    if not (
        dist.is_available()
        and dist.is_initialized()
    ):
        raise RuntimeError(
            "Megatron drafter training requires "
            "initialized torch.distributed"
        )

    world_size = int(
        dist.get_world_size()
    )

    rollout_tp = int(
        config.rollout.tensor_model_parallel_size
    )

    rollout_dp = int(
        config.rollout.data_parallel_size
    )

    rollout_pp = int(
        config.rollout.pipeline_model_parallel_size
    )

    if rollout_dp != 1:
        raise NotImplementedError(
            "Round 3 Megatron DSpark requires "
            "rollout data_parallel_size=1, "
            f"got {rollout_dp}"
        )

    if rollout_pp != 1:
        raise NotImplementedError(
            "Round 3 Megatron DSpark requires"
            "rollout pipeline_parallel_size=1, "
            f"got {rollout_pp}"
        )

    if (
        int(training_group_world_size)
        != rollout_tp
    ):
        raise RuntimeError(
            "Speco drafter training group must contain "
            "exactly the rollout TP ranks: "
            f"training_group={training_group_world_size}, "
            f"rollout_tp={rollout_tp}"
        )

    if (
        world_size
        != int(training_group_world_size)
    ):
        raise NotImplementedError(
            "Round 3 still uses the Round-2 "
            "WORLD==TP restriction. "
            f"WORLD={world_size}, "
            f"training_group={training_group_world_size}. "
            "Multiple rollout replicas / Megatron "
            "sub-group initialization is a later extension."
        )

    return world_size

def _validate_dspark_training_contract(
    hf_config:DSparkConfig,
    training_cfg
):
    if (
        str(
            getattr(
                hf_config,
                "model_type",
                "",
            )
        ).lower()
        != "dspark"
    ):
        raise ValueError(
            "Megatron DSpark expects a normalized "
            "SpeCo checkpoint with model_type='dspark'"
        )

    architectures = list(
        getattr(
            hf_config,
            "architectures",
            None,
        )
        or []
    )

    if architectures != ["Qwen3DSparkModel"]:
        raise ValueError(
            "Megatron-Bridge registration expects "
            "architectures=['Qwen3DSparkModel']; "
            f"checkpoint has {architectures!r}. "
            "Normalize/convert the DSpark checkpoint first."
        )

    loss_mode = str(
        training_cfg.get("dspark_loss_mode", "full_vocab") or "full_vocab"
    ).lower()

    if loss_mode != "full_vocab":
        raise NotImplementedError(
            "Round 3 Megatron DSpark supports "
            "dspark_loss_mode=full_vocab only"
        )

    confidence_loss_alpha = float(training_cfg.get("dspark_confidence_loss_alpha", 0.0) or 0.0)

    markov_type = str(training_cfg.get("dspark_markov_head_type", "vanilla") or "vanilla").lower()


    if markov_type != "vanilla":
        raise NotImplementedError(
            "Round 3 supports only "
            "dspark_markov_head_type=vanilla"
        )

    expected_rank = int(training_cfg.get("dspark_markov_rank", 256))

    checkpoint_rank = int(getattr(hf_config, "markov_rank", expected_rank))

    if expected_rank != checkpoint_rank:
        raise ValueError(
            "draft markov_head changes parameter "
            "shapes and must match the checkpoint: "
            f"training={expected_rank}, "
            f"checkpoint={checkpoint_rank}"
        )

    checkpoint_markov_type = str(getattr(hf_config, "markov_head_type", "vanilla") or "vanilla").lower()

    if checkpoint_markov_type != markov_type:
        raise ValueError(
            "dspark_markov_head_type must match "
            "the checkpoint: "
            f"training={markov_type!r}, "
            f"checkpoint={checkpoint_markov_type!r}"
        )

    configured_hidden = training_cfg.get("dspark_hidden_size", None)

    if (
        configured_hidden is not None
        and int(configured_hidden) != int(hf_config.hidden_size)
    ):
        raise ValueError(
            f"dspark_hidden_size={configured_hidden} "
            "does not match checkpoint "
            f"hidden_size={hf_config.hidden_size}"
        )

    configured_intermediate = training_cfg.get(
        "dspark_intermediate_size",
        None
    )

    if (
        configured_intermediate is not None
        and int(configured_intermediate) != int(hf_config.intermediate_size)
    ):
        raise ValueError(
            "dspark intermediate_size does not match "
            "checkpoint: "
            f"training={configured_intermediate}, "
            f"checkpoint={hf_config.intermediate_size}"
        )

    configured_layers = training_cfg.get(
        "dspark_num_hidden_layers",
        None
    )

    if (
        configured_layers is not None
        and int(configured_layers) != int(hf_config.num_hidden_layers) 
    ):
        raise ValueError(
            "dspark_num_hidden_layers does not match "
            "checkpoint: "
            f"training={configured_layers}, "
            f"checkpoint={hf_config.num_hidden_layers}"
        )
    checkpoint_target_ids = list(
        getattr(hf_config, "target_layer_ids", None)
        or getattr(hf_config, "aux_hidden_state_layer_ids", None)
        or []
    )
    configured_target_ids = training_cfg.get("dspark_target_layer_ids", None)

    if configured_target_ids is not None:
        configured_target_ids = [
            int(x) for x in configured_target_ids
        ]

        if (
            configured_target_ids != [int(x) for x in checkpoint_target_ids]
        ):
            raise ValueError(
                "dspark_target_layer_ids changes the "
                "fc input contract and must match "
                "the checkpoint:"
                f"training={configured_target_ids}, "
                f"checkpoint={checkpoint_target_ids}"
            )

    configured_target_layers = training_cfg.get("dspark_num_target_layers", None)

    if (
        configured_target_layers is not None
        and checkpoint_target_ids
        ):
        if (
            int(configured_target_layers) != len(checkpoint_target_ids)
        ):
            raise ValueError(
                "dspark_num_target_layers must match "
                "checkpoint target_layer_ids: "
                f"training={configured_target_layers},"
                f"checkpoint="
                f"{len(checkpoint_target_ids)}"
            )
    checkpoint_conf_with_markov = bool(
        getattr(hf_config, "confidence_head_with_markov", True)
    )

    configured_conf_with_markov = bool(
        training_cfg.get("dspark_confidence_head_with_markov", checkpoint_conf_with_markov)
    )

    if bool(
        getattr(hf_config, "enable_confidence_head", False)
    ) and (
        configured_conf_with_markov != checkpoint_conf_with_markov
    ):
        raise ValueError(
            "confidence_head_with_markov_changes "
            "confidence-head input geometry and "
            "must match the checkpoint"
        )

def build_megatron_drafter_config(
        config,
        *,
        training_group_world_size: int
) -> MegatronDrafterConfigBundle:
    world_size = _validate_worker_topology(
        config,
        training_group_world_size=(
            training_group_world_size
        )
    )

    training_cfg = config.rollout.drafter.training

    megatron_cfg = _to_plain_dict(training_cfg.get("megatron", None))

    optimizer_cfg = _to_plain_dict(megatron_cfg.get("optimizer", None))

    checkpoint_cfg = _to_plain_dict(megatron_cfg.get("checkpoint", None))

    drafter_model_path = str(
        megatron_cfg.get("hf_model_path")
        or config.rollout.drafter.get("model_path", "")
    ).strip()

    if not drafter_model_path:
        raise ValueError(
            "Megatron DSpark requires "
            "rollout.drafter.model_path"
        )

    _register_dspark_autoconfig()

    model_config = HFModelConfig(
        path=drafter_model_path,
        load_tokenizer=False,
        trust_remote_code=bool(
            config.model.get(
                "trust_remote_code",
                False,
            )
            if config.get(
                "model",
                None
            )
            is not None else False
        ),
        enable_gradient_checkpointing=False,
        use_remove_padding=False
    )

    if not isinstance(
        model_config.hf_config,
        DSparkConfig
    ):
        raise TypeError(
            "AutoConfig did not resolve the drafter "
            "checkpoint as DSparkConfig: "
            f"got {type(model_config.hf_config)!r}. "
            "The checkpoint must be normalized to "
            "model_type='dspark' before the "
            "Megatron-Bridge path is used."
        )

    _validate_dspark_training_contract(
        model_config.hf_config,
        training_cfg
    )

    configured_tp = megatron_cfg.get(
        "tensor_model_parallel_size",
        None
    )

    tp_size = (
        world_size
        if configured_tp is None
        else int(configured_tp)
    )

    if tp_size != world_size:
        raise NotImplementedError(
            "Project requires Megatron TP "
            "to span WORLD: "
            f"configured TP={tp_size}, "
            f"WORLD={world_size}"
        )

    pp_size = int(
        _non_null(megatron_cfg, "pipeline_model_parallel_size", 1)
    )

    cp_size = int(
        _non_null(megatron_cfg, "context_parallel_size", 1)
    )

    sequence_parallel = bool(
        _non_null(megatron_cfg, "sequence_parallel", False)
    )

    if (
        pp_size != 1 or cp_size != 1 or sequence_parallel
    ):
        raise NotImplementedError(
            "Project preserves the following topology: "
            "PP=1, CP=1, sequence_parallel=False"
        )

    objective_overrides = {
        "block_size": int(
            training_cfg.get(
                "dspark_block_size", 7
            )
        ),
        "num_anchors" : int(training_cfg.get(
            "dspark_num_anchors",
            32
            )
        ),
        "loss_decay_gamma": float(
            training_cfg.get(
                "dspark_loss_decay_gamma",
                7.0
            )
        ),
        "ce_loss_alpha": float(
            training_cfg.get(
                "dspark_ce_loss_alpha",
                0.1
            )
        ),
        "l1_loss_alpha": float(
            training_cfg.get(
                "dspark_l1_loss_alpha",
                0.9
            )
        ),
        "confidence_head_alpha": 0.0
    }

    objective_overrides.update(
        _to_plain_dict(
            megatron_cfg.get(
                "override_transformer_config",
                None
            )
        )
    )

    engine_config = McoreEngineConfig(
        tensor_model_parallel_size=tp_size,

        expert_model_parallel_size=int(
            _non_null(
                megatron_cfg,
                "expert_model_parallel_size",
                1
            )
        ),

        expert_tensor_parallel_size=int(
            _non_null(
                megatron_cfg, "expert_tensor_parallel_size", 1
            )
        ),

        pipeline_model_parallel_size=pp_size,

        virtual_pipeline_model_parallel_size=(
            megatron_cfg.get(
                "virtual_pipeline_model_parallel_size",
                None
            )
        ),

        context_parallel_size=cp_size,
        
        dynamic_context_parallel=False,

        sequence_parallel=sequence_parallel,

        use_distributed_optimizer=bool(
            _non_null(
                megatron_cfg,
                "use_distributed_optimizer",
                True
            )
        ),

        use_dist_checkpointing=bool(
            _non_null(
                megatron_cfg,
                "use_dist_checkpointing",
                False
            )
        ),

        override_ddp_config=_to_plain_dict(
            megatron_cfg.get(
                "override_ddp_config",
                None
            )
        ),

        override_transformer_config=objective_overrides,

        override_mcore_model_config=(
            _to_plain_dict(
                megatron_cfg.get(
                    "override_mcore_model_config",
                    None
                )
            )
        ),

        use_mbridge=True,
        vanilla_mbridge=False,
        use_megatron_fsdp=False,

        param_offload=bool(
            _non_null(
                megatron_cfg,
                "param_offload",
                False
            )
        ),

        optimizer_offload=bool(
            _non_null(
                megatron_cfg,
                "optimizer_offload",
                False
            )
        ),

        grad_offload=bool(
            _non_null(
                megatron_cfg,
                "grad_offload",
                False
            )
        ),

        forward_only=False,

        dtype=str(
            _non_null(
                megatron_cfg,
                "dtype",
                "bf16"
            )
        ),

        use_dynamic_bsz=False,
        use_remove_padding=False,

        seed=int(
            _non_null(
                megatron_cfg,
                "seed",
                42
            )
        )
    )

    requested_optimizer = str(
        _non_null(
            optimizer_cfg,
            "optimizer",
            training_cfg.get(
                "optimizer", "adamw"
            )
        )
        or "adam"
    ).lower()

    if requested_optimizer not in {
        "adamw", "adam"
    }:
        raise NotImplementedError(
            "Megatron drafter supports "
            "Adam/AdamW semantics only; "
            f"got optimizer={requested_optimizer!r}"
        )

    scheduler_style = str(
        _non_null(
            optimizer_cfg,
            "lr_decay_style",
            training_cfg.get(
                "lr_scheduler_style", "constant"
            )
        )
        or "constant"
    ).lower()

    if scheduler_style == "global_cosine":
        raise NotImplementedError(
            "global_cosine is a SpeCo/FSDP scheduler "
            "mode; use constant/cosine/linear for "
            "Megatron"
        )

    if scheduler_style not in {
        "constant",
        "linear",
        "cosine",
        "inverse_square_root"
    }:
        raise ValueError(
            "unsupported Megatron "
            f"lr_decay_style={scheduler_style!r}"
        )

    betas_value = _non_null(
        optimizer_cfg,
        "betas",
        training_cfg.get(
            "adamw_betas",
            [0.9, 0.95]
        )
    )

    betas = tuple(
        float(x) for x in betas_value
    )

    if len(betas) != 2:
        raise ValueError(
            "Megatron AdamW betas must contain "
            f"two values, got {betas!r}"

        )

    optimizer_config = McoreOptimizerConfig(
        optimizer="adam",

        lr=float(
            _non_null(
                optimizer_cfg,
                "lr",
                training_cfg.get(
                    "lr",
                    1e-5
                )
            )
        ),

        weight_decay=float(
            _non_null(
                optimizer_cfg,
                "weight_decay",
                training_cfg.get(
                    "weight_decay",
                    1e-2
                )
            )
        ),

        betas=betas,

        clip_grad=float(
            _non_null(
                optimizer_cfg,
                "clip_grad",
                1.0
            )
        ),

        total_training_steps=int(
            _non_null(
                optimizer_cfg,
                "total_training_steps",
                1_000_000,
            )
        ),

        lr_warmup_steps_ratio=float(
            _non_null(
                optimizer_cfg,
                "lr_warmup_steps_ratio",
                0.0
            )
        ),

        lr_warmup_steps=int(
            _non_null(
                optimizer_cfg,
                "lr_warmup_steps",
                training_cfg.get(
                    "lr_warmup_steps",
                    0
                )
            )
        ),

        lr_warmup_init=float(
            _non_null(
                optimizer_cfg,
                "lr_warmup_init",
                0.0
            )
        ),

        lr_decay_steps=(
            None
            if optimizer_cfg.get(
                "lr_decay_steps",
                None
            )
            is None
            else int(
                optimizer_cfg["lr_decay_steps"]
            )
        ),

        lr_decay_style=scheduler_style,

        min_lr=float(
            _non_null(
                optimizer_cfg,
                "min_lr",
                0.0
            )
        ),

        override_optimizer_config=(
            _to_plain_dict(
                optimizer_cfg.get(
                    "override_optimizer_config",
                    None
                )
            )
            or None
        )
    )

    if optimizer_config.total_training_steps <= 0:
        raise ValueError(
            "Megatron optimizer "
            "total_training_steps must be positive"
        )

    async_save = bool(
        _non_null(
            checkpoint_cfg,
            "async_save",
            False
        )
    )

    if async_save:
        raise NotImplementedError(
            "Project uses synchronous Megatron "
            "drafter checkpointing; "
            "set async_save=False"
        )

    checkpoint_config = CheckpointConfig(
        save_contents=list(
        _non_null(
            checkpoint_cfg,
            "save_contents",
                [
                    "model",
                    "optimizer",
                    "extra"
                ]
            )
        ),

        load_contents=list(
            _non_null(
                checkpoint_cfg,
                "load_contents",
                [
                    "model",
                    "optimizer",
                    "extra"
                ]
            )
        ),

        async_save=False,

        strict=bool(
            _non_null(
                checkpoint_cfg,
                "strict",
                True
            )
        ),

        save_lora_only=False
    )

    return MegatronDrafterConfigBundle(
        model=model_config,
        engine=engine_config,
        optimizer=optimizer_config,
        checkpoint=checkpoint_config
    )

__all__ = [
    "MegatronDrafterConfigBundle",
    "build_megatron_drafter_config"
]