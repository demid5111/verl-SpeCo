# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import transformers
from transformers import Qwen3ForCausalLM

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ReplicatedMapping,
)
from megatron.bridge.models.conversion import auto_bridge as _auto_bridge

from verl_speco.models.mcore.dspark import MCoreDSparkDraftModel
from verl_speco.models.mcore.dspark_provider import DSparkModelProvider

_DSPARK_ARCHITECTURE = "Qwen3DSparkModel"

if not hasattr(_auto_bridge, "SUPPORTED_HF_ARCHITECTURES"):
    raise RuntimeError("Unsupported Megatron-Bridge AutoBridge architecture API")
if _DSPARK_ARCHITECTURE not in _auto_bridge.SUPPORTED_HF_ARCHITECTURES:
    _auto_bridge.SUPPORTED_HF_ARCHITECTURES += (_DSPARK_ARCHITECTURE,)

if not hasattr(transformers, _DSPARK_ARCHITECTURE):

    class Qwen3DSparkModel(Qwen3ForCausalLM):
        pass

    setattr(transformers, _DSPARK_ARCHITECTURE, Qwen3DSparkModel)


@MegatronModelBridge.register_bridge(
    source=getattr(transformers, _DSPARK_ARCHITECTURE),
    target=MCoreDSparkDraftModel,
    provider=DSparkModelProvider,
    model_type="dspark",
)
class DSparkModelBridge(MegatronModelBridge):
    MODEL_CONFIG_CLASS = None

    def provider_bridge(self, hf_pretrained) -> DSparkModelProvider:
        provider = super().provider_bridge(hf_pretrained)
        cfg = hf_pretrained.config

        provider.num_attention_heads = cfg.num_attention_heads
        provider.num_query_groups = cfg.num_key_value_heads
        provider.kv_channels = getattr(cfg, "head_dim", None) or (
            cfg.hidden_size // cfg.num_attention_heads
        )

        provider.target_hidden_size = getattr(
            cfg, "target_hidden_size", getattr(cfg, "hidden_size")
        )

        provider.target_num_hidden_layers = getattr(
            cfg,
            "target_num_hidden_layers",
            getattr(cfg, "num_target_layers", getattr(cfg, "num_hidden_layers")),
        )

        target_layer_ids = getattr(cfg, "target_layer_ids", None)
        if target_layer_ids is None:
            target_layer_ids = getattr(cfg, "aux_hidden_state_layer_ids", None)
        if not target_layer_ids:
            raise ValueError(
                "DSpark checkpoint config must provide target_layer_ids or "
                "aux_hidden_state_layer_ids."
            )
        provider.target_layer_ids = [int(x) for x in target_layer_ids]

        num_context_layers = getattr(cfg, "num_context_layers", None)

        provider.num_context_layers = (
            num_context_layers
            if num_context_layers is not None
            else len(provider.target_layer_ids)
        )

        mask_token_id = getattr(cfg, "mask_token_id", None)

        provider.mask_token_id = int(
            mask_token_id if mask_token_id is not None else int(cfg.vocab_size) - 1
        )
        provider.block_size = getattr(cfg, "block_size", 7)
        provider.num_anchors = getattr(cfg, "num_anchors", 512)
        provider.markov_rank = getattr(cfg, "markov_rank", 256)
        provider.markov_head_type = getattr(cfg, "markov_head_type", "vanilla")
        provider.enable_confidence_head = getattr(cfg, "enable_confidence_head", False)
        provider.confidence_head_alpha = getattr(cfg, "confidence_head_alpha", 0.0)
        provider.confidence_head_with_markov = getattr(
            cfg, "confidence_head_with_markov", True
        )
        provider.ce_loss_alpha = getattr(cfg, "ce_loss_alpha", 0.1)
        provider.l1_loss_alpha = getattr(cfg, "l1_loss_alpha", 0.9)
        provider.loss_decay_gamma = getattr(cfg, "loss_decay_gamma", 7.0)

        provider.normalization = "RMSNorm"
        provider.add_bias_linear = False
        provider.add_qkv_bias = False
        provider.should_pad_vocab = False

        return provider

    def mapping_registry(self) -> MegatronMappingRegistry:
        return MegatronMappingRegistry(
            AutoMapping("fc.weight", "fc.weight"),
            ReplicatedMapping("hidden_norm.weight", "hidden_norm.weight"),
            AutoMapping("embed_tokens.weight", "embed_tokens.weight"),
            ReplicatedMapping(
                "layers.*.input_layernorm.weight", "layers.*.input_layernorm.weight"
            ),
            AutoMapping(
                "layers.*.self_attn.q_proj.weight", "layers.*.self_attn.q_proj.weight"
            ),
            AutoMapping(
                "layers.*.self_attn.k_proj.weight", "layers.*.self_attn.k_proj.weight"
            ),
            AutoMapping(
                "layers.*.self_attn.v_proj.weight", "layers.*.self_attn.v_proj.weight"
            ),
            AutoMapping(
                "layers.*.self_attn.o_proj.weight", "layers.*.self_attn.o_proj.weight"
            ),
            ReplicatedMapping(
                "layers.*.self_attn.q_norm.weight", "layers.*.self_attn.q_norm.weight"
            ),
            ReplicatedMapping(
                "layers.*.self_attn.k_norm.weight", "layers.*.self_attn.k_norm.weight"
            ),
            ReplicatedMapping(
                "layers.*.post_attention_layernorm.weight",
                "layers.*.post_attention_layernorm.weight",
            ),
            AutoMapping(
                "layers.*.mlp.gate_proj.weight", "layers.*.mlp.gate_proj.weight"
            ),
            AutoMapping("layers.*.mlp.up_proj.weight", "layers.*.mlp.up_proj.weight"),
            AutoMapping(
                "layers.*.mlp.down_proj.weight", "layers.*.mlp.down_proj.weight"
            ),
            ReplicatedMapping("norm.weight", "norm.weight"),
            AutoMapping("markov_head.markov_w1.weight", "markov_head.markov_w1.weight"),
            AutoMapping("markov_head.markov_w2.weight", "markov_head.markov_w2.weight"),
            ReplicatedMapping(
                "confidence_head.proj.weight", "confidence_head.proj.weight"
            ),
            ReplicatedMapping("confidence_head.proj.bias", "confidence_head.proj.bias"),
        )

    @classmethod
    def megatron_to_hf_config(cls, provider: DSparkModelProvider) -> dict:
        cfg = super().megatron_to_hf_config(provider)
        cfg.update(
            {
                "architectures": ["Qwen3DSparkModel"],
                "model_type": "dspark",
                "target_hidden_size": provider.target_hidden_size,
                "target_num_hidden_layers": provider.target_num_hidden_layers,
                "target_layer_ids": [int(x) for x in provider.target_layer_ids],
                "num_context_layers": provider.num_context_layers,
                "mask_token_id": provider.mask_token_id,
                "block_size": provider.block_size,
                "num_anchors": provider.num_anchors,
                "markov_rank": provider.markov_rank,
                "markov_head_type": provider.markov_head_type,
                "enable_confidence_head": provider.enable_confidence_head,
                "confidence_head_alpha": provider.confidence_head_alpha,
                "confidence_head_with_markov": provider.confidence_head_with_markov,
                "ce_loss_alpha": provider.ce_loss_alpha,
                "l1_loss_alpha": provider.l1_loss_alpha,
                "loss_decay_gamma": provider.loss_decay_gamma,
            }
        )
        return cfg


__all__ = ["DSparkModelBridge"]
