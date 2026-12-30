# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Optional

from megatron.bridge.models.gpt_provider import GPTModelProvider

from verl_speco.models.dspark import DSparkConfig
from verl_speco.models.mcore.dspark import MCoreDSparkDraftModel


@dataclass
class DSparkModelProvider(GPTModelProvider):
    target_hidden_size: int = 0
    target_num_hidden_layers: int = 0
    target_layer_ids: list[int] = field(default_factory=list)
    num_context_layers: int = 0
    mask_token_id: Optional[int] = None

    block_size: int = 7
    num_anchors: int = 512
    markov_rank: int = 256
    markov_head_type: str = "vanilla"
    enable_confidence_head: bool = False
    confidence_head_alpha: float = 0.0
    confidence_head_with_markov: bool = True
    ce_loss_alpha: float = 0.1
    l1_loss_alpha: float = 0.9
    loss_decay_gamma: float = 7.0

    def finalize(self) -> None:
        super().finalize()

        if int(self.pipeline_model_parallel_size) != 1:
            raise NotImplementedError(
                "DSpark Megatron doesn't support pipeline parallelism yet."
            )
        if self.virtual_pipeline_model_parallel_size not in (None, 1):
            raise NotImplementedError(
                "DSpark Megatron doesn't support virtual pipeline parallelism yet."
            )
        if int(self.context_parallel_size) != 1:
            raise NotImplementedError(
                "DSpark Megatron support requires context_parallel_size=1."
            )
        if bool(self.sequence_parallel):
            raise NotImplementedError(
                "DSpark Megatron support requires sequence_parallel=False."
            )
        if self.vocab_size is None:
            raise ValueError("DSpark provider requires vocab_size")
        if int(self.vocab_size) % int(self.tensor_model_parallel_size) != 0:
            raise ValueError(
                "DSpark vocab_size must be divisible by tensor_model_parallel_size "
                f"for the first implementation: vocab={self.vocab_size}, "
                f"TP={self.tensor_model_parallel_size}."
            )
        if not self.target_layer_ids:
            raise ValueError("DSpark provider requires target_layer_ids.")
        if self.num_context_layers in (0, None):
            self.num_context_layers = len(self.target_layer_ids)
        if int(self.num_context_layers) != len(self.target_layer_ids):
            raise ValueError(
                "num_context_layers must match len(target_layer_ids):"
                f"{self.num_context_layers} vs {self.target_layer_ids}"
            )
        if (
            str(self.markov_head_type).lower() != "vanilla"
            and int(self.markov_rank) > 0
        ):
            raise NotImplementedError(
                "MCore DSpark supports only markov_head_type='vanilla' yet."
            )

    def to_dspark_config(self) -> DSparkConfig:
        head_dim = self.kv_channels or (self.hidden_size // self.num_attention_heads)
        num_kv_heads = self.num_query_groups or self.num_attention_heads
        target_hidden = self.target_hidden_size or self.hidden_size
        target_num_layers = self.target_num_hidden_layers or self.num_layers
        mask_token_id = (
            self.mask_token_id
            if self.mask_token_id is not None
            else self.vocab_size - 1
        )

        return DSparkConfig(
            hidden_size=self.hidden_size,
            intermediate_size=self.ffn_hidden_size,
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            vocab_size=self.vocab_size,
            max_position_embeddings=self.seq_length,
            rms_norm_eps=self.layernorm_epsilon,
            rope_theta=self.rotary_base,
            target_hidden_size=target_hidden,
            target_num_hidden_layers=target_num_layers,
            target_layer_ids=[int(x) for x in self.target_layer_ids],
            mask_token_id=mask_token_id,
            block_size=self.block_size,
            num_anchors=self.num_anchors,
            markov_rank=self.markov_rank,
            markov_head_type=self.markov_head_type,
            enable_confidence_head=self.enable_confidence_head,
            confidence_head_alpha=self.confidence_head_alpha,
            confidence_head_with_markov=self.confidence_head_with_markov,
            ce_loss_alpha=self.ce_loss_alpha,
            l1_loss_alpha=self.l1_loss_alpha,
            loss_decay_gamma=self.loss_decay_gamma,
        )

    def provide(
        self, pre_process=None, post_process=None, vp_stage=None
    ) -> MCoreDSparkDraftModel:
        pre_process = True if pre_process is None else pre_process
        post_process = True if post_process is None else post_process

        if not pre_process or not post_process:
            raise NotImplementedError(
                "DSpark provider supports only PP=1 yet, so each model chunk "
                "must be both pre_process and post_process."
            )

        return MCoreDSparkDraftModel(
            self.to_dspark_config(),
            self,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
        )


__all__ = ["DSparkModelProvider"]
