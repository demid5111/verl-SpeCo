# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


from megatron.core.tensor_parallel.layers import (
    ColumnParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from megatron.core.transformer.module import MegatronModule

from verl_speco.models.dflash.modeling_dflash import (
    DFlashRMSNorm,
    DFlashRotaryEmbedding,
    rotate_half,
    repeat_kv,
)


def _linear_output(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = module(x)
    return out[0] if isinstance(out, tuple) else out


class MCoreDFlashAttention(nn.Module):
    def __init__(self, draft_config, mcore_config):
        super().__init__()
        self.hidden_size = int(draft_config.hidden_size)
        self.num_heads = int(draft_config.num_attention_heads)
        self.num_kv_heads = int(draft_config.num_key_value_heads)
        self.head_dim = int(
            getattr(draft_config, "head_dim", self.hidden_size // self.num_heads)
        )

        tp = int(getattr(mcore_config, "tensor_model_parallel_size", 1))

        if self.num_kv_heads % tp != 0:
            raise ValueError(
                f"DSpark num_key_value_heads={self.num_kv_heads} must be divisible by TP={tp}"
            )

        self.local_heads = self.num_heads // tp
        self.local_kv_heads = self.num_kv_heads // tp

        if self.local_heads % self.local_kv_heads != 0:
            raise ValueError(
                f"DSpark local attention heads ({self.local_heads}) must be divisible by local key-value heads ({self.local_kv_heads})."
            )

        self.local_kv_groups = self.local_heads // self.local_kv_heads

        self.q_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            config=mcore_config,
            init_method=mcore_config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
        )

        self.k_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            config=mcore_config,
            init_method=mcore_config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
        )

        self.v_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            config=mcore_config,
            init_method=mcore_config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
        )

        self.o_proj = RowParallelLinear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            config=mcore_config,
            init_method=mcore_config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
        )

        self.q_norm = DFlashRMSNorm(self.head_dim, eps=float(draft_config.rms_norm_eps))
        self.k_norm = DFlashRMSNorm(self.head_dim, eps=float(draft_config.rms_norm_eps))
        self.rotary_emb = DFlashRotaryEmbedding(
            self.head_dim,
            max_position_embeddings=int(
                getattr(draft_config, "max_position_embeddings", 32768)
            ),
            base=float(getattr(draft_config, "rope_theta", 10000.0)),
        )

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        *,
        dense_attention_mask: Optional[torch.Tensor] = None,
        block_mask=None,
    ) -> torch.Tensor:
        if block_mask is not None:
            raise NotImplementedError("Megatron DSpark does not support block_mask.")

        bsz, draft_len, _ = draft_hidden.shape
        context_len = context_hidden.shape[1]

        q = _linear_output(self.q_proj, draft_hidden)
        q = q.view(bsz, draft_len, self.local_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)

        k_ctx = _linear_output(self.k_proj, context_hidden)
        v_ctx = _linear_output(self.v_proj, context_hidden)
        k_draft = _linear_output(self.k_proj, draft_hidden)
        v_draft = _linear_output(self.v_proj, draft_hidden)

        k = torch.cat((k_ctx, k_draft), dim=1)
        v = torch.cat((v_ctx, v_draft), dim=1)

        total_len = context_len + draft_len

        k = k.view(bsz, total_len, self.local_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.view(bsz, total_len, self.local_kv_heads, self.head_dim).transpose(1, 2)

        full_position_ids = torch.cat((context_position_ids, draft_position_ids), dim=1)
        cos, sin = self.rotary_emb(q, seq_len=total_len)
        cos = cos.to(q.device).squeeze(0).squeeze(0)
        sin = sin.to(q.device).squeeze(0).squeeze(0)

        q_cos = cos[draft_position_ids].unsqueeze(1)
        q_sin = sin[draft_position_ids].unsqueeze(1)
        q = q * q_cos + rotate_half(q) * q_sin

        k_cos = cos[full_position_ids].unsqueeze(1)
        k_sin = sin[full_position_ids].unsqueeze(1)
        k = k * k_cos + rotate_half(k) * k_sin

        k = repeat_kv(k, self.local_kv_groups)
        v = repeat_kv(v, self.local_kv_groups)

        attn = F.scaled_dot_product_attention(
            q,
            k.contiguous(),
            v.contiguous(),
            attn_mask=dense_attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )

        attn = attn.transpose(1, 2).contiguous()
        attn = attn.view(bsz, draft_len, self.local_heads * self.head_dim)

        return _linear_output(self.o_proj, attn)


class MCoreDFlashMLP(nn.Module):
    def __init__(self, draft_config, mcore_config):
        super().__init__()
        hidden = int(draft_config.hidden_size)
        intermediate = int(draft_config.intermediate_size)

        self.gate_proj = ColumnParallelLinear(
            hidden,
            intermediate,
            config=mcore_config,
            init_method=mcore_config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
        )

        self.up_proj = ColumnParallelLinear(
            hidden,
            intermediate,
            config=mcore_config,
            init_method=mcore_config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
        )

        self.down_proj = RowParallelLinear(
            intermediate,
            hidden,
            config=mcore_config,
            init_method=mcore_config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(_linear_output(self.gate_proj, x))
        up = _linear_output(self.up_proj, x)

        return _linear_output(self.down_proj, gate * up)


class MCoreDFlashLayer(nn.Module):
    def __init__(self, draft_config, mcore_config):
        super().__init__()
        hidden = int(draft_config.hidden_size)
        eps = float(draft_config.rms_norm_eps)
        self.self_attn = MCoreDFlashAttention(draft_config, mcore_config)
        self.mlp = MCoreDFlashMLP(draft_config, mcore_config)
        self.input_layernorm = DFlashRMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = DFlashRMSNorm(hidden, eps=eps)

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if block_mask is not None:
            raise NotImplementedError("Megatron DSpark does not support block_mask.")

        residual = draft_hidden
        x = self.input_layernorm(draft_hidden)
        x = self.self_attn(
            x,
            context_hidden,
            draft_position_ids,
            context_position_ids,
            dense_attention_mask=dense_attention_mask,
        )
        draft_hidden = residual + x

        residual = draft_hidden
        x = self.post_attention_layernorm(draft_hidden)
        x = self.mlp(x)

        return residual + x


class MCoreDSparkVanillaMarkovHead(nn.Module):
    def __init__(self, *, vocab_size: int, markov_rank: int, mcore_config):
        super().__init__()
        if markov_rank <= 0:
            raise ValueError(f"markov_rank must be positive, got {markov_rank}")
        self.vocab_size = int(vocab_size)
        self.markov_rank = int(markov_rank)

        self.markov_w1 = VocabParallelEmbedding(
            self.vocab_size,
            self.markov_rank,
            init_method=mcore_config.init_method,
            config=mcore_config,
        )
        self.markov_w2 = ColumnParallelLinear(
            self.markov_rank,
            self.vocab_size,
            config=mcore_config,
            init_method=mcore_config.output_layer_init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
        )

    def get_prev_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_w1(token_ids.long())

    def compute_step_bias(
        self, token_ids: torch.Tensor, hidden_states: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        del hidden_states
        return _linear_output(self.markov_w2, self.get_prev_embeddings(token_ids))

    def apply_block_logits(
        self,
        base_logits: torch.Tensor,
        *,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return base_logits + self.compute_step_bias(token_ids, hidden_states)


class MCoreDSparkConfidenceHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.proj = nn.Linear(int(input_dim), 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features).squeeze(-1)


class MCoreDSparkDraftModel(MegatronModule):
    def __init__(
        self,
        draft_config,
        mcore_config,
        *,
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: Optional[int] = None,
    ):
        super().__init__(config=mcore_config)
        self.config = mcore_config
        self.draft_config = draft_config

        self.mask_token_id = int(draft_config.mask_token_id)

        if not 0 <= self.mask_token_id < int(draft_config.vocab_size):
            raise ValueError(
                f"Invalid mask_token_id={self.mask_token_id} "
                f"for vocab_size={draft_config.vocab_size}"
            )

        self.pre_process = bool(pre_process)
        self.post_process = bool(post_process)
        self.vp_stage = vp_stage
        self._input_tensor = None

        hidden = int(draft_config.hidden_size)
        target_hidden = int(
            getattr(draft_config, "target_hidden_size", draft_config.hidden_size)
        )
        target_layer_ids = [int(x) for x in draft_config.target_layer_ids]
        self.target_layer_ids = target_layer_ids
        self.num_context_layers = len(target_layer_ids)

        self.fc = ColumnParallelLinear(
            self.num_context_layers * target_hidden,
            hidden,
            config=mcore_config,
            init_method=mcore_config.init_method,
            bias=False,
            gather_output=True,
            skip_bias_add=False,
        )
        self.hidden_norm = DFlashRMSNorm(hidden, eps=float(draft_config.rms_norm_eps))

        self.embed_tokens = VocabParallelEmbedding(
            int(draft_config.vocab_size),
            hidden,
            init_method=mcore_config.init_method,
            config=mcore_config,
        )

        self.embed_tokens.weight.requires_grad_(False)

        self.layers = nn.ModuleList(
            [
                MCoreDFlashLayer(draft_config, mcore_config)
                for _ in range(int(draft_config.num_hidden_layers))
            ]
        )
        self.norm = DFlashRMSNorm(hidden, eps=float(draft_config.rms_norm_eps))

        markov_rank = int(getattr(draft_config, "markov_rank", 0))
        markov_type = str(
            getattr(draft_config, "markov_head_type", "vanilla") or "vanilla"
        ).lower()
        if markov_rank > 0 and markov_type != "vanilla":
            raise NotImplementedError(
                "MCore support only markov_head_type='vanilla' yet; "
                f"got {markov_type!r}."
            )
        self.markov_head = (
            MCoreDSparkVanillaMarkovHead(
                vocab_size=int(draft_config.vocab_size),
                markov_rank=markov_rank,
                mcore_config=mcore_config,
            )
            if markov_rank > 0
            else None
        )

        self.enable_confidence_head = bool(
            getattr(draft_config, "enable_confidence_head", False)
        )
        self.confidence_head_with_markov = bool(
            getattr(draft_config, "confidence_head_with_markov", True)
        )
        if (
            self.enable_confidence_head
            and self.confidence_head_with_markov
            and self.markov_head is None
        ):
            raise ValueError("confidence_head_with_markov requires markov_rank > 0")

        self.confidence_head = None
        if self.enable_confidence_head:
            confidence_input = hidden
            if self.confidence_head_with_markov:
                confidence_input += markov_rank
            self.confidence_head = MCoreDSparkConfidenceHead(confidence_input)

    def set_input_tensor(self, input_tensor) -> None:
        self._input_tensor = input_tensor

    def extract_context_feature(
        self, all_hidden_states: list[torch.Tensor]
    ) -> torch.Tensor:
        if len(all_hidden_states) != self.num_context_layers:
            raise ValueError(
                f"Expected {self.num_context_layers} target hidden states, "
                f"got {len(all_hidden_states)}."
            )
        x = torch.cat(all_hidden_states, dim=-1).to(self.fc.weight.dtype)
        return self.hidden_norm(_linear_output(self.fc, x))

    def forward(
        self,
        draft_input_ids: Optional[torch.Tensor],
        context_feature: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if block_mask is not None:
            raise NotImplementedError(
                "MCore DSpark uses dense_attention_mask; FlexAttention "
                "block_mask is intentionally not wired into the Ascend/Megatron"
            )

        if noise_embedding is not None:
            draft_hidden = noise_embedding.to(context_feature.dtype)
        else:
            if draft_input_ids is None:
                raise ValueError(
                    "draft_input_ids is required when noise_embedding is None"
                )
            draft_hidden = self.embed_tokens(draft_input_ids).to(context_feature.dtype)

        for layer in self.layers:
            draft_hidden = layer(
                draft_hidden,
                context_feature,
                draft_position_ids,
                context_position_ids,
                dense_attention_mask=dense_attention_mask,
            )
        return self.norm(draft_hidden)

    def apply_markov_logits(
        self,
        base_logits: torch.Tensor,
        *,
        prev_token_ids: torch.Tensor,
        draft_hidden: torch.Tensor,
    ) -> torch.Tensor:
        if self.markov_head is None:
            return base_logits
        return self.markov_head.apply_block_logits(
            base_logits,
            token_ids=prev_token_ids,
            hidden_states=draft_hidden,
        )

    def predict_confidence(
        self,
        draft_hidden: torch.Tensor,
        *,
        prev_token_ids: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if self.confidence_head is None:
            return None

        features = draft_hidden

        if self.confidence_head_with_markov:
            if self.markov_head is None:
                raise RuntimeError("confidence_head_with_markov requires a Markov head")
            prev = self.markov_head.get_prev_embeddings(prev_token_ids).to(
                dtype=draft_hidden.dtype
            )
            features = torch.cat((draft_hidden, prev), dim=-1)
        return self.confidence_head(features).float()

    def freeze_embedding(self) -> None:
        self.embed_tokens.weight.requires_grad = False

    def freeze_confidence_head(self) -> None:
        if self.confidence_head is not None:
            for param in self.confidence_head.parameters():
                param.requires_grad = False


__all__ = [
    "MCoreDSparkDraftModel",
    "MCoreDFlashLayer",
    "MCoreDFlashAttention",
    "MCoreDFlashMLP",
    "MCoreDSparkVanillaMarkovHead",
    "MCoreDSparkConfidenceHead",
]
