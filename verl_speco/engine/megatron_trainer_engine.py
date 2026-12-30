# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
from dataclasses import replace
from functools import partial
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import parallel_state as mpu
from tensordict import TensorDict

from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
)

from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_id
from verl.utils.megatron_utils import unwrap_model
from verl.workers.engine.megatron.transformer_impl import MegatronEngine

from verl_speco.backends.dflash_trainer_backend import (
    _resolve_sliding_windows,
    build_dflash_attention_masks,
)


from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.mcore.dspark import MCoreDSparkDraftModel
from verl_speco.models.mcore.dspark_provider import DSparkModelProvider
from verl_speco.ops.dspark_mcore_loss import dspark_loss
from verl_speco.models.mcore import dspark_bridge  # noqa: F401

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class MegatronDSparkEngine(MegatronEngine):
    def __init__(
        self, model_config, engine_config, optimizer_config, checkpoint_config
    ):
        super().__init__(
            model_config, engine_config, optimizer_config, checkpoint_config
        )

        self._target_lm_head_weight: Optional[torch.Tensor] = None
        self._semantics_helpers: dict[int, DSparkModelProvider] = {}
        self.active_sample_indices: list[int] | None = None
        self.last_valid_tokens: float = 0.0

        self._validate_static_round2_topology()

    def _validate_static_round2_topology(self):
        cfg = self.engine_config

        if int(cfg.pipeline_model_parallel_size) != 1:
            raise NotImplementedError(
                "The implementation requires pipeline_model_parallel_size=1"
            )

        if int(cfg.context_parallel_size) != 1:
            raise NotImplementedError(
                "The implementation requires context_parallel_size=1"
            )

        if bool(cfg.sequence_parallel):
            raise NotImplementedError(
                "The implementation requires sequence_parallel=False"
            )

        if getattr(cfg, "use_remove_padding", False):
            raise NotImplementedError(
                "DSpark expects padded [B,S,...] tensors; set use_remove_padding=False"
            )

        if bool(getattr(cfg, "use_dynamic_bsz", False)):
            raise NotImplementedError(
                "DSpark expects fixed batch size; set use_dynamic_bsz=False"
            )

        if bool(getattr(cfg, "forward_only", False)):
            raise NotImplementedError(
                "DSpark expects forward and backward; set forward_only=False"
            )

        if bool(getattr(cfg, "vanilla_mbridge", True)):
            raise ValueError(
                "MegatronDSparkEngine requires NVIDIA Megatron-Bridge: "
                "set use_mbridge=True and vanilla_mbridge=False"
            )

    def _build_tf_config(self):
        super()._build_tf_config()

        if not isinstance(self.provider, DSparkModelProvider):
            raise TypeError(
                f"Megatron-Bridge resolved the wrong model provider; expected DSparkModelProvider, got {type(self.provider)}"
                "Check config.json.architectures/model_type and DSparkModelBridge registration"
            )

        training_loss_mode = str(
            getattr(self.provider, "loss_mode", "full_vocab") or "full_vocab"
        ).lower()

        if training_loss_mode != "full_vocab":
            raise NotImplementedError(
                f"MegatronDSparkEngine only supports full_vocab loss mode; got {training_loss_mode}"
            )

        confidence_alpha = float(
            getattr(self.provider, "confidence_head_alpha", 0.0) or 0.0
        )
        if confidence_alpha != 0.0:
            raise NotImplementedError(
                f"MegatronDSparkEngine does not support confidence_head_alpha > 0; got {confidence_alpha}"
            )

    def _build_megatron_module(self):
        engine_config = self.engine_config

        try:
            if (
                engine_config.use_dist_checkpointing
                and not engine_config.dist_checkpointing_path
            ):
                self.engine_config = replace(
                    engine_config,
                    use_dist_checkpointing=False,
                )

            module = super()._build_megatron_module()

        finally:
            self.engine_config = engine_config

        if len(module) != 1:
            raise RuntimeError(
                f"MegatronDSparkEngine expects a single model module; got {len(module)}"
            )

        draft_model = self._unwrap_dspark_model(module[0])

        if not isinstance(draft_model, MCoreDSparkDraftModel):
            raise TypeError(
                f"MegatronDSparkEngine expects a "
                f"MCoreDSparkDraftModel; got {type(draft_model)}"
            )

        return module

    def initialize(self):
        super().initialize()

        if mpu.get_data_parallel_world_size() != 1:
            raise NotImplementedError(
                "MegatronDSparkEngine expects data_parallel_world_size=1"
            )

        if mpu.get_tensor_model_parallel_world_size() != int(
            self.engine_config.tensor_model_parallel_size
        ):
            raise RuntimeError(
                "MegatronDSparkEngine expects tensor_model_parallel_world_size=1"
            )

    @torch.no_grad()
    def load_target_embedding(self, full_embedding_weight):
        if full_embedding_weight.dim() != 2:
            raise ValueError(
                f"MegatronDSparkEngine expects [vocab, hidden] embedding weight; got {full_embedding_weight.shape}"
            )

        draft_model = self._unwrap_dspark_model(self.module[0])
        local_weight = draft_model.embed_tokens.weight

        tp = mpu.get_tensor_model_parallel_world_size()
        tp_rank = mpu.get_tensor_model_parallel_rank()
        vocab, hidden = map(int, full_embedding_weight.shape)

        if vocab % tp != 0:
            raise ValueError(
                f"MegatronDSparkEngine expects vocab size {vocab} to be divisible by tensor_model_parallel_world_size {tp}"
            )
        if hidden != int(local_weight.shape[1]):
            raise ValueError(
                f"MegatronDSparkEngine expects hidden size {hidden} to match local embedding weight shape {local_weight.shape}"
            )

        local_vocab = vocab // tp
        if int(local_weight.shape[0]) != local_vocab:
            raise ValueError(
                f"MCore embedding local rows={local_weight.shape[0]} but expect {local_vocab}"
            )
        start = tp_rank * local_vocab
        end = start + local_vocab
        shard = full_embedding_weight[start:end, :]
        local_weight.copy_(
            shard.to(device=local_weight.device, dtype=local_weight.dtype)
        )
        local_weight.requires_grad_(False)

    def bind_target_lm_head(self, lm_head_or_weight):
        weight = getattr(lm_head_or_weight, "weight", lm_head_or_weight)
        if not torch.is_tensor(weight):
            raise TypeError(
                f"bind_target_lm_head expects a torch.Tensor or nn.Module with weight attribute; got {type(lm_head_or_weight)}"
            )
        if weight.dim() != 2:
            raise ValueError(
                f"bind_target_lm_head expects a 2D weight tensor; got shape {weight.shape}"
            )

        weight.requires_grad_(False)
        self._target_lm_head_weight = weight

    def clear_target_lm_head(self):
        self._target_lm_head_weight = None

    def _local_target_lm_head_weight(self, device):
        if self._target_lm_head_weight is None:
            raise RuntimeError("No target LM head weight bound")
        full_weight = self._target_lm_head_weight
        if full_weight.device != device:
            raise RuntimeError(
                f"Target LM head weight is on device {full_weight.device}, but requested device is {device}"
            )

        tp = mpu.get_tensor_model_parallel_world_size()
        tp_rank = mpu.get_tensor_model_parallel_rank()
        vocab = int(full_weight.shape[0])

        if vocab % tp != 0:
            raise ValueError(
                f"Target LM head weight vocab size {vocab} is not divisible by tensor_model_parallel_world_size {tp}"
            )

        local_vocab_size = vocab // tp
        start = tp_rank * local_vocab_size
        end = start + local_vocab_size
        return full_weight[start:end, :].contiguous().detach()

    @staticmethod
    def _unwrap_dspark_model(model):
        unwrapped = unwrap_model(model)
        if isinstance(unwrapped, (list, tuple)):
            if len(unwrapped) != 1:
                raise RuntimeError(
                    f"Expected a single model module; got {len(unwrapped)}"
                )
            unwrapped = unwrapped[0]
        return unwrapped

    def _semantics(self, draft_model):
        key = id(draft_model)
        helper = self._semantics_helpers.get(key)
        if helper is None:
            cfg = draft_model.draft_config
            helper = DSparkTrainingModel(
                draft_model=draft_model,
                block_size=int(getattr(cfg, "block_size", 7)),
                num_anchors=int(getattr(cfg, "num_anchors", 512)),
                loss_decay_gamma=float(getattr(cfg, "loss_decay_gamma", 7.0)),
                loss_mode="full_vocab",
                sampled_ce_negatives=0,
                ce_loss_alpha=float(getattr(cfg, "ce_loss_alpha", 0.1)),
                l1_loss_alpha=float(getattr(cfg, "l1_loss_alpha", 0.9)),
                confidence_head_alpha=0.0,
                distribution_loss_impl="eager",
            )
            self._semantics_helpers[key] = helper
        return helper

    @staticmethod
    def _split_context_hidden(
        hidden_states,
        num_context_layers,
    ):
        if hidden_states.dim() != 3:
            raise ValueError(
                f"_split_context_hidden expects hidden_states of shape [B, S, H]; got {hidden_states.shape}"
            )
        if hidden_states.shape[-1] % num_context_layers != 0:
            raise ValueError(
                f"_split_context_hidden expects hidden_states last dimension {hidden_states.shape[-1]} to be divisible by num_context_layers {num_context_layers}"
            )

        per_layer = hidden_states.shape[-1] // num_context_layers
        return list(hidden_states.split(per_layer, dim=-1))

    def prepare_model_inputs(self, batch):
        required = (
            "input_ids",
            "hidden_states",
            "loss_mask",
            "target_last_hidden_states",
        )
        missing = [key for key in required if key not in batch.keys()]
        if missing:
            raise KeyError(f"Batch is missing required keys: {missing}")

        return {
            "input_ids": batch["input_ids"],
            "hidden_states": batch["hidden_states"],
            "loss_mask": batch["loss_mask"],
            "target_last_hidden_states": batch["target_last_hidden_states"],
            "document_ids": batch.get("document_ids", None),
            "label_ids": batch.get("label_ids", None),
            "label_mask": batch.get("label_mask", None),
            "next_token_ids": batch.get("next_token_ids", None),
            "next_token_loss_mask": batch.get("next_token_loss_mask", None),
        }

    def forward_step(
        self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func
    ):
        del logits_processor_func

        batch: TensorDict = next(batch_iter)
        batch = batch.to(get_device_id())
        inputs = self.prepare_model_inputs(batch)

        draft_model = self._unwrap_dspark_model(model)
        helper = self._semantics(draft_model)

        input_ids = inputs["input_ids"]
        hidden_states = inputs["hidden_states"]
        loss_mask = inputs["loss_mask"]
        target_last_hidden_states = inputs["target_last_hidden_states"]
        document_ids = inputs["document_ids"]
        label_ids = (
            inputs["label_ids"] if inputs["label_ids"] is not None else input_ids
        )
        label_mask = (
            inputs["label_mask"] if inputs["label_mask"] is not None else loss_mask
        )
        next_token_ids = inputs["next_token_ids"]
        next_token_loss_mask = inputs["next_token_loss_mask"]

        uses_aligned_next_tokens = next_token_loss_mask is not None

        if (next_token_ids is not None) != (next_token_loss_mask is not None):
            raise ValueError(
                "Both next_token_ids and next_token_loss_mask must be provided together"
            )

        if input_ids.dim() != 2:
            raise ValueError(
                f"Expected input_ids of shape [B, S]; got {input_ids.shape}"
            )

        bsz, seq_len = input_ids.shape
        label_len = int(label_ids.shape[1])
        device = input_ids.device

        hidden_states_list = self._split_context_hidden(
            hidden_states, draft_model.num_context_layers
        )
        context_feature = draft_model.extract_context_feature(hidden_states_list)

        anchor_seq_len = seq_len
        anchor_loss_mask = loss_mask

        if not uses_aligned_next_tokens:
            anchor_seq_len = label_len
            anchor_loss_mask = label_mask

        anchor_positions, block_keep_mask = helper._sample_anchor_positions(
            anchor_seq_len,
            anchor_loss_mask,
            device,
            document_ids=document_ids,
            next_token_loss_mask=next_token_loss_mask,
        )

        if mpu.get_tensor_model_parallel_world_size() > 1:
            tp_group = mpu.get_tensor_model_parallel_group()
            src_rank = mpu.get_tensor_model_parallel_src_rank()

            dist.broadcast(anchor_positions, src=src_rank, group=tp_group)
            dist.broadcast(block_keep_mask, src=src_rank, group=tp_group)

        block_keep_mask = block_keep_mask & (anchor_positions < seq_len)
        n_blocks = int(anchor_positions.shape[1])

        noise_embedding = helper._create_noise_embed(
            input_ids, anchor_positions, block_keep_mask
        )
        context_position_ids, draft_position_ids = helper._create_position_ids(
            anchor_positions, seq_len
        )

        windows = _resolve_sliding_windows(draft_model.draft_config)
        if len(set(windows)) > 1:
            raise NotImplementedError(
                "Round 2 does not yet support mixed full/sliding-attention layers "
                "inside the MCore DSpark backbone"
            )

        block_mask, dense_attention_mask = build_dflash_attention_masks(
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            ctx_len=seq_len,
            block_size=helper.block_size,
            device=device,
            windows=windows,
            document_ids=document_ids,
        )

        if block_mask is not None:
            raise NotImplementedError(
                "MCore DSpark expects dense_attention_mask. "
                "The current CUDA/FlexAttention BlockMask path is not implemented"
            )

        draft_hidden = draft_model(
            draft_input_ids=None,
            context_feature=context_feature,
            draft_position_ids=draft_position_ids,
            context_position_ids=context_position_ids,
            block_mask=None,
            dense_attention_mask=dense_attention_mask,
            noise_embedding=noise_embedding,
        ).view(bsz, n_blocks, helper.block_size, -1)

        label_source_ids = input_ids
        label_source_mask = loss_mask

        if not uses_aligned_next_tokens:
            label_source_ids = label_ids
            label_source_mask = label_mask

        target_ids, prev_token_ids, eval_mask, label_indices = (
            helper._build_label_tensors(
                input_ids=label_source_ids,
                loss_mask=label_source_mask,
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                next_token_ids=next_token_ids,
                next_token_loss_mask=next_token_loss_mask,
            )
        )

        aligned_target_hidden = helper._gather_aligned_target_hidden(
            target_last_hidden_states=target_last_hidden_states,
            label_indices=label_indices,
            block_keep_mask=block_keep_mask,
        )
        if aligned_target_hidden is None:
            raise ValueError(
                "full_vocab distillation requires target_last_hidden_states"
            )

        weight_mask = eval_mask.float()
        gamma = float(getattr(helper, "loss_decay_gamma", 0.0) or 0.0)
        if gamma > 0:
            positions = helper._cached_arange(
                "dspark_megatron_decay_positions",
                helper.block_size,
                device,
                view_shape=(1, 1, -1),
            )
            weight_mask = weight_mask * torch.exp(-positions.float() / gamma)

        flat_weights = weight_mask.reshape(-1)
        active_mask = flat_weights > 0

        self.last_valid_tokens = float(weight_mask.sum().item())

        if self.active_sample_indices is not None:
            active_blocks = (weight_mask > 0).any(dim=-1)

            if document_ids is None:
                indices = active_blocks.any(dim=-1).nonzero(as_tuple=True)[0]
            else:
                doc_ids = document_ids.gather(1, anchor_positions.clamp(0, seq_len - 1))
                indices = torch.unique(doc_ids[active_blocks], sorted=True)

            self.active_sample_indices.extend(indices.tolist())

        flat_hidden = draft_hidden.reshape(-1, draft_hidden.shape[-1])
        flat_target_hidden = aligned_target_hidden.reshape(
            -1, aligned_target_hidden.shape[-1]
        )
        flat_target_ids = target_ids.reshape(-1)
        flat_prev_ids = prev_token_ids.reshape(-1)

        active_hidden = flat_hidden[active_mask]
        active_target_hidden = flat_target_hidden[active_mask]
        active_target_ids = flat_target_ids[active_mask]
        active_prev_ids = flat_prev_ids[active_mask]
        active_weights = flat_weights[active_mask]

        print(
            f"[MEGATRON DATA] rank={dist.get_rank()} "
            f"block_size={helper.block_size} "
            f"num_anchors={helper.num_anchors} "
            f"gamma={helper.loss_decay_gamma} "
            f"valid_tokens={loss_mask.sum().item()} "
            f"valid_anchors={block_keep_mask.sum().item()} "
            f"active_tokens={active_mask.sum().item()} "
            f"weight_sum={active_weights.sum().item():.6f} ",
            flush=True,
        )

        if active_hidden.numel() == 0:
            zero_loss = draft_hidden.sum() * 0.0
            model_output = {
                "empty": True,
                "zero_loss": zero_loss,
                "active_weights": active_weights,
            }
        else:
            local_lm_weight = self._local_target_lm_head_weight(device)
            local_lm_weight = local_lm_weight.to(dtype=active_hidden.dtype)

            tp_hidden = copy_to_tensor_model_parallel_region(active_hidden)

            local_draft_logits = F.linear(tp_hidden, local_lm_weight)

            local_draft_logits = draft_model.apply_markov_logits(
                local_draft_logits,
                prev_token_ids=active_prev_ids,
                draft_hidden=active_hidden,
            )

            with torch.no_grad():
                local_target_logits = F.linear(
                    active_target_hidden.to(local_lm_weight.dtype), local_lm_weight
                )

            model_output = {
                "empty": False,
                "local_draft_logits": local_draft_logits,
                "local_target_logits": local_target_logits,
                "target_ids": active_target_ids,
                "active_weights": active_weights,
            }

        return model_output, partial(postprocess_micro_batch_func, data=batch)

    def loss_function(self, *, model_output, data, dp_group):
        del data, dp_group
        if bool(model_output.get("empty", False)):
            zero = model_output["zero_loss"]
            return zero, {
                "draft/loss": zero.detach(),
                "draft/ce": zero.detach(),
                "draft/l1": zero.detach(),
                "draft/tokens": zero.detach(),
            }

        cfg = self.provider
        loss, metrics = dspark_loss(
            local_draft_logits=model_output["local_draft_logits"],
            local_target_logits=model_output["local_target_logits"],
            target_ids=model_output["target_ids"],
            eval_mask=torch.ones_like(model_output["target_ids"], dtype=torch.bool),
            token_weights=model_output["active_weights"],
            ce_alpha=float(getattr(cfg, "ce_loss_alpha", 0.1)),
            l1_alpha=float(getattr(cfg, "l1_loss_alpha", 0.9)),
        )

        return loss, metrics

    def postprocess_micro_batch_func(self, output, data, forward_only, loss_function):
        if loss_function is None:
            raise ValueError("MegatronDSparkEngine requires a loss_function")

        loss, metrics = loss_function(
            model_output=output,
            data=data,
            dp_group=self.get_data_parallel_group(),
        )

        if forward_only:
            return {
                "loss": loss.detach(),
                "metrics": {
                    k: v.detach() if torch.is_tensor(v) else v
                    for k, v in metrics.items()
                },
            }

        num_micro_batch = int(
            tu.get_non_tensor_data(data, key="num_micro_batch", default=1)
        )
        scaled_loss = loss * num_micro_batch

        return scaled_loss, {
            "loss": loss.detach(),
            "metrics": {
                k: v.detach() if torch.is_tensor(v) else v for k, v in metrics.items()
            },
        }


__all__ = ["MegatronDSparkEngine"]
