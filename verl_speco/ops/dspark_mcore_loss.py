# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import torch.distributed as dist

from megatron.core import parallel_state as mpu
from megatron.core.tensor_parallel.cross_entropy import vocab_parallel_cross_entropy


class DSparkProbabilityL1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, draft_logits: torch.Tensor, target_logits: torch.Tensor):
        group = mpu.get_tensor_model_parallel_group()

        draft = draft_logits.float()
        target = target_logits.detach().float()

        draft_max = draft.max(dim=-1, keepdim=True).values
        target_max = target.max(dim=-1, keepdim=True).values
        dist.all_reduce(draft_max, op=dist.ReduceOp.MAX, group=group)
        dist.all_reduce(target_max, op=dist.ReduceOp.MAX, group=group)

        draft_exp = torch.exp(draft - draft_max)
        target_exp = torch.exp(target - target_max)
        draft_sum = draft_exp.sum(dim=-1, keepdim=True)
        target_sum = target_exp.sum(dim=-1, keepdim=True)
        dist.all_reduce(draft_sum, op=dist.ReduceOp.SUM, group=group)
        dist.all_reduce(target_sum, op=dist.ReduceOp.SUM, group=group)

        p = draft_exp / draft_sum
        q = target_exp / target_sum
        sign = torch.sign(p - q)

        local_l1 = torch.abs(p - q).sum(dim=-1)
        global_l1 = local_l1.clone()
        dist.all_reduce(global_l1, op=dist.ReduceOp.SUM, group=group)

        ctx.group = group
        ctx.input_dtype = draft_logits.dtype
        ctx.save_for_backward(p, sign)
        return global_l1

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        p, sign = ctx.saved_tensors

        local_expectation = (p * sign).sum(dim=-1, keepdim=True)
        dist.all_reduce(local_expectation, op=dist.ReduceOp.SUM, group=ctx.group)

        grad = p * (sign - local_expectation)
        grad = grad * grad_output.unsqueeze(-1)
        return grad.to(ctx.input_dtype), None


def probability_l1(
    local_draft_logits: torch.Tensor,
    local_target_logits: torch.Tensor,
) -> torch.Tensor:
    return DSparkProbabilityL1.apply(local_draft_logits, local_target_logits)


def dspark_loss(
    *,
    local_draft_logits: torch.Tensor,
    local_target_logits: torch.Tensor,
    target_ids: torch.Tensor,
    eval_mask: torch.Tensor,
    ce_alpha: float,
    l1_alpha: float,
    token_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if local_draft_logits.shape != local_target_logits.shape:
        raise ValueError(
            "Draft and target local logits must have identical TP-local shapes: "
            f"{tuple(local_draft_logits.shape)} vs {tuple(local_target_logits.shape)}"
        )
    if target_ids.shape != local_draft_logits.shape[:-1]:
        raise ValueError(
            "target_ids shape must match logits without vocab dimension: "
            f"{tuple(target_ids.shape)} vs {tuple(local_draft_logits.shape[:-1])}"
        )

    ce = vocab_parallel_cross_entropy(
        local_draft_logits.clone(), target_ids.long()
    ).float()
    l1 = probability_l1(local_draft_logits, local_target_logits).float()

    weights = eval_mask.to(device=ce.device, dtype=torch.float32)
    if token_weights is not None:
        weights = weights * token_weights.to(device=ce.device, dtype=torch.float32)

    denom = weights.sum().clamp_min(1.0)
    ce_loss = (ce * weights).sum() / denom
    l1_loss = (l1 * weights).sum() / denom
    total = float(ce_alpha) * ce_loss + float(l1_alpha) * l1_loss

    return total, {
        "draft/ce": ce_loss.detach(),
        "draft/l1": l1_loss.detach(),
        "draft/loss": total.detach(),
        "draft/tokens": denom.detach(),
    }


__all__ = ["probability_l1", "dspark_loss"]
