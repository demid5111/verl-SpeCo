# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import fnmatch
import logging
import os
import time
from typing import Any, Optional, cast

import torch
import torch.distributed as dist
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu

from verl_speco.trainer.base_trainer import DrafterBaseTrainer
from verl_speco.engine.megatron_trainer_engine import MegatronDSparkEngine

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class MegatronDrafterTrainer(DrafterBaseTrainer):
    def __init__(
        self,
        config,
        world_size: int,
        rollout_dp_rank: int,
        training_device_mesh,
        backend,
        *,
        megatron_model_config,
        megatron_engine_config,
        megatron_optimizer_config,
        megatron_checkpoint_config,
        training_process_group=None,
        data_parallel_process_group=None,
    ):
        super().__init__(
            config=config,
            world_size=world_size,
            rollout_dp_rank=rollout_dp_rank,
            training_device_mesh=training_device_mesh,
            backend=backend,
            training_process_group=training_process_group,
            data_parallel_process_group=data_parallel_process_group,
        )

        if getattr(self.backend, "model_type", None) != "dspark":
            raise TypeError(
                "MegatronDrafterTrainer currently supports DSpark only; "
                f"backend={getattr(self.backend, 'model_type', None)!r}"
            )

        self.megatron_model_config = megatron_model_config
        self.megatron_engine_config = megatron_engine_config
        self.megatron_optimizer_config = megatron_optimizer_config
        self.megatron_checkpoint_config = megatron_checkpoint_config

        self.engine: Optional[MegatronDSparkEngine] = None

        self._validate_training_configuration()

    def _validate_training_configuration(self) -> None:
        training_cfg = self.config.rollout.drafter.training

        loss_mode = str(training_cfg.get("dspark_loss_mode", "full_vocab")).lower()
        if loss_mode != "full_vocab":
            raise NotImplementedError(
                "Megatron DSpark supports dspark_loss_mode=full_vocab only"
            )

        confidence_alpha = float(
            training_cfg.get("dspark_confidence_loss_alpha", 0.0) or 0.0
        )
        if confidence_alpha != 0.0:
            raise NotImplementedError(
                "The implementation freezes the DSpark confidence head; "
                "set dspark_confidence_loss_alpha=0"
            )

        if int(self.megatron_engine_config.pipeline_model_parallel_size) != 1:
            raise NotImplementedError("The implementation requires PP=1")

        if int(self.megatron_engine_config.context_parallel_size) != 1:
            raise NotImplementedError("The implementation requires CP=1")

        if bool(self.megatron_engine_config.sequence_parallel):
            raise NotImplementedError(
                "The implementation requires sequence_parallel=False"
            )

        if dist.is_available() and dist.is_initialized():
            default_world = dist.get_world_size()
            expected_world = int(self.megatron_engine_config.tensor_model_parallel_size)
            if default_world != expected_world:
                raise NotImplementedError(
                    "The implementation uses DP=PP=CP=1, therefore torch.distributed WORLD "
                    "must equal Megatron TP size: "
                    f"WORLD={default_world}, TP={expected_world}. "
                    "Sub-group Megatron drafter training is a later extension."
                )

            if self.training_process_group is not None:
                drafter_world = dist.get_world_size(self.training_process_group)
                if drafter_world != default_world:
                    raise NotImplementedError(
                        "The implementation requires the Speco drafter training group to span "
                        f"the default WORLD group: training_group={drafter_world}, "
                        f"WORLD={default_world}"
                    )

    def _build_engine(self) -> MegatronDSparkEngine:
        return MegatronDSparkEngine(
            model_config=self.megatron_model_config,
            engine_config=self.megatron_engine_config,
            optimizer_config=self.megatron_optimizer_config,
            checkpoint_config=self.megatron_checkpoint_config,
        )

    def _ensure_target_lm_head(self) -> None:
        if self._target_lm_head_module() is not None:
            return

        if not hasattr(self.backend, "_build_target_lm_head"):
            raise AttributeError(
                "DSpark backend does not expose _build_target_lm_head required "
                "by the Megatron drafter path"
            )

        target_model_path = self.config.model.path
        target_hf_config = (
            self.backend._get_target_hf_config()
            if hasattr(self.backend, "_get_target_hf_config")
            else None
        )
        self.backend.target_lm_head = self.backend._build_target_lm_head(
            target_model_path,
            target_hf_config,
        )
        self.backend.target_lm_head.requires_grad_(False)

    def _load_target_embedding_into_engine(self) -> None:
        if self.engine is None:
            raise RuntimeError("Megatron DSpark engine is not initialized")

        from verl_speco.models.eagle.base import resolve_embedding_key

        target_model_path = self.config.model.path
        embedding_key = resolve_embedding_key(
            target_model_path,
            "model.embed_tokens.weight",
        )
        full_embedding = self._load_checkpoint_tensor(
            target_model_path,
            embedding_key,
        )
        try:
            self.engine.load_target_embedding(full_embedding)
        finally:
            del full_embedding

    def _bind_engine_target_head(self) -> None:
        if self.engine is None:
            raise RuntimeError("Megatron DSpark engine is not initialized")

        lm_head = self._target_lm_head_module()
        if lm_head is None:
            raise RuntimeError("DSpark target LM head is not initialized")

        self.engine.bind_target_lm_head(lm_head)

    async def activate_training_model(self) -> bool:
        start_ts = time.time()

        try:
            if self.engine is None:
                self.engine = self._build_engine()
                self.engine.initialize()

                if len(self.engine.module) != 1:
                    raise RuntimeError(
                        "The implementation expects one Megatron model chunk"
                    )

                self.model = self.engine.module[0]
                self.optimizer = self.engine.optimizer
                self.lr_scheduler = self.engine.lr_scheduler

                if self.engine.provider is None:
                    raise RuntimeError(
                        "Megatron DSpark provider is missing after initialize()"
                    )

                self.model_config = self.engine.provider.to_dspark_config()

                self._load_target_embedding_into_engine()

                per_tensor_param, _ = self.engine.get_per_tensor_param()

                self._training_initialized = True

            self._ensure_target_lm_head()

            self._apply_pending_target_lm_head_weight()
            self._move_target_lm_head(self.runtime_device)
            self._bind_engine_target_head()

            self._training_active = True
            self.record_training_timing(
                "timing_s/drafter_activation",
                time.time() - start_ts,
            )

            logger.info(
                "[MegatronDSpark rank=%s] training model active TP=%s",
                self.rank,
                self.megatron_engine_config.tensor_model_parallel_size,
            )
            return True

        except Exception:
            logger.exception("Failed to activate Megatron DSpark training model")
            self._training_active = False
            self._training_initialized = False

            self.engine = None
            self.model = None
            self.optimizer = None
            self.lr_scheduler = None

            return False

    def _to_engine_batch(self, batch: dict[str, torch.Tensor]) -> TensorDict:
        tensor_batch: dict[str, torch.Tensor] = {}
        for key, value in batch.items():
            if key.startswith("_speco_"):
                continue
            if torch.is_tensor(value):
                tensor_batch[key] = value

        if "input_ids" not in tensor_batch:
            raise KeyError("SpeCo training batch does not contain input_ids")
        if "loss_mask" not in tensor_batch:
            raise KeyError("SpeCo training batch does not contain loss_mask")

        batch_size = int(tensor_batch["input_ids"].shape[0])
        if batch_size <= 0:
            raise ValueError("Megatron DSpark received an empty batch")

        data = TensorDict(
            tensor_batch,
            batch_size=[batch_size],
        )

        tu.assign_non_tensor(
            data,
            use_dynamic_bsz=False,
            micro_batch_size_per_gpu=batch_size,
            use_remove_padding=False,
            return_model_output=False,
            update_lr_scheduler=False,
        )

        return data

    async def training_step(
        self, step: int, *, min_sample_step=None, max_sample_step=None
    ) -> bool:
        return await super().training_step(
            step, min_sample_step=min_sample_step, max_sample_step=max_sample_step
        )

    async def _training_step_on_batch(
        self,
        batch: dict[str, torch.Tensor],
        step: int,
        *,
        accumulation_steps: int = 1,
        accumulation_index: int = 0,
        history_sample_ids: list[str] | None = None,
        padding_batch: bool = False,
    ) -> bool:
        if accumulation_steps != 1 or accumulation_index != 0:
            raise NotImplementedError(
                "Megatron DSpark gradient accumulation is not implemented yet"
            )

        if self.engine is None or self.model is None:
            logger.debug("Megatron DSpark model is not active")
            return False

        padding_ranks = int(padding_batch)
        world_size = 1

        if dist.is_initialized():
            flag = torch.tensor(
                padding_ranks,
                dtype=torch.int32,
                device=self.runtime_device,
            )
            dist.all_reduce(flag, op=dist.ReduceOp.SUM)
            padding_ranks = int(flag.item())
            world_size = dist.get_world_size()

        if padding_ranks not in (0, world_size):
            raise RuntimeError("Megatron TP ranks disagree on padding_batch")

        if padding_ranks:
            return False

        self._apply_pending_target_lm_head_weight()
        self._move_target_lm_head(self.runtime_device)
        self._bind_engine_target_head()

        data = self._to_engine_batch(batch)

        coverage: list[int] | None = [] if history_sample_ids is not None else None
        self.engine.active_sample_indices = coverage

        train_ts = time.time()

        try:
            with self.engine.train_mode():
                output = self.engine.train_batch(
                    data,
                    loss_function=self.engine.loss_function,
                )
                current_lr = self.engine.lr_scheduler_step()
        finally:
            self.engine.active_sample_indices = None

        self.record_training_timing(
            "timing_s/drafter_forward_backward_optimizer",
            time.time() - train_ts,
        )
        self.optimizer_steps_total += 1
        self.training_steps += 1
        self._training_metric_steps += 1

        self._last_optimizer_valid_tokens = int(self.engine.last_valid_tokens)

        sample_ids = cast(tuple[str, ...], batch.get("_speco_sample_ids", ()))
        sample_count = int(batch.get("_speco_sample_count", 0) or 0)

        if history_sample_ids is not None:
            assert coverage is not None

            if any(i < 0 or i >= len(sample_ids) for i in coverage):
                raise IndexError("DSpark history sample coverage index out of range")

            history_sample_ids.extend(sample_ids[i] for i in coverage)
            sample_count = len(history_sample_ids)

        successful_sample_ids = (
            history_sample_ids if history_sample_ids is not None else sample_ids
        )

        self._training_sample_draws += sample_count
        self._training_unique_sample_ids.update(successful_sample_ids)

        if self.engine.is_mp_src_rank_with_outputs() and output:
            metrics = output.get("metrics", {})
            for key, value in metrics.items():
                values = value if isinstance(value, list) else [value]
                numeric_values = []

                for item in values:
                    if torch.is_tensor(item):
                        numeric_values.append(float(item.detach().float().cpu().item()))
                    elif isinstance(item, (int, float)):
                        numeric_values.append(float(item))
                if not numeric_values:
                    continue
                metric_value = sum(numeric_values) / len(numeric_values)
                self._training_metric_sums[key] = (
                    float(self._training_metric_sums.get(key, 0.0)) + metric_value
                )

            loss_items = output.get("loss", [])

            if not isinstance(loss_items, list):
                loss_items = [loss_items]

            loss_values = []

            for item in loss_items:
                if torch.is_tensor(item) and item.numel() == 1:
                    loss_values.append(float(item.detach().float().cpu().item()))
                elif isinstance(item, (int, float)):
                    loss_values.append(float(item))

            loss_value = sum(loss_values) / len(loss_values) if loss_values else None

            logger.info(
                "[MegatronDSpark] rl_step=%s train_step=%s optimizer_step=%s "
                "loss=%s lr=%s metrics=%s",
                step,
                self.training_steps,
                self.optimizer_steps_total,
                loss_value,
                current_lr,
                {
                    k: round(float(v), 6)
                    for k, v in self._training_metric_sums.items()
                    if isinstance(v, (int, float)) and k.startswith("draft/")
                },
            )

        return True

    @torch.no_grad()
    def evaluate_drafter_quality(self) -> dict[str, float]:
        return {}

    async def cleanup_training(
        self, clear_data: bool = True, *, keep_hot: bool = False
    ):
        self._training_active = False
        self._last_cleanup_stage_timings = {}
        self._last_keep_hot_cache_trim_elapsed_sec = 0.0

        if keep_hot:
            if clear_data:
                self.collected_data.clear()
                self.data_buffer.clear()
                self._mark_buffer_changed()

            self._training_initialized = self.engine is not None

            logger.warning(
                "[MegatronDSpark] cleanup keep_hot=True rank=%s engine_initialized=%s",
                self.rank,
                self.engine is not None,
            )
            return

        if self.engine is not None:
            try:
                self._move_target_lm_head("cpu")
                self.engine.clear_target_lm_head()
            except Exception as exc:
                logger.debug("Failed to offload target LM head: %s", exc)

            try:
                self.engine.to(
                    device="cpu",
                    model=self.engine.is_param_offload_enabled,
                    optimizer=self.engine.is_optimizer_offload_enabled,
                    grad=self.engine.is_param_offload_enabled,
                )
            except Exception as exc:
                logger.debug("Megatron engine offload skipped/failed: %s", exc)

        if clear_data:
            self.collected_data.clear()
            self.data_buffer.clear()
            self._mark_buffer_changed()

        self._training_initialized = self.engine is not None

        self.device_module.synchronize()
        self.device_module.empty_cache()

    async def release_training_memory_after_activation(
        self, *, strict: bool = False, single_cache_reclaim: bool = False
    ):
        self._training_active = False

        if single_cache_reclaim:
            logger.warning(
                "single_cache_reclaim is not supported by MegatronEngine. "
                "Using standard offload behavior."
            )

        if self.engine is None:
            return

        try:
            self._move_target_lm_head("cpu")
            self.engine.clear_target_lm_head()
            self.engine.to(
                device="cpu",
                model=self.engine.is_param_offload_enabled,
                optimizer=self.engine.is_optimizer_offload_enabled,
                grad=self.engine.is_param_offload_enabled,
            )
        except Exception as exc:
            logger.warning(
                "Drafter parking failed: strict=%s error=%s",
                strict,
                exc,
            )
            if strict:
                raise
        return True

    @staticmethod
    def _publish_dtype_from_config(value) -> Optional[torch.dtype]:
        if value is None:
            return None
        text = str(value).lower()
        if text in {"float32", "fp32"}:
            return torch.float32
        if text in {"float16", "fp16"}:
            return torch.float16
        if text in {"bfloat16", "bf16"}:
            return torch.bfloat16
        raise ValueError(f"Unsupported drafter publish_dtype={value!r}")

    @staticmethod
    def _trainable_name_candidates(export_name: str) -> tuple[str, ...]:
        candidates = [export_name]
        for prefix in ("module.", "model."):
            if export_name.startswith(prefix):
                candidates.append(export_name[len(prefix) :])
        return tuple(dict.fromkeys(candidates))

    def get_model_state_dict(self) -> Optional[dict[str, torch.Tensor]]:
        if self.engine is None or self.model is None:
            return None

        draft_model = self.engine._unwrap_dspark_model(self.engine.module[0])
        trainable_names = {
            name
            for name, parameter in draft_model.named_parameters()
            if parameter.requires_grad
        }
        if not trainable_names:
            logger.warning("Megatron DSpark has no trainable parameters to publish")
            return None

        training_cfg = self.config.rollout.drafter.training

        if float(training_cfg.get("dspark_confidence_loss_alpha", 0.0)) <= 0.0:
            trainable_names = {
                name for name in trainable_names if "confidence_head." not in name
            }
        patterns = training_cfg.get("publish_param_name_patterns", None)
        if isinstance(patterns, str):
            patterns = [patterns]
        elif patterns is not None:
            patterns = list(patterns)

        publish_dtype = self._publish_dtype_from_config(
            training_cfg.get("publish_dtype", None)
        )

        per_tensor_param, peft_config = self.engine.get_per_tensor_param()
        if peft_config is not None:
            raise NotImplementedError("Megatron DSpark publish does not use PEFT/LoRA")

        keep_payload = bool(self.engine.is_mp_src_rank_with_outputs())
        result: dict[str, torch.Tensor] = {}
        exported_count = 0
        trainable_export_count = 0

        for export_name, tensor in per_tensor_param:
            exported_count += 1
            candidates = self._trainable_name_candidates(str(export_name))
            canonical_name = next(
                (candidate for candidate in candidates if candidate in trainable_names),
                None,
            )
            if canonical_name is None:
                continue

            trainable_export_count += 1

            if patterns and not any(
                fnmatch.fnmatch(str(export_name), pattern)
                or fnmatch.fnmatch(canonical_name, pattern)
                for pattern in patterns
            ):
                continue

            if not keep_payload:
                continue

            value = tensor.detach()
            if publish_dtype is not None:
                value = value.to(dtype=publish_dtype)
            result[str(export_name)] = value.to(device="cpu").contiguous()

        if trainable_export_count == 0 and exported_count > 0:
            raise RuntimeError(
                "Megatron-Bridge exported parameters, but none matched the trainable "
                "MCore DSpark names. Check DSparkModelBridge mappings before publishing."
            )

        if not keep_payload:
            return None

        if patterns and not result:
            logger.debug(
                "[Rank %s] No Megatron DSpark parameters matched publish param name patterns=%s",
                self.rank,
                patterns,
            )
            return None

        return result or None

    def save_checkpoint(
        self, step: int, wait: bool = True, defer_completion: bool = False
    ) -> dict[str, Any]:
        del wait

        if defer_completion:
            raise NotImplementedError(
                "Deferred checkpoint completion is not supported "
                "by MegatronDrafterTrainer."
            )

        if not self.checkpoint_dir:
            return {"saved": False, "reason": "missing_checkpoint_dir"}
        if self.engine is None:
            return {"saved": False, "reason": "megatron_engine_not_initialized"}
        if bool(getattr(self.megatron_checkpoint_config, "async_save", False)):
            raise RuntimeError("Megatron drafter checkpointing must be synchronous")

        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f"draft_step_{int(step)}",
        )
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        started = time.perf_counter()
        self.engine.save_checkpoint(
            local_path=checkpoint_path,
            global_step=int(step),
        )

        if self.engine.is_mp_src_rank_with_outputs():
            torch.save(
                {
                    "version": 1,
                    "optimizer_steps_total": int(self.optimizer_steps_total),
                    "training_steps": int(self.training_steps),
                    "current_rl_step": int(self.current_rl_step),
                },
                os.path.join(checkpoint_path, "speco_trainer_state.pt"),
            )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        logger.info(
            "[MegatronDSpark] checkpoint saved step=%s path=%s elapsed=%.2fs",
            step,
            checkpoint_path,
            time.perf_counter() - started,
        )
        return {
            "saved": True,
            "path": checkpoint_path,
            "reason": "saved",
        }

    def wait_checkpoint(self) -> dict[str, Any]:
        return {
            "waited": False,
            "completed": True,
            "reason": "synchronous_megatron_checkpoint",
        }


__all__ = ["MegatronDrafterTrainer"]
