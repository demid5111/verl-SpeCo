# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
from pathlib import Path


def resolve_bridge_src() -> Path:
    candidates = []
    if os.environ.get("MEGATRON_BRIDGE_ROOT"):
        candidates.append(Path(os.environ["MEGATRON_BRIDGE_ROOT"]) / "src")
    if os.environ.get("PROJECT_ROOT"):
        candidates.append(Path(os.environ["PROJECT_ROOT"]) / "Megatron-Bridge" / "src")
    for src in candidates:
        if (src / "megatron" / "bridge").is_dir():
            return src

    try:
        import megatron.bridge

        for parent in Path(megatron.bridge.__file__).resolve().parents:
            if (parent / "megatron" / "bridge").is_dir():
                return parent
    except ImportError:
        pass
    raise RuntimeError(
        "Cannot locate Megatron-Bridge source tree. Set MEGATRON_BRIDGE_ROOT or"
        "PROJECT_ROOT, or install Megatron-Bridge first."
    )


def patch_train_utils(bridge_src: Path) -> None:
    path = bridge_src / "megatron" / "bridge" / "training" / "utils" / "train_utils.py"
    if not path.exists():
        raise RuntimeError(f"Cannot locate Megatron-Bridge train_utils.py at {path}")

    text = path.read_text()
    corrected = text.replace(
        "def __init__(self, input_size:", "def __init__(self, input_size:"
    )
    if corrected != text:
        path.write_text(corrected)
        text = corrected
    if "class LinearForLastLayer" not in text:
        print(f"VERL_PATCH_MEGATRON_BRIDGE_HELPERS: patching {path}")
        path.write_text(
            text
            + r"""
import torch.nn as nn

class LinearForLastLayer(nn.Linear):
    def __init__(self, input_size: int, output_size: int, sequence_parallel: bool) -> None:
        super().__init__(in_features=input_size, out_features = output_size, bias=False)
        self.sequence_parallel = sequence_parallel
        if sequence_parallel:
            setattr(self.weight, "sequence_parallel", True)

    def forward(self, input_, weight=None, runtime_gather_output=None):
        del weight, runtime_gather_output
        logits = super().forward(input_).float()
        if self.sequence_parallel:
            from megatron.core import tensor_parallel as _verl_tensor_parallel

            logits = _verl_tensor_parallel.gather_from_sequence_parallel_region(
            logits,
            tensor_parallel_output_grad=False
            )
        return logits, None

def _verl_ensure_model_list(model):
    return model if isinstance(model, list) else [model]

def _verl_freeze_parameter_if_present(module, name):
    parameter = getattr(module, name, None)
    if parameter is not None:
        parameter.requires_grad = False

def _verl_register_linear_for_last_layer_mapping():
    from megatron.bridge.models.conversion.param_mapping import AutoMapping
    AutoMapping.register_module_type("LinearForLastLayer", "replicated")

def create_value_head_hook(hidden_size: int, sequence_parallel: bool, output_size: int = 1):
    from megatron.core import parallel_state

    _verl_register_linear_for_last_layer_mapping()

    def hook(model):
        model_chunks = _verl_ensure_model_list(model)
        model_post_process=[]
        if (parallel_state.get_pipeline_model_parallel_world_size() > 1
            and parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None
        ):
            for vp_stage in range(parallel_state.get_virtual_pipeline_model_parallel_world_size()):
                model_post_process.append(
                    parallel_state.is_pipeline_last_stage(ignore_virtual = False, vp_stage = vp_stage)
                )
        else:
            model_post_process.append(parallel_state.is_pipeline_last_stage())

        if len(model_post_process) != len(model_chunks):
            raise ValueError(
            "Model list length and pipeline post-process list length must match. "
            f"Got {len(model_chunks)} model chunks and {len(model_post_process)} post-process flags."
            )

        for index, model_chunk in enumerate(model_chunks):
            if model_post_process[index]:
                model_chunk.output_layer = LinearForLastLayer(
                input_size = hidden_size,
                output_size = output_size,
                sequence_parallel = sequence_parallel,
                )

        return model_chunks

    return hook

def make_value_model(hidden_size: int, sequence_parallel: bool):
    return create_value_head_hook(hidden_size = hidden_size, sequence_parallel = sequence_parallel)


def freeze_moe_router(model):
    model_chunks = _verl_ensure_model_list(model)
    for model_chunk in model_chunks:
        decoder = getattr(model_chunk, "decoder", None)
        layers = getattr(decoder, "layers", None)
        if layers is None:
            continue
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                continue
            router = getattr(mlp, "router", None)
            if router is not None:
                _verl_freeze_parameter_if_present(router, "weight")
                _verl_freeze_parameter_if_present(router, "bias")

            shared_experts = getattr(mlp, "shared_experts", None)
            if shared_experts is not None:
                _verl_freeze_parameter_if_present(shared_experts, "gate_weight")
                _verl_freeze_parameter_if_present(shared_experts, "gate_bias")
    return model_chunks
            """
        )
    else:
        print(f"VERL_PATCH_MEGATRON_BRIDGE_HELPERS: already available in {path}")

    patched_text = path.read_text()
    missing = [
        name
        for name in (
            "class LinearForLastLayer",
            "def make_value_model",
            "def freeze_moe_router",
        )
        if name not in patched_text
    ]
    if missing:
        raise RuntimeError(f"Megatron-Bridge helper patch failed, missing: {missing}")
    print("VERL_PATCH_MEGATRON_BRIDGE_HELPERS: verified")


def patch_model_provider(bridge_src: Path) -> None:
    path = bridge_src / "megatron" / "bridge" / "models" / "model_provider.py"
    if not path.exists():
        raise RuntimeError(f"Cannot locate Megatron-Bridge model_provider.py at {path}")

    text = path.read_text()
    if "apply_overrides_and_finalize" not in text:
        print(
            f"VERL_PATCH_MEGATRON_BRIDGE_PROVIDER_API: patching dynamic provider API into {path}"
        )
        path.write_text(
            text
            + r"""
# VERL_DYNAMIC_APPLY_OVERRIDES_AND_FINALIZE
def _verl_apply_overrides_and_finalize(self, dtype=None, overrides=None):
    import torch

    if dtype is not None:
        self.params_dtype = dtype
        self.fp16 = dtype == torch.float16
        self.bf16 = dtype == torch.bfloat16

    for name, value in (overrides or {}).items():
        if not hasattr(self, name):
            print(
            f"VERL_PATCH_MEGATRON_BRIDGE_PROVIDER_API: "
            f"set dynamic override {type(self).__name__}.{name}={value!r}"
            )
        setattr(self, name, value)

    self.finalize()
    return self

ModelProviderMixin.apply_overrides_and_finalize = _verl_apply_overrides_and_finalize
"""
        )
    else:
        print(
            f"VERL_PATCH_MEGATRON_BRIDGE_PROVIDER_API: dynamic provider API already available in {path}"
        )

    patched_text = path.read_text()
    if "apply_overrides_and_finalize" not in patched_text:
        raise RuntimeError("Megatron-Bridge provider API patch failed")
    print("VERL_PATCH_MEGATRON_BRIDGE_PROVIDER_API: verified")


def patch_peft_utils(bridge_src: Path) -> None:
    path = bridge_src / "megatron" / "bridge" / "peft" / "utils.py"
    if not path.exists():
        raise RuntimeError(f"Cannot locate Megatron-Bridge peft/utils.py at {path}")

    text = path.read_text()
    if not all(
        name in text
        for name in ("def create_peft_hook", "def load_peft_adapter_checkpoint")
    ):
        print(f"VERL_PATCH_MEGATRON_BRIDGE_PEFT_API: patching {path}")
        path.write_text(
            text
            + r"""
# VERL_PEFT_EXTERNAL_TRAINER_HELPERS
def _verl_peft_ensure_model_list(model):
    return model if isinstance(model, list) else [model]

def _verl_apply_peft(peft, model, training = True):
    transformed_model = peft(model, training=training)
    peft.set_params_to_save(transformed_model)
    return transformed_model

def create_peft_hook(peft, training=True):
    def hook(model):
        return _verl_apply_peft(peft, model, training=training)
    return hook

def load_peft_adapter_checkpoint(
    model,
    adapter_checkpoint_path,
    peft,
    strict=False,
    model_sd_kwargs=None,
    ckpt_format="torch_dist",
    pg_collection = None,
    fully_parallel_load = True,
    load_strategy=None,
):
    from megatron.core import dist_checkpointing, parallel_state as _verl_parallel_state
    from megatron.core.dist_checkpointing.serialization import get_default_load_sharded_strategy
    from megatron.core.dist_checkpointing.strategies.fully_parallel import FullyParallelLoadStrategyWrapper

    from megatron.bridge.training.checkpointing import(
        _generate_model_state_dict,
        apply_peft_adapter_filter_to_state_dict,
    )

    model_chunks = _verl_peft_ensure_model_list(model)
    sharded_state_dict = _generate_model_state_dict(
        model_chunks,
        model_sd_kwargs,
        ckpt_format,
        pg_collection = pg_collection,
    )
    sharded_state_dict = apply_peft_adapter_filter_to_state_dict(sharded_state_dict, peft)

    checkpoint_path = str(adapter_checkpoint_path)
    if load_strategy is None:
        load_strategy = get_default_load_sharded_strategy(checkpoint_path)
        if fully_parallel_load and _verl_parallel_state.is_initialized():
            load_strategy = FullyParallelLoadStrategyWrapper(
            load_strategy,
            _verl_parallel_state.get_data_parallel_group(with_context_parallel = True),
            )

    loaded_state_dict = dist_checkpointing.load(sharded_state_dict, checkpoint_path, load_strategy)
    for vpp_rank, model_chunk in enumerate(model_chunks):
        model_key = "model" if len(model_chunks) == 1 else f"model{vpp_rank}"
        if model_key not in loaded_state_dict:
            if len(model_chunks) == 1:
                fallback_model_key = next((key for key in loaded_state_dict if key.startswith("model")), None)
                if fallback_model_key is not None:
                    model_key = fallback_model_key
                else:
                    raise KeyError(
                    "Expected adapter checkpoint to contain a top-level 'model' or 'model*' key, "
                    f"but found keys: {list(loaded_state_dict.keys())}"
                    )
            else:
                expected_model_keys = [f"model{rank}" for rank in range(len(model_chunks))]
                raise KeyError(
                f"Expected adapter checkpoint to contain top-level key {model_key!r} "
                f"for virtual pipeline model chunk {vpp_rank}"
                f"(expected keys: {expected_model_keys}), "
                f"but found keys: {list(loaded_state_dict.keys())}"
                )

        model_chunk.load_state_dict(loaded_state_dict[model_key], strict = strict)
"""
        )
    else:
        print(f"VERL_PATCH_MEGATRON_BRIDGE_PEFT_API: already available in {path}")

    patched_text = path.read_text()
    missing = [
        name
        for name in ("def create_peft_hook", "def load_peft_adapter_checkpoint")
        if name not in patched_text
    ]

    if missing:
        raise RuntimeError(f"Megatron-Bridge PEFT API patch failed, missing: {missing}")
    print("VERL_PATCH_MEGATRON_BRIDGE_PEFT_API: verified")


def patch_config_utils(bridge_src: Path) -> None:
    path = bridge_src / "megatron" / "bridge" / "training" / "utils" / "config_utils.py"

    text = path.read_text()
    corrected = text.replace("wrap_with_ddp=true", "wrap_with_ddp=True")
    if corrected != text:
        path.write_text(corrected)
        text = corrected
    if "def create_ddp_config" not in text:
        print(f"VERL_PATCH_MEGATRON_BRIDGE_CONFIG_API: patching {path}")
        path.write_text(
            text
            + r"""
# VERL_DDP_CONFIG_HELPER
def create_ddp_config(
    wrap_with_ddp=True,
    use_distributed_optimizer=True,
    use_megatron_fsdp=False,
    overrides=None,
    finalize=True,
):
    if not wrap_with_ddp:
        return None

    from megatron.bridge.training.config import DistributedDataParallelConfig

    ddp_config = {
        "use_distributed_optimizer": use_distributed_optimizer,
        }
    if use_megatron_fsdp:
        ddp_config.update(
            {
                "use_distributed_optimizer": True,
                "check_for_nan_in_grad": True,
                "use_megatron_fsdp": True,
                "data_parallel_sharding_strategy": "optim_grads_params",
                "overlap_grad_reduce": True,
            }
        )

    ddp_config.update(overrides or {})

    config = DistributedDataParallelConfig(**ddp_config)
    if finalize:
        config.finalize()
    return config
"""
        )
    else:
        print(f"VERL_PATCH_MEGATRON_BRIDGE_CONFIG_API: already available in {path}")

    patched_text = path.read_text()
    if "def create_ddp_config" not in patched_text:
        raise RuntimeError("Megatron-Bridge config API patch failed")
    print("VERL_PATCH_MEGATRON_BRIDGE_CONFIG_API: verified")


def silence_apex_probe_log(bridge_src: Path) -> None:
    path = bridge_src / "megatron" / "bridge" / "utils" / "import_utils.py"
    if not path.exists():
        print(f"VERL_PATCH_IMPORT_UTILS_LOGLEVEL: {path} not found, skipped")
        return
    text = path.read_text()
    noisy = (
        'logger.info(f"Import of {symbol} from {module} failed with: {exception_text}")'
    )
    quiet = noisy.replace("logger.info", "logger.debug")
    if noisy in text:
        path.write_text(text.replace(noisy, quiet))
        print(
            f"VERL_PATCH_IMPORT_UTILS_LOGLEVEL: downgraded apex probe log to DEBUG in {path}"
        )
    elif quiet in text:
        print("VERL_PATCH_IMPORT_UTILS_LOGLEVEL: already quiet")
    else:
        print(
            "VERL_PATCH_IMPORT_UTILS_LOGLEVEL: pattern not found (bridge version changed?), skipped"
        )


def verify_imports() -> None:
    try:
        import transformer_engine.pytorch as te

        print("Transformer Engine import ok:", te)
    except Exception as exc:
        print(
            "WARNING: transformer_engine.pytorch is not importable in this Ascend environment"
        )
        print(
            "WARNING: Do not install the PyPI transformer-engine meta package here; it is CUDA/NVIDIA-oriented and breaks Megatron fallback."
        )
        print(
            "WARNING: If Megatron-Bridge fails during import, use a Ascend image/package that provides TE-compatible modules via MindSpeed, or add a local compatibility shim before importing Megatron-Bridge."
        )
        print("WARNING: Original transformer_engine error:", repr(exc))

    from megatron.core import parallel_state  # noqa: F401 - verify import
    from mindspeed.megatron_adaptor import repatch  # noqa: F401 - activate MindSpeed patches
    from megatron.bridge import AutoBridge  # noqa: F401 - verify import
    from megatron.bridge.models.model_provider import ModelProviderMixin
    from megatron.bridge.peft.utils import (
        create_peft_hook,
        load_peft_adapter_checkpoint,
    )
    from megatron.bridge.training.utils.config_utils import create_ddp_config
    from megatron.bridge.training.utils.train_utils import (
        LinearForLastLayer,
        freeze_moe_router,
        make_value_model,
    )

    assert all(
        callable(symbol)
        for symbol in (
            create_peft_hook,
            load_peft_adapter_checkpoint,
            create_ddp_config,
            LinearForLastLayer,
            freeze_moe_router,
            make_value_model,
        )
    )

    from verl.workers.engine import EngineRegistry

    registry = EngineRegistry._engines
    print("Megatron-LM import ok")
    print("MindSpeed import ok")
    print("Megatron-Bridge import ok")
    print("Megatron-Bridge external trainer helpers ok")
    print("Megatron-Bridge PEFT helpers ok")
    print("Megatron-Bridge config helpers ok")
    assert hasattr(ModelProviderMixin, "apply_overrides_and_finalize")
    print("Megatron-Bridge provider API ok")
    print("EngineRegistry", registry)
    assert "megatron" in registry.get("language_model", {}), registry
    assert "npu" in registry["language_model"]["megatron"], registry["language_model"][
        "megatron"
    ]
    print("VERL megatron/npu engine registration ok")


def main() -> int:
    bridge_src = resolve_bridge_src()
    print(f"Megatron-Bridge source root: {bridge_src}")
    patch_train_utils(bridge_src)
    patch_model_provider(bridge_src)
    patch_peft_utils(bridge_src)
    patch_config_utils(bridge_src)
    silence_apex_probe_log(bridge_src)
    verify_imports()
    print("ALL MEGATRON-BRIDGE COMPAT PATCHES APPLIED AND VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
