# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0


"""Prepare a Megatron-only *view* a native DSpark checkpoint.

The original checkpoint is used unchanged by vLLM. Megatron receives a
separate config.json with model_type="dspark" and symlinks to the same files.

Create the view before Ray workers start: never rewrite the source in place.
"""

import argparse
import json
import sys
from pathlib import Path


class DSparkCheckpointViewError(ValueError):
    """Indicate an invalid or unsafe DSpark checkpoint configuration.

    Raise this error when the source checkpoint or destination directory
    does not meet the requirements for creating a Megatron-compatible
    checkpoint view.
    """


def _load_and_validate_config(source: Path, destination: Path) -> tuple[Path, dict]:
    """Load and validate the source checkpoint configuration.

    Args:
        source: Source checkpoint directory.
        destination: Existing directory of the checkpoint view.

    Returns:
        The source configuration path and parsed configuration.

    Raises:
        DSparkCheckpointViewError: If the paths or configuration are invalid.
    """

    config_path = source / "config.json"

    for valid, message in (
        (source.is_dir(), f"Not a checkpoint directory: {source}"),
        (config_path.is_file(), f"Checkpoint config.json not found: {config_path}"),
        (destination.is_dir(), f"Output directory must already exist: {destination}"),
    ):
        if not valid:
            raise DSparkCheckpointViewError(message)
    if any(destination.iterdir()):
        raise DSparkCheckpointViewError(f"Output directory is not empty: {destination}")
    if destination.is_relative_to(source):
        raise DSparkCheckpointViewError(
            "Output directory must be outside the canonical checkpoint tree"
        )

    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise DSparkCheckpointViewError("Checkpoint config must be JSON object")

    model_type = config.get("model_type")

    for valid, message in (
        (
            model_type == "qwen3",
            f"Source checkpoint need model_type='qwen3', got {model_type!r}",
        ),
        (
            config.get("target_hidden_size") is not None,
            "DSpark config.json must explicitly set target_hidden_size",
        ),
    ):
        if not valid:
            raise DSparkCheckpointViewError(message)

    return config_path, config


def create_megatron_dspark_view(source: str | Path, destination: str | Path) -> Path:
    """Create a megatron-compatible view of a canonical DSpark checkpoint.

    Generate a separate configuration with model_type='dspark' as symlink all
    remaining checkpoint files without copying weights of modifying the source.

    Args:
        source (str | Path): Path to the canonical DSpark checkpoint directory.
        destination (str | Path): Path to an existing empty directory for the
            Megatron checkpoint view, accessible to all rollout workers.

    Returns:
        Path: Path to the created Megatron-compatible checkpoint view

    Raises:
        DSparkCheckpointViewError: If the checkpoint configuration if invalid,
            the destination is unsuitable, or configuration integrity checks fail.
        FileNotFoundError: If the source checkpoint path does not exists
    """

    source = Path(source).expanduser().resolve(strict=True)
    destination = Path(destination).expanduser().absolute()

    config_path, config = _load_and_validate_config(source, destination)

    for entry in source.iterdir():
        if entry.name == "config.json":
            continue
        (destination / entry.name).symlink_to(
            entry.resolve(strict=True), target_is_directory=entry.is_dir()
        )

    megatron_config = dict(config)
    megatron_config["model_type"] = "dspark"
    out_config = destination / "config.json"
    with out_config.open("x", encoding="utf-8") as f:
        json.dump(megatron_config, f, indent=2, ensure_ascii=False)
        f.write("\n")

    with config_path.open("r", encoding="utf-8") as f:
        original = json.load(f)
    with out_config.open("r", encoding="utf-8") as f:
        derived = json.load(f)
    if original != config:
        raise DSparkCheckpointViewError("Source config changed while building view")
    if derived.get("model_type") != "dspark" or {
        k: v for k, v in derived.items() if k != "model_type"
    } != {k: v for k, v in original.items() if k != "model_type"}:
        raise DSparkCheckpointViewError("Unexpected Megatron configuration difference")
    return destination


def main(argv: list[str] | None = None) -> int:
    """Create a Megatron-compatible DSpark checkpoint view form command-line arguments.

    Parse the source and destination paths, invoke the checkpoint view creation
    function, and report the resulting directory.

    Args:
        argv (Optional[list[str]]): Command-line arguments to parse.
            Defaults to None.

    Returns:
        int: Exit status code, with 0 indicating successful completion.

    Raises:
        DSparkCheckpointViewError: If checkpoint validation or view creation fails.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, help="Canonical DSpark checkpoint directory"
    )
    parser.add_argument(
        "--destination",
        required=True,
        help="Empty temporary directory for the Megatron view",
    )
    args = parser.parse_args(argv)
    result = create_megatron_dspark_view(args.source, args.destination)
    print(f"DSPark Megatron view prepared: {result}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
