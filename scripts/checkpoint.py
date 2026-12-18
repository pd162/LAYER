# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
"""
Checkpoint loading utilities

The original evaluation entry point supports two modes:
1. Evaluation: compute accuracy and compression statistics.
2. Generation: generate predictions and save them as JSONL.
"""

import os
import sys
import json
import yaml
import argparse
import hashlib
import math
import pickle
import shutil
import time
import types
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
from tqdm import tqdm
import torch
import re
import numpy as np
from dataclasses import dataclass
from collections import OrderedDict
from enum import Enum

sys.path.append(str(Path(__file__).parent.parent))
from models.cot_compressor import CoTCompressor
from models.cot_compressor_v2 import CoTCompressorV2
from scripts.runtime_paths import normalize_config_paths, resolve_repo_path


DS_VERSION_KEY = "ds_version"
OPTIMIZER_STATE_DICT_KEY = "optimizer_state_dict"
SINGLE_PARTITION_OF_FP32_GROUPS_KEY = "single_partition_of_fp32_groups"
FP32_FLAT_GROUPS_KEY = "fp32_flat_groups"
ZERO_STAGE_KEY = "zero_stage"
PARTITION_COUNT_KEY = "partition_count"
PARAM_SHAPES_KEY = "param_shapes"
BUFFER_NAMES_KEY = "buffer_names"
FROZEN_PARAM_SHAPES_KEY = "frozen_param_shapes"
FROZEN_PARAM_FRAGMENTS_KEY = "frozen_param_fragments"


@dataclass
class _ZeroModelState:
    buffers: Dict[str, torch.Tensor]
    param_shapes: List[OrderedDict]
    shared_params: List[Tuple[str, str]]
    ds_version: Optional[str]
    frozen_param_shapes: Optional[Dict[str, torch.Size]]
    frozen_param_fragments: Optional[Dict[str, torch.Tensor]]


class _GatheredTensor:
    """Memory-efficient view over ZeRO-3 partitioned flat parameter groups."""

    def __init__(
        self,
        flat_groups: List[List[torch.Tensor]],
        flat_groups_offset: List[int],
        offset: int,
        partitioned_numel: int,
        shape: torch.Size,
    ) -> None:
        self.flat_groups = flat_groups
        self.flat_groups_offset = flat_groups_offset
        self.offset = offset
        self.partitioned_numel = partitioned_numel
        self.shape = shape
        self.dtype = self.flat_groups[0][0].dtype

    def contiguous(self) -> torch.Tensor:
        end_idx = self.offset + self.partitioned_numel
        world_size = len(self.flat_groups)
        padded_chunks: List[torch.Tensor] = []

        for rank_idx in range(world_size):
            flat_groups_at_rank = self.flat_groups[rank_idx]
            start_group_id = None
            end_group_id = None

            for group_id in range(len(self.flat_groups_offset) - 1):
                group_start = self.flat_groups_offset[group_id]
                group_end = self.flat_groups_offset[group_id + 1]
                if group_start <= self.offset < group_end:
                    start_group_id = group_id
                if group_start < end_idx <= group_end:
                    end_group_id = group_id
                    break

            if start_group_id is None or end_group_id is None:
                raise ValueError(
                    f"Failed to locate flat group range for offset={self.offset}, end_idx={end_idx}"
                )

            for group_id in range(start_group_id, end_group_id + 1):
                flat_tensor = flat_groups_at_rank[group_id]
                start_offset = self.offset - self.flat_groups_offset[group_id]
                end_offset = min(end_idx, self.flat_groups_offset[group_id + 1]) - self.flat_groups_offset[group_id]
                padded_chunks.append(flat_tensor[start_offset:end_offset])

        padded_param = torch.cat(padded_chunks, dim=0)
        return padded_param[: self.shape.numel()].view(self.shape).contiguous()


def _atoi(text: str) -> Union[int, str]:
    return int(text) if text.isdigit() else text


def _natural_keys(text: str) -> List[Union[int, str]]:
    return [_atoi(part) for part in re.split(r"(\d+)", text)]


def _parse_global_step_index(step_dir: Path) -> int:
    match = re.search(r"(\d+)$", step_dir.name)
    return int(match.group(1)) if match else -1


def _is_distributed_ready() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _validate_torch_archive(file_path: Path) -> None:
    reader = torch._C.PyTorchFileReader(str(file_path))
    records = reader.get_all_records()
    if "byteorder" not in records:
        raise RuntimeError(f"PyTorch archive has no byteorder record: {file_path}")
    reader.get_record("byteorder")


def _load_torch_checkpoint_with_retry(
    file_path: Path,
    *,
    map_location: Union[str, torch.device],
    attempts: int = 3,
) -> Any:
    errors: List[str] = []
    for attempt in range(1, attempts + 1):
        try:
            _validate_torch_archive(file_path)
            return torch.load(file_path, map_location=map_location, weights_only=False)
        except (OSError, RuntimeError, EOFError) as exc:
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if attempt < attempts:
                time.sleep(float(attempt))

    raise RuntimeError(
        "Failed to read PyTorch checkpoint after retries. "
        f"File: {file_path}. Errors: {' | '.join(errors)}"
    )


def _get_local_checkpoint_cache_file(source_file: Path) -> Path:
    stat_result = source_file.stat()
    fingerprint = (
        f"{source_file.resolve()}:{stat_result.st_size}:"
        f"{stat_result.st_mtime_ns}"
    )
    cache_key = hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()[:20]
    cache_root = Path(
        os.environ.get(
            "ROT_STAGE2_LOCAL_CACHE_DIR",
            "/tmp/rot_stage2_state_cache",
        )
    )
    return cache_root / f"{source_file.stem}_{cache_key}{source_file.suffix}"


def _cache_checkpoint_file_locally(
    source_file: Path,
    *,
    verbose: bool,
) -> Path:
    if _env_flag("ROT_DISABLE_LOCAL_STAGE2_CACHE"):
        return source_file
    if not _is_distributed_ready():
        return source_file

    cache_file = _get_local_checkpoint_cache_file(source_file)
    global_rank = torch.distributed.get_rank()
    cache_error: List[Optional[str]] = [None]

    if global_rank == 0:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_valid = False
            if cache_file.exists() and cache_file.stat().st_size == source_file.stat().st_size:
                try:
                    cache_valid = True
                    _validate_torch_archive(cache_file)
                except (OSError, RuntimeError):
                    cache_valid = False
                    cache_file.unlink(missing_ok=True)

            if not cache_valid:
                if verbose:
                    print(
                        "  Caching checkpoint file on local storage to avoid "
                        f"concurrent reads from shared storage:\n    {source_file}\n"
                        f"    -> {cache_file}"
                    )

                last_error: Optional[Exception] = None
                for attempt in range(1, 4):
                    temp_file = cache_file.with_name(
                        f".{cache_file.name}.tmp-{os.getpid()}-{attempt}"
                    )
                    temp_file.unlink(missing_ok=True)
                    try:
                        with source_file.open("rb") as source_obj, temp_file.open("wb") as target_obj:
                            shutil.copyfileobj(source_obj, target_obj, length=64 * 1024 * 1024)
                            target_obj.flush()
                            os.fsync(target_obj.fileno())
                        if temp_file.stat().st_size != source_file.stat().st_size:
                            raise RuntimeError(
                                "Local cache size mismatch: "
                                f"source={source_file.stat().st_size}, "
                                f"cache={temp_file.stat().st_size}"
                            )
                        _validate_torch_archive(temp_file)
                        os.replace(temp_file, cache_file)
                        cache_valid = True
                        break
                    except (OSError, RuntimeError) as exc:
                        last_error = exc
                        temp_file.unlink(missing_ok=True)
                        time.sleep(float(attempt))

                if not cache_valid:
                    raise RuntimeError(
                        "Failed to create a valid local checkpoint cache "
                        f"from {source_file}: {last_error}"
                    )
        except Exception as exc:
            cache_error[0] = f"{type(exc).__name__}: {exc}"

    torch.distributed.broadcast_object_list(cache_error, src=0)
    if cache_error[0]:
        raise RuntimeError(
            "Rank 0 failed to prepare the local checkpoint cache. "
            f"Source: {source_file}. Error: {cache_error[0]}"
        )
    torch.distributed.barrier()
    if not cache_file.exists():
        raise FileNotFoundError(
            f"Local checkpoint cache was not created: {cache_file}"
        )
    _validate_torch_archive(cache_file)
    return cache_file


def _extract_state_dict(checkpoint_state: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint_state, dict):
        for key in ["module", "model_state_dict", "model", "state_dict"]:
            value = checkpoint_state.get(key)
            if isinstance(value, dict):
                return value
        return checkpoint_state
    raise ValueError("Could not find model state dict in checkpoint")


def _get_checkpoint_files(step_dir: Path, glob_pattern: str) -> List[Path]:
    files = sorted(step_dir.glob(glob_pattern), key=lambda path: _natural_keys(path.name))
    if not files:
        raise FileNotFoundError(f"Cannot find files matching {glob_pattern} under {step_dir}")
    return files


def _has_callable(obj: Any, attr_name: str) -> bool:
    return callable(getattr(obj, attr_name, None))


def _ensure_stub_module(module_name: str) -> types.ModuleType:
    parts = module_name.split(".")
    for idx in range(1, len(parts) + 1):
        current_name = ".".join(parts[:idx])
        if current_name not in sys.modules:
            module = types.ModuleType(current_name)
            sys.modules[current_name] = module
            if idx > 1:
                parent = sys.modules[".".join(parts[:idx - 1])]
                setattr(parent, parts[idx - 1], module)
    return sys.modules[module_name]


def _add_safe_global_stub(qualified_name: str) -> None:
    module_name, class_name = qualified_name.rsplit(".", 1)
    module = _ensure_stub_module(module_name)

    if hasattr(module, class_name):
        stub_class = getattr(module, class_name)
    elif class_name == "ZeroStageEnum":
        stub_class = Enum(
            "ZeroStageEnum",
            {
                "disabled": 0,
                "optimizer_states": 1,
                "gradients": 2,
                "weights": 3,
            },
            type=int,
        )
        stub_class.__module__ = module_name
        setattr(module, class_name, stub_class)
    else:
        stub_class = type(class_name, (), {})
        stub_class.__module__ = module_name
        setattr(module, class_name, stub_class)

    torch.serialization.add_safe_globals([stub_class])


def _register_numpy_safe_globals() -> None:
    numpy_safe_globals = [
        np.dtype,
        np.core.multiarray.scalar,
        type(np.dtype(np.float16)),
        type(np.dtype(np.float32)),
        type(np.dtype(np.float64)),
        type(np.dtype(np.int32)),
        type(np.dtype(np.int64)),
        type(np.dtype(np.bool_)),
    ]
    torch.serialization.add_safe_globals(numpy_safe_globals)


def _safe_torch_load(file_path: Path, map_location: Union[str, torch.device] = "cpu") -> Any:
    attempted_globals = set()
    _register_numpy_safe_globals()
    while True:
        try:
            return torch.load(file_path, map_location=map_location, weights_only=True)
        except pickle.UnpicklingError as exc:
            match = re.search(r"Unsupported global: GLOBAL ([A-Za-z0-9_\.]+)", str(exc))
            if not match:
                raise
            qualified_name = match.group(1)
            if qualified_name in attempted_globals:
                raise RuntimeError(
                    f"Repeated unsupported global while loading {file_path}: {qualified_name}"
                ) from exc
            attempted_globals.add(qualified_name)
            _add_safe_global_stub(qualified_name)


def _parse_zero_model_states(model_files: List[Path]) -> List[_ZeroModelState]:
    zero_model_states: List[_ZeroModelState] = []

    for file_path in model_files:
        state_dict = _safe_torch_load(file_path, map_location="cpu")
        if BUFFER_NAMES_KEY not in state_dict:
            raise ValueError(f"{file_path} is not a valid ZeRO model-state checkpoint")

        buffer_names = state_dict[BUFFER_NAMES_KEY]
        buffers = {
            name: tensor.float()
            for name, tensor in state_dict["module"].items()
            if name in buffer_names
        }
        shared_params = list(state_dict.get("shared_params", {}).items())

        zero_model_states.append(
            _ZeroModelState(
                buffers=buffers,
                param_shapes=state_dict[PARAM_SHAPES_KEY],
                shared_params=shared_params,
                ds_version=state_dict.get(DS_VERSION_KEY),
                frozen_param_shapes=state_dict.get(FROZEN_PARAM_SHAPES_KEY),
                frozen_param_fragments=state_dict.get(FROZEN_PARAM_FRAGMENTS_KEY),
            )
        )

    return zero_model_states


def _parse_zero_optim_states(step_dir: Path) -> Tuple[int, int, List[List[torch.Tensor]]]:
    optim_files = _get_checkpoint_files(step_dir, "*_optim_states.pt")
    state_dicts: List[Dict[str, Any]] = []

    for file_path in tqdm(optim_files, desc="Loading ZeRO optimizer shards"):
        state = _safe_torch_load(file_path, map_location="cpu")
        optimizer_state = state.get(OPTIMIZER_STATE_DICT_KEY, {})
        optimizer_state.pop("optimizer_state_dict", None)
        state_dicts.append(state)

    if not state_dicts:
        raise ValueError(f"No optimizer state shards found under {step_dir}")

    if ZERO_STAGE_KEY not in state_dicts[0][OPTIMIZER_STATE_DICT_KEY]:
        raise ValueError(f"{optim_files[0]} is not a ZeRO checkpoint")

    zero_stage = state_dicts[0][OPTIMIZER_STATE_DICT_KEY][ZERO_STAGE_KEY]
    world_size = state_dicts[0][OPTIMIZER_STATE_DICT_KEY][PARTITION_COUNT_KEY]
    if isinstance(world_size, list):
        world_size = max(world_size)

    if world_size != len(state_dicts):
        raise ValueError(
            f"Expected {world_size} optimizer shards under {step_dir}, but found {len(state_dicts)}"
        )

    if zero_stage <= 2:
        fp32_groups_key = SINGLE_PARTITION_OF_FP32_GROUPS_KEY
    elif zero_stage == 3:
        fp32_groups_key = FP32_FLAT_GROUPS_KEY
    else:
        raise ValueError(f"Unsupported ZeRO stage: {zero_stage}")

    fp32_flat_groups = [
        state_dicts[idx][OPTIMIZER_STATE_DICT_KEY][fp32_groups_key]
        for idx in range(len(state_dicts))
    ]
    return zero_stage, world_size, fp32_flat_groups


def _zero3_partitioned_param_info(unpartitioned_numel: int, world_size: int) -> Tuple[int, int]:
    remainder = unpartitioned_numel % world_size
    padding_numel = (world_size - remainder) if remainder else 0
    partitioned_numel = math.ceil(unpartitioned_numel / world_size)
    return partitioned_numel, padding_numel


def _merge_zero2_frozen_params(
    state_dict: "OrderedDict[str, torch.Tensor]",
    zero_model_states: List[_ZeroModelState],
) -> None:
    frozen_param_shapes = zero_model_states[0].frozen_param_shapes
    frozen_param_fragments = zero_model_states[0].frozen_param_fragments
    if not frozen_param_shapes or not frozen_param_fragments:
        return

    for name, shape in frozen_param_shapes.items():
        state_dict[name] = frozen_param_fragments[name].view(shape)


def _merge_zero2_trainable_params(
    state_dict: "OrderedDict[str, torch.Tensor]",
    world_size: int,
    fp32_flat_groups: List[List[torch.Tensor]],
    zero_model_states: List[_ZeroModelState],
) -> None:
    param_shapes = zero_model_states[0].param_shapes
    num_param_groups = len(fp32_flat_groups[0])
    merged_partitions: List[torch.Tensor] = []

    for group_idx in range(num_param_groups):
        merged_partitions.append(torch.cat([rank_groups[group_idx] for rank_groups in fp32_flat_groups], dim=0))

    align_to = 2 * world_size

    def _zero2_align(numel: int) -> int:
        return align_to * math.ceil(numel / align_to)

    for shapes, full_vector in zip(param_shapes, merged_partitions):
        offset = 0
        available_numel = full_vector.numel()

        for name, shape in shapes.items():
            unpartitioned_numel = shape.numel() if _has_callable(shape, "numel") else math.prod(shape)
            state_dict[name] = full_vector.narrow(0, offset, unpartitioned_numel).view(shape)
            offset += unpartitioned_numel

        if _zero2_align(offset) != _zero2_align(available_numel):
            raise ValueError(
                f"Invalid ZeRO-2 checkpoint layout: consumed {_zero2_align(offset)} numels out of {_zero2_align(available_numel)}"
            )


def _reconstruct_zero2_state_dict(
    world_size: int,
    fp32_flat_groups: List[List[torch.Tensor]],
    zero_model_states: List[_ZeroModelState],
) -> Dict[str, torch.Tensor]:
    state_dict: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    state_dict.update(zero_model_states[0].buffers)
    _merge_zero2_frozen_params(state_dict, zero_model_states)
    _merge_zero2_trainable_params(state_dict, world_size, fp32_flat_groups, zero_model_states)

    for dst_name, src_name in zero_model_states[0].shared_params:
        if src_name in state_dict:
            state_dict[dst_name] = state_dict[src_name]

    return dict(state_dict)


def _merge_zero3_frozen_params(
    state_dict: "OrderedDict[str, Union[torch.Tensor, _GatheredTensor]]",
    world_size: int,
    zero_model_states: List[_ZeroModelState],
) -> None:
    frozen_param_shapes = zero_model_states[0].frozen_param_shapes
    if not frozen_param_shapes:
        return

    for name, shape in frozen_param_shapes.items():
        param_fragments = tuple(
            model_state.frozen_param_fragments[name]
            for model_state in zero_model_states
        )
        full_param = torch.cat(param_fragments, dim=0).narrow(0, 0, shape.numel()).view(shape)
        state_dict[name] = full_param


def _merge_zero3_trainable_params(
    state_dict: "OrderedDict[str, Union[torch.Tensor, _GatheredTensor]]",
    world_size: int,
    fp32_flat_groups: List[List[torch.Tensor]],
    zero_model_states: List[_ZeroModelState],
) -> None:
    param_shapes = {name: shape for group in zero_model_states[0].param_shapes for name, shape in group.items()}
    offset = 0
    flat_groups_offset = [0] + list(np.cumsum([tensor.numel() for tensor in fp32_flat_groups[0]]))
    available_numel = sum(tensor.numel() for tensor in fp32_flat_groups[0]) * world_size

    for name, shape in tqdm(param_shapes.items(), desc="Gathering ZeRO-3 parameters"):
        unpartitioned_numel = shape.numel()
        partitioned_numel, _ = _zero3_partitioned_param_info(unpartitioned_numel, world_size)
        state_dict[name] = _GatheredTensor(
            flat_groups=fp32_flat_groups,
            flat_groups_offset=flat_groups_offset,
            offset=offset,
            partitioned_numel=partitioned_numel,
            shape=shape,
        )
        offset += partitioned_numel

    if offset * world_size != available_numel:
        raise ValueError(
            f"Invalid ZeRO-3 checkpoint layout: consumed {offset * world_size} numels out of {available_numel}"
        )


def _to_torch_tensor(
    state_dict: "OrderedDict[str, Union[torch.Tensor, _GatheredTensor]]"
) -> Dict[str, torch.Tensor]:
    torch_state_dict: Dict[str, torch.Tensor] = {}
    converted_tensors: Dict[int, str] = {}

    for name, tensor in state_dict.items():
        tensor_id = id(tensor)
        if tensor_id in converted_tensors:
            torch_state_dict[name] = torch_state_dict[converted_tensors[tensor_id]]
            continue

        converted_tensors[tensor_id] = name
        if isinstance(tensor, _GatheredTensor):
            torch_state_dict[name] = tensor.contiguous()
        else:
            torch_state_dict[name] = tensor

    return torch_state_dict


def _reconstruct_zero3_state_dict(
    world_size: int,
    fp32_flat_groups: List[List[torch.Tensor]],
    zero_model_states: List[_ZeroModelState],
) -> Dict[str, torch.Tensor]:
    state_dict: "OrderedDict[str, Union[torch.Tensor, _GatheredTensor]]" = OrderedDict()
    state_dict.update(zero_model_states[0].buffers)
    _merge_zero3_frozen_params(state_dict, world_size, zero_model_states)
    _merge_zero3_trainable_params(state_dict, world_size, fp32_flat_groups, zero_model_states)

    for dst_name, src_name in zero_model_states[0].shared_params:
        if src_name in state_dict:
            state_dict[dst_name] = state_dict[src_name]

    return _to_torch_tensor(state_dict)


def _reconstruct_zero_state_dict(step_dir: Path, verbose: bool = True) -> Dict[str, torch.Tensor]:
    if verbose:
        print(f"  Reconstructing ZeRO checkpoint from optimizer shards under: {step_dir}")

    zero_stage, world_size, fp32_flat_groups = _parse_zero_optim_states(step_dir)
    model_files = _get_checkpoint_files(step_dir, "*_model_states.pt")
    zero_model_states = _parse_zero_model_states(model_files)

    if verbose:
        print(f"  Detected ZeRO stage: {zero_stage}, world_size: {world_size}")
        print(f"  Parsing checkpoint created by deepspeed=={zero_model_states[0].ds_version}")

    if zero_stage <= 2:
        return _reconstruct_zero2_state_dict(world_size, fp32_flat_groups, zero_model_states)
    if zero_stage == 3:
        return _reconstruct_zero3_state_dict(world_size, fp32_flat_groups, zero_model_states)

    raise ValueError(f"Unsupported ZeRO stage: {zero_stage}")


def _is_valid_projection_head_state(state_dict: Dict[str, Any]) -> bool:
    """Check whether a projection_head state_dict contains complete weights, not empty ZeRO-3 shards.

    A historical Stage-II bug saved projection_head.bin directly from state_dict() under ZeRO-3,
    producing empty or partial tensors (large Linear weights had shape (0,), in a ~19 KB file).
    Detect these invalid evaluation weights and fall back to the complete Stage-I projection_head.bin.
    All tensors must be nonempty (numel > 0), with at least one 2D weight corresponding to Linear.weight.
    """
    if not isinstance(state_dict, dict) or len(state_dict) == 0:
        return False
    has_2d_weight = False
    for value in state_dict.values():
        if not hasattr(value, "numel"):
            return False
        if value.numel() == 0:
            return False
        if getattr(value, "ndim", 0) == 2:
            has_2d_weight = True
    return has_2d_weight


def _select_stage2_step_dir(checkpoint_path: Path) -> Path:
    ds_dirs = sorted(
        [d for d in checkpoint_path.glob("global_step*") if d.is_dir()],
        key=_parse_global_step_index,
    )
    if not ds_dirs:
        raise ValueError(f"No global_step_* directories found in {checkpoint_path}")

    latest_file = checkpoint_path / "latest"
    if latest_file.exists():
        tag = latest_file.read_text().strip()
        if not tag:
            raise ValueError(f"Latest file is empty: {latest_file}")
        latest_step_dir = checkpoint_path / tag
        if not latest_step_dir.exists():
            available = ", ".join(d.name for d in ds_dirs)
            raise FileNotFoundError(
                f"Latest file points to non-existent directory: {latest_step_dir}. "
                f"Available step directories: {available}"
            )
        return latest_step_dir

    return ds_dirs[-1]


def _get_zero_checkpoint_cache_file(checkpoint_path: Path, step_dir: Path) -> Path:
    fingerprint_parts = [str(checkpoint_path.resolve()), step_dir.name]
    for pattern in ("*_model_states.pt", "*_optim_states.pt"):
        for file_path in sorted(step_dir.glob(pattern)):
            stat_result = file_path.stat()
            fingerprint_parts.append(
                f"{file_path.name}:{stat_result.st_size}:{stat_result.st_mtime_ns}"
            )

    cache_key = hashlib.sha1("|".join(fingerprint_parts).encode("utf-8")).hexdigest()[:16]
    cache_root = Path(os.environ.get("ROT_ZERO_STATE_CACHE_DIR", "/tmp/rot_zero_state_cache"))
    return cache_root / f"{checkpoint_path.name}_{step_dir.name}_{cache_key}.pt"


def _load_zero_sharded_state_dict(
    checkpoint_path: Path,
    step_dir: Path,
    verbose: bool = True,
) -> Dict[str, torch.Tensor]:
    cache_file = _get_zero_checkpoint_cache_file(checkpoint_path, step_dir)
    distributed_ready = _is_distributed_ready()
    global_rank = torch.distributed.get_rank() if distributed_ready else 0

    if cache_file.exists():
        if verbose:
            print(f"  Using cached ZeRO reconstruction: {cache_file}")
        return _extract_state_dict(torch.load(cache_file, map_location="cpu", weights_only=False))

    state_dict: Optional[Dict[str, torch.Tensor]] = None

    if global_rank == 0:
        if verbose:
            print("  Detected ZeRO-sharded Stage 2 checkpoint; reconstructing full state_dict from optimizer shards")
            print(f"  Step directory: {step_dir}")
        state_dict = _reconstruct_zero_state_dict(step_dir=step_dir, verbose=verbose)

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_cache_file = cache_file.with_suffix(f"{cache_file.suffix}.tmp-rank{global_rank}")
        torch.save(
            {
                "state_dict": state_dict,
                "source_step": step_dir.name,
                "checkpoint_root": str(checkpoint_path),
            },
            tmp_cache_file,
        )
        os.replace(tmp_cache_file, cache_file)

        if verbose:
            print(f"  Saved reconstructed state_dict cache to: {cache_file}")

    if distributed_ready:
        torch.distributed.barrier()

    if state_dict is not None:
        return state_dict

    if not cache_file.exists():
        raise FileNotFoundError(
            f"Expected reconstructed ZeRO cache to exist after synchronization: {cache_file}"
        )

    return _extract_state_dict(torch.load(cache_file, map_location="cpu", weights_only=False))


def _load_stage2_state_dict(
    checkpoint_path: Path,
    step_dir: Path,
    device: torch.device,
    verbose: bool = True,
) -> Tuple[Dict[str, torch.Tensor], str]:
    direct_model_file = step_dir / "mp_rank_00_model_states.pt"
    if direct_model_file.exists():
        load_file = _cache_checkpoint_file_locally(
            direct_model_file,
            verbose=verbose,
        )
        if verbose:
            print(f"  Loading direct DeepSpeed model state: {load_file}")
            if load_file != direct_model_file:
                print(f"  Original state source: {direct_model_file}")
        checkpoint_state = _load_torch_checkpoint_with_retry(
            load_file,
            map_location=device,
        )
        state_source = str(load_file)
        if load_file != direct_model_file:
            state_source = f"{load_file} [local cache of {direct_model_file}]"
        return _extract_state_dict(checkpoint_state), state_source

    zero_model_files = sorted(step_dir.glob("zero_pp_rank_*_mp_rank_00_model_states.pt"))
    zero_optim_files = sorted(step_dir.glob("*_optim_states.pt"))
    if zero_model_files and zero_optim_files:
        state_dict = _load_zero_sharded_state_dict(
            checkpoint_path=checkpoint_path,
            step_dir=step_dir,
            verbose=verbose,
        )
        return state_dict, f"{step_dir} [ZeRO reconstructed]"

    available_files = ", ".join(sorted(p.name for p in step_dir.glob("*model_states.pt"))) or "<none>"
    raise FileNotFoundError(
        f"No loadable model states file found under {step_dir}. "
        f"Expected either mp_rank_00_model_states.pt or ZeRO model/optimizer shards. "
        f"Available model-state files: {available_files}"
    )


def load_model(
    checkpoint_path: str,
    config: Dict[str, Any],
    model_type: str = "v2",
    verbose: bool = True,
    stage1_checkpoint: Optional[str] = None
) -> torch.nn.Module:
    """Load model weights from the Stage 2 DeepSpeed checkpoint layout."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"\nUsing device: {device}")

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Stage 2 checkpoint path not found: {checkpoint_path}")

    if model_type != "v2":
        raise ValueError("This loader currently supports only model_type='v2'.")

    enable_lora = config["training"].get("enable_lora", True)
    full_finetuning = config["training"].get("full_finetuning", False)
    train_lm_head_only = config["training"].get("train_lm_head_only", False)
    lora_r = config["training"].get("lora_r", 16)
    lora_alpha = config["training"].get("lora_alpha", 32)
    lora_dropout = config["training"].get("lora_dropout", 0.05)
    lora_target_modules = config["training"].get("lora_target_modules", None)
    if not config["training"].get("stage2_mode", False):
        raise ValueError(
            "Stage 2 evaluation requires a Stage 2 config with training.stage2_mode=true. "
            "The provided config looks like a Stage 1 config; pass the Stage 2 config that "
            "was used to train the checkpoint."
        )
    if not (full_finetuning or enable_lora or train_lm_head_only):
        raise ValueError(
            "Stage 2 evaluation config does not select a loadable training strategy. "
            "Set one of training.full_finetuning=true, training.enable_lora=true, or "
            "training.train_lm_head_only=true. This usually means a Stage 1 config was "
            "passed for a Stage 2 checkpoint."
        )

    if stage1_checkpoint is None:
        stage1_checkpoint = config.get("logging", {}).get("stage1_checkpoint", None)
    if stage1_checkpoint is None:
        raise ValueError(
            "Stage 1 checkpoint path must be provided for Stage 2 evaluation.\n"
            "Special token embeddings (special_tokens.bin) are saved in Stage 1 training directory.\n"
            "Please provide --stage1_checkpoint argument or set it in config file."
        )

    stage1_path = Path(stage1_checkpoint)
    if not stage1_path.exists():
        raise FileNotFoundError(f"Stage 1 checkpoint path not found: {stage1_path}")

    if verbose:
        print("\n" + "=" * 80)
        print("Loading Stage 2 checkpoint with Stage 1 projection head")
        print("=" * 80)
        print(f"Stage 2 checkpoint dir: {checkpoint_path}")
        print(f"Stage 1 checkpoint dir: {stage1_path}")
        if full_finetuning:
            print(f"Training mode: Full Fine-tuning (all parameters)")
        elif enable_lora:
            print(f"Training mode: LoRA (r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout})")
        else:
            print(f"Training mode: lm_head-only (legacy)")

    # Set stage2_mode=True to initialize the model correctly for a Stage-II checkpoint.
    model = CoTCompressorV2(
        ocr_model_path=config["ocr_model"]["model_path"],
        llm_model_path=config["llm_model"]["model_path"],
        image_size=config["rendering"]["image_size"],
        max_pixels=config["rendering"].get("max_pixels", None),
        font_size=config["rendering"]["font_size"],
        device=device,
        freeze_vision=True,
        use_projection_head=True,
        projection_hidden_dim=config["training"].get("projection_hidden_dim", 2048),
        enable_lora=enable_lora,
        full_finetuning=full_finetuning,  # Support full-parameter fine-tuning.
        train_lm_head_only=train_lm_head_only,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_target_modules=lora_target_modules,
        use_custom_llm=config["llm_model"].get("use_custom_llm", False),
        loss_type=config["training"].get("loss_type", "mse_only"),
        stage2_mode=True,  # Enable Stage-II mode when evaluating a Stage-II checkpoint.
        freeze_projection_head=True,  # The projection head was trained in Stage I.
        include_vision_loss=False,  # Vision loss is unnecessary during evaluation.
        include_img_end_loss=False,  # Image-end loss is unnecessary during evaluation.
    )

    # ====================================================================
    # Load checkpoint components according to the saving logic in train.py.
    # ====================================================================
    
    # [Step 1/3] Load projection_head.bin.
    # Prefer the trained Stage-II projection head when it was unfrozen during training.
    # If it is absent or contains legacy empty ZeRO-3 shards (~19 KB, large Linear weights shaped (0,)),
    # fall back to the complete Stage-I weights, preserving behavior for older frozen-head checkpoints.
    # Matches train.py: torch.save(projection_head.state_dict(), output_dir / "projection_head.bin").
    if verbose:
        print(f"\n[Step 1/3] Loading projection_head")

    stage1_projection_file = stage1_path / "projection_head.bin"
    stage2_projection_file = checkpoint_path / "projection_head.bin"

    projection_source = None
    projection_state = None

    # Try the projection head trained in Stage II.
    if stage2_projection_file.exists():
        try:
            stage2_projection_load_file = _cache_checkpoint_file_locally(
                stage2_projection_file,
                verbose=verbose,
            )
            candidate_state = _load_torch_checkpoint_with_retry(
                stage2_projection_load_file,
                map_location=device,
            )
            if _is_valid_projection_head_state(candidate_state):
                projection_state = candidate_state
                projection_source = stage2_projection_load_file
                if verbose:
                    print(f"  Using trained projection_head from Stage 2 checkpoint")
            elif verbose:
                print(
                    f"  ⚠️  Stage 2 projection_head.bin looks incomplete "
                    f"(likely legacy ZeRO-3 empty shard); falling back to Stage 1"
                )
        except Exception as e:  # noqa: BLE001 - fall back to stage1 on any load error
            if verbose:
                print(f"  ⚠️  Failed to load Stage 2 projection_head.bin ({e}); falling back to Stage 1")

    # Fall back to the complete Stage-I projection head.
    if projection_state is None:
        if not stage1_projection_file.exists():
            raise FileNotFoundError(
                f"projection_head.bin not found in Stage 1 checkpoint: {stage1_projection_file}\n"
                f"and no valid projection_head.bin in Stage 2 checkpoint: {stage2_projection_file}\n"
                f"Stage 1 training should save projection_head.bin in the root directory."
            )
        stage1_projection_load_file = _cache_checkpoint_file_locally(
            stage1_projection_file,
            verbose=verbose,
        )
        projection_state = _load_torch_checkpoint_with_retry(
            stage1_projection_load_file,
            map_location=device,
        )
        projection_source = stage1_projection_load_file
        if verbose:
            print(f"  Using projection_head from Stage 1 checkpoint")

    try:
        if verbose:
            print(f"  File: {projection_source}")
        model.projection_head.load_state_dict(projection_state)
        if verbose:
            param_count = sum(p.numel() for p in model.projection_head.parameters())
            size_mb = projection_source.stat().st_size / (1024**2)
            print(f"  ✓ Loaded projection_head ({param_count:,} parameters, {size_mb:.2f} MB)")
    except Exception as e:
        raise RuntimeError(f"Failed to load projection_head from {projection_source}: {e}")
    
    # [Step 2/3] Load special_tokens.bin from the Stage-I checkpoint root.
    # Matches the trainer save operation: torch.save(special_tokens_state, output_dir / "special_tokens.bin").
    if verbose:
        print(f"\n[Step 2/3] Loading special token embeddings from Stage 1 checkpoint")
    
    special_tokens_file = stage1_path / "special_tokens.bin"
    if not special_tokens_file.exists():
        raise FileNotFoundError(
            f"special_tokens.bin not found in Stage 1 checkpoint: {special_tokens_file}\n"
            f"Stage 1 training should save special_tokens.bin in the root directory.\n"
            f"Without special tokens, evaluation will produce incorrect results!"
        )
    
    try:
        if verbose:
            print(f"  File: {special_tokens_file}")
        special_tokens_load_file = _cache_checkpoint_file_locally(
            special_tokens_file,
            verbose=verbose,
        )
        special_tokens_state = _load_torch_checkpoint_with_retry(
            special_tokens_load_file,
            map_location=device,
        )
        
        # Get the embedding table.
        embed_table = model.language_model.get_input_embeddings()
        
        # Load the <img_begin> embedding into the embedding table.
        # Matches the trainer access: embed_table.weight[img_begin_token_id].
        if 'img_begin_emb' in special_tokens_state and hasattr(model, 'img_begin_token_id'):
            embed_table.weight.data[model.img_begin_token_id].copy_(special_tokens_state['img_begin_emb'])
            if verbose:
                norm = embed_table.weight.data[model.img_begin_token_id].norm().item()
                print(f"    ✓ Loaded <img_begin> embedding (norm={norm:.4f})")
        else:
            raise ValueError("<img_begin> embedding not found in special_tokens.bin")
        
        # Load the <img_end> embedding into the embedding table.
        # Matches the trainer access: embed_table.weight[img_end_token_id].
        if 'img_end_emb' in special_tokens_state and hasattr(model, 'img_end_token_id'):
            embed_table.weight.data[model.img_end_token_id].copy_(special_tokens_state['img_end_emb'])
            if verbose:
                norm = embed_table.weight.data[model.img_end_token_id].norm().item()
                print(f"    ✓ Loaded <img_end> embedding (norm={norm:.4f})")
        else:
            raise ValueError("<img_end> embedding not found in special_tokens.bin")
        
        # Verify that token IDs match.
        if 'img_begin_token_id' in special_tokens_state:
            if special_tokens_state['img_begin_token_id'] != model.img_begin_token_id:
                if verbose:
                    print(f"    ⚠️  Warning: img_begin_token_id mismatch!")
                    print(f"       Checkpoint: {special_tokens_state['img_begin_token_id']}")
                    print(f"       Current model: {model.img_begin_token_id}")
        
        if 'img_end_token_id' in special_tokens_state:
            if special_tokens_state['img_end_token_id'] != model.img_end_token_id:
                if verbose:
                    print(f"    ⚠️  Warning: img_end_token_id mismatch!")
                    print(f"       Checkpoint: {special_tokens_state['img_end_token_id']}")
                    print(f"       Current model: {model.img_end_token_id}")
        
        if verbose:
            size_mb = special_tokens_file.stat().st_size / (1024**2)
            print(f"  ✓ Special token embeddings loaded ({size_mb:.4f} MB)")
            
    except Exception as e:
        raise RuntimeError(f"Failed to load special tokens from {special_tokens_file}: {e}")
    
    # [Step 3/3] Load model weights from the Stage-II DeepSpeed checkpoint directory.
    # Matches the trainer save operation: self.model_engine.save_checkpoint(output_dir).
    # Support two checkpoint layouts:
    # 1. Directly loadable: {output_dir}/global_step_XXX/mp_rank_00_model_states.pt
    # 2. ZeRO shards: {output_dir}/global_step_XXX/zero_pp_rank_*_mp_rank_00_model_states.pt + *_optim_states.pt
    if verbose:
        print(f"\n[Step 3/3] Loading model weights from Stage 2 DeepSpeed checkpoint")

    if verbose:
        print(f"  Checkpoint root: {checkpoint_path}")

    try:
        latest_step_dir = _select_stage2_step_dir(checkpoint_path)
        state_dict, state_source = _load_stage2_state_dict(
            checkpoint_path=checkpoint_path,
            step_dir=latest_step_dir,
            device=device,
            verbose=verbose,
        )

        if verbose:
            print(f"  Directory: {latest_step_dir}")
            print(f"  State source: {state_source}")
            print(f"  Total parameters in checkpoint: {len(state_dict)}")

        # Select a loading strategy for the training mode.
        if not (hasattr(model, 'vision_encoder') and hasattr(model.vision_encoder, 'mllm_model')):
            raise ValueError("Expected model.vision_encoder.mllm_model to be available")
        
        mllm_model = model.vision_encoder.mllm_model
        
        # Clean checkpoint key prefixes.
        clean_state: Dict[str, torch.Tensor] = {}
        
        for key, value in state_dict.items():
            clean_key = key
            
            # Remove training prefixes introduced by DeepSpeed or DDP wrappers.
            for prefix in ["module.", "model.", "vision_encoder.mllm_model."]:
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix):]
                    break
            
            # Skip components that do not belong to mllm_model.
            if any(component in key for component in [
                "text_renderer",      # Text renderer; not needed here.
                "vision_encoder.ocr", # OCR model; loaded during initialization.
                "projection_head",    # Projection head; loaded in Step 1.
                "vision_encoder.clip",    # CLIP model; not needed here.
                "vision_encoder.sam",     # SAM model; not needed here.
                "vision_encoder.sam_model",
                "vision_encoder.clip_model",
            ]):
                continue
            
            clean_state[clean_key] = value
        
        if verbose:
            print(f"  Cleaned {len(clean_state)} parameters")
        
        # Normalize checkpoint key formats.
        # Historical training checkpoints use inconsistent key nesting.
        # Three formats occur:
        #   Format 1: base_model.model.model.xxx (expected format).
        #   Format 2: base_model.model.xxx (missing an intermediate model. prefix).
        #   Format 3: language_model.xxx or llm_lm_head.xxx (missing base_model.model.model.).
        # Normalize formats 2 and 3 to format 1.
        normalized_state: Dict[str, torch.Tensor] = {}
        keys_normalized = 0
        
        for key, value in clean_state.items():
            normalized_key = key
            
            # Case 1: the base_model.model. prefix is absent.
            if not key.startswith("base_model.model."):
                # Check whether the full prefix is required.
                needs_full_prefix = any(key.startswith(pattern) for pattern in [
                    "language_model.",
                    "visual.",
                    "llm_lm_head",
                ])
                
                if needs_full_prefix:
                    normalized_key = f"base_model.model.model.{key}"
                    keys_normalized += 1
            
            # Case 2: base_model.model. is present, but an intermediate model. prefix is missing.
            elif key.startswith("base_model.model.") and not key.startswith("base_model.model.model."):
                suffix = key[len("base_model.model."):]
                
                needs_model_layer = any(suffix.startswith(pattern) for pattern in [
                    "language_model.",
                    "visual.",
                    "llm_lm_head",
                ])
                
                if needs_model_layer:
                    normalized_key = f"base_model.model.model.{suffix}"
                    keys_normalized += 1
            
            normalized_state[normalized_key] = value
        
        clean_state = normalized_state
        
        if verbose and keys_normalized > 0:
            print(f"  🔧 Normalized {keys_normalized} keys (added 'base_model.model.model.' prefix)")
            print(f"  Total keys after normalization: {len(clean_state)}")
        
        # Strategy 1: load full-parameter fine-tuning weights directly into language_model.
        if full_finetuning:
            from peft import PeftModel
            
            if isinstance(mllm_model, PeftModel):
                raise ValueError(
                    "Model is initialized as PeftModel (LoRA enabled), but checkpoint was trained with full_finetuning.\n"
                    "Please set enable_lora=False and full_finetuning=True in config file."
                )
            
            if verbose:
                print(f"  Loading full fine-tuning weights")
                # Count parameters.
                param_count = len(clean_state)
                print(f"    - Total parameters: {param_count}")
            
            # Load directly into mllm_model.
            missing_keys, unexpected_keys = mllm_model.load_state_dict(clean_state, strict=False)
            
            if verbose:
                print(f"  ✓ Loaded checkpoint into language model")
                
                # Report relevant missing keys.
                if missing_keys:
                    important_missing = [k for k in missing_keys]
                    if important_missing:
                        print(f"    ⚠️  Missing keys: {len(important_missing)}")
                        for k in important_missing[:10]:
                            print(f"       - {k}")
                        if len(important_missing) > 10:
                            print(f"       ... and {len(important_missing) - 10} more")
                
                # Report unexpected keys.
                if unexpected_keys:
                    print(f"    ⚠️  Unexpected keys: {len(unexpected_keys)}")
                    for k in unexpected_keys[:10]:
                        print(f"       - {k}")
                    if len(unexpected_keys) > 10:
                        print(f"       ... and {len(unexpected_keys) - 10} more")
        
        # Strategy 2: load LoRA fine-tuning weights into PeftModel.
        elif enable_lora:
            from peft import PeftModel
            
            if not isinstance(mllm_model, PeftModel):
                raise ValueError(
                    "Model is not a PeftModel, but Stage 2 training uses LoRA.\n"
                    "Ensure stage2_mode=True and enable_lora=True are set during model initialization."
                )
            
            if verbose:
                print(f"  Model is PeftModel (LoRA enabled)")
                # Count base-model and LoRA parameters.
                base_params = sum(1 for k in clean_state.keys() if "lora" not in k.lower())
                lora_params = sum(1 for k in clean_state.keys() if "lora" in k.lower())
                print(f"    - Base model parameters: {base_params}")
                print(f"    - LoRA parameters: {lora_params}")
            
            # Load into PeftModel.
            # PeftModel structure: base_model.model.xxx (base weights) + base_model.model.xxx.lora_xxx (LoRA weights).
            missing_keys, unexpected_keys = mllm_model.load_state_dict(clean_state, strict=False)
            
            if verbose:
                print(f"  ✓ Loaded checkpoint into PeftModel")
                
                # Report relevant missing keys, excluding expected base_model prefixes.
                if missing_keys:
                    important_missing = [k for k in missing_keys if not k.startswith("base_model.model.")]
                    if important_missing:
                        print(f"    ⚠️  Missing keys: {len(important_missing)}")
                        for k in important_missing[:10]:
                            print(f"       - {k}")
                        if len(important_missing) > 10:
                            print(f"       ... and {len(important_missing) - 10} more")
                
                # Report unexpected keys.
                if unexpected_keys:
                    print(f"    ⚠️  Unexpected keys: {len(unexpected_keys)}")
                    for k in unexpected_keys[:10]:
                        print(f"       - {k}")
                    if len(unexpected_keys) > 10:
                        print(f"       ... and {len(unexpected_keys) - 10} more")
            
            # Verify that LoRA weights loaded successfully.
            lora_loaded = False
            for name, param in mllm_model.named_parameters():
                if "lora" in name.lower():
                    lora_loaded = True
                    break
            
            if not lora_loaded:
                raise ValueError(
                    "Failed to load LoRA weights from checkpoint!\n"
                    "No LoRA parameters found in the loaded model."
                )
            
            if verbose:
                print(f"  ✓ LoRA weights successfully loaded and verified")

        # Strategy 3: load legacy lm_head-only weights directly into the base model.
        elif train_lm_head_only:
            from peft import PeftModel

            if isinstance(mllm_model, PeftModel):
                raise ValueError(
                    "Model is initialized as PeftModel (LoRA enabled), but checkpoint was trained with lm_head-only.\n"
                    "Please set enable_lora=False and train_lm_head_only=True in config file."
                )

            if verbose:
                print(f"  Loading lm_head-only weights")

            missing_keys, unexpected_keys = mllm_model.load_state_dict(clean_state, strict=False)

            if verbose:
                print(f"  ✓ Loaded checkpoint into language model")
                if missing_keys:
                    print(f"    ⚠️  Missing keys: {len(missing_keys)}")
                    for k in missing_keys[:10]:
                        print(f"       - {k}")
                    if len(missing_keys) > 10:
                        print(f"       ... and {len(missing_keys) - 10} more")
                if unexpected_keys:
                    print(f"    ⚠️  Unexpected keys: {len(unexpected_keys)}")
                    for k in unexpected_keys[:10]:
                        print(f"       - {k}")
                    if len(unexpected_keys) > 10:
                        print(f"       ... and {len(unexpected_keys) - 10} more")
            
    except Exception as e:
        if verbose:
            print(f"\n❌ Error loading Stage 2 checkpoint: {e}")
            import traceback
            traceback.print_exc()
        raise

    # [Step 3.5/3] Restore the trained special-token parameters.
    # generate()/forward() use the three model.img_*_embed_param nn.Parameters,
    # rather than the embedding table. Step 2/3 updates only that table, which does not affect inference.
    # These parameters are top-level CoTCompressorV2 attributes, outside mllm_model.
    # The mllm_model.load_state_dict() call above therefore discards them as unexpected keys.
    # Leaving them randomly initialized would corrupt the latent bridge and answer-start control embeddings.
    # Copy their final trained values directly from the Stage-II checkpoint state_dict.
    if verbose:
        print(f"\n[Step 3.5/3] Restoring trained special-token parameters")
    _special_param_names = ["img_begin_embed_param", "img_token_embed_param", "img_end_embed_param"]
    restored = 0
    for attr in _special_param_names:
        if attr in state_dict and hasattr(model, attr):
            target = getattr(model, attr)
            with torch.no_grad():
                target.data.copy_(state_dict[attr].to(target.device, dtype=target.dtype))
            restored += 1
            if verbose:
                norm = target.data.float().norm().item()
                print(f"    ✓ Restored {attr} (norm={norm:.4f})")
        elif verbose:
            print(f"    ⚠️  {attr} not found in checkpoint or model")
    if restored != len(_special_param_names):
        print(f"    ⚠️  Only restored {restored}/{len(_special_param_names)} special-token params — "
              f"generation may be broken")

    if verbose:
        print("\n" + "=" * 80)
        print("Checkpoint Loading Complete")
        print("=" * 80)
        print("All model components loaded successfully:")
        print("  ✓ projection_head (from Stage 1)")
        print("  ✓ special_tokens (from Stage 1)")
        if full_finetuning:
            print("  ✓ mllm_model weights (from Stage 2, full fine-tuning)")
        else:
            print("  ✓ mllm_model weights (from Stage 2, including LoRA)")
        print("=" * 80)
    
    # Move the model to the target device and enable evaluation mode.
    model.to(device)
    model.eval()
    
    if verbose:
        print("\n✓ Model ready for evaluation")
    
    return model
