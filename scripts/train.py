#!/usr/bin/env python3
# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
"""
Training script.

Train the CoT compressor model.
"""

import os
import sys
import json
import yaml
import argparse
import ast
import re
import logging
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional
from tqdm import tqdm

# Hard-disable TorchDynamo/Inductor before importing torch.
# Conservative defaults inherited by distributed child processes.
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")

_TOPLEVEL_DEBUG = os.environ.get("ROT_DEBUG_IMPORTS", "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _import_debug(message: str) -> None:
    if _TOPLEVEL_DEBUG:
        print(f"[debug][import] {message}", flush=True)


_import_debug("before import torch")
import torch
_import_debug("after import torch")
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
_import_debug("before import transformers symbols")
from transformers import get_linear_schedule_with_warmup
from transformers import PreTrainedModel
_import_debug("after import transformers symbols")
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import shutil

# DeepSpeed support: defer this import because spawned DataLoader workers re-import
# this file. A top-level deepspeed import would also trigger operator compatibility
# checks and compilation probes in workers, causing long stalls or errors before the first batch.
deepspeed = None
DEEPSPEED_AVAILABLE: Optional[bool] = None
DEEPSPEED_IMPORT_ERROR: Optional[Exception] = None


def _configure_deepspeed_logging() -> None:
    deepspeed_logger = logging.getLogger("deepspeed")
    deepspeed_logger.setLevel(logging.WARNING)

    comm_logger = logging.getLogger("deepspeed.comm")
    comm_logger.setLevel(logging.ERROR)

    logging.getLogger("deepspeed.utils").setLevel(logging.WARNING)


def _ensure_deepspeed_loaded() -> Optional[Any]:
    global deepspeed, DEEPSPEED_AVAILABLE, DEEPSPEED_IMPORT_ERROR

    if deepspeed is not None:
        return deepspeed
    if DEEPSPEED_AVAILABLE is False:
        return None

    try:
        import deepspeed as deepspeed_module
    except Exception as exc:
        DEEPSPEED_AVAILABLE = False
        DEEPSPEED_IMPORT_ERROR = exc
        return None

    deepspeed = deepspeed_module
    DEEPSPEED_AVAILABLE = True
    DEEPSPEED_IMPORT_ERROR = None
    _configure_deepspeed_logging()
    return deepspeed

# Add the project directory to the import path.
sys.path.append(str(Path(__file__).parent.parent))

_import_debug("before import local model modules")
from models.cot_compressor import CoTCompressor
from models.cot_compressor_v2 import CoTCompressorV2
from scripts.runtime_paths import configure_run_output_dirs, normalize_config_paths
from scripts.ocr_grounded_kie import (
    build_grounded_prompt_text,
    build_layout_aware_evidence_text,
    get_grounded_prompt_options,
)
_import_debug("after import local model modules")


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _debug_log(message: str, *, enabled: bool, rank: Optional[int] = None) -> None:
    if not enabled:
        return
    prefix = "[debug]"
    if rank is not None:
        prefix = f"[debug][rank{rank}]"
    print(f"{prefix} {message}", flush=True)


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stage1_fingerprint(stage1_checkpoint: Optional[str]) -> Optional[Dict[str, Any]]:
    if not stage1_checkpoint:
        return None
    checkpoint = Path(stage1_checkpoint).expanduser().resolve()
    files = {}
    for name in ("projection_head.bin", "special_tokens.bin"):
        file_path = checkpoint / name
        files[name] = {
            "exists": file_path.is_file(),
            "sha256": _sha256_file(file_path),
            "size": file_path.stat().st_size if file_path.is_file() else None,
        }
    return {
        "path": str(checkpoint),
        "exists": checkpoint.exists(),
        "files": files,
    }


def _validate_checkpoint_archive(file_path: Path) -> None:
    reader = torch._C.PyTorchFileReader(str(file_path))
    records = reader.get_all_records()
    if "byteorder" not in records:
        raise RuntimeError(f"PyTorch archive has no byteorder record: {file_path}")
    reader.get_record("byteorder")


def _extract_message_text(content: Any) -> str:
    """Extract plain text from ms-swift multimodal message content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(text)
            elif item is not None:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


_INT_PATTERN = re.compile(r"^[+-]?\d+$")
_FLOAT_PATTERN = re.compile(
    r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$"
)


def _coerce_numeric_config_scalars(value: Any) -> Any:
    """Recursively coerce numeric-looking YAML strings into Python numbers.

    Some configs in this repo use scientific notation like `3e-4`. Depending on
    the YAML parser/version, these values may be loaded as plain strings and
    later passed directly into optimizers or DeepSpeed config fields, which then
    fail type checks at runtime. Normalize them once at config load time.
    """
    if isinstance(value, dict):
        return {key: _coerce_numeric_config_scalars(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_coerce_numeric_config_scalars(item) for item in value]
    if not isinstance(value, str):
        return value

    text = value.strip()
    if not text:
        return value
    if _INT_PATTERN.fullmatch(text):
        try:
            return int(text)
        except Exception:
            return value
    if _FLOAT_PATTERN.fullmatch(text):
        try:
            return float(text)
        except Exception:
            return value
    return value


def _normalize_kie_record(item: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Normalize RoT processed records and raw ms-swift KIE JSONL records."""
    if {"image", "question", "answer"}.issubset(item):
        return {
            "image": item["image"],
            "question": item["question"],
            "cot": item.get("cot", "") or "",
            "answer": item["answer"],
            "meta": item.get("meta", {}) or {},
        }

    images = item.get("images") or []
    messages = item.get("messages") or []
    if not images or not messages:
        return None

    user = next((m for m in messages if m.get("role") == "user"), None)
    assistant = next((m for m in messages if m.get("role") == "assistant"), None)
    if user is None or assistant is None:
        return None

    question = _extract_message_text(user.get("content", "")).replace("<image>", "").strip()
    answer = _extract_message_text(assistant.get("content", "")).strip()
    cot = item.get("cot", "") or ""

    return {
        "image": images[0],
        "question": question,
        "cot": cot,
        "answer": answer,
        "meta": item.get("meta", {}) or {},
    }


def _safe_json_dict(value: Any) -> Optional[Dict[str, Any]]:
    """Parse KIE answers from JSON or occasional Python dictionary literals."""
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        obj = json.loads(text)
    except Exception:
        try:
            obj = ast.literal_eval(text)
        except Exception:
            return None
    return obj if isinstance(obj, dict) else None


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
        except Exception:
            pass
        return [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value]
    return [str(value)]


class KieKeySubsetAugmentor:
    """Swift KIE key-subset prompt augmentation for RoT records.

    RoT records store image separately, so the Swift prompt prefix may contain
    a literal "<image>" placeholder that must be removed before feeding text to
    the language model.
    """

    def __init__(
        self,
        *,
        min_keys: int = 3,
        max_keys: int = 8,
        prob: float = 1.0,
        exclude_keys: Optional[List[str]] = None,
        prompt_prefix: str = "<image>Extract structured information from the image.",
        missing_value: str = "",
    ):
        self.min_keys = max(int(min_keys), 1)
        self.max_keys = max(int(max_keys), self.min_keys)
        self.prob = float(prob)
        self.exclude_keys = set(exclude_keys or [])
        self.prompt_prefix = str(prompt_prefix or "").replace("<image>", "").strip()
        self.missing_value = missing_value

    def _looks_like_kie_sample(self, target: Dict[str, Any]) -> bool:
        keys = set(target.keys())
        if any("\u53d1\u7968" in k for k in keys):
            return True
        if any(k.startswith("\u8d2d\u4e70\u65b9") or k.startswith("\u9500\u552e\u65b9") for k in keys):
            return True
        return len(keys) >= 10

    def __call__(self, item: Dict[str, str], idx: int) -> Dict[str, str]:
        if self.prob <= 0:
            return item
        if self.prob < 1.0 and np.random.random() > self.prob:
            return item

        target = _safe_json_dict(item.get("answer", ""))
        if target is None or not self._looks_like_kie_sample(target):
            return item

        cand_keys = [k for k in target.keys() if k not in self.exclude_keys]
        if not cand_keys:
            return item

        n_keys = int(np.random.randint(self.min_keys, self.max_keys + 1))
        n_keys = min(n_keys, len(cand_keys))
        chosen = np.random.choice(cand_keys, size=n_keys, replace=False).tolist()

        new_target = {key: target.get(key, self.missing_value) for key in chosen}
        key_str = ", ".join(chosen)
        new_question = (
            f"{self.prompt_prefix}"
            f" Return only a JSON object with these fields (no extra fields or explanations): {key_str}."
            f" Use an empty string for missing fields."
        )

        new_item = dict(item)
        new_item["question"] = new_question
        new_item["answer"] = json.dumps(new_target, ensure_ascii=False)
        return new_item


def build_kie_key_subset_augmentor(config: Dict[str, Any]) -> Optional[KieKeySubsetAugmentor]:
    data_cfg = config.get("data", {})
    training_cfg = config.get("training", {})

    def get_value(name: str, default: Any) -> Any:
        if name in data_cfg:
            return data_cfg[name]
        if name in training_cfg:
            return training_cfg[name]
        return default

    if not _as_bool(get_value("kie_key_subset_aug", False)):
        return None

    return KieKeySubsetAugmentor(
        min_keys=get_value("kie_key_subset_aug_min_keys", 3),
        max_keys=get_value("kie_key_subset_aug_max_keys", 8),
        prob=get_value("kie_key_subset_aug_prob", 1.0),
        exclude_keys=_as_list(get_value("kie_key_subset_aug_exclude_keys", [])),
        prompt_prefix=get_value("kie_key_subset_aug_prompt_prefix", "<image>Extract structured information from the image."),
    )


class CoTDataset(Dataset):
    """CoT dataset."""

    def __init__(
        self,
        data_file: str,
        tokenizer=None,
        silent: bool = False,
        prompt_augmentor: Optional[KieKeySubsetAugmentor] = None,
        grounded_prompt_options: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            data_file: Path to the preprocessed data file.
            tokenizer: Tokenizer used to obtain eos_token_id and apply the chat template.
            silent: Suppress output to avoid duplicate logs during multi-GPU training.
        """
        self.data = []
        self.tokenizer = tokenizer
        self.skipped = 0
        self.prompt_augmentor = prompt_augmentor
        self.grounded_prompt_options = grounded_prompt_options or {}
        
        with open(data_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw_item = json.loads(line)
                normalized = _normalize_kie_record(raw_item)
                if normalized is None:
                    self.skipped += 1
                    continue
                self.data.append(normalized)

        if not silent:
            print(f"✓ Loaded {len(self.data)} samples from {data_file}")
            if self.skipped:
                print(f"  Skipped {self.skipped} malformed samples")
            if tokenizer is not None:
                eos_token = tokenizer.eos_token if hasattr(tokenizer, 'eos_token') else None
                print(f"  Using Qwen3-VL chat template with EOS token: {eos_token}")
            if self.prompt_augmentor is not None:
                print(
                    "  KIE key-subset prompt augmentation: "
                    f"enabled (prob={self.prompt_augmentor.prob}, "
                    f"min_keys={self.prompt_augmentor.min_keys}, "
                    f"max_keys={self.prompt_augmentor.max_keys})"
                )
            if self.grounded_prompt_options.get("enabled"):
                print(
                    "  OCR-grounded prompt enhancement: "
                    f"enabled (max_blocks={self.grounded_prompt_options.get('max_blocks')}, "
                    f"max_chars_per_block={self.grounded_prompt_options.get('max_chars_per_block')})"
                )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        if self.prompt_augmentor is not None:
            item = self.prompt_augmentor(item, idx)

        # KIE RoT data: {image, question, cot (full OCR text), answer (KV JSON)}
        image = item["image"]
        question = item["question"]
        cot = item["cot"]
        answer = item["answer"]  # KV JSON: keep the answer free of prefixes.
        meta = item.get("meta", {}) or {}

        grounded_cfg = meta.get("grounded_kie") or {}
        if meta.get("raw_ocr_text") and grounded_cfg and grounded_cfg.get("ocr_blocks"):
            use_layout_evidence = _as_bool(
                os.environ.get("ROT_USE_LAYOUT_EVIDENCE", "0")
            )
            if use_layout_evidence:
                cot = build_layout_aware_evidence_text(question, grounded_cfg, max_blocks=64)
        if self.grounded_prompt_options.get("enabled"):
            question = build_grounded_prompt_text(
                question,
                meta,
                max_blocks=self.grounded_prompt_options.get("max_blocks", 32),
                max_chars_per_block=self.grounded_prompt_options.get("max_chars_per_block", 48),
                max_raw_lines=self.grounded_prompt_options.get("max_raw_lines", 12),
                include_bbox=self.grounded_prompt_options.get("include_bbox", True),
            )

        return {
            "image": image,
            "question": question,
            "cot": cot,
            "answer": answer,
            "meta": meta,
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Return a list without padding because image and OCR lengths vary by sample."""
    return {
        "images": [item["image"] for item in batch],
        "questions": [item["question"] for item in batch],
        "cots": [item["cot"] for item in batch],
        "answers": [item["answer"] for item in batch],
        "metas": [item.get("meta", {}) for item in batch],
    }


def _build_dataloader_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """Build safer DataLoader kwargs for distributed multimodal training.

    This codebase initializes CUDA/DeepSpeed before constructing the final
    training DataLoader. Using fork workers after CUDA init can hang on some
    hosts at the first iteration, so default to spawn when workers are enabled.
    """
    training_cfg = config.get("training", {})
    misc_cfg = config.get("misc", {})

    num_workers = training_cfg.get("dataloader_num_workers", misc_cfg.get("num_workers", 0))
    if num_workers is None:
        num_workers = 0
    num_workers = max(int(num_workers), 0)

    kwargs: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": training_cfg.get("dataloader_pin_memory", True),
    }

    if num_workers > 0:
        kwargs["persistent_workers"] = bool(training_cfg.get("dataloader_persistent_workers", True))
        kwargs["prefetch_factor"] = int(training_cfg.get("dataloader_prefetch_factor", 2))
        kwargs["multiprocessing_context"] = training_cfg.get("dataloader_multiprocessing_context", "spawn")

    return kwargs


class Trainer:
    """Model trainer."""

    def __init__(self, config: Dict[str, Any], deepspeed_config_path: Optional[str] = None):
        self.config = config
        self.deepspeed_config_path = deepspeed_config_path
        self.debug_init = _env_flag("ROT_DEBUG_INIT")

        # Initialize distributed training.
        self.local_rank = int(os.environ.get("LOCAL_RANK", -1))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.deepspeed = None
        requested_deepspeed = (
            self.deepspeed_config_path is not None
            and os.path.exists(self.deepspeed_config_path)
            and self.local_rank >= 0
        )
        if requested_deepspeed:
            self.deepspeed = _ensure_deepspeed_loaded()
            if self.deepspeed is None:
                raise RuntimeError(
                    "DeepSpeed requested but unavailable: "
                    f"{DEEPSPEED_IMPORT_ERROR}"
                )
        self.use_deepspeed = self.deepspeed is not None and requested_deepspeed

        if self.use_deepspeed:
            # DeepSpeed initializes the distributed environment via deepspeed.initialize.
            # The DeepSpeed launcher normally sets MASTER_ADDR and MASTER_PORT.
            # Set defaults only when these variables are absent.
            if "MASTER_ADDR" not in os.environ:
                os.environ["MASTER_ADDR"] = "localhost"
            
            # Select an available port only when MASTER_PORT is unset.
            # The DeepSpeed launcher should normally set MASTER_PORT.
            # Otherwise, select a port based on the PID and time.
            if "MASTER_PORT" not in os.environ:
                import socket
                import os as os_module
                
                # All processes need the same port, so use a deterministic selection method.
                # Select a port using the process-group parent PID and a timestamp.
                base_port = 29500
                # Use the parent PID when available, or the current process PID.
                # DeepSpeed child processes share the same parent PID.
                try:
                    # Try to obtain the shared parent PID used by DeepSpeed processes.
                    parent_pid = os_module.getppid()
                    pid = parent_pid
                except:
                    pid = os_module.getpid()
                
                # Generate a unique starting port from the PID and timestamp.
                import time
                time_hash = int(time.time()) % 1000
                port_offset = (pid + time_hash) % 400  # Restrict the starting port to 29500-29899.
                start_port = base_port + port_offset
                
                # Search for an available port from the starting value, with at most 50 attempts.
                selected_port = None
                for i in range(50):
                    port = start_port + i
                    if port > 29999:  # Limit the maximum port number.
                        port = base_port + (port - 29999 - 1)
                    
                    try:
                        # Test availability by binding temporarily without reserving the port.
                        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                            s.bind(("localhost", port))
                            selected_port = port
                            if self.local_rank == 0:
                                print(f"✓ Auto-selected MASTER_PORT={port} (from PID {pid})")
                            break
                    except (OSError, socket.error):
                        # The port is occupied; try the next one.
                        continue
                
                # If no available port is found, use a deterministic PID-based port even if occupied.
                if selected_port is None:
                    selected_port = base_port + (pid % 400)
                    if self.local_rank == 0:
                        print(f"⚠️  Warning: Using deterministic port {selected_port} based on PID")
                
                # Set the environment variables required by all processes.
                os.environ["MASTER_PORT"] = str(selected_port)

            # Set flags indicating that the DeepSpeed launcher is in use.
            # DeepSpeed checks these environment variables to detect its launcher.
            os.environ["DEEPSPEED_LAUNCHER"] = "1"

            # Set a longer default NCCL timeout if none is configured.
            # Saving DeepSpeed ZeRO Stage 2 checkpoints requires a sufficiently long timeout.
            if "NCCL_TIMEOUT" not in os.environ:
                # Set the default timeout to 30 minutes (1800 seconds).
                os.environ["NCCL_TIMEOUT"] = "1800"
                if self.local_rank == 0:
                    print("  Note: NCCL_TIMEOUT not set, using default 1800 seconds")
            else:
                nccl_timeout = int(os.environ.get("NCCL_TIMEOUT", "1800"))
                if nccl_timeout < 1800 and self.local_rank == 0:
                    print(f"  Warning: NCCL_TIMEOUT={nccl_timeout} may be too short for DeepSpeed checkpoint saving")
                    print(f"  Recommended: export NCCL_TIMEOUT=1800 or higher")

            # Set the device before calling deepspeed.initialize.
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f"cuda:{self.local_rank}")
            self.is_main_process = self.local_rank == 0

            # Do not initialize the distributed environment manually in DeepSpeed mode.
            # DeepSpeed initializes it automatically in deepspeed.initialize().
        elif self.local_rank >= 0:
            # Use standard PyTorch DDP.
            torch.distributed.init_process_group(backend="nccl")
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f"cuda:{self.local_rank}")
            self.is_main_process = self.local_rank == 0
        else:
            # Single-GPU training.
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.is_main_process = True

        _debug_log(
            f"trainer init start: local_rank={self.local_rank}, world_size={self.world_size}, use_deepspeed={self.use_deepspeed}",
            enabled=self.debug_init,
            rank=self.local_rank if self.local_rank >= 0 else 0,
        )

        # Create the output directory.
        self.output_dir = Path(config["logging"]["checkpoint_dir"])
        if (
            self.is_main_process
            and
            self.output_dir.exists()
            and any(self.output_dir.iterdir())
            and not config.get("run", {}).get("resuming", False)
            and config.get("run", {}).get("run_subdir_enabled", False)
        ):
            raise FileExistsError(
                f"Run checkpoint directory already exists and is not empty: {self.output_dir}. "
                "Use a new ROT_RUN_ID/ROT_RUN_TIMESTAMP, or pass --resume_from_checkpoint "
                "to continue the existing run."
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.log_dir = Path(config["logging"]["log_dir"])
        if (
            self.is_main_process
            and
            self.log_dir.exists()
            and any(self.log_dir.iterdir())
            and not config.get("run", {}).get("resuming", False)
            and config.get("run", {}).get("run_subdir_enabled", False)
        ):
            raise FileExistsError(
                f"Run log directory already exists and is not empty: {self.log_dir}. "
                "Use a new ROT_RUN_ID/ROT_RUN_TIMESTAMP, or pass --resume_from_checkpoint."
            )
        self.log_dir.mkdir(parents=True, exist_ok=True)

        if self.is_main_process:
            manifest = {
                **config.get("run", {}),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "config_checkpoint_dir": str(self.output_dir),
                "config_log_dir": str(self.log_dir),
            }
            with (self.output_dir / "run_manifest.json").open("w", encoding="utf-8") as file_obj:
                json.dump(manifest, file_obj, ensure_ascii=False, indent=2)
            with (self.log_dir / "run_manifest.json").open("w", encoding="utf-8") as file_obj:
                json.dump(manifest, file_obj, ensure_ascii=False, indent=2)

        # Initialize TensorBoard on the main process only.
        if self.is_main_process:
            try:
                self.tensorboard_dir = self.log_dir / "tensorboard"
                self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
                self.writer = SummaryWriter(log_dir=str(self.tensorboard_dir))
                print(f"✓ TensorBoard logging to: {self.tensorboard_dir}", flush=True)
                print(f"  Log directory: {self.log_dir.absolute()}", flush=True)
            except Exception as e:
                print(f"⚠️  Warning: Failed to initialize TensorBoard: {e}", flush=True)
                print(f"  Continuing without TensorBoard logging...", flush=True)
                self.writer = None
        else:
            self.writer = None

        # Initialize the model.
        if self.is_main_process:
            print("\n" + "=" * 80)
            print("Initializing Model")
            print("=" * 80)

        # With DeepSpeed, initialize the model on CPU and let DeepSpeed assign its GPU.
        # Otherwise, place the model directly on the specified device.
        model_device = "cpu" if self.use_deepspeed else self.device
        _debug_log(
            f"about to construct CoTCompressorV2 on device={model_device}",
            enabled=self.debug_init,
            rank=self.local_rank if self.local_rank >= 0 else 0,
        )

        self.model = CoTCompressorV2(
            ocr_model_path=config["ocr_model"]["model_path"],
            llm_model_path=config["llm_model"]["model_path"],
            image_size=config["rendering"]["image_size"],
            max_pixels=config["rendering"].get("max_pixels", None),
            font_size=config["rendering"]["font_size"],
            device=model_device,  # Start on CPU in DeepSpeed mode; DeepSpeed assigns the GPU.
            freeze_vision=config["training"].get("freeze_vision", True),
            use_projection_head=config["training"].get("use_projection_head", True),
            projection_hidden_dim=config["training"].get("projection_hidden_dim", 2048),
            enable_lora=config["training"].get("enable_lora", True),
            lora_r=config["training"].get("lora_r", 16),
            lora_alpha=config["training"].get("lora_alpha", 32),
            lora_dropout=config["training"].get("lora_dropout", 0.05),
            lora_target_modules=config["training"].get("lora_target_modules", None),
            # Loss weights.
            use_uncertainty_weighting=config["training"].get("use_uncertainty_weighting", True),
            vision_loss_weight=config["training"].get("loss_weights", {}).get("vision_loss_weight", 1.0),
            lm_loss_weight=config["training"].get("loss_weights", {}).get("lm_loss_weight", 1.0),
            use_custom_llm=config["llm_model"].get("use_custom_llm", False),
            loss_type=config["training"].get("loss_type", "stable_similarity"),  # Pass the loss type.
            # Stage 2 training parameters.
            stage2_mode=config["training"].get("stage2_mode", False),
            train_lm_head_only=config["training"].get("train_lm_head_only", False),
            freeze_projection_head=config["training"].get("freeze_projection_head", False),
            include_img_end_loss=config["training"].get("include_img_end_loss", False),
            include_vision_loss=config["training"].get("include_vision_loss", True),
            latent_only_lm_loss_prob=config["training"].get("latent_only_lm_loss_prob", 0.0),
            max_vision_tokens=config["training"].get("max_vision_tokens", 256),
            max_answer_tokens=config["training"].get("max_answer_tokens", 512),
            full_finetuning=config["training"].get("full_finetuning", False),  # Enable full-parameter fine-tuning when requested.
            use_faithfulness_loss=config["training"].get("use_faithfulness_loss", False),
            faithfulness_loss_weight=config["training"].get("faithfulness_loss_weight", 0.0),
            faithfulness_token_boost=config["training"].get("faithfulness_token_boost", 1.0),
            faithfulness_min_match_score=config["training"].get("faithfulness_min_match_score", 0.0),
            faithfulness_min_ocr_confidence=config["training"].get("faithfulness_min_ocr_confidence", 0.0),
            faithfulness_unique_match_only=config["training"].get("faithfulness_unique_match_only", False),
            faithfulness_max_token_weight=config["training"].get("faithfulness_max_token_weight", 2.5),
            use_adaptive_routing=config["training"].get("use_adaptive_routing", False),
            adaptive_fast_tokens=config["training"].get("adaptive_fast_tokens", 32),
            adaptive_short_tokens=config["training"].get("adaptive_short_tokens", 96),
            adaptive_full_tokens=config["training"].get("adaptive_full_tokens", config["training"].get("max_vision_tokens", 256)),
            adaptive_fast_threshold=config["training"].get("adaptive_fast_threshold", 0.75),
            adaptive_short_threshold=config["training"].get("adaptive_short_threshold", 1.55),
            adaptive_force_full_prob=config["training"].get("adaptive_force_full_prob", 0.0),
            adaptive_disable_fast_route=config["training"].get("adaptive_disable_fast_route", False),
            use_field_block_alignment=config["training"].get("use_field_block_alignment", False),
            alignment_loss_weight=config["training"].get("alignment_loss_weight", 0.0),
            alignment_min_match_score=config["training"].get("alignment_min_match_score", 0.9),
            alignment_min_ocr_confidence=config["training"].get("alignment_min_ocr_confidence", 0.9),
            alignment_unique_match_only=config["training"].get("alignment_unique_match_only", True),
            alignment_skip_ambiguous_spans=config["training"].get("alignment_skip_ambiguous_spans", True),
            alignment_max_examples_per_sample=config["training"].get("alignment_max_examples_per_sample", 8),
            alignment_temperature=config["training"].get("alignment_temperature", 0.07),
            use_copy_aux_loss=config["training"].get("use_copy_aux_loss", False),
            copy_aux_loss_weight=config["training"].get("copy_aux_loss_weight", 0.0),
            copy_aux_min_match_score=config["training"].get("copy_aux_min_match_score", 0.9),
            copy_aux_min_ocr_confidence=config["training"].get("copy_aux_min_ocr_confidence", 0.9),
            copy_aux_unique_match_only=config["training"].get("copy_aux_unique_match_only", True),
            copy_aux_skip_ambiguous_spans=config["training"].get("copy_aux_skip_ambiguous_spans", True),
            copy_aux_max_examples_per_sample=config["training"].get("copy_aux_max_examples_per_sample", 8),
            copy_aux_temperature=config["training"].get("copy_aux_temperature", 0.07),
            use_visual_layout_teacher=config["training"].get("use_visual_layout_teacher", False),
            visual_layout_teacher_max_blocks=config["training"].get("visual_layout_teacher_max_blocks", 128),
            visual_layout_teacher_show_block_index=config["training"].get("visual_layout_teacher_show_block_index", False),
            visual_layout_teacher_render_mode=config["training"].get("visual_layout_teacher_render_mode", "square"),
        )
        _debug_log(
            "CoTCompressorV2 constructed",
            enabled=self.debug_init,
            rank=self.local_rank if self.local_rank >= 0 else 0,
        )

        # Move the model manually only outside DeepSpeed mode.
        if not self.use_deepspeed:
            self.model = self.model.to(self.device)

        # Loss weights.
        self.vision_loss_weight = config["training"]["loss_weights"].get("vision_loss_weight", 1.0)
        self.lm_loss_weight = config["training"]["loss_weights"].get("lm_loss_weight", 1.0)

        if self.is_main_process:
            print(f"  Model config:")
            print(f"    - Use projection head: {config['training'].get('use_projection_head', True)}")
            print(f"    - Projection hidden dim: {config['training'].get('projection_hidden_dim', 2048)}")
            print(f"    - Freeze vision: {config['training'].get('freeze_vision', True)}")
            print(f"    - Enable LoRA: {config['training'].get('enable_lora', True)}")
            print(f"    - Python executable: {sys.executable}")
            print(f"    - Forward impl: {getattr(self.model, 'forward_impl', 'unknown')}")
            print(f"    - Forward impl file: {getattr(self.model, 'forward_impl_file', 'unknown')}")
            print(f"    - Max vision tokens: {getattr(self.model, 'max_vision_tokens', 'unknown')}")
            print(f"    - Max answer tokens: {getattr(self.model, 'max_answer_tokens', 'unknown')}")
            print(f"    - Latent-only LM loss prob: {getattr(self.model, 'latent_only_lm_loss_prob', 'unknown')}")
            print(f"    - Visual layout teacher: {getattr(self.model, 'use_visual_layout_teacher', False)}")
            print(f"    - Visual layout teacher render mode: {getattr(self.model, 'visual_layout_teacher_render_mode', 'square')}")
            print(f"    - Loss type: {getattr(self.model, 'loss_type', 'unknown')}")
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"    - Trainable params: {trainable_params:,}")
            if config["training"].get("enable_lora", True):
                print(f"    - LoRA r: {config['training'].get('lora_r', 16)}")
                print(f"    - LoRA alpha: {config['training'].get('lora_alpha', 32)}")
                print(f"    - LoRA dropout: {config['training'].get('lora_dropout', 0.05)}")
            print(f"    - Vision loss weight: {self.vision_loss_weight}")
            print(f"    - LM loss weight: {self.lm_loss_weight}")

        # Obtain the tokenizer before loading the data.
        self.tokenizer = self.model.tokenizer
        
        # Load the data.
        if self.is_main_process:
            print("\n" + "=" * 80, flush=True)
            print("Loading Data", flush=True)
            print("=" * 80, flush=True)
        train_file = config["data"].get("train_file", None)
        if train_file:
            train_file = Path(train_file)
        else:
            train_file = Path(config["data"]["processed_dir"]) / f"{config['data']['dataset_name']}_train_processed.jsonl"
        if self.is_main_process:
            print(f"  Train file: {train_file}", flush=True)
        # Silence non-main processes and pass the tokenizer to apply the chat template.
        self.kie_prompt_augmentor = build_kie_key_subset_augmentor(config)
        self.grounded_prompt_options = get_grounded_prompt_options(config)
        self.train_dataset = CoTDataset(
            train_file,
            tokenizer=self.tokenizer,
            silent=not self.is_main_process,
            prompt_augmentor=self.kie_prompt_augmentor,
            grounded_prompt_options=self.grounded_prompt_options,
        )
        self.dataloader_kwargs = _build_dataloader_kwargs(config)

        if self.is_main_process:
            print(
                "  DataLoader settings: "
                f"workers={self.dataloader_kwargs['num_workers']}, "
                f"pin_memory={self.dataloader_kwargs['pin_memory']}, "
                f"multiprocessing_context={self.dataloader_kwargs.get('multiprocessing_context', 'n/a')}"
            )

        # Compute the number of training steps using a temporary DataLoader or dataset length.
        # For DeepSpeed, create a temporary DataLoader to compute the step count.
        if self.use_deepspeed:
            # Create the actual DeepSpeed DataLoader later with a DistributedSampler.
            # Create a temporary DataLoader to compute the number of training steps.
            temp_loader = DataLoader(
                self.train_dataset,
                batch_size=config["training"]["batch_size"],
                shuffle=False,  # Temporary loader; no shuffling is needed.
                collate_fn=collate_fn,
                num_workers=0,  # Temporary loader; no multiprocessing is needed.
            )
            num_training_steps = len(temp_loader) * config["training"]["num_epochs"]
            self.train_loader = None  # Create this after DeepSpeed initialization.
        else:
            # Standard training mode.
            if self.local_rank >= 0:
                # Use a DistributedSampler for multi-GPU DDP.
                from torch.utils.data.distributed import DistributedSampler

                train_sampler = DistributedSampler(
                    self.train_dataset,
                    num_replicas=self.world_size,
                    rank=self.local_rank,
                    shuffle=True,
                )
                self.train_sampler = train_sampler  # Keep the sampler so set_epoch can be called each epoch.
                self.train_loader = DataLoader(
                    self.train_dataset,
                    batch_size=config["training"]["batch_size"],
                    sampler=train_sampler,
                    collate_fn=collate_fn,
                    **self.dataloader_kwargs,
                )
            else:
                # Single-GPU mode.
                self.train_loader = DataLoader(
                    self.train_dataset,
                    batch_size=config["training"]["batch_size"],
                    shuffle=True,
                    collate_fn=collate_fn,
                    **self.dataloader_kwargs,
                )
            num_training_steps = len(self.train_loader) * config["training"]["num_epochs"]

        # Initialize the optimizer and learning-rate scheduler, or let DeepSpeed manage them.
        if self.use_deepspeed:
            # Initialize the DeepSpeed engine.
            if self.is_main_process:
                print(f"\n" + "=" * 80)
                print("Initializing DeepSpeed")
                print("=" * 80)
                print(f"  DeepSpeed config: {self.deepspeed_config_path}")
                print(f"  Local rank: {self.local_rank}")
                print(f"  World size: {self.world_size}")

            # Read and update the DeepSpeed configuration with the actual training parameters.
            with open(self.deepspeed_config_path, "r") as f:
                ds_config = json.load(f)
            
            # Check whether ZeRO Stage 3 with CPU offload is enabled.
            zero_config = ds_config.get("zero_optimization", {})
            zero_stage = zero_config.get("stage", 0)
            use_cpu_offload = (
                zero_config.get("offload_optimizer", {}).get("device", None) == "cpu"
                or zero_config.get("offload_param", {}).get("device", None) == "cpu"
            )
            
            # Do not pass a custom optimizer when using ZeRO Stage 3 with CPU offload.
            # Let DeepSpeed use the optimizer defined in its configuration.
            use_custom_optimizer = not (zero_stage == 3 and use_cpu_offload)
            
            if self.is_main_process:
                print(f"  ZeRO Stage: {zero_stage}")
                print(f"  CPU Offload: {use_cpu_offload}")
                print(f"  Use custom optimizer: {use_custom_optimizer}")
            
            # Create a custom optimizer only when ZeRO Stage 3 with CPU offload is disabled.
            optimizer = None
            lr_scheduler = None
            
            if use_custom_optimizer:
                # Optimize only trainable parameters, which matters for LoRA and Stage 2 training.
                model_parameters = [p for p in self.model.parameters() if p.requires_grad]
                if len(model_parameters) == 0:
                    raise ValueError(
                        "No trainable parameters found! Check your training configuration. "
                        "For stage2 training, ensure enable_lora=True or train_lm_head_only=True."
                    )
                optimizer = AdamW(
                    model_parameters,
                    lr=config["training"]["learning_rate"],
                    betas=(0.9, 0.999),
                    eps=1e-8,
                    weight_decay=0.01,
                )
                lr_scheduler = get_linear_schedule_with_warmup(
                    optimizer,
                    num_warmup_steps=config["training"]["warmup_steps"],
                    num_training_steps=num_training_steps,
                )
                if self.is_main_process:
                    print(f"  Created custom AdamW optimizer")
            else:
                # Verify that trainable parameters exist, even without a custom optimizer.
                model_parameters = [p for p in self.model.parameters() if p.requires_grad]
                if len(model_parameters) == 0:
                    raise ValueError(
                        "No trainable parameters found! Check your training configuration. "
                        "For stage2 training, ensure enable_lora=True, full_finetuning=True, or train_lm_head_only=True."
                    )
                if self.is_main_process:
                    print(f"  Will use DeepSpeed optimizer from config (required for ZeRO Stage 3 + CPU Offload)")
                    print(f"  Trainable parameters: {len(model_parameters)}")

            # Set concrete training parameters instead of "auto" values.
            batch_size = config["training"]["batch_size"]
            gradient_accumulation_steps = config["training"].get("gradient_accumulation_steps", 1)
            learning_rate = config["training"]["learning_rate"]
            warmup_steps = config["training"].get("warmup_steps", 100)
            max_grad_norm = config["training"].get("max_grad_norm", 1.0)

            # Compute global batch size: per_gpu_batch_size * num_gpus * gradient_accumulation_steps.
            train_batch_size = batch_size * self.world_size * gradient_accumulation_steps

            ds_config["train_batch_size"] = train_batch_size
            ds_config["train_micro_batch_size_per_gpu"] = batch_size
            ds_config["gradient_accumulation_steps"] = gradient_accumulation_steps
            ds_config["gradient_clipping"] = max_grad_norm

            # Set the optimizer learning rate.
            if "optimizer" in ds_config and "params" in ds_config["optimizer"]:
                ds_config["optimizer"]["params"]["lr"] = learning_rate

            # Set the learning-rate scheduler warmup steps.
            if "scheduler" in ds_config and "params" in ds_config["scheduler"]:
                ds_config["scheduler"]["params"]["warmup_num_steps"] = warmup_steps
                ds_config["scheduler"]["params"]["warmup_min_lr"] = 0 if warmup_steps > 0 else learning_rate
                ds_config["scheduler"]["params"]["warmup_max_lr"] = learning_rate

            if self.is_main_process:
                print(f"  Train batch size: {train_batch_size}")
                print(f"  Micro batch size per GPU: {batch_size}")
                print(f"  Gradient accumulation steps: {gradient_accumulation_steps}")
                print(f"  Learning rate: {learning_rate}")
                print(f"  Warmup steps: {warmup_steps}")

            # Initialize DeepSpeed with the updated configuration.
            # DeepSpeed assigns the model to the correct GPU automatically.
            # Temporarily suppress INFO logs, including MPI detection messages.
            import logging

            old_levels = {}
            for logger_name in ["deepspeed", "deepspeed.comm", "deepspeed.utils"]:
                logger = logging.getLogger(logger_name)
                old_levels[logger_name] = logger.level
                logger.setLevel(logging.ERROR)  # Temporarily use ERROR to suppress INFO messages completely.

            try:
                # Choose arguments based on whether a custom optimizer is used.
                init_kwargs = {
                    "model": self.model,
                    "config": ds_config,  # Pass the configuration dictionary instead of a file path.
                }
                
                # Pass optimizer and lr_scheduler only when using a custom optimizer.
                if use_custom_optimizer:
                    init_kwargs["optimizer"] = optimizer
                    init_kwargs["lr_scheduler"] = lr_scheduler
                
                self.model_engine, self.optimizer, _, self.scheduler = self.deepspeed.initialize(**init_kwargs)
            finally:
                # Restore the logging level.
                for logger_name, old_level in old_levels.items():
                    logging.getLogger(logger_name).setLevel(old_level)

            # Recreate the DataLoader with distributed sampling for DeepSpeed.
            from torch.utils.data.distributed import DistributedSampler

            train_sampler = DistributedSampler(
                self.train_dataset,
                num_replicas=self.world_size,
                rank=self.local_rank,
                shuffle=True,
            )
            self.train_sampler = train_sampler  # Keep the sampler so set_epoch can be called each epoch.

            # Prewarm processor/model-side lazy initialization before worker startup.
            # This keeps heavy shared-disk loads away from the first training step.
            if hasattr(self.model, "vision_encoder") and hasattr(self.model.vision_encoder, "_ensure_processor"):
                self.model.vision_encoder._ensure_processor()

            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=config["training"]["batch_size"],
                sampler=train_sampler,
                collate_fn=collate_fn,
                **self.dataloader_kwargs,
            )

            # DeepSpeed places the model on the correct device automatically.
            # Retrieve the underlying model from the DeepSpeed wrapper.
            self.model = self.model_engine.module  # Retrieve the underlying model.

            # Ensure that the model's device attribute is updated correctly.
            if hasattr(self.model, "device"):
                # Determine the actual device from the model parameters.
                model_device = next(self.model.parameters()).device
                self.model.device = str(model_device)

            # Ensure that all submodules, parameters, and buffers are on the correct device.
            # DeepSpeed may move only some modules, so recursively check every submodule.
            model_device = next(self.model.parameters()).device

            def move_module_to_device(module, device):
                """Recursively move a module and all its submodules to the specified device."""
                try:
                    module.to(device)
                except Exception as e:
                    if self.is_main_process:
                        print(f"Warning: Could not move module {type(module).__name__} to {device}: {e}")

                # Ensure that all parameters are on the correct device.
                for name, param in module.named_parameters(recurse=False):
                    if param.device != device:
                        try:
                            param.data = param.data.to(device)
                        except Exception as e:
                            if self.is_main_process:
                                print(f"Warning: Could not move parameter {name} to {device}: {e}")

                # Ensure that all registered buffers are on the correct device, including rotary_emb buffers.
                for name, buffer in module.named_buffers(recurse=False):
                    if buffer.device != device:
                        try:
                            buffer.data = buffer.data.to(device)
                        except Exception as e:
                            if self.is_main_process:
                                print(f"Warning: Could not move buffer {name} to {device}: {e}")

                # Process every child module recursively.
                for child_name, child_module in module.named_children():
                    move_module_to_device(child_module, device)

            # Move vision_encoder and all its submodules.
            if hasattr(self.model, "vision_encoder"):
                move_module_to_device(self.model.vision_encoder, model_device)
                # Handle vision_encoder submodules explicitly.
                if hasattr(self.model.vision_encoder, "mllm_model"):
                    move_module_to_device(self.model.vision_encoder.mllm_model, model_device)

            # Move language_model and all its submodules, including rotary_emb.
            # This is essential because rotary_emb buffers must be on the correct device.
            if hasattr(self.model, "language_model"):
                move_module_to_device(self.model.language_model, model_device)
                # Check rotary_emb modules explicitly; Qwen3-VL may contain several of them.
                try:
                    # Find all submodules whose names contain rotary or rope.
                    for name, child in self.model.language_model.named_modules():
                        if "rotary" in name.lower() or "rope" in name.lower():
                            move_module_to_device(child, model_device)
                            if self.is_main_process:
                                print(f"  Found and moved {name} to {model_device}")
                except Exception as e:
                    if self.is_main_process:
                        print(f"Warning: Could not find/move rotary_emb modules: {e}")

            # Move projection_head.
            if hasattr(self.model, "projection_head") and self.model.projection_head is not None:
                move_module_to_device(self.model.projection_head, model_device)

            if self.is_main_process:
                print("✓ DeepSpeed initialized successfully")
                print(f"  Model device: {next(self.model.parameters()).device}")
                if hasattr(self.model, "vision_encoder"):
                    try:
                        vision_device = next(self.model.vision_encoder.parameters()).device
                        print(f"  Vision encoder device: {vision_device}")
                    except:
                        pass
                if hasattr(self.model, "language_model"):
                    try:
                        lm_device = next(self.model.language_model.parameters()).device
                        print(f"  Language model device: {lm_device}")
                        # Check the rotary_emb device.
                        if hasattr(self.model.language_model, "model") and hasattr(
                            self.model.language_model.model, "embed_tokens"
                        ):
                            if hasattr(self.model.language_model.model.embed_tokens, "rotary_emb"):
                                try:
                                    rotary_device = next(
                                        self.model.language_model.model.embed_tokens.rotary_emb.parameters()
                                    ).device
                                    print(f"  Rotary embedding device: {rotary_device}")
                                except:
                                    pass
                    except:
                        pass
        else:
            # Standard PyTorch training.
            # Optimize only trainable parameters.
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            if len(trainable_params) == 0:
                raise ValueError(
                    "No trainable parameters found! Check your training configuration. "
                    "For stage2 training, ensure enable_lora=True or train_lm_head_only=True."
                )
            self.optimizer = AdamW(
                trainable_params,
                lr=config["training"]["learning_rate"],
            )

            num_training_steps = len(self.train_loader) * config["training"]["num_epochs"]
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=config["training"]["warmup_steps"],
                num_training_steps=num_training_steps,
            )

            # Enable multi-GPU DDP when DeepSpeed is disabled.
            if self.local_rank >= 0:
                self.model = torch.nn.parallel.DistributedDataParallel(
                    self.model,
                    device_ids=[self.local_rank],
                    output_device=self.local_rank,
                    find_unused_parameters=False,
                )

            self.model_engine = None

        # Training state.
        self.global_step = 0
        self.best_loss = float("inf")
        
        # Keep a sampler reference for calling set_epoch each epoch.
        self.train_sampler = None
        self.stage1_checkpoint_for_training = None
        self.stage1_fingerprint_for_training = None

        # Stage 2 training: load the Stage 1 checkpoint.
        if config["training"].get("stage2_mode", False):
            stage1_checkpoint = config["logging"].get("stage1_checkpoint", None)
            if stage1_checkpoint and os.path.exists(stage1_checkpoint):
                self.stage1_checkpoint_for_training = str(Path(stage1_checkpoint).expanduser().resolve())
                self.stage1_fingerprint_for_training = _stage1_fingerprint(stage1_checkpoint)
                _debug_log(
                    f"about to load stage1 checkpoint from {stage1_checkpoint}",
                    enabled=self.debug_init,
                    rank=self.local_rank if self.local_rank >= 0 else 0,
                )
                if self.is_main_process:
                    print(f"\n" + "="*80)
                    print("Loading Stage 1 Checkpoint")
                    print("="*80)
                    print(f"  Checkpoint path: {stage1_checkpoint}")
                
                # Load only the projection_head weights trained in Stage 1.
                self._load_stage1_checkpoint(stage1_checkpoint)
                _debug_log(
                    "stage1 checkpoint load finished",
                    enabled=self.debug_init,
                    rank=self.local_rank if self.local_rank >= 0 else 0,
                )
                
                if self.is_main_process:
                    print("✓ Stage 1 checkpoint loaded successfully")
                    print("="*80)

        if self.is_main_process:
            print(f"\n✓ Training setup complete", flush=True)
            print(f"  Device: {self.device}", flush=True)
            print(f"  Local rank: {self.local_rank}", flush=True)
            print(f"  World size: {self.world_size}", flush=True)
            print(f"  Use DeepSpeed: {self.use_deepspeed}", flush=True)
            print(
                "  Torch compile guards: "
                f"TORCH_COMPILE_DISABLE={os.environ.get('TORCH_COMPILE_DISABLE')}, "
                f"TORCHDYNAMO_DISABLE={os.environ.get('TORCHDYNAMO_DISABLE')}, "
                f"TORCHINDUCTOR_DISABLE={os.environ.get('TORCHINDUCTOR_DISABLE')}, "
                f"TORCHINDUCTOR_COMPILE_THREADS={os.environ.get('TORCHINDUCTOR_COMPILE_THREADS')}",
                flush=True,
            )
            print(f"  Training samples: {len(self.train_dataset)}", flush=True)
            print(f"  Batch size: {config['training']['batch_size']}", flush=True)
            print(f"  Total steps: {num_training_steps}", flush=True)
            
            # Verify the log directory and files.
            print(f"\n📁 Logging Configuration:", flush=True)
            print(f"  Log directory: {self.log_dir.absolute()}", flush=True)
            print(f"  TensorBoard dir: {self.tensorboard_dir.absolute() if hasattr(self, 'tensorboard_dir') and self.tensorboard_dir else 'Not initialized'}", flush=True)
            
            # Check the JSONL log file.
            jsonl_file = self.log_dir / "training_log.jsonl"
            if jsonl_file.exists():
                print(f"  JSONL log file: {jsonl_file.absolute()} (exists)", flush=True)
            else:
                print(f"  JSONL log file: {jsonl_file.absolute()} (will be created)", flush=True)
            
            # Check the TensorBoard files.
            if hasattr(self, 'tensorboard_dir') and self.tensorboard_dir.exists():
                tb_files = list(self.tensorboard_dir.glob("events.out.tfevents.*"))
                if tb_files:
                    print(f"  TensorBoard files: {len(tb_files)} file(s) found", flush=True)
                else:
                    print(f"  TensorBoard files: Will be created during training", flush=True)
            print("", flush=True)

    def train_epoch(self, epoch: int, skip_batches: int = 0) -> Dict[str, float]:
        """Train for one epoch.

        Args:
            epoch: Current epoch index.
            skip_batches: Number of batches to skip when resuming training.

        Returns:
            Dictionary of mean losses: {'total_loss', 'vision_loss', 'lm_loss'}.
        """
        if self.model_engine is not None:
            self.model_engine.train()
        else:
            self.model.train()
        epoch_losses = []
        epoch_vision_losses = []
        epoch_lm_losses = []
        epoch_faithfulness_losses = []
        epoch_copy_aux_losses = []

        # Display the progress bar on the main process only.
        if self.is_main_process:
            progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}")
        else:
            progress_bar = self.train_loader

        # Track skipped batches.
        skipped_count = 0
        debug_first_batch = _env_flag("ROT_DEBUG_FIRST_BATCH")

        for batch_idx, batch in enumerate(progress_bar):
            # Skip batches that have already been processed.
            if skipped_count < skip_batches:
                skipped_count += 1
                continue

            current_batch_debug = debug_first_batch and batch_idx == skip_batches
            if current_batch_debug:
                _debug_log(
                    f"entered first active batch of epoch={epoch+1}, batch_idx={batch_idx}",
                    enabled=True,
                    rank=self.local_rank if self.local_rank >= 0 else 0,
                )

            # Process the batch.
            questions = batch["questions"]
            cots = batch["cots"]
            answers = batch["answers"]
            images = batch["images"]
            metas = batch.get("metas")

            if current_batch_debug:
                _debug_log(
                    f"batch payload ready: batch_size={len(images)}, first_image={images[0] if images else 'n/a'}",
                    enabled=True,
                    rank=self.local_rank if self.local_rank >= 0 else 0,
                )

            # Batched forward pass.
            if self.model_engine is not None:
                # DeepSpeed mode.
                if current_batch_debug:
                    _debug_log("calling model_engine forward", enabled=True, rank=self.local_rank)
                outputs = self.model_engine(
                    question_texts=questions, cot_texts=cots, answer_texts=answers,
                    images=images, sample_metas=metas, return_loss=True
                )
            else:
                if current_batch_debug:
                    _debug_log("calling model forward", enabled=True, rank=self.local_rank if self.local_rank >= 0 else 0)
                outputs = self.model(question_texts=questions, cot_texts=cots, answer_texts=answers,
                                     images=images, sample_metas=metas, return_loss=True)

            if current_batch_debug:
                _debug_log("forward returned", enabled=True, rank=self.local_rank if self.local_rank >= 0 else 0)

            loss = outputs["loss"]
            vision_loss = outputs.get("vision_loss", None)
            lm_loss = outputs.get("lm_loss", None)
            faithfulness_loss = outputs.get("faithfulness_loss", None)
            copy_aux_loss = outputs.get("copy_aux_loss", None)

            if loss is not None:
                # DeepSpeed handles gradient accumulation and backpropagation automatically.
                if self.model_engine is not None:
                    if current_batch_debug:
                        _debug_log("calling model_engine.backward", enabled=True, rank=self.local_rank)
                    self.model_engine.backward(loss)
                    if current_batch_debug:
                        _debug_log("calling model_engine.step", enabled=True, rank=self.local_rank)
                    self.model_engine.step()
                    if current_batch_debug:
                        _debug_log("model_engine.step finished", enabled=True, rank=self.local_rank)
                else:
                    # Standard PyTorch training.
                    loss = loss / self.config["training"]["gradient_accumulation_steps"]
                    loss.backward()

                # Keep only scalar loss values, without retaining tensor references.
                loss_value = loss.item()
                if self.model_engine is None:
                    loss_value = loss_value * self.config["training"]["gradient_accumulation_steps"]
                epoch_losses.append(loss_value)

                # Record individual loss components.
                if vision_loss is not None:
                    epoch_vision_losses.append(vision_loss.item())
                if lm_loss is not None:
                    epoch_lm_losses.append(lm_loss.item())
                if faithfulness_loss is not None:
                    epoch_faithfulness_losses.append(faithfulness_loss.item())
                if copy_aux_loss is not None:
                    epoch_copy_aux_losses.append(copy_aux_loss.item())

            # Clear the outputs dictionary to release GPU memory.
            del outputs, loss, vision_loss, lm_loss, faithfulness_loss, copy_aux_loss
            # Trim the loss history periodically, keeping only the latest 100 entries.
            if len(epoch_losses) > 100:
                epoch_losses = epoch_losses[-100:]
                epoch_vision_losses = epoch_vision_losses[-100:]
                epoch_lm_losses = epoch_lm_losses[-100:]
                epoch_faithfulness_losses = epoch_faithfulness_losses[-100:]
                epoch_copy_aux_losses = epoch_copy_aux_losses[-100:]

            # Accumulate gradients outside DeepSpeed mode; DeepSpeed handles this automatically.
            if self.model_engine is None:
                if (batch_idx + 1) % self.config["training"]["gradient_accumulation_steps"] == 0:
                    # Check that gradients are valid.
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["training"]["max_grad_norm"])

                    # Update parameters.
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)  # Use set_to_none=True to clear gradients more thoroughly.

                    self.global_step += 1

                    # Compute current losses for logging.
                    current_loss = epoch_losses[-1] if epoch_losses else 0.0
                    current_vision_loss = epoch_vision_losses[-1] if epoch_vision_losses else 0.0
                    current_lm_loss = epoch_lm_losses[-1] if epoch_lm_losses else 0.0
                    current_faithfulness_loss = epoch_faithfulness_losses[-1] if epoch_faithfulness_losses else 0.0
                    current_copy_aux_loss = epoch_copy_aux_losses[-1] if epoch_copy_aux_losses else 0.0

                    # Log each step to TensorBoard on the main process only.
                    if self.is_main_process and self.writer is not None:
                        try:
                            self.writer.add_scalar("Step/total_loss", current_loss, self.global_step)
                            self.writer.add_scalar("Step/vision_loss", current_vision_loss, self.global_step)
                            self.writer.add_scalar("Step/lm_loss", current_lm_loss, self.global_step)
                            self.writer.add_scalar("Step/faithfulness_loss", current_faithfulness_loss, self.global_step)
                            self.writer.add_scalar("Step/copy_aux_loss", current_copy_aux_loss, self.global_step)
                            self.writer.add_scalar("Step/learning_rate", self.scheduler.get_last_lr()[0], self.global_step)
                            # Flush TensorBoard every 10 steps.
                            if self.global_step % 10 == 0:
                                self.writer.flush()
                        except Exception as e:
                            if self.global_step % 100 == 0:  # Print at most one warning every 100 steps to avoid flooding the log.
                                print(f"⚠️  Warning: Failed to write to TensorBoard: {e}", flush=True)
                    
                    # Periodically print and save logs on the main process in single-GPU mode.
                    if self.is_main_process and self.global_step % self.config["logging"]["log_interval"] == 0:
                        avg_loss = np.mean(epoch_losses[-10:]) if epoch_losses else 0.0
                        avg_vision_loss = np.mean(epoch_vision_losses[-10:]) if epoch_vision_losses else 0.0
                        avg_lm_loss = np.mean(epoch_lm_losses[-10:]) if epoch_lm_losses else 0.0
                        avg_faithfulness_loss = (
                            np.mean(epoch_faithfulness_losses[-10:]) if epoch_faithfulness_losses else 0.0
                        )
                        avg_copy_aux_loss = (
                            np.mean(epoch_copy_aux_losses[-10:]) if epoch_copy_aux_losses else 0.0
                        )

                        if isinstance(progress_bar, tqdm):
                            current_lr = self.scheduler.get_last_lr()[0]
                            progress_bar.set_postfix(
                                {
                                    "loss": f"{avg_loss:.4f}",
                                    "v_loss": f"{avg_vision_loss:.4f}",
                                    "lm_loss": f"{avg_lm_loss:.4f}",
                                    "f_loss": f"{avg_faithfulness_loss:.4f}",
                                    "copy_loss": f"{avg_copy_aux_loss:.4f}",
                                    "lr": f"{current_lr:.2e}",
                                }
                            )

                        # Write metrics to the JSONL file.
                        current_lr = self.scheduler.get_last_lr()[0]
                        self._log_metrics(
                            {
                                "loss": avg_loss,
                                "vision_loss": avg_vision_loss,
                                "lm_loss": avg_lm_loss,
                                "faithfulness_loss": avg_faithfulness_loss,
                                "copy_aux_loss": avg_copy_aux_loss,
                                "lr": current_lr,
                            }
                        )

                        # Also log average losses to TensorBoard for smoother curves.
                        if self.writer is not None:
                            try:
                                self.writer.add_scalar("Average/total_loss", avg_loss, self.global_step)
                                self.writer.add_scalar("Average/vision_loss", avg_vision_loss, self.global_step)
                                self.writer.add_scalar("Average/lm_loss", avg_lm_loss, self.global_step)
                                self.writer.add_scalar("Average/faithfulness_loss", avg_faithfulness_loss, self.global_step)
                                self.writer.add_scalar("Average/copy_aux_loss", avg_copy_aux_loss, self.global_step)
                                self.writer.flush()  # Flush immediately.
                            except Exception as e:
                                print(f"⚠️  Warning: Failed to write average metrics to TensorBoard: {e}", flush=True)
                    
                    # Periodically release cached GPU memory.
                    if self.global_step % 10 == 0:
                        torch.cuda.empty_cache()
                    
                    # Save checkpoints at the configured step interval in single-GPU mode.
                    should_save = self.global_step % self.config["logging"]["save_interval"] == 0
                    if should_save:
                        if self.is_main_process:
                            print(f"\n[Step {self.global_step}] Saving checkpoint...", flush=True)
                        self.save_checkpoint(f"checkpoint_step_{self.global_step}")
            else:
                # DeepSpeed mode: call backward and step each time; DeepSpeed handles accumulation.
                self.global_step += 1

                # Compute current losses for logging.
                current_loss = epoch_losses[-1] if epoch_losses else 0.0
                current_vision_loss = epoch_vision_losses[-1] if epoch_vision_losses else 0.0
                current_lm_loss = epoch_lm_losses[-1] if epoch_lm_losses else 0.0
                current_faithfulness_loss = epoch_faithfulness_losses[-1] if epoch_faithfulness_losses else 0.0
                current_copy_aux_loss = epoch_copy_aux_losses[-1] if epoch_copy_aux_losses else 0.0

                # Log each step to TensorBoard on the main process only.
                if self.is_main_process and self.writer is not None:
                    current_lr = (
                        self.scheduler.get_last_lr()[0]
                        if hasattr(self.scheduler, "get_last_lr")
                        else self.scheduler.get_lr()[0]
                    )
                    self.writer.add_scalar("Step/total_loss", current_loss, self.global_step)
                    self.writer.add_scalar("Step/vision_loss", current_vision_loss, self.global_step)
                    self.writer.add_scalar("Step/lm_loss", current_lm_loss, self.global_step)
                    self.writer.add_scalar("Step/faithfulness_loss", current_faithfulness_loss, self.global_step)
                    self.writer.add_scalar("Step/copy_aux_loss", current_copy_aux_loss, self.global_step)
                    self.writer.add_scalar("Step/learning_rate", current_lr, self.global_step)

                # Periodically release cached GPU memory.
                if self.global_step % 10 == 0:
                    torch.cuda.empty_cache()

                # Periodically print and save logs on the main process only.
                if self.is_main_process and self.global_step % self.config["logging"]["log_interval"] == 0:
                    avg_loss = np.mean(epoch_losses[-10:]) if epoch_losses else 0.0
                    avg_vision_loss = np.mean(epoch_vision_losses[-10:]) if epoch_vision_losses else 0.0
                    avg_lm_loss = np.mean(epoch_lm_losses[-10:]) if epoch_lm_losses else 0.0
                    avg_faithfulness_loss = (
                        np.mean(epoch_faithfulness_losses[-10:]) if epoch_faithfulness_losses else 0.0
                    )
                    avg_copy_aux_loss = (
                        np.mean(epoch_copy_aux_losses[-10:]) if epoch_copy_aux_losses else 0.0
                    )

                    if isinstance(progress_bar, tqdm):
                        current_lr = (
                            self.scheduler.get_last_lr()[0]
                            if hasattr(self.scheduler, "get_last_lr")
                            else self.scheduler.get_lr()[0]
                        )
                        progress_bar.set_postfix(
                            {
                                "loss": f"{avg_loss:.4f}",
                                "v_loss": f"{avg_vision_loss:.4f}",
                                "lm_loss": f"{avg_lm_loss:.4f}",
                                "f_loss": f"{avg_faithfulness_loss:.4f}",
                                "copy_loss": f"{avg_copy_aux_loss:.4f}",
                                "lr": f"{current_lr:.2e}",
                            }
                        )

                    # Write metrics to the log file.
                    current_lr = (
                        self.scheduler.get_last_lr()[0]
                        if hasattr(self.scheduler, "get_last_lr")
                        else self.scheduler.get_lr()[0]
                    )
                    self._log_metrics(
                        {
                            "loss": avg_loss,
                            "vision_loss": avg_vision_loss,
                            "lm_loss": avg_lm_loss,
                            "faithfulness_loss": avg_faithfulness_loss,
                            "copy_aux_loss": avg_copy_aux_loss,
                            "lr": current_lr,
                        }
                    )

                    # Also log average losses to TensorBoard for smoother curves.
                    if self.writer is not None:
                        self.writer.add_scalar("Average/total_loss", avg_loss, self.global_step)
                        self.writer.add_scalar("Average/vision_loss", avg_vision_loss, self.global_step)
                        self.writer.add_scalar("Average/lm_loss", avg_lm_loss, self.global_step)
                        self.writer.add_scalar("Average/faithfulness_loss", avg_faithfulness_loss, self.global_step)
                        self.writer.add_scalar("Average/copy_aux_loss", avg_copy_aux_loss, self.global_step)

                # Save checkpoints at the configured step interval.
                # All DeepSpeed processes must participate in saving at the specified intervals.
                should_save = self.global_step % self.config["logging"]["save_interval"] == 0
                if should_save:
                    if self.is_main_process:
                        print(f"\n[Step {self.global_step}] Saving checkpoint...")
                    self.save_checkpoint(f"checkpoint_step_{self.global_step}")

        # Compute the mean losses for the epoch.
        avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else float("inf")
        avg_epoch_vision_loss = np.mean(epoch_vision_losses) if epoch_vision_losses else 0.0
        avg_epoch_lm_loss = np.mean(epoch_lm_losses) if epoch_lm_losses else 0.0
        avg_epoch_faithfulness_loss = (
            np.mean(epoch_faithfulness_losses) if epoch_faithfulness_losses else 0.0
        )
        avg_epoch_copy_aux_loss = (
            np.mean(epoch_copy_aux_losses) if epoch_copy_aux_losses else 0.0
        )

        return {
            "total_loss": avg_epoch_loss,
            "vision_loss": avg_epoch_vision_loss,
            "lm_loss": avg_epoch_lm_loss,
            "faithfulness_loss": avg_epoch_faithfulness_loss,
            "copy_aux_loss": avg_epoch_copy_aux_loss,
        }

    def train(self):
        """Run the complete training loop."""
        if self.is_main_process:
            print("\n" + "=" * 80)
            print("Starting Training")
            print("=" * 80)

        # Compute the starting position when resuming training.
        start_epoch = 0
        skip_batches_first_epoch = 0
        
        if self.global_step > 0:
            # Compute the total number of micro-batches already processed.
            if self.use_deepspeed:
                # In this script, global_step counts micro-batches in DeepSpeed mode.
                batches_processed = self.global_step
            else:
                # Outside DeepSpeed mode, global_step counts optimizer steps.
                batches_processed = self.global_step * self.config["training"].get("gradient_accumulation_steps", 1)
            
            # Compute the number of batches per epoch.
            batches_per_epoch = len(self.train_loader)
            
            start_epoch = batches_processed // batches_per_epoch
            skip_batches_first_epoch = batches_processed % batches_per_epoch
            
            if self.is_main_process:
                print(f"\nResume training info:")
                print(f"  Global step: {self.global_step}")
                print(f"  Batches processed: {batches_processed}")
                print(f"  Start epoch: {start_epoch + 1}")
                print(f"  Skip batches in first epoch: {skip_batches_first_epoch}")

        for epoch in range(start_epoch, self.config["training"]["num_epochs"]):
            # Call set_epoch at the beginning of each epoch.
            # DistributedSampler requires this to shuffle the data differently each epoch.
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)
            
            if self.is_main_process:
                print(f"\n{'='*80}")
                print(f"Epoch {epoch+1}/{self.config['training']['num_epochs']}")
                print(f"{'='*80}")

            # Compute the number of batches to skip in the current epoch.
            current_skip = skip_batches_first_epoch if epoch == start_epoch else 0
            if current_skip > 0 and self.is_main_process:
                print(f"  Skipping first {current_skip} batches...")
                
            epoch_metrics = self.train_epoch(epoch, skip_batches=current_skip)

            epoch_total_loss = epoch_metrics["total_loss"]
            epoch_vision_loss = epoch_metrics["vision_loss"]
            epoch_lm_loss = epoch_metrics["lm_loss"]
            epoch_faithfulness_loss = epoch_metrics.get("faithfulness_loss", 0.0)
            epoch_copy_aux_loss = epoch_metrics.get("copy_aux_loss", 0.0)

            # In DeepSpeed mode, synchronize all processes after they finish the epoch.
            if self.use_deepspeed:
                torch.distributed.barrier()
                # Finish pending CUDA operations to avoid blocking subsequent NCCL communication.
                torch.cuda.synchronize()

            if self.is_main_process:
                print(f"\nEpoch {epoch+1} completed:")
                print(f"  Total Loss: {epoch_total_loss:.4f}")
                print(f"  Vision Loss: {epoch_vision_loss:.6f}")
                print(f"  LM Loss: {epoch_lm_loss:.4f}")
                print(f"  Faithfulness Loss: {epoch_faithfulness_loss:.4f}")
                print(f"  Copy Aux Loss: {epoch_copy_aux_loss:.4f}")

                # Log epoch-level losses to TensorBoard.
                if self.writer is not None:
                    self.writer.add_scalar("Epoch/total_loss", epoch_total_loss, epoch + 1)
                    self.writer.add_scalar("Epoch/vision_loss", epoch_vision_loss, epoch + 1)
                    self.writer.add_scalar("Epoch/lm_loss", epoch_lm_loss, epoch + 1)
                    self.writer.add_scalar("Epoch/faithfulness_loss", epoch_faithfulness_loss, epoch + 1)
                    self.writer.add_scalar("Epoch/copy_aux_loss", epoch_copy_aux_loss, epoch + 1)

            # In DeepSpeed mode, all processes must participate in checkpoint saving.
            # ZeRO Stage 2 must aggregate parameter shards distributed across processes.
            # Synchronize again before saving to ensure that all processes are ready.
            if self.use_deepspeed:
                torch.distributed.barrier()
            
            # All DeepSpeed processes save the epoch checkpoint; only the main process logs it.
            self.save_checkpoint(f"checkpoint_epoch_{epoch+1}")

            # Update the best loss and save the best model.
            if self.use_deepspeed:
                # Use the main process's loss in DeepSpeed mode, while all processes participate in saving.
                # Broadcast whether the best model needs to be saved.
                if self.is_main_process:
                    # The main process decides whether to update the best model.
                    should_save_best = epoch_total_loss < self.best_loss
                    save_flag = torch.tensor(1.0 if should_save_best else 0.0, device=self.device)
                else:
                    save_flag = torch.tensor(0.0, device=self.device)
                
                # Broadcast the save flag to all processes.
                torch.distributed.broadcast(save_flag, src=0)
                
                if save_flag.item() > 0.5:
                    # Update best_loss on all processes to keep them synchronized.
                    # Update it on the main process first, then broadcast it to all processes.
                    if self.is_main_process:
                        self.best_loss = epoch_total_loss
                        best_loss_tensor = torch.tensor(self.best_loss, device=self.device)
                    else:
                        best_loss_tensor = torch.tensor(0.0, device=self.device)
                    
                    # Broadcast best_loss to all processes.
                    torch.distributed.broadcast(best_loss_tensor, src=0)
                    
                    # Update best_loss on non-main processes as well.
                    if not self.is_main_process:
                        self.best_loss = best_loss_tensor.item()
                    
                    # All processes must participate in saving, as required by DeepSpeed ZeRO Stage 2.
                    torch.distributed.barrier()
                    self.save_checkpoint("best_model")
                    if self.is_main_process:
                        print(f"✓ Saved best model (loss: {epoch_total_loss:.4f})")
            else:
                # Outside DeepSpeed mode, save on the main process only.
                if epoch_total_loss < self.best_loss:
                    self.best_loss = epoch_total_loss
                    if self.is_main_process:
                        self.save_checkpoint("best_model")
                        print(f"✓ Saved best model (loss: {self.best_loss:.4f})")

            # Synchronize after saving so all processes finish before the next epoch.
            if self.use_deepspeed:
                torch.distributed.barrier()

        # Close the TensorBoard writer on the main process only.
        if self.is_main_process:
            if self.writer is not None:
                self.writer.close()
                print(f"\n✓ TensorBoard writer closed", flush=True)

            print("\n" + "=" * 80, flush=True)
            print("Training Completed!", flush=True)
            print("=" * 80, flush=True)
            print(f"Best loss: {self.best_loss:.4f}", flush=True)
            
            # Verify the log files.
            print(f"\n📊 Logging Summary:", flush=True)
            if hasattr(self, 'tensorboard_dir') and self.tensorboard_dir:
                print(f"  TensorBoard logs: {self.tensorboard_dir.absolute()}", flush=True)
                tb_files = list(self.tensorboard_dir.glob("events.out.tfevents.*"))
                print(f"  TensorBoard files: {len(tb_files)} file(s)", flush=True)
                if tb_files:
                    print(f"  To view: tensorboard --logdir={self.tensorboard_dir}", flush=True)
            
            jsonl_file = self.log_dir / "training_log.jsonl"
            if jsonl_file.exists():
                file_size = jsonl_file.stat().st_size
                try:
                    line_count = sum(1 for _ in open(jsonl_file, encoding='utf-8'))
                except:
                    line_count = 0
                print(f"  JSONL log file: {jsonl_file.absolute()}", flush=True)
                print(f"  JSONL size: {file_size:,} bytes, {line_count} lines", flush=True)
            else:
                print(f"  ⚠️  JSONL log file not found: {jsonl_file.absolute()}", flush=True)
            
            print("=" * 80 + "\n", flush=True)

        # DeepSpeed requires synchronization across all processes.
        if self.use_deepspeed:
            torch.distributed.barrier()

    def save_checkpoint(self, name: str):
        """Save a checkpoint in Hugging Face format."""
        # Check whether Stage 1 training is active.
        model_to_check = self.model.module if hasattr(self.model, "module") else self.model
        if self.model_engine is not None:
            model_to_check = self.model_engine.module
        is_stage1 = not getattr(model_to_check, 'stage2_mode', False)
        
        # Save the DeepSpeed checkpoint.
        if self.model_engine is not None:
            # All processes must participate in saving a distributed DeepSpeed checkpoint.
            # With ZeRO in particular, each process saves a different shard.
            # All processes must call model_engine.save_checkpoint().

            output_dir = self.output_dir / name

            # The main process creates the directory and prints logs.
            if self.is_main_process:
                output_dir.mkdir(parents=True, exist_ok=True)
                if is_stage1:
                    print(f"\nSaving Stage 1 checkpoint (projection_head only): {output_dir}")
                else:
                    in_progress_file = output_dir / ".checkpoint_in_progress"
                    in_progress_file.write_text(
                        json.dumps(
                            {
                                "global_step": self.global_step,
                                "status": "saving",
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    (output_dir / "checkpoint_ready.json").unlink(missing_ok=True)
                    print(f"\nSaving DeepSpeed checkpoint: {output_dir}")
                    print("  Note: DeepSpeed checkpoint saving may take a while...")
                    print("  All processes are participating in checkpoint saving...")
                import time

                start_time = time.time()
            else:
                # Non-main processes also ensure the directory exists to avoid race conditions.
                output_dir.mkdir(parents=True, exist_ok=True)
                import time

                start_time = time.time()

            # Ensure that all processes finish their current computations and synchronize before saving.
            # This avoids synchronization problems during parameter aggregation in save_checkpoint.
            if self.use_deepspeed:
                # Finish pending CUDA operations to avoid blocking subsequent NCCL communication.
                torch.cuda.synchronize()
                # Synchronize after directory creation and before saving, when all processes are ready.
                torch.distributed.barrier()

            # Stage 1: save projection_head, special_tokens, and optimizer/scheduler states for resuming.
            if is_stage1:
                try:
                    # Save projection_head on the main process only.
                    model_to_save = self.model_engine.module
                    if hasattr(model_to_save, 'projection_head') and model_to_save.projection_head is not None:
                        if self.is_main_process:
                            print("  Saving projection_head.bin (Stage 1 training)...")
                            step_start = time.time()
                        torch.save(model_to_save.projection_head.state_dict(), output_dir / "projection_head.bin")
                        if self.is_main_process:
                            elapsed = time.time() - step_start
                            size_mb = (output_dir / "projection_head.bin").stat().st_size / (1024**2)
                            print(f"  ✓ Saved projection_head.bin ({size_mb:.2f} MB, took {elapsed:.2f} seconds)")
                    
                    # Save special token embeddings in DeepSpeed mode.
                    # Save on the main process only to avoid concurrent writes.
                    if self.is_main_process:
                        try:
                            special_tokens_state = {}
                            
                            # Retrieve the embedding table.
                            embed_table = model_to_save.language_model.get_input_embeddings()
                            
                            # Extract and save the <img_begin> embedding from the embedding table.
                            if hasattr(model_to_save, 'img_begin_token_id'):
                                if hasattr(model_to_save, 'img_begin_embed_param'):
                                    img_begin_emb = model_to_save.img_begin_embed_param.detach().cpu()
                                else:
                                    img_begin_emb = embed_table.weight[model_to_save.img_begin_token_id].data.cpu()
                                special_tokens_state['img_begin_emb'] = img_begin_emb
                                norm = img_begin_emb.norm().item()
                                print(f"  ✓ Saved <img_begin> embedding (norm={norm:.4f})")

                            # Save the <img> query embedding.
                            if hasattr(model_to_save, 'img_token_id'):
                                if hasattr(model_to_save, 'img_token_embed_param'):
                                    img_token_emb = model_to_save.img_token_embed_param.detach().cpu()
                                else:
                                    img_token_emb = embed_table.weight[model_to_save.img_token_id].data.cpu()
                                special_tokens_state['img_token_emb'] = img_token_emb
                                special_tokens_state['img_token_id'] = model_to_save.img_token_id
                                norm = img_token_emb.norm().item()
                                print(f"  ✓ Saved <img> embedding (norm={norm:.4f})")
                            
                            # Extract and save the <img_end> embedding from the embedding table.
                            if hasattr(model_to_save, 'img_end_token_id'):
                                if hasattr(model_to_save, 'img_end_embed_param'):
                                    img_end_emb = model_to_save.img_end_embed_param.detach().cpu()
                                else:
                                    img_end_emb = embed_table.weight[model_to_save.img_end_token_id].data.cpu()
                                special_tokens_state['img_end_emb'] = img_end_emb
                                norm = img_end_emb.norm().item()
                                print(f"  ✓ Saved <img_end> embedding (norm={norm:.4f})")
                            
                            # Save token IDs for validation.
                            if hasattr(model_to_save, 'img_begin_token_id') and hasattr(model_to_save, 'img_end_token_id'):
                                special_tokens_state['img_begin_token_id'] = model_to_save.img_begin_token_id
                                special_tokens_state['img_end_token_id'] = model_to_save.img_end_token_id
                            
                            if special_tokens_state:
                                torch.save(special_tokens_state, output_dir / "special_tokens.bin")
                                size_mb = (output_dir / "special_tokens.bin").stat().st_size / (1024**2)
                                print(f"  ✓ Saved special token embeddings ({size_mb:.4f} MB)")
                        except Exception as e:
                            print(f"  ⚠️  Warning: Failed to save special token embeddings: {e}")
                            import traceback
                            traceback.print_exc()
                    
                    # Save optimizer and scheduler states for resuming training.
                    # In DeepSpeed mode, save a complete checkpoint including optimizer and scheduler states.
                    if self.is_main_process:
                        print("  Saving optimizer and scheduler state for resume training...")
                    
                    try:
                        # Store training state in client_state.
                        client_state = {
                            "global_step": self.global_step,
                            "best_loss": self.best_loss,
                        }
                        
                        # Call DeepSpeed save_checkpoint to save optimizer and scheduler states.
                        # This creates a global_step_XXX directory under output_dir.
                        self.model_engine.save_checkpoint(str(output_dir), tag=None, client_state=client_state)
                        
                        if self.is_main_process:
                            print(f"  ✓ Saved optimizer and scheduler state (DeepSpeed checkpoint)")
                    except Exception as e:
                        if self.is_main_process:
                            print(f"  ⚠️  Warning: Failed to save optimizer/scheduler state: {e}")
                            print(f"     Resume training will use fresh optimizer/scheduler")
                    
                    # Synchronize all processes.
                    if self.use_deepspeed:
                        torch.cuda.synchronize()
                        torch.distributed.barrier()
                    
                    if self.is_main_process:
                        elapsed = time.time() - start_time
                        print(f"✓ Saved Stage 1 checkpoint to {output_dir} (took {elapsed:.2f} seconds)")
                        print(f"  Components: projection_head + special tokens + optimizer/scheduler")
                except Exception as e:
                    if self.is_main_process:
                        print(f"❌ Failed to save Stage 1 checkpoint: {e}")
                        import traceback
                        traceback.print_exc()
                    raise
            else:
                # Stage 2: save the complete DeepSpeed checkpoint.
                # All processes call DeepSpeed checkpoint saving, which handles synchronization internally.
                try:
                    if self.is_main_process:
                        print(f"  Process {self.local_rank}: Calling model_engine.save_checkpoint()...")
                        print(f"  This may take a while due to parameter aggregation (ZeRO Stage 2)...")
                        print(f"  Note: If this times out, try increasing NCCL_TIMEOUT environment variable")

                    # With ZeRO, save_checkpoint triggers parameter aggregation (ALLREDUCE).
                    # All GPUs must synchronize; ensure that all processes are ready before calling it.
                    # Store training state in client_state for resuming training.
                    client_state = {
                        "global_step": self.global_step,
                        "best_loss": self.best_loss,
                    }
                    
                    # Save training_state.json in the checkpoint root for resuming training.
                    # Try to save this file even if DeepSpeed saving fails, so progress remains available.
                    if self.is_main_process:
                        try:
                            training_state = {
                                "global_step": self.global_step,
                                "best_loss": self.best_loss,
                                "stage": "stage2",
                                "use_lora": self.config["training"].get("enable_lora", True),
                                "full_finetuning": self.config["training"].get("full_finetuning", False),
                                "stage1_checkpoint": self.stage1_checkpoint_for_training,
                                "stage1_fingerprint": self.stage1_fingerprint_for_training,
                            }
                            # Save to the checkpoint root directory.
                            with open(output_dir / "training_state.json", "w") as f:
                                json.dump(training_state, f, indent=2)
                            print(f"  ✓ Saved training_state.json (step={self.global_step}, best_loss={self.best_loss:.4f})")
                        except Exception as e:
                            print(f"  ⚠️  Warning: Failed to save training_state.json: {e}")

                    # Call DeepSpeed save_checkpoint.
                    # With ZeRO Stage 2/3, this triggers parameter aggregation and may take some time.
                    # A slow network filesystem can increase the waiting time.
                    # If NCCL times out, consider the following:
                    #   1. Increase NCCL_TIMEOUT, for example: export NCCL_TIMEOUT=1800.
                    #   2. Check filesystem performance if the checkpoint is stored on a network filesystem.
                    self.model_engine.save_checkpoint(str(output_dir), tag=None, client_state=client_state)

                    # Synchronize again after saving, even if DeepSpeed has already synchronized internally.
                    if self.use_deepspeed:
                        # Synchronize CUDA before the barrier to ensure that all save operations have completed.
                        torch.cuda.synchronize()
                        torch.distributed.barrier()

                    if self.is_main_process:
                        print(f"  Process {self.local_rank}: save_checkpoint() completed successfully")

                    # Also save projection_head.bin after saving the DeepSpeed checkpoint.
                    # This keeps the format consistent with other checkpoints and simplifies later loading.
                    model_to_save = self.model.module if hasattr(self.model, "module") else self.model
                    if hasattr(model_to_save, 'projection_head') and model_to_save.projection_head is not None:
                        if self.is_main_process:
                            print("  Saving projection_head.bin for compatibility...")
                            step_start = time.time()
                        # ZeRO-3 shards projection_head parameters, so a direct state_dict() contains
                        # empty or partial tensors, which can produce a ~19 KB projection_head.bin with
                        # large Linear weights of shape (0,). Use GatheredParameters on all ranks to gather
                        # complete weights, then write only on rank 0 to obtain the full ~42 MB evaluation file.
                        proj_params = list(model_to_save.projection_head.parameters())
                        with self.deepspeed.zero.GatheredParameters(proj_params, modifier_rank=0):
                            if self.is_main_process:
                                torch.save(model_to_save.projection_head.state_dict(), output_dir / "projection_head.bin")
                        if self.is_main_process:
                            elapsed = time.time() - step_start
                            size_mb = (output_dir / "projection_head.bin").stat().st_size / (1024**2)
                            print(f"  ✓ Saved projection_head.bin ({size_mb:.2f} MB, took {elapsed:.2f} seconds)")

                    # Save training_state.json in the checkpoint root for resuming training.
                    # Although client_state is passed to DeepSpeed, it may not be readable later.
                    # The main process therefore also saves training_state.json separately.
                    if self.is_main_process:
                        try:
                            training_state = {
                                "global_step": self.global_step,
                                "best_loss": self.best_loss,
                                "stage": "stage2",
                                "stage1_checkpoint": self.stage1_checkpoint_for_training,
                                "stage1_fingerprint": self.stage1_fingerprint_for_training,
                            }
                            with open(output_dir / "training_state.json", "w") as f:
                                json.dump(training_state, f, indent=2)
                            print(f"  ✓ Saved training_state.json (step={self.global_step}, best_loss={self.best_loss:.4f})")
                        except Exception as e:
                            print(f"  ⚠️  Warning: Failed to save training_state.json: {e}")

                    if self.use_deepspeed:
                        torch.distributed.barrier()

                    validation_error: List[Optional[str]] = [None]
                    if self.is_main_process:
                        try:
                            latest_file = output_dir / "latest"
                            if not latest_file.is_file():
                                raise FileNotFoundError(
                                    f"DeepSpeed checkpoint latest tag is missing: {latest_file}"
                                )
                            latest_tag = latest_file.read_text(encoding="utf-8").strip()
                            if not latest_tag:
                                raise RuntimeError(
                                    f"DeepSpeed checkpoint latest tag is empty: {latest_file}"
                                )
                            model_state_file = (
                                output_dir / latest_tag / "mp_rank_00_model_states.pt"
                            )
                            if not model_state_file.is_file():
                                raise FileNotFoundError(
                                    f"DeepSpeed model state is missing: {model_state_file}"
                                )
                            _validate_checkpoint_archive(model_state_file)

                            projection_file = output_dir / "projection_head.bin"
                            if not projection_file.is_file():
                                raise FileNotFoundError(
                                    f"Stage 2 projection head is missing: {projection_file}"
                                )
                            _validate_checkpoint_archive(projection_file)

                            ready_payload = {
                                "ready": True,
                                "global_step": self.global_step,
                                "latest_tag": latest_tag,
                                "model_state_file": str(model_state_file),
                                "model_state_size": model_state_file.stat().st_size,
                                "projection_head_file": str(projection_file),
                                "projection_head_size": projection_file.stat().st_size,
                            }
                            ready_file = output_dir / "checkpoint_ready.json"
                            temp_ready_file = output_dir / ".checkpoint_ready.json.tmp"
                            with temp_ready_file.open("w", encoding="utf-8") as file_obj:
                                json.dump(ready_payload, file_obj, ensure_ascii=False, indent=2)
                                file_obj.flush()
                                os.fsync(file_obj.fileno())
                            os.replace(temp_ready_file, ready_file)
                            (output_dir / ".checkpoint_in_progress").unlink(missing_ok=True)
                            print(f"  ✓ Checkpoint integrity verified: {ready_file}")
                        except Exception as exc:
                            validation_error[0] = f"{type(exc).__name__}: {exc}"

                    if self.use_deepspeed:
                        torch.distributed.broadcast_object_list(validation_error, src=0)
                    if validation_error[0]:
                        raise RuntimeError(
                            "Checkpoint integrity validation failed; "
                            f"the checkpoint remains marked in progress: {validation_error[0]}"
                        )
                    
                    # Run filesystem statistics after the barrier and keep these checks lightweight.
                    # Avoid filesystem operations blocking subsequent synchronization and causing timeouts.
                    if self.is_main_process:
                        elapsed = time.time() - start_time
                        print(f"✓ Saved DeepSpeed checkpoint to {output_dir} (took {elapsed:.2f} seconds)")

                        # Use simple filesystem statistics instead of recursively traversing many files.
                        # Skip failed quick checks without blocking the main process.
                        try:
                            # Inspect only immediate children to avoid blocking on a network filesystem.
                            all_items = list(output_dir.iterdir())
                            print(f"  Checkpoint contains {len(all_items)} items")
                            # Display only the first five entries to limit traversal.
                            for item in all_items[:5]:
                                try:
                                    if item.is_dir():
                                        print(f"    - {item.name}/ (directory)")
                                    else:
                                        size_mb = item.stat().st_size / (1024**2)
                                        print(f"    - {item.name} ({size_mb:.2f} MB)")
                                except:
                                    pass  # Ignore failures when inspecting an individual file.
                            if len(all_items) > 5:
                                print(f"    ... and {len(all_items) - 5} more items")
                        except Exception as e:
                            # Filesystem statistics failures do not invalidate a successful save.
                            print(f"  Note: Could not check checkpoint details (non-critical): {e}")
                except Exception as e:
                    # On exceptions, try to synchronize all processes without masking the original error.
                    if self.use_deepspeed:
                        try:
                            # Try to synchronize without waiting excessively.
                            torch.cuda.synchronize()
                            # Try the barrier without letting its failure obscure the original error.
                            torch.distributed.barrier()
                        except Exception as sync_error:
                            # A synchronization failure must not mask the original error.
                            if self.is_main_process:
                                print(f"  Warning: Barrier failed during error handling: {sync_error}")
                    
                    if self.is_main_process:
                        print(f"❌ Failed to save DeepSpeed checkpoint: {e}")
                        print(f"  Process {self.local_rank} encountered error during save_checkpoint()")
                        import traceback

                        traceback.print_exc()
                    else:
                        # Also report errors on non-main processes to aid debugging when their logs are visible.
                        print(f"[Process {self.local_rank}] Error in save_checkpoint: {e}", flush=True)
                    
                    # Re-raise the exception so the caller knows saving failed.
                    raise

            return

        # Outside DeepSpeed mode, save on the main process only.
        if not self.is_main_process:
            return

        # Save in sharded Hugging Face format.
        output_dir = self.output_dir / name
        output_dir.mkdir(parents=True, exist_ok=True)

        # Retrieve the underlying model, using .module for DDP.
        model_to_save = self.model.module if hasattr(self.model, "module") else self.model

        # Stage 1: save projection_head, special token embeddings, and optimizer/scheduler states.
        if is_stage1:
            if self.is_main_process:
                print(f"\nSaving Stage 1 checkpoint: {output_dir}")
                import time
                checkpoint_start_time = time.time()

            # Save projection_head.
            if model_to_save.projection_head is not None:
                torch.save(model_to_save.projection_head.state_dict(), output_dir / "projection_head.bin")
                if self.is_main_process:
                    elapsed = time.time() - checkpoint_start_time
                    size_mb = (output_dir / "projection_head.bin").stat().st_size / (1024**2)
                    print(f"  ✓ Saved projection_head ({size_mb:.2f} MB, took {elapsed:.2f} seconds)")
            else:
                if self.is_main_process:
                    print("⚠️  Warning: No projection head to save")
            
            # Save special token embeddings.
            # Stage 1 trains three components:
            # 1. projection_head, saved above.
            # 2. The <img_begin> embedding in the embedding table.
            # 3. The <img_end> embedding in the embedding table.
            try:
                special_tokens_state = {}
                
                # Retrieve the embedding table.
                embed_table = model_to_save.language_model.get_input_embeddings()
                
                # Extract and save the <img_begin> embedding from the embedding table.
                if hasattr(model_to_save, 'img_begin_token_id'):
                    if hasattr(model_to_save, 'img_begin_embed_param'):
                        img_begin_emb = model_to_save.img_begin_embed_param.detach().cpu()
                    else:
                        img_begin_emb = embed_table.weight[model_to_save.img_begin_token_id].data.cpu()
                    special_tokens_state['img_begin_emb'] = img_begin_emb
                    if self.is_main_process:
                        norm = img_begin_emb.norm().item()
                        print(f"  ✓ Saved <img_begin> embedding (norm={norm:.4f})")

                # Save the <img> query embedding.
                if hasattr(model_to_save, 'img_token_id'):
                    if hasattr(model_to_save, 'img_token_embed_param'):
                        img_token_emb = model_to_save.img_token_embed_param.detach().cpu()
                    else:
                        img_token_emb = embed_table.weight[model_to_save.img_token_id].data.cpu()
                    special_tokens_state['img_token_emb'] = img_token_emb
                    special_tokens_state['img_token_id'] = model_to_save.img_token_id
                    if self.is_main_process:
                        norm = img_token_emb.norm().item()
                        print(f"  ✓ Saved <img> embedding (norm={norm:.4f})")
                
                # Extract and save the <img_end> embedding from the embedding table.
                if hasattr(model_to_save, 'img_end_token_id'):
                    if hasattr(model_to_save, 'img_end_embed_param'):
                        img_end_emb = model_to_save.img_end_embed_param.detach().cpu()
                    else:
                        img_end_emb = embed_table.weight[model_to_save.img_end_token_id].data.cpu()
                    special_tokens_state['img_end_emb'] = img_end_emb
                    if self.is_main_process:
                        norm = img_end_emb.norm().item()
                        print(f"  ✓ Saved <img_end> embedding (norm={norm:.4f})")
                
                # Save token IDs for validation.
                if hasattr(model_to_save, 'img_begin_token_id') and hasattr(model_to_save, 'img_end_token_id'):
                    special_tokens_state['img_begin_token_id'] = model_to_save.img_begin_token_id
                    special_tokens_state['img_end_token_id'] = model_to_save.img_end_token_id
                
                if special_tokens_state:
                    torch.save(special_tokens_state, output_dir / "special_tokens.bin")
                    if self.is_main_process:
                        size_mb = (output_dir / "special_tokens.bin").stat().st_size / (1024**2)
                        print(f"  ✓ Saved special token embeddings ({size_mb:.2f} MB)")
            except Exception as e:
                if self.is_main_process:
                    print(f"  ⚠️  Warning: Failed to save special token embeddings: {e}")
                    import traceback
                    traceback.print_exc()

            # Save optimizer and scheduler states for resuming training.
            if self.optimizer is not None and self.scheduler is not None:
                try:
                    optimizer_state = {
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "scheduler_state_dict": self.scheduler.state_dict(),
                    }
                    torch.save(optimizer_state, output_dir / "optimizer.bin")
                    if self.is_main_process:
                        size_mb = (output_dir / "optimizer.bin").stat().st_size / (1024**2)
                        print(f"  ✓ Saved optimizer and scheduler ({size_mb:.2f} MB)")
                except Exception as e:
                    if self.is_main_process:
                        print(f"  ⚠️  Warning: Failed to save optimizer/scheduler: {e}")

            # Save training metadata.
            training_state = {
                "global_step": self.global_step,
                "best_loss": self.best_loss,
                "stage": "stage1",
            }
            with open(output_dir / "training_state.json", "w") as f:
                json.dump(training_state, f, indent=2)

            # Save the configuration file.
            with open(output_dir / "config.yaml", "w") as f:
                yaml.dump(self.config, f, default_flow_style=False)

            if self.is_main_process:
                elapsed_total = time.time() - checkpoint_start_time
                print(f"✓ Saved Stage 1 checkpoint to {output_dir} (took {elapsed_total:.2f} seconds)")
                print(f"  Components: projection_head + special tokens + optimizer/scheduler")
            
            return

        # Stage 2: save the complete model, including LoRA, the projection head, and other components.
        if self.is_main_process:
            print(f"\nSaving checkpoint in HF format: {output_dir}")

        # Check whether LoRA is enabled.
        use_lora = self.config["training"].get("enable_lora", True)

        if use_lora:
            # For LoRA training, save the LoRA weights and projection-head weights.
            if self.is_main_process:
                print("  Detected LoRA training, saving LoRA weights and projection head...")
                import time

                checkpoint_start_time = time.time()

            # 1. Save LoRA weights.
            try:
                from peft import PeftModel

                if hasattr(model_to_save, "language_model") and isinstance(model_to_save.language_model, PeftModel):
                    if self.is_main_process:
                        print("    Step 1/2: Saving LoRA weights...")
                    model_to_save.language_model.save_pretrained(output_dir)
                    if self.is_main_process:
                        elapsed = time.time() - checkpoint_start_time
                        print(f"    ✓ Saved LoRA weights to {output_dir} (took {elapsed:.2f} seconds)")
                        # Check the LoRA file size.
                        try:
                            lora_size = sum(f.stat().st_size for f in output_dir.glob("adapter*.bin"))
                            size_mb = lora_size / (1024**2)
                            print(f"      LoRA files size: {size_mb:.2f} MB")
                        except:
                            pass
                else:
                    if self.is_main_process:
                        print("⚠️  Warning: LoRA enabled but language_model is not PeftModel")
            except Exception as e:
                if self.is_main_process:
                    print(f"⚠️  Failed to save LoRA weights: {e}")
                    print("  Continuing with projection head only...")
                    import traceback

                    traceback.print_exc()

            # 2. Save projection_head.
            if model_to_save.projection_head is not None:
                if self.is_main_process:
                    print("    Step 2/2: Saving projection head...")
                    step_start = time.time()
                torch.save(model_to_save.projection_head.state_dict(), output_dir / "projection_head.bin")
                if self.is_main_process:
                    elapsed = time.time() - step_start
                    size_mb = (output_dir / "projection_head.bin").stat().st_size / (1024**2)
                    print(f"    ✓ Saved projection_head ({size_mb:.2f} MB, took {elapsed:.2f} seconds)")

        else:
            # Without LoRA training, save only the projection-head weights.
            if self.is_main_process:
                print("  Detected non-LoRA training, saving projection head only...")
                import time

                checkpoint_start_time = time.time()

            # Save only projection_head.
            if model_to_save.projection_head is not None:
                torch.save(model_to_save.projection_head.state_dict(), output_dir / "projection_head.bin")
                if self.is_main_process:
                    elapsed = time.time() - checkpoint_start_time
                    size_mb = (output_dir / "projection_head.bin").stat().st_size / (1024**2)
                    print(f"  ✓ Saved projection_head ({size_mb:.2f} MB, took {elapsed:.2f} seconds)")
            else:
                if self.is_main_process:
                    print("⚠️  Warning: No projection head to save")

        # 3. Save other training metadata.
        training_state = {
            "global_step": self.global_step,
            "best_loss": self.best_loss,
            "use_lora": use_lora,  # Record whether LoRA was used.
        }
        with open(output_dir / "training_state.json", "w") as f:
            json.dump(training_state, f, indent=2)

        # 4. Save the configuration file.
        with open(output_dir / "config.yaml", "w") as f:
            yaml.dump(self.config, f, default_flow_style=False)

        # 5. Optionally save optimizer and scheduler states for resuming training.
        if self.optimizer is not None and self.scheduler is not None:
            optimizer_state = {
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
            }
            torch.save(optimizer_state, output_dir / "optimizer.bin")

        if self.is_main_process:
            print(f"✓ Saved checkpoint in HF format to {output_dir}")

        # Remove old checkpoints, keeping the latest N.
        self._cleanup_checkpoints()

    def _cleanup_checkpoints(self):
        """Remove old checkpoints, keeping the latest N directories."""
        keep_last_n = self.config["logging"]["keep_last_n_checkpoints"]

        # Collect all checkpoint directories.
        checkpoints = sorted(
            [d for d in self.output_dir.glob("checkpoint_step_*") if d.is_dir()], key=lambda x: x.stat().st_mtime
        )

        # Delete old directories.
        for old_checkpoint_dir in checkpoints[:-keep_last_n]:
            shutil.rmtree(old_checkpoint_dir)
            if self.is_main_process:
                print(f"  Removed old checkpoint: {old_checkpoint_dir.name}")

    def _log_metrics(self, metrics: Dict[str, float]):
        """Write metrics to a JSONL file."""
        if not self.is_main_process:
            return  # Log on the main process only.
        
        try:
            log_file = self.log_dir / "training_log.jsonl"
            
            # Ensure that the directory exists.
            log_file.parent.mkdir(parents=True, exist_ok=True)

            log_entry = {"step": self.global_step, **metrics}

            # Append to the file and flush immediately.
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
                f.flush()  # Flush immediately to disk.
            
            # Verify that the file was written successfully.
            if log_file.exists() and log_file.stat().st_size > 0:
                pass  # The file is valid.
            else:
                print(f"⚠️  Warning: Log file {log_file} may not be written correctly", flush=True)
        except Exception as e:
            print(f"⚠️  Warning: Failed to write to log file: {e}", flush=True)
            import traceback
            traceback.print_exc()
    
    def _verify_stage1_checkpoint(self, checkpoint_path: Path) -> bool:
        """
        Validate the completeness of a Stage 1 checkpoint.
        
        Returns:
            True if checkpoint is valid, False otherwise
        """
        if not checkpoint_path.exists():
            return False
        
        required_files = {
            "projection_head.bin": "Projection head weights",
            "special_tokens.bin": "Special token embeddings",  # Special token embeddings are required.
        }
        
        optional_files = {
            "adapter_config.json": "LoRA configuration",
            "adapter_model.bin": "LoRA weights",
            "training_state.json": "Training state",
        }
        
        if self.is_main_process:
            print(f"\n  Validating Stage 1 Checkpoint Structure:")
        
        all_valid = True
        for filename, description in required_files.items():
            file_path = checkpoint_path / filename
            if file_path.exists():
                file_size = file_path.stat().st_size / (1024 * 1024)  # MB
                if self.is_main_process:
                    print(f"    ✓ {description}: {filename} ({file_size:.2f} MB)")
            else:
                if self.is_main_process:
                    print(f"    ❌ {description}: {filename} (MISSING - REQUIRED)")
                all_valid = False
        
        for filename, description in optional_files.items():
            file_path = checkpoint_path / filename
            if file_path.exists():
                file_size = file_path.stat().st_size / (1024 * 1024)  # MB
                if self.is_main_process:
                    print(f"    ℹ️  {description}: {filename} ({file_size:.2f} MB)")
        
        return all_valid

    def _load_stage1_checkpoint(self, checkpoint_path: str):
        """
        Load a Stage 1 checkpoint.
        
        Components trained in Stage 1:
        - projection_head: Required.
        - LoRA weights, if used: Optional.
        
        In DeepSpeed mode, access the model through model_engine.module.
        """
        checkpoint_path = Path(checkpoint_path)
        debug_init = _env_flag("ROT_DEBUG_INIT")
        _debug_log(
            f"_load_stage1_checkpoint entered: {checkpoint_path}",
            enabled=debug_init,
            rank=self.local_rank if self.local_rank >= 0 else 0,
        )
        
        if not checkpoint_path.exists():
            if self.is_main_process:
                print(f"⚠️  Stage 1 checkpoint not found: {checkpoint_path}")
            return
        
        if self.is_main_process:
            print(f"\n{'='*60}")
            print("Loading Stage 1 Model Components")
            print(f"{'='*60}")
        
        # Validate checkpoint completeness.
        is_valid = self._verify_stage1_checkpoint(checkpoint_path)
        _debug_log(
            f"stage1 checkpoint verification finished: valid={is_valid}",
            enabled=debug_init,
            rank=self.local_rank if self.local_rank >= 0 else 0,
        )
        if not is_valid:
            if self.is_main_process:
                print(f"\n❌ Stage 1 checkpoint validation failed!")
                print(f"   Please check that the checkpoint is complete.")
            # Continue loading; any missing components will cause an error later.
        else:
            if self.is_main_process:
                print(f"\n✓ Stage 1 checkpoint validation passed")
        
        # Retrieve the underlying model from the DeepSpeed wrapper.
        if self.use_deepspeed and self.model_engine is not None:
            model = self.model_engine.module
        else:
            model = self.model.module if hasattr(self.model, 'module') else self.model
        
        # 1. Load projection_head, which is required.
        projection_file = checkpoint_path / "projection_head.bin"
        if projection_file.exists():
            if model.projection_head is not None:
                try:
                    _debug_log(
                        "stage1 projection_head load start",
                        enabled=debug_init,
                        rank=self.local_rank if self.local_rank >= 0 else 0,
                    )
                    state_dict = torch.load(projection_file, map_location='cpu')

                    # Use strict=False to report missing and unexpected keys.
                    # ZeRO-3 shards projection_head parameters; ordinary load_state_dict cannot
                    # scatter weights into each rank's shard correctly. Wrap loading in
                    # GatheredParameters on all ranks, with only rank 0 writing the weights.
                    # On context exit, DeepSpeed redistributes rank 0's complete weights into shards.
                    incompatible_keys = None
                    if self.use_deepspeed:
                        params = list(model.projection_head.parameters())
                        with self.deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                            if self.is_main_process:
                                incompatible_keys = model.projection_head.load_state_dict(state_dict, strict=False)
                        # DeepSpeed handles device placement automatically.
                    else:
                        incompatible_keys = model.projection_head.load_state_dict(state_dict, strict=False)
                        model.projection_head = model.projection_head.to(self.device)

                    if self.is_main_process:
                        param_count = sum(p.numel() for p in model.projection_head.parameters())
                        print(f"  ✓ Loaded projection_head ({param_count:,} parameters)")

                        # Check for missing or unexpected keys; only rank 0 holds incompatible_keys.
                        if incompatible_keys is not None and incompatible_keys.missing_keys:
                            print(f"    ⚠️  Warning: {len(incompatible_keys.missing_keys)} missing keys in projection_head:")
                            for key in incompatible_keys.missing_keys[:5]:  # Display only the first five.
                                print(f"       - {key}")
                            if len(incompatible_keys.missing_keys) > 5:
                                print(f"       ... and {len(incompatible_keys.missing_keys) - 5} more")

                        if incompatible_keys is not None and incompatible_keys.unexpected_keys:
                            print(f"    ⚠️  Warning: {len(incompatible_keys.unexpected_keys)} unexpected keys in projection_head checkpoint:")
                            for key in incompatible_keys.unexpected_keys[:5]:  # Display only the first five.
                                print(f"       - {key}")
                            if len(incompatible_keys.unexpected_keys) > 5:
                                print(f"       ... and {len(incompatible_keys.unexpected_keys) - 5} more")

                        # Report success only when all weights match exactly.
                        if incompatible_keys is not None and not incompatible_keys.missing_keys and not incompatible_keys.unexpected_keys:
                            print(f"    ✓ All projection_head weights matched perfectly")

                        # Report whether projection_head is trainable.
                        # Stage 2 may unfreeze projection_head for joint training; it is no longer always frozen.
                        trainable = sum(p.numel() for p in model.projection_head.parameters() if p.requires_grad)
                        if getattr(model, "freeze_projection_head", False):
                            if trainable > 0:
                                print(f"    ⚠️  Warning: projection_head has {trainable:,} trainable parameters (expected 0 when frozen)")
                            else:
                                print(f"    ✓ projection_head is correctly frozen")
                        else:
                            print(f"    ✓ projection_head is trainable (will be fine-tuned in stage2)")
                    _debug_log(
                        "stage1 projection_head load done",
                        enabled=debug_init,
                        rank=self.local_rank if self.local_rank >= 0 else 0,
                    )
                except Exception as e:
                    if self.is_main_process:
                        print(f"  ❌ Failed to load projection_head: {e}")
                        import traceback
                        traceback.print_exc()
            else:
                if self.is_main_process:
                    print(f"  ⚠️  Model has no projection_head, skipping")
        else:
            if self.is_main_process:
                print(f"  ❌ projection_head.bin not found in {checkpoint_path}")
                print(f"     Stage 2 training requires projection_head from stage 1!")
        
        # Load special token embeddings.
        # Stage 1 trains the <img_begin> and <img_end> embeddings, so they must be loaded.
        special_tokens_file = checkpoint_path / "special_tokens.bin"
        if special_tokens_file.exists():
            try:
                _debug_log(
                    "stage1 special_tokens load start",
                    enabled=debug_init,
                    rank=self.local_rank if self.local_rank >= 0 else 0,
                )
                special_tokens_state = torch.load(special_tokens_file, map_location='cpu')
                
                if self.is_main_process:
                    print(f"\n  Loading special token embeddings...")
                
                # Retrieve the embedding table.
                embed_table = model.language_model.get_input_embeddings()
                
                # Count successful and failed loads.
                loaded_embeddings = []
                missing_embeddings = []
                unexpected_keys = []
                
                # Inspect all keys in the checkpoint.
                expected_keys = {
                    'img_begin_emb', 'img_token_emb', 'img_end_emb',
                    'img_begin_token_id', 'img_token_id', 'img_end_token_id'
                }
                for key in special_tokens_state.keys():
                    if key not in expected_keys:
                        unexpected_keys.append(key)
                
                # Load the <img_begin> embedding into the embedding table.
                if 'img_begin_emb' in special_tokens_state and hasattr(model, 'img_begin_token_id'):
                    embed_table.weight.data[model.img_begin_token_id].copy_(special_tokens_state['img_begin_emb'])
                    if hasattr(model, 'img_begin_embed_param'):
                        model.img_begin_embed_param.data.copy_(special_tokens_state['img_begin_emb'].to(model.img_begin_embed_param.device, model.img_begin_embed_param.dtype))
                    if self.is_main_process:
                        norm = embed_table.weight.data[model.img_begin_token_id].norm().item()
                        print(f"    ✓ Loaded <img_begin> embedding (norm={norm:.4f})")
                        loaded_embeddings.append('img_begin_emb')
                elif 'img_begin_emb' not in special_tokens_state:
                    missing_embeddings.append('img_begin_emb')
                    if self.is_main_process:
                        print(f"    ⚠️  Warning: 'img_begin_emb' not found in checkpoint")
                elif not hasattr(model, 'img_begin_token_id'):
                    if self.is_main_process:
                        print(f"    ⚠️  Warning: Model has no 'img_begin_token_id' attribute")
                
                # Load the <img> query embedding into the embedding table or standalone parameter.
                if 'img_token_emb' in special_tokens_state and hasattr(model, 'img_token_id'):
                    embed_table.weight.data[model.img_token_id].copy_(special_tokens_state['img_token_emb'])
                    if hasattr(model, 'img_token_embed_param'):
                        model.img_token_embed_param.data.copy_(special_tokens_state['img_token_emb'].to(model.img_token_embed_param.device, model.img_token_embed_param.dtype))
                    if self.is_main_process:
                        norm = embed_table.weight.data[model.img_token_id].norm().item()
                        print(f"    ✓ Loaded <img> embedding (norm={norm:.4f})")
                        loaded_embeddings.append('img_token_emb')

                # Load the <img_end> embedding into the embedding table.
                if 'img_end_emb' in special_tokens_state and hasattr(model, 'img_end_token_id'):
                    embed_table.weight.data[model.img_end_token_id].copy_(special_tokens_state['img_end_emb'])
                    if hasattr(model, 'img_end_embed_param'):
                        model.img_end_embed_param.data.copy_(special_tokens_state['img_end_emb'].to(model.img_end_embed_param.device, model.img_end_embed_param.dtype))
                    if self.is_main_process:
                        norm = embed_table.weight.data[model.img_end_token_id].norm().item()
                        print(f"    ✓ Loaded <img_end> embedding (norm={norm:.4f})")
                        loaded_embeddings.append('img_end_emb')
                elif 'img_end_emb' not in special_tokens_state:
                    missing_embeddings.append('img_end_emb')
                    if self.is_main_process:
                        print(f"    ⚠️  Warning: 'img_end_emb' not found in checkpoint")
                elif not hasattr(model, 'img_end_token_id'):
                    if self.is_main_process:
                        print(f"    ⚠️  Warning: Model has no 'img_end_token_id' attribute")
                
                # Verify that token IDs match.
                if 'img_begin_token_id' in special_tokens_state and hasattr(model, 'img_begin_token_id'):
                    if special_tokens_state['img_begin_token_id'] != model.img_begin_token_id:
                        if self.is_main_process:
                            print(f"    ⚠️  Warning: img_begin_token_id mismatch!")
                            print(f"       Checkpoint: {special_tokens_state['img_begin_token_id']}")
                            print(f"       Current model: {model.img_begin_token_id}")
                
                if 'img_end_token_id' in special_tokens_state and hasattr(model, 'img_end_token_id'):
                    if special_tokens_state['img_end_token_id'] != model.img_end_token_id:
                        if self.is_main_process:
                            print(f"    ⚠️  Warning: img_end_token_id mismatch!")
                            print(f"       Checkpoint: {special_tokens_state['img_end_token_id']}")
                            print(f"       Current model: {model.img_end_token_id}")
                
                # Report the loading summary.
                if self.is_main_process:
                    if missing_embeddings:
                        print(f"    ⚠️  Warning: {len(missing_embeddings)} embeddings missing in checkpoint: {missing_embeddings}")
                    
                    if unexpected_keys:
                        print(f"    ⚠️  Warning: {len(unexpected_keys)} unexpected keys in checkpoint: {unexpected_keys}")
                    
                    # Report success only if all expected embeddings loaded and no unexpected keys remain.
                    if len(loaded_embeddings) == 2 and not missing_embeddings and not unexpected_keys:
                        print(f"  ✓ All special token embeddings loaded successfully")
                    elif loaded_embeddings:
                        print(f"  ⚠️  Partial success: loaded {len(loaded_embeddings)}/2 embeddings")
                    
            except Exception as e:
                if self.is_main_process:
                    print(f"  ❌ Failed to load special token embeddings: {e}")
                    print(f"     This will cause high initial loss in Stage 2!")
                    import traceback
                    traceback.print_exc()
        else:
            if self.is_main_process:
                print(f"\n  ⚠️  special_tokens.bin not found in {checkpoint_path}")
                print(f"     This checkpoint may be from an old version.")
                print(f"     Special token embeddings will use random initialization!")
                print(f"     Expected high initial loss - consider re-training Stage 1.")
        
        # 2. Load LoRA weights if they exist and Stage 1 used LoRA.
        adapter_config_file = checkpoint_path / "adapter_config.json"
        adapter_model_file = checkpoint_path / "adapter_model.bin"
        
        if adapter_config_file.exists() and adapter_model_file.exists():
            if self.is_main_process:
                print(f"\n  Found LoRA weights from stage 1")
                print(f"  Note: Stage 2 does not use LoRA, but loading for reference...")
            
            try:
                # Read adapter_config for metadata.
                with open(adapter_config_file, 'r') as f:
                    adapter_config = json.load(f)
                    if self.is_main_process:
                        print(f"    LoRA rank: {adapter_config.get('r', 'unknown')}")
                        print(f"    LoRA alpha: {adapter_config.get('lora_alpha', 'unknown')}")
                        print(f"    Target modules: {adapter_config.get('target_modules', 'unknown')}")
                
                # Stage 2 does not use LoRA here, so do not load these weights.
                if self.is_main_process:
                    print(f"    ℹ️  LoRA weights not loaded (stage 2 trains lm_head only)")
            except Exception as e:
                if self.is_main_process:
                    print(f"    ⚠️  Could not read LoRA config: {e}")
        
        # 3. Load training-state metadata for logging.
        training_state_file = checkpoint_path / "training_state.json"
        if training_state_file.exists():
            try:
                with open(training_state_file, 'r') as f:
                    training_state = json.load(f)
                    if self.is_main_process:
                        print(f"\n  Stage 1 Training Info:")
                        print(f"    Global step: {training_state.get('global_step', 'unknown')}")
                        print(f"    Best loss: {training_state.get('best_loss', 'unknown')}")
                        if 'use_lora' in training_state:
                            print(f"    Used LoRA: {training_state.get('use_lora', False)}")
            except Exception as e:
                if self.is_main_process:
                    print(f"    ⚠️  Could not read training state: {e}")
        
        # 4. Verify the loaded model with lightweight checks to avoid scanning all parameters.
        # Iterating over all parameters in DeepSpeed ZeRO mode may cause memory problems.
        final_lm_head_trainable = 0
        
        # All processes perform the checks, but only the main process prints results.
        try:
            if hasattr(model, 'vision_encoder') and hasattr(model.vision_encoder, 'mllm_model'):
                if hasattr(model.vision_encoder.mllm_model, 'lm_head'):
                    lm_head = model.vision_encoder.mllm_model.lm_head
                    # Check only the parameter count; materialize list() to avoid generator issues.
                    try:
                        lm_head_params = list(lm_head.parameters())
                        if lm_head_params:  # Ensure that parameters exist.
                            lm_head_trainable = sum(p.numel() for p in lm_head_params if p.requires_grad)
                            final_lm_head_trainable = lm_head_trainable
                            
                            if self.is_main_process:
                                lm_head_total = sum(p.numel() for p in lm_head_params)
                                print(f"\n  {'='*56}")
                                print("  Verifying Model State for Stage 2 Training")
                                print(f"  {'='*56}")
                                print(f"\n  Direct lm_head check:")
                                print(f"    lm_head.trainable: {lm_head_trainable:,} / {lm_head_total:,}")
                                if lm_head_trainable > 0:
                                    print(f"    ✓ lm_head is trainable")
                                    print(f"\n  Stage 2 Requirements Check:")
                                    print(f"    ✓ lm_head is trainable ({lm_head_trainable:,} parameters)")
                                else:
                                    print(f"    ❌ lm_head is NOT trainable")
                                    print(f"\n  Stage 2 Requirements Check:")
                                    print(f"    ❌ lm_head is NOT trainable (ERROR!)")
                        else:
                            if self.is_main_process:
                                print(f"\n  {'='*56}")
                                print("  Verifying Model State for Stage 2 Training")
                                print(f"  {'='*56}")
                                print(f"    ⚠️  lm_head has no parameters")
                    except Exception as e:
                        if self.is_main_process:
                            print(f"    ⚠️  Error checking lm_head parameters: {e}")
                else:
                    if self.is_main_process:
                        print(f"\n  {'='*56}")
                        print("  Verifying Model State for Stage 2 Training")
                        print(f"  {'='*56}")
                        print(f"    ⚠️  Cannot find mllm_model.lm_head")
            else:
                if self.is_main_process:
                    print(f"\n  {'='*56}")
                    print("  Verifying Model State for Stage 2 Training")
                    print(f"  {'='*56}")
                    print(f"    ⚠️  Cannot find vision_encoder.mllm_model")
        except Exception as e:
            if self.is_main_process:
                print(f"    ⚠️  Error accessing lm_head: {e}")
        
        # 5. Re-enable lm_head training if DeepSpeed initialization disabled it.
        if self.config["training"].get("train_lm_head_only", False) and final_lm_head_trainable == 0:
            if self.is_main_process:
                print(f"\n  ⚠️  lm_head is not trainable, attempting to re-enable...")
            
            try:
                # Access lm_head directly and re-enable its gradients.
                if hasattr(model, 'vision_encoder') and hasattr(model.vision_encoder, 'mllm_model'):
                    if hasattr(model.vision_encoder.mllm_model, 'lm_head'):
                        lm_head = model.vision_encoder.mllm_model.lm_head
                        # Use list() to avoid generator issues.
                        lm_head_params = list(lm_head.parameters())
                        for param in lm_head_params:
                            param.requires_grad = True
                        
                        # Use a lightweight verification to avoid repeated traversal.
                        if lm_head_params:
                            recheck_trainable = sum(p.numel() for p in lm_head_params if p.requires_grad)
                            if self.is_main_process:
                                if recheck_trainable > 0:
                                    print(f"    ✓ Successfully re-enabled lm_head ({recheck_trainable:,} parameters)")
                                else:
                                    print(f"    ❌ Failed to re-enable lm_head")
            except Exception as e:
                if self.is_main_process:
                    print(f"    ⚠️  Error re-enabling lm_head: {e}")
        
        if self.is_main_process:
            print(f"{'='*60}\n")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load a checkpoint and restore training state.
        
        Supported modes:
        1. Resume Stage 1: load projection_head, special_tokens, and training state.
        2. Resume Stage 2: load the complete model from a DeepSpeed checkpoint or LoRA weights.
        """
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            raise ValueError(f"Checkpoint path does not exist: {checkpoint_path}")
        
        if self.is_main_process:
            print("\n" + "="*80)
            print("Resume Training from Checkpoint")
            print("="*80)
            print(f"Checkpoint path: {checkpoint_path}")
        
        # Check the training stage: Stage 1 or Stage 2.
        model_to_check = self.model.module if hasattr(self.model, "module") else self.model
        if self.model_engine is not None:
            model_to_check = self.model_engine.module
        is_stage1 = not getattr(model_to_check, 'stage2_mode', False)
        
        if self.is_main_process:
            print(f"Training stage: {'Stage 1' if is_stage1 else 'Stage 2'}")
        
        # Resume Stage 1 training.
        if is_stage1:
            self._resume_stage1_training(checkpoint_path)
        # Resume Stage 2 training.
        else:
            self._resume_stage2_training(checkpoint_path)
        
        if self.is_main_process:
            print("="*80)
            print(f"✓ Successfully resumed training from step {self.global_step}")
            print(f"  Best loss so far: {self.best_loss:.4f}")
            print("="*80 + "\n")
    
    def _resume_stage1_training(self, checkpoint_path: Path):
        """Resume Stage 1 training."""
        if self.is_main_process:
            print("\n📂 Loading Stage 1 checkpoint components...")
        
        # Retrieve the underlying model from the DeepSpeed wrapper.
        if self.use_deepspeed and self.model_engine is not None:
            model = self.model_engine.module
        else:
            model = self.model.module if hasattr(self.model, 'module') else self.model
        
        # 1. Load training state: global_step and best_loss.
        state_file = checkpoint_path / "training_state.json"
        if state_file.exists():
            with open(state_file, "r") as f:
                training_state = json.load(f)
                self.global_step = training_state.get("global_step", 0)
                self.best_loss = training_state.get("best_loss", float("inf"))
                if self.is_main_process:
                    print(f"  ✓ Training state loaded")
                    print(f"    - Global step: {self.global_step}")
                    print(f"    - Best loss: {self.best_loss:.4f}")
        else:
            if self.is_main_process:
                print(f"  ⚠️  training_state.json not found")
            
            # Try to infer global_step from the DeepSpeed checkpoint directory name.
            # The layout may be checkpoint_step_2000/global_step2000/ or a similar structure.
            # More commonly, checkpoint_path itself contains the step, such as checkpoint_step_2000.
            try:
                # 1. First infer the step from the checkpoint_path name, such as checkpoint_step_2000.
                step_match = re.search(r"checkpoint_step_(\d+)", checkpoint_path.name)
                if step_match:
                    self.global_step = int(step_match.group(1))
                    if self.is_main_process:
                        print(f"  ✓ Inferred global_step={self.global_step} from directory name '{checkpoint_path.name}'")
                else:
                    # 2. Try the nested global_step* directories.
                    ds_step_dirs = list(checkpoint_path.glob("global_step*"))
                    if ds_step_dirs:
                        # Use the largest step number.
                        latest_dir = max(ds_step_dirs, key=lambda x: int(re.search(r"(\d+)", x.name).group(1) if re.search(r"(\d+)", x.name) else 0))
                        step_match = re.search(r"(\d+)", latest_dir.name)
                        if step_match:
                            # Depending on the configuration, DeepSpeed's step may count micro-steps or global steps.
                            # It can usually be used directly as global_step.
                            self.global_step = int(step_match.group(1))
                            if self.is_main_process:
                                print(f"  ✓ Inferred global_step={self.global_step} from DeepSpeed directory '{latest_dir.name}'")
            except Exception as e:
                if self.is_main_process:
                    print(f"  ⚠️  Failed to infer global_step: {e}")
                    print(f"     Starting from step 0")
        
        # 2. Load projection_head.
        projection_file = checkpoint_path / "projection_head.bin"
        if projection_file.exists() and model.projection_head is not None:
            try:
                state_dict = torch.load(projection_file, map_location='cpu')
                model.projection_head.load_state_dict(state_dict)
                
                # Ensure that weights are on the correct device.
                if not self.use_deepspeed:
                    model.projection_head = model.projection_head.to(self.device)
                
                if self.is_main_process:
                    param_count = sum(p.numel() for p in model.projection_head.parameters())
                    print(f"  ✓ Projection head loaded ({param_count:,} parameters)")
            except Exception as e:
                if self.is_main_process:
                    print(f"  ❌ Failed to load projection_head: {e}")
                raise
        else:
            if self.is_main_process:
                print(f"  ⚠️  projection_head.bin not found")
        
        # 3. Load special token embeddings.
        special_tokens_file = checkpoint_path / "special_tokens.bin"
        if special_tokens_file.exists():
            try:
                special_tokens_state = torch.load(special_tokens_file, map_location='cpu')
                embed_table = model.language_model.get_input_embeddings()
                
                if 'img_begin_emb' in special_tokens_state and hasattr(model, 'img_begin_token_id'):
                    embed_table.weight.data[model.img_begin_token_id].copy_(special_tokens_state['img_begin_emb'])
                    if hasattr(model, 'img_begin_embed_param'):
                        model.img_begin_embed_param.data.copy_(special_tokens_state['img_begin_emb'].to(model.img_begin_embed_param.device, model.img_begin_embed_param.dtype))
                    if self.is_main_process:
                        norm = embed_table.weight.data[model.img_begin_token_id].norm().item()
                        print(f"  ✓ <img_begin> embedding loaded (norm={norm:.4f})")

                if 'img_token_emb' in special_tokens_state and hasattr(model, 'img_token_id'):
                    embed_table.weight.data[model.img_token_id].copy_(special_tokens_state['img_token_emb'])
                    if hasattr(model, 'img_token_embed_param'):
                        model.img_token_embed_param.data.copy_(special_tokens_state['img_token_emb'].to(model.img_token_embed_param.device, model.img_token_embed_param.dtype))
                    if self.is_main_process:
                        norm = embed_table.weight.data[model.img_token_id].norm().item()
                        print(f"  ✓ <img> embedding loaded (norm={norm:.4f})")
                
                if 'img_end_emb' in special_tokens_state and hasattr(model, 'img_end_token_id'):
                    embed_table.weight.data[model.img_end_token_id].copy_(special_tokens_state['img_end_emb'])
                    if hasattr(model, 'img_end_embed_param'):
                        model.img_end_embed_param.data.copy_(special_tokens_state['img_end_emb'].to(model.img_end_embed_param.device, model.img_end_embed_param.dtype))
                    if self.is_main_process:
                        norm = embed_table.weight.data[model.img_end_token_id].norm().item()
                        print(f"  ✓ <img_end> embedding loaded (norm={norm:.4f})")
                _debug_log(
                    "stage1 special_tokens load done",
                    enabled=debug_init,
                    rank=self.local_rank if self.local_rank >= 0 else 0,
                )
            except Exception as e:
                if self.is_main_process:
                    print(f"  ⚠️  Failed to load special token embeddings: {e}")
        else:
            if self.is_main_process:
                print(f"  ⚠️  special_tokens.bin not found")
        
        # 4. In DeepSpeed mode, restore optimizer and scheduler states.
        if self.use_deepspeed and self.model_engine is not None:
            # Check for a DeepSpeed checkpoint.
            global_step_dirs = list(checkpoint_path.glob("global_step_*"))
            if global_step_dirs or (checkpoint_path / "latest").exists():
                if self.is_main_process:
                    print(f"\n  📦 Loading DeepSpeed optimizer/scheduler state...")
                try:
                    # Find the correct tag.
                    if global_step_dirs:
                        latest_step_dir = max(global_step_dirs, key=lambda x: int(x.name.split("_")[-1]))
                        tag = latest_step_dir.name
                        load_path = str(checkpoint_path)
                    elif (checkpoint_path / "latest").exists():
                        with open(checkpoint_path / "latest", "r") as f:
                            tag = f.read().strip()
                        load_path = str(checkpoint_path)
                    else:
                        load_path = str(checkpoint_path)
                        tag = None
                    
                    # Load the DeepSpeed checkpoint, restoring optimizer and scheduler states.
                    _, client_state = self.model_engine.load_checkpoint(load_path, tag=tag)
                    
                    # Update training state if it is available in client_state.
                    if client_state:
                        self.global_step = client_state.get("global_step", self.global_step)
                        self.best_loss = client_state.get("best_loss", self.best_loss)
                    
                    if self.is_main_process:
                        print(f"  ✓ DeepSpeed state loaded (optimizer + scheduler)")
                except Exception as e:
                    if self.is_main_process:
                        print(f"  ⚠️  Failed to load DeepSpeed state: {e}")
                        print(f"     Will start with fresh optimizer/scheduler")
            else:
                if self.is_main_process:
                    print(f"  ℹ️  No DeepSpeed checkpoint found, using fresh optimizer/scheduler")
        
        # 5. Outside DeepSpeed mode, restore optimizer and scheduler states.
        else:
            optimizer_file = checkpoint_path / "optimizer.bin"
            if optimizer_file.exists() and self.optimizer is not None and self.scheduler is not None:
                try:
                    optimizer_state = torch.load(optimizer_file, map_location=self.device)
                    self.optimizer.load_state_dict(optimizer_state["optimizer_state_dict"])
                    self.scheduler.load_state_dict(optimizer_state["scheduler_state_dict"])
                    if self.is_main_process:
                        print(f"  ✓ Optimizer and scheduler state loaded")
                except Exception as e:
                    if self.is_main_process:
                        print(f"  ⚠️  Failed to load optimizer/scheduler: {e}")
            else:
                if self.is_main_process:
                    print(f"  ℹ️  No optimizer.bin found, using fresh optimizer/scheduler")

    def _select_latest_deepspeed_step_dir(self, checkpoint_path: Path) -> Optional[Path]:
        """Select the latest DeepSpeed step directory under the checkpoint root."""
        step_dirs = [d for d in checkpoint_path.glob("global_step*") if d.is_dir()]
        if not step_dirs:
            return None

        latest_file = checkpoint_path / "latest"
        if latest_file.exists():
            try:
                tag = latest_file.read_text().strip()
                if tag:
                    tagged_dir = checkpoint_path / tag
                    if tagged_dir.is_dir():
                        return tagged_dir
            except Exception as e:
                if self.is_main_process:
                    print(f"  ⚠️  Failed to read DeepSpeed latest tag: {e}")

        def _step_index(path: Path) -> int:
            match = re.search(r"(\d+)$", path.name)
            return int(match.group(1)) if match else -1

        return max(step_dirs, key=_step_index)

    def _infer_deepspeed_checkpoint_world_size(self, step_dir: Optional[Path]) -> Optional[int]:
        """Infer the saved world size from optimizer-shard metadata."""
        if step_dir is None or not step_dir.exists():
            return None

        optim_files = sorted(step_dir.glob("*_optim_states.pt"))
        if not optim_files:
            return None

        try:
            state = torch.load(optim_files[0], map_location="cpu", weights_only=False)
            optimizer_state = state.get("optimizer_state_dict", {})
            partition_count = optimizer_state.get("partition_count")
            if isinstance(partition_count, list):
                partition_count = max(partition_count)
            if isinstance(partition_count, int) and partition_count > 0:
                return partition_count
        except Exception as e:
            if self.is_main_process:
                print(f"  ⚠️  Failed to inspect optimizer shard metadata: {e}")

        return len(optim_files)

    def _load_stage2_projection_head(self, checkpoint_path: Path):
        """Load projection_head.bin from a Stage 2 checkpoint."""
        projection_file = checkpoint_path / "projection_head.bin"
        if not projection_file.exists():
            if self.is_main_process:
                print(f"  ⚠️  projection_head.bin not found in {checkpoint_path}; keeping current projection head")
            return

        if self.use_deepspeed and self.model_engine is not None:
            model = self.model_engine.module
        else:
            model = self.model.module if hasattr(self.model, "module") else self.model

        if not hasattr(model, "projection_head") or model.projection_head is None:
            if self.is_main_process:
                print("  ⚠️  Model has no projection_head; skipping Stage 2 projection restore")
            return

        if self.is_main_process:
            print(f"  🔧 Loading Stage 2 projection head from {projection_file}")

        state_dict = torch.load(projection_file, map_location="cpu")
        missing_keys = []
        unexpected_keys = []

        if self.use_deepspeed:
            current_named_params = dict(model.projection_head.named_parameters())
            for name, param in current_named_params.items():
                if name not in state_dict:
                    missing_keys.append(name)
                    continue
                with self.deepspeed.zero.GatheredParameters([param], modifier_rank=0):
                    if self.is_main_process:
                        src = state_dict[name].to(device=param.device, dtype=param.dtype)
                        if tuple(src.shape) != tuple(param.shape):
                            raise RuntimeError(
                                f"projection_head param shape mismatch for {name}: "
                                f"checkpoint={tuple(src.shape)}, current={tuple(param.shape)}"
                            )
                        param.data.copy_(src)

            unexpected_keys = sorted(set(state_dict.keys()) - set(current_named_params.keys()))
        else:
            incompatible_keys = model.projection_head.load_state_dict(state_dict, strict=False)
            missing_keys = list(incompatible_keys.missing_keys)
            unexpected_keys = list(incompatible_keys.unexpected_keys)
            model.projection_head = model.projection_head.to(self.device)

        if self.is_main_process:
            param_count = sum(p.numel() for p in model.projection_head.parameters())
            print(f"  ✓ Restored Stage 2 projection_head ({param_count:,} parameters)")
            if missing_keys:
                print(f"    ⚠️  projection_head missing keys: {len(missing_keys)}")
            if unexpected_keys:
                print(f"    ⚠️  projection_head unexpected keys: {len(unexpected_keys)}")

    def _manual_load_stage2_mllm_weights(self, checkpoint_path: Path):
        """Manually load Stage 2 mllm weights, including sharded ZeRO checkpoints."""
        from scripts.checkpoint import _load_stage2_state_dict, _select_stage2_step_dir

        latest_step_dir = _select_stage2_step_dir(checkpoint_path)
        checkpoint_world_size = self._infer_deepspeed_checkpoint_world_size(latest_step_dir)
        state_dict, state_source = _load_stage2_state_dict(
            checkpoint_path=checkpoint_path,
            step_dir=latest_step_dir,
            device=self.device,
            verbose=self.is_main_process,
        )

        if self.use_deepspeed and self.model_engine is not None:
            model_to_load = self.model_engine.module
        else:
            model_to_load = self.model.module if hasattr(self.model, "module") else self.model

        if not hasattr(model_to_load, "vision_encoder") or not hasattr(model_to_load.vision_encoder, "mllm_model"):
            raise ValueError("Model structure unexpected: missing vision_encoder.mllm_model")

        mllm_model = model_to_load.vision_encoder.mllm_model
        full_finetuning = self.config["training"].get("full_finetuning", False)

        if self.is_main_process:
            print(f"  Loading weights from: {state_source}")
            print(f"  Total parameters in checkpoint: {len(state_dict)}")

        clean_state = {}
        for key, value in state_dict.items():
            clean_key = key
            for prefix in ["module.", "model.", "vision_encoder.mllm_model."]:
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix):]
                    break

            if any(component in key for component in [
                "text_renderer",
                "vision_encoder.ocr",
                "projection_head",
                "vision_encoder.clip",
                "vision_encoder.sam",
                "vision_encoder.sam_model",
                "vision_encoder.clip_model",
            ]):
                continue

            clean_state[clean_key] = value

        normalized_state = {}
        keys_normalized = 0
        for key, value in clean_state.items():
            normalized_key = key
            if not key.startswith("base_model.model."):
                if any(key.startswith(pattern) for pattern in ["language_model.", "visual.", "llm_lm_head"]):
                    normalized_key = f"base_model.model.model.{key}"
                    keys_normalized += 1
            elif key.startswith("base_model.model.") and not key.startswith("base_model.model.model."):
                suffix = key[len("base_model.model."):]
                if any(suffix.startswith(pattern) for pattern in ["language_model.", "visual.", "llm_lm_head"]):
                    normalized_key = f"base_model.model.model.{suffix}"
                    keys_normalized += 1
            normalized_state[normalized_key] = value

        if self.is_main_process:
            print(f"  Normalized {keys_normalized} keys. Total keys after normalization: {len(normalized_state)}")

        # When resuming LoRA or lm_head-only training, restore only trainable parameters to avoid gathering the full base model with ZeRO-3.
        if full_finetuning:
            load_state = normalized_state
            params_to_gather = list(mllm_model.parameters()) if self.use_deepspeed else []
            if self.is_main_process:
                print(f"  Restoring full fine-tuning weights")
        else:
            trainable_keys = {name for name, param in mllm_model.named_parameters() if param.requires_grad}
            load_state = {key: value for key, value in normalized_state.items() if key in trainable_keys}
            params_to_gather = [param for _, param in mllm_model.named_parameters() if param.requires_grad] if self.use_deepspeed else []
            if self.is_main_process:
                print(f"  Restoring trainable Stage 2 weights only")
                print(f"    - Current trainable parameters: {len(trainable_keys)}")
                print(f"    - Matched checkpoint tensors: {len(load_state)}")

        if not load_state:
            raise ValueError("No Stage 2 weights matched the current model's trainable parameters")

        missing_keys = []
        unexpected_keys = []

        if self.use_deepspeed:
            current_named_params = dict(mllm_model.named_parameters())
            matched_keys = set()
            copy_failures = []

            if self.is_main_process and checkpoint_world_size != self.world_size:
                print(
                    "  ℹ️  Using per-parameter ZeRO restore because checkpoint world size "
                    f"({checkpoint_world_size}) differs from current world size ({self.world_size})"
                )

            for name, param in current_named_params.items():
                if name not in load_state:
                    continue
                matched_keys.add(name)
                with self.deepspeed.zero.GatheredParameters([param], modifier_rank=0):
                    if self.is_main_process:
                        src = load_state[name].to(device=param.device, dtype=param.dtype)
                        if tuple(src.shape) != tuple(param.shape):
                            copy_failures.append(
                                f"{name}: checkpoint={tuple(src.shape)}, current={tuple(param.shape)}"
                            )
                            continue
                        param.data.copy_(src)

            unexpected_keys = sorted(set(load_state.keys()) - matched_keys)
            if copy_failures:
                raise RuntimeError(
                    "Stage 2 parameter copy shape mismatches detected:\n" + "\n".join(copy_failures[:10])
                )
        else:
            incompatible = mllm_model.load_state_dict(load_state, strict=False)
            missing_keys = list(incompatible.missing_keys)
            unexpected_keys = list(incompatible.unexpected_keys)

        if self.is_main_process:
            if full_finetuning:
                important_missing = missing_keys
            else:
                important_missing = [key for key in missing_keys if key in load_state]

            print(f"  ✅ Manual Stage 2 weight loading completed")
            if important_missing:
                print(f"    ⚠️  Missing keys: {len(important_missing)}")
                for key in important_missing[:5]:
                    print(f"       - {key}")
                if len(important_missing) > 5:
                    print(f"       ... and {len(important_missing) - 5} more")
            if unexpected_keys:
                print(f"    ⚠️  Unexpected keys: {len(unexpected_keys)}")
                for key in unexpected_keys[:5]:
                    print(f"       - {key}")
                if len(unexpected_keys) > 5:
                    print(f"       ... and {len(unexpected_keys) - 5} more")

        if self.use_deepspeed:
            torch.distributed.barrier()
    
    def _resume_stage2_training(self, checkpoint_path: Path):
        """Resume Stage 2 training.
        
        Follow evaluate.py to keep checkpoint loading consistent with inference.
        """
        if self.is_main_process:
            print(f"\n📂 Resuming Stage 2 training from {checkpoint_path}")
        
        # 1. Try to restore training state: global_step and best_loss.
        # Prefer values from training_state.json.
        state_file = checkpoint_path / "training_state.json"
        if state_file.exists():
            try:
                with open(state_file, "r") as f:
                    training_state = json.load(f)
                    self.global_step = training_state.get("global_step", 0)
                    self.best_loss = training_state.get("best_loss", float("inf"))
                    if self.is_main_process:
                        print(f"  ✓ Loaded training state: step={self.global_step}, best_loss={self.best_loss:.4f}")
            except Exception as e:
                if self.is_main_process:
                    print(f"  ⚠️  Failed to load training_state.json: {e}")
        else:
            # Try to infer the step from the directory name.
            try:
                latest = self._select_latest_deepspeed_step_dir(checkpoint_path)
                if latest is not None:
                    step_str = latest.name.replace("global_step", "").replace("_", "")
                    self.global_step = int(step_str)
                    if self.is_main_process:
                        print(f"  ⚠️  Inferred global_step={self.global_step} from directory name")
            except:
                pass

        # 2. [DeepSpeed] Load optimizer and scheduler states.
        # This also attempts to load model weights, but key mismatches may leave incorrect values.
        # Reload the weights manually below.
        latest_step_dir = self._select_latest_deepspeed_step_dir(checkpoint_path)
        checkpoint_world_size = self._infer_deepspeed_checkpoint_world_size(latest_step_dir)
        optimizer_state_loaded = False

        if self.is_main_process and latest_step_dir is not None:
            print(f"  📦 DeepSpeed step dir: {latest_step_dir}")
            if checkpoint_world_size is not None:
                print(f"  📦 Checkpoint shard world size: {checkpoint_world_size}")

        if self.use_deepspeed and self.model_engine is not None:
            if checkpoint_world_size is not None and checkpoint_world_size != self.world_size:
                if self.is_main_process:
                    print(
                        f"  ⚠️  DeepSpeed checkpoint was saved with world_size={checkpoint_world_size}, "
                        f"but current run uses world_size={self.world_size}"
                    )
                    print(f"     Skipping optimizer/scheduler restore because ZeRO shard shapes are not compatible")
                    print(f"     Training will resume model weights only with a fresh optimizer/scheduler")
            else:
                if self.is_main_process:
                    print(f"  🔄 Calling model_engine.load_checkpoint()...")

                try:
                    load_path = str(checkpoint_path)
                    tag = latest_step_dir.name if latest_step_dir is not None else None
                    # load_checkpoint returns (load_path, client_state).
                    _, client_state = self.model_engine.load_checkpoint(load_path, tag=tag)
                    optimizer_state_loaded = True

                    if self.is_main_process:
                        print(f"  ✓ DeepSpeed load_checkpoint completed (Optimizer/Scheduler loaded)")

                    # If training_state was not found earlier, try client_state.
                    if client_state and (not state_file.exists() or self.global_step == 0):
                        self.global_step = client_state.get("global_step", self.global_step)
                        self.best_loss = client_state.get("best_loss", self.best_loss)
                        if self.is_main_process:
                            print(f"  ✓ Loaded state from DeepSpeed client_state: step={self.global_step}")

                except Exception as e:
                    if self.is_main_process:
                        print(f"  ❌ DeepSpeed load_checkpoint failed: {e}")
                        print(f"     Falling back to fresh optimizer/scheduler and manual model weight restore")

        # 3. Restore the Stage 2 projection_head.
        self._load_stage2_projection_head(checkpoint_path)

        # 4. Manually load Stage 2 model weights.
        # Follow evaluate.py to handle key mismatches and sharded ZeRO checkpoints.
        if self.is_main_process:
            print(f"  🔧 Manually loading Stage 2 weights (fixing key mismatches / ZeRO shards)...")

        try:
            self._manual_load_stage2_mllm_weights(checkpoint_path)
        except Exception as e:
            if self.is_main_process:
                print(f"  ❌ Manual weight loading failed: {e}")
                import traceback
                traceback.print_exc()

        if self.is_main_process and not optimizer_state_loaded:
            print("  ℹ️  Optimizer/scheduler state was not restored; continuing with freshly initialized states")
                
        # Synchronize.
        if self.use_deepspeed:
            torch.distributed.barrier()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    config = _coerce_numeric_config_scalars(config)
    return normalize_config_paths(config)


def main():
    parser = argparse.ArgumentParser(description="Train CoT Compressor")
    parser.add_argument("--config", type=str, default="configs/stage1.yaml", help="Config file path")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name (override config)")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size (override config)")
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=None,
        help="Gradient accumulation steps (override config)",
    )
    parser.add_argument("--num_epochs", type=int, default=None, help="Number of epochs (override config)")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (override config)")
    parser.add_argument("--deepspeed_config", type=str, default=None, help="DeepSpeed config file path")
    parser.add_argument(
        "--save_interval", type=int, default=None, help="Save checkpoint every N steps (override config)"
    )
    parser.add_argument(
        "--stage1_checkpoint",
        type=str,
        default=None,
        help="Stage 1 checkpoint path (override logging.stage1_checkpoint)",
    )
    parser.add_argument(
        "--kie_key_subset_aug",
        type=str,
        default=None,
        help="Enable KIE key-subset prompt augmentation (true/false, override config)",
    )
    parser.add_argument(
        "--kie_key_subset_aug_prob",
        type=float,
        default=None,
        help="KIE key-subset augmentation probability (override config)",
    )
    parser.add_argument(
        "--kie_key_subset_aug_min_keys",
        type=int,
        default=None,
        help="Minimum sampled KIE keys for prompt augmentation (override config)",
    )
    parser.add_argument(
        "--kie_key_subset_aug_max_keys",
        type=int,
        default=None,
        help="Maximum sampled KIE keys for prompt augmentation (override config)",
    )
    parser.add_argument(
        "--kie_key_subset_aug_exclude_keys",
        type=str,
        default=None,
        help="Comma-separated or JSON-list KIE keys excluded from prompt augmentation (override config)",
    )
    parser.add_argument(
        "--kie_key_subset_aug_prompt_prefix",
        type=str,
        default=None,
        help="Prompt prefix for KIE key-subset augmentation (override config)",
    )
    parser.add_argument(
        "--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint directory to resume training from"
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default=None,
        help=(
            "Run directory suffix. Defaults to "
            "stage1-<stage1-version>__<YYYYmmdd-HHMMSS>."
        ),
    )
    parser.add_argument(
        "--run_timestamp",
        type=str,
        default=None,
        help="Shared run timestamp in YYYYmmdd-HHMMSS format.",
    )
    parser.add_argument(
        "--disable_run_subdir",
        action="store_true",
        help="Keep legacy output directories without a per-run subdirectory.",
    )

    # DeepSpeed and distributed-training arguments are passed automatically by DeepSpeed.
    # Use parse_known_args to ignore unknown arguments passed by DeepSpeed.
    parser.add_argument(
        "--local_rank", type=int, default=-1, help="Local rank for distributed training (set by DeepSpeed)"
    )

    # Use parse_known_args to handle additional arguments from DeepSpeed.
    args, unknown_args = parser.parse_known_args()

    # Warn about unknown arguments without raising an error.
    if unknown_args:
        if any("local_rank" in arg or "local-rank" in arg for arg in unknown_args):
            # Ignore the local_rank argument passed by DeepSpeed.
            pass
        else:
            print(f"Warning: Unknown arguments ignored: {unknown_args}")

    # If DeepSpeed is enabled, use the path in the configuration file.
    if args.deepspeed_config is None:
        args.deepspeed_config = None  # Trainer reads this from config.

    # Load the configuration.
    config = load_config(args.config)

    # Apply command-line overrides.
    if args.dataset:
        config["data"]["dataset_name"] = args.dataset
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.gradient_accumulation_steps:
        config["training"]["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    if args.num_epochs:
        config["training"]["num_epochs"] = args.num_epochs
    if args.lr:
        config["training"]["learning_rate"] = args.lr
    if args.save_interval:
        config["logging"]["save_interval"] = args.save_interval
    if args.stage1_checkpoint:
        config.setdefault("logging", {})["stage1_checkpoint"] = args.stage1_checkpoint
    if args.kie_key_subset_aug is not None:
        config.setdefault("data", {})["kie_key_subset_aug"] = _as_bool(args.kie_key_subset_aug)
    if args.kie_key_subset_aug_prob is not None:
        config.setdefault("data", {})["kie_key_subset_aug_prob"] = args.kie_key_subset_aug_prob
    if args.kie_key_subset_aug_min_keys is not None:
        config.setdefault("data", {})["kie_key_subset_aug_min_keys"] = args.kie_key_subset_aug_min_keys
    if args.kie_key_subset_aug_max_keys is not None:
        config.setdefault("data", {})["kie_key_subset_aug_max_keys"] = args.kie_key_subset_aug_max_keys
    if args.kie_key_subset_aug_exclude_keys is not None:
        config.setdefault("data", {})["kie_key_subset_aug_exclude_keys"] = _as_list(args.kie_key_subset_aug_exclude_keys)
    if args.kie_key_subset_aug_prompt_prefix is not None:
        config.setdefault("data", {})["kie_key_subset_aug_prompt_prefix"] = args.kie_key_subset_aug_prompt_prefix

    stage1_checkpoint = config.get("logging", {}).get("stage1_checkpoint")
    config = configure_run_output_dirs(
        config,
        stage1_checkpoint=stage1_checkpoint,
        run_id=args.run_id,
        run_timestamp=args.run_timestamp,
        resume_from_checkpoint=args.resume_from_checkpoint,
        disable_run_subdir=args.disable_run_subdir,
    )

    # Set the random seed.
    torch.manual_seed(config["misc"]["seed"])
    np.random.seed(config["misc"]["seed"])

    # Determine the DeepSpeed configuration file path.
    deepspeed_config_path = args.deepspeed_config
    if deepspeed_config_path is None:
        deepspeed_config_path = config.get("deepspeed", {}).get("config_file", None)

    # Print the configuration.
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if local_rank <= 0:  # Print only on the main process or in single-GPU mode.
        print("=" * 80)
        print("Configuration")
        print("=" * 80)
        print(f"Dataset: {config['data']['dataset_name']}")
        print(f"Batch size: {config['training']['batch_size']}")
        print(f"Gradient accumulation steps: {config['training'].get('gradient_accumulation_steps', 1)}")
        print(f"Num epochs: {config['training']['num_epochs']}")
        print(f"Learning rate: {config['training']['learning_rate']}")
        print(f"Save interval: {config['logging']['save_interval']} steps")
        print(f"Run ID: {config.get('run', {}).get('run_id') or '<legacy output dirs>'}")
        print(f"Stage 1 version: {config.get('run', {}).get('stage1_version')}")
        print(f"Checkpoint directory: {config['logging']['checkpoint_dir']}")
        print(f"Log directory: {config['logging']['log_dir']}")
        print(f"KIE key-subset aug: {config.get('data', {}).get('kie_key_subset_aug', False)}")
        if config.get("data", {}).get("kie_key_subset_aug", False):
            print(f"KIE key-subset aug prob: {config['data'].get('kie_key_subset_aug_prob', 1.0)}")
            print(
                "KIE key-subset aug keys: "
                f"{config['data'].get('kie_key_subset_aug_min_keys', 3)}-"
                f"{config['data'].get('kie_key_subset_aug_max_keys', 8)}"
            )
        print(f"Local rank: {local_rank}")
        print(f"DeepSpeed config: {deepspeed_config_path}")
        print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
        print("=" * 80)

    # Train the model.
    trainer = Trainer(config, deepspeed_config_path=deepspeed_config_path)
    
    # Load the resume checkpoint if a path was provided.
    if args.resume_from_checkpoint:
        trainer.load_checkpoint(args.resume_from_checkpoint)
    
    trainer.train()


if __name__ == "__main__":
    main()
