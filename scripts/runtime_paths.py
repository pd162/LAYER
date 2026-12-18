# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
from __future__ import annotations

import copy
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


ROOT_DIR = Path(__file__).resolve().parent.parent
_RUN_COMPONENT_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
_TIMESTAMP_PATTERN = re.compile(r"^\d{8}-\d{6}$")
_RUN_ID_PATTERN = re.compile(r"^stage1-[A-Za-z0-9._-]+__\d{8}-\d{6}$")


def resolve_repo_path(raw_path: Optional[str]) -> Optional[str]:
    """Resolve an explicitly configured local path relative to the release root.

    Model weights must be downloaded locally. No sibling-project discovery or
    private storage aliases are used in the supplementary release.
    """
    if raw_path is None:
        return None
    value = str(raw_path).strip()
    if not value:
        return value
    path = Path(os.path.expandvars(value)).expanduser()
    return str(path.resolve() if path.is_absolute() else (ROOT_DIR / path).resolve())


def _maybe_override(env_name: str, current_value: Optional[str]) -> Optional[str]:
    override = os.environ.get(env_name)
    if override and override.strip():
        return override.strip()
    return current_value


def _sanitize_run_component(value: str, fallback: str) -> str:
    component = _RUN_COMPONENT_PATTERN.sub("-", str(value).strip()).strip("-._")
    return component or fallback


def describe_stage1_version(stage1_checkpoint: Optional[str]) -> str:
    if not stage1_checkpoint:
        return "init"

    checkpoint_path = Path(str(stage1_checkpoint).rstrip("/"))
    checkpoint_name = _sanitize_run_component(checkpoint_path.name, "checkpoint")
    parent_name = _sanitize_run_component(checkpoint_path.parent.name, "stage1")
    if checkpoint_name.startswith("checkpoint_") or checkpoint_name == "best_model":
        if _RUN_ID_PATTERN.fullmatch(parent_name):
            experiment_name = _sanitize_run_component(
                checkpoint_path.parent.parent.name,
                "stage1",
            )
            source_timestamp = parent_name.rsplit("__", 1)[-1]
            return f"{experiment_name}-{checkpoint_name}-src{source_timestamp}"
        return f"{parent_name}-{checkpoint_name}"
    return checkpoint_name


def build_run_id(
    stage1_checkpoint: Optional[str],
    *,
    run_id: Optional[str] = None,
    run_timestamp: Optional[str] = None,
) -> tuple[str, str, str]:
    requested_run_id = run_id or os.environ.get("ROT_RUN_ID")
    stage1_version = describe_stage1_version(stage1_checkpoint)

    if requested_run_id:
        normalized_run_id = _sanitize_run_component(requested_run_id, "run")
        timestamp = run_timestamp or os.environ.get("ROT_RUN_TIMESTAMP") or "manual"
        return normalized_run_id, stage1_version, timestamp

    timestamp = run_timestamp or os.environ.get("ROT_RUN_TIMESTAMP")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not timestamp and world_size > 1:
        raise ValueError(
            "Distributed training requires a shared ROT_RUN_TIMESTAMP. "
            "Use a repository launcher or export ROT_RUN_TIMESTAMP=$(date +%Y%m%d-%H%M%S)."
        )
    timestamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    if not _TIMESTAMP_PATTERN.fullmatch(timestamp):
        raise ValueError(
            f"Invalid run timestamp {timestamp!r}; expected YYYYmmdd-HHMMSS, "
            "for example 20000101-000000."
        )

    return f"stage1-{stage1_version}__{timestamp}", stage1_version, timestamp


def _append_run_id(base_dir: str, run_id: str) -> str:
    path = Path(base_dir)
    if path.name == run_id:
        return str(path)
    return str(path / run_id)


def _resume_output_root(resume_from_checkpoint: str) -> Path:
    checkpoint_path = Path(resume_from_checkpoint)
    if checkpoint_path.name.startswith("checkpoint_") or checkpoint_path.name == "best_model":
        return checkpoint_path.parent
    return checkpoint_path


def _matching_log_root(checkpoint_root: Path, configured_log_dir: str) -> Path:
    parts = list(checkpoint_root.parts)
    if "checkpoints" in parts:
        index = len(parts) - 1 - parts[::-1].index("checkpoints")
        parts[index] = "logs"
        return Path(*parts)

    configured_path = Path(configured_log_dir)
    return configured_path.parent / checkpoint_root.name


def configure_run_output_dirs(
    config: Dict[str, Any],
    *,
    stage1_checkpoint: Optional[str],
    run_id: Optional[str] = None,
    run_timestamp: Optional[str] = None,
    resume_from_checkpoint: Optional[str] = None,
    disable_run_subdir: bool = False,
) -> Dict[str, Any]:
    cfg = copy.deepcopy(config)
    logging_cfg = cfg.setdefault("logging", {})
    data_cfg = cfg.setdefault("data", {})

    disabled_by_env = os.environ.get("ROT_DISABLE_RUN_SUBDIR", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    if disable_run_subdir or disabled_by_env:
        cfg["run"] = {
            "run_id": None,
            "run_timestamp": None,
            "stage1_version": describe_stage1_version(stage1_checkpoint),
            "stage1_checkpoint": stage1_checkpoint,
            "run_subdir_enabled": False,
        }
        return cfg

    stage1_version = describe_stage1_version(stage1_checkpoint)
    resolved_run_id = ""
    resolved_timestamp = ""

    checkpoint_dir = logging_cfg.get("checkpoint_dir")
    log_dir = logging_cfg.get("log_dir")
    if not checkpoint_dir or not log_dir:
        raise ValueError("Both logging.checkpoint_dir and logging.log_dir are required.")

    if resume_from_checkpoint:
        resume_root = _resume_output_root(resume_from_checkpoint)
        if _RUN_ID_PATTERN.fullmatch(resume_root.name):
            resolved_run_id = resume_root.name
            resolved_timestamp = resume_root.name.rsplit("__", 1)[-1]
            logging_cfg["checkpoint_dir"] = str(resume_root)
            logging_cfg["log_dir"] = str(_matching_log_root(resume_root, log_dir))
        else:
            logging_cfg["checkpoint_dir"] = str(resume_root)
            logging_cfg["log_dir"] = str(_matching_log_root(resume_root, log_dir))
            resolved_run_id = resume_root.name
            resolved_timestamp = "legacy-resume"
    else:
        resolved_run_id, stage1_version, resolved_timestamp = build_run_id(
            stage1_checkpoint,
            run_id=run_id,
            run_timestamp=run_timestamp,
        )
        logging_cfg["checkpoint_dir"] = _append_run_id(checkpoint_dir, resolved_run_id)
        logging_cfg["log_dir"] = _append_run_id(log_dir, resolved_run_id)

    if data_cfg.get("save_rendered_images") and data_cfg.get("rendered_images_dir"):
        data_cfg["rendered_images_dir"] = _append_run_id(
            data_cfg["rendered_images_dir"],
            resolved_run_id,
        )

    cfg["run"] = {
        "run_id": resolved_run_id,
        "run_timestamp": resolved_timestamp,
        "stage1_version": stage1_version,
        "stage1_checkpoint": stage1_checkpoint,
        "resuming": bool(resume_from_checkpoint),
        "run_subdir_enabled": True,
        "checkpoint_dir": logging_cfg["checkpoint_dir"],
        "log_dir": logging_cfg["log_dir"],
    }
    return cfg


def normalize_config_paths(config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(config)

    data_cfg = cfg.setdefault("data", {})
    data_cfg["processed_dir"] = resolve_repo_path(data_cfg.get("processed_dir", "data")) or data_cfg.get(
        "processed_dir", "data"
    )
    for key, env_name in [
        ("train_file", "ROT_TRAIN_FILE"),
        ("test_file", "ROT_TEST_FILE"),
        ("cache_dir", "ROT_CACHE_DIR"),
        ("rendered_images_dir", "ROT_RENDERED_IMAGES_DIR"),
    ]:
        value = _maybe_override(env_name, data_cfg.get(key))
        if value is not None:
            data_cfg[key] = resolve_repo_path(value)

    for section_name, env_name in [("llm_model", "ROT_LLM_MODEL_PATH"), ("ocr_model", "ROT_OCR_MODEL_PATH")]:
        section = cfg.setdefault(section_name, {})
        value = _maybe_override(env_name, section.get("model_path"))
        if value is not None:
            section["model_path"] = resolve_repo_path(value)

    logging_cfg = cfg.setdefault("logging", {})
    for key, env_name in [
        ("log_dir", "ROT_LOG_DIR"),
        ("checkpoint_dir", "ROT_CHECKPOINT_DIR"),
        ("stage1_checkpoint", "ROT_STAGE1_CHECKPOINT"),
    ]:
        value = _maybe_override(env_name, logging_cfg.get(key))
        if value is not None:
            logging_cfg[key] = resolve_repo_path(value)

    deepspeed_cfg = cfg.setdefault("deepspeed", {})
    if deepspeed_cfg.get("config_file") is not None:
        deepspeed_cfg["config_file"] = resolve_repo_path(deepspeed_cfg.get("config_file"))

    return cfg
