"""CoDI training entry point.

Trains a strategy-generation model using the CoDI reward:
    R = R_EIR × (1 + β · R_ICR)

Two training modes (set via --training-mode):
  codi      — Decoupled: a separate, frozen Answer Solver evaluates quality.
  codi_e2e  — Ablation: the strategy model is reused as the Answer Solver.

Usage:
    bash scripts/train.sh                  # paper main experiment
    bash scripts/run_main.sh               # fully explicit paper command
    python train.py --help                 # see all CLI options
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, cast

import agentlightning as agl

from .agent import StrategyGenerationAgent, StrategyGenerationTask
from .config import StrategyConfig, get_verl_config
from .dataset import (
    build_train_dataset_balanced,
    build_train_dataset_exhaustive,
    build_val_dataset,
    load_dataset_from_file,
)
from .prompt import list_versions as list_prompt_versions
from .reward import list_reward_versions
from .utils.seed import set_seed

logger = logging.getLogger(__name__)


# ---- Experiment setup helpers ---- #


def _setup_experiment(
    checkpoint_dir: str,
    resume_from_checkpoint: bool,
    resume_from_path: Optional[str],
) -> Tuple[str, str]:
    """Determine experiment ID and checkpoint directory.

    Args:
        checkpoint_dir: Base checkpoint directory (absolute path).
        resume_from_checkpoint: Auto-resume from latest checkpoint.
        resume_from_path: Resume from a specific checkpoint path.

    Returns:
        (experiment_id, resolved_checkpoint_dir)
    """
    if not resume_from_checkpoint and resume_from_path is None:
        experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        resolved_dir = os.path.join(checkpoint_dir, experiment_id)
        os.makedirs(resolved_dir, exist_ok=True)
        logger.info("New experiment: %s", experiment_id)
        return experiment_id, resolved_dir

    experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if resume_from_path:
        parts = os.path.normpath(os.path.abspath(resume_from_path)).split(os.sep)
        for part in parts:
            if len(part) == 15 and part[8] == "_" and part[:8].isdigit() and part[9:].isdigit():
                experiment_id = part
                break
    resolved_dir = os.path.join(checkpoint_dir, experiment_id)
    os.makedirs(resolved_dir, exist_ok=True)
    logger.info("Resuming experiment: %s", experiment_id)
    return experiment_id, resolved_dir


def _setup_file_logging(checkpoint_dir: str, experiment_id: str, log_level: str) -> str:
    """Set up file-based logging under the checkpoint directory.

    Args:
        checkpoint_dir: Resolved checkpoint directory.
        experiment_id: Current experiment identifier.
        log_level: Logging level string (e.g. "INFO").

    Returns:
        Path to the created log file.
    """
    log_dir = os.path.join(checkpoint_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"train_{experiment_id}.log")
    agl.setup_logging(
        log_level,
        files={
            "agentlightning": log_file,
            "codi": log_file,
        },
    )
    logger.info("Log file: %s", log_file)
    return log_file


def _save_training_config(
    checkpoint_dir: str, experiment_id: str, config_dict: dict
) -> None:
    """Persist the training configuration to a JSON file.

    Args:
        checkpoint_dir: Resolved checkpoint directory.
        experiment_id: Current experiment identifier.
        config_dict: Serializable training configuration.
    """
    cfg_dir = os.path.join(checkpoint_dir, "training_configs")
    os.makedirs(cfg_dir, exist_ok=True)
    cfg_file = os.path.join(cfg_dir, f"config_{experiment_id}.json")
    try:
        with open(cfg_file, "w", encoding="utf-8") as fh:
            json.dump(config_dict, fh, ensure_ascii=False, indent=2)
        logger.info("Config saved: %s", cfg_file)
    except Exception as exc:
        logger.warning("Failed to save config: %s", exc)


def _load_baseline_cache(path: str) -> dict[str, float]:
    """Load a baseline cache JSON file.

    Args:
        path: Path to the JSON file (may be empty string).

    Returns:
        Dict mapping problem_key -> baseline accuracy, or {} if path is empty.
    """
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            cache = json.load(fh)
        logger.info("Loaded baseline cache: %d entries from %s", len(cache), path)
        return cache
    except Exception as exc:
        logger.warning("Failed to load baseline cache (%s): %s", path, exc)
        return {}


def _persist_baseline_cache(cache: dict[str, float], path: str) -> None:
    """Write updated baseline cache back to disk after training.

    Args:
        cache: Updated cache dict (modified in-place by EMA updates).
        path: Destination file path.
    """
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, ensure_ascii=False)
        logger.info("Baseline cache persisted: %d entries → %s", len(cache), path)
    except Exception as exc:
        logger.warning("Failed to persist baseline cache: %s", exc)


def _build_train_dataset(
    train_dir: str,
    train_sampling_mode: str,
    fewshot_min: int,
    fewshot_max: int,
    num_train_samples: int,
    train_new_problems_per_sample: int,
    eval_problems_per_subtask: int,
    baseline_cache: dict[str, float],
    filter_to_baseline_cache: bool,
    seed: int = 42,
) -> list[dict]:
    """Build the training dataset from data directory.

    Args:
        train_dir: Full path to training data directory.
        train_sampling_mode: "per_subtask_exhaustive" or "problem_type_balanced".
        fewshot_min: Minimum few-shot examples per sample.
        fewshot_max: Maximum few-shot examples per sample.
        num_train_samples: Target number of samples (balanced mode only).
        train_new_problems_per_sample: k new problems per batch (exhaustive mode).
        eval_problems_per_subtask: Sibling eval problems per sample.
        baseline_cache: Pre-loaded baseline cache (for filtering).
        filter_to_baseline_cache: When True, drop examples not in baseline cache.
        seed: Random seed.

    Returns:
        List of training sample dicts.
    """
    if train_sampling_mode == "per_subtask_exhaustive":
        cache_arg = baseline_cache if filter_to_baseline_cache else None
        return build_train_dataset_exhaustive(
            data_dir=train_dir,
            fewshot_n=fewshot_min,
            new_problems_per_sample=train_new_problems_per_sample,
            seed=seed,
            baseline_cache=cache_arg,
        )
    return build_train_dataset_balanced(
        data_dir=train_dir,
        fewshot_min=fewshot_min,
        fewshot_max=fewshot_max,
        num_samples=num_train_samples,
        seed=seed,
        eval_problems_per_subtask=eval_problems_per_subtask,
    )


def _build_val_datasets(
    val_root: str,
    validation_subdirs: list[str],
    val_sampling_mode: str,
    fewshot_min: int,
    fewshot_max: int,
    val_samples_per_subtask: int,
    num_val_samples: int,
    val_sampling_seed: int,
) -> list[dict]:
    """Build and concatenate validation datasets.

    Args:
        val_root: Root directory containing validation subdirectories.
        validation_subdirs: List of subdirectory names (e.g. ["test-bbh"]).
        val_sampling_mode: "per_subtask_fixed" or "problem_type_balanced".
        fewshot_min: Minimum few-shot examples.
        fewshot_max: Maximum few-shot examples.
        val_samples_per_subtask: Samples per subtask (per_subtask_fixed mode).
        num_val_samples: Target samples (balanced mode).
        val_sampling_seed: Random seed.

    Returns:
        Concatenated list of validation samples.
    """
    val_datasets = []
    for idx, subdir in enumerate(validation_subdirs):
        val_dir = os.path.join(val_root, subdir)
        logger.info("Loading val set %d/%d: %s", idx + 1, len(validation_subdirs), subdir)
        if val_sampling_mode == "per_subtask_fixed":
            vds = build_val_dataset(
                data_dir=val_dir,
                fewshot_min=fewshot_min,
                fewshot_max=fewshot_max,
                samples_per_subtask=val_samples_per_subtask,
                seed=val_sampling_seed,
            )
        else:
            vds = build_train_dataset_balanced(
                data_dir=val_dir,
                fewshot_min=fewshot_min,
                fewshot_max=fewshot_max,
                num_samples=num_val_samples,
                seed=43 + idx,
            )
        val_datasets.append(vds)
        logger.info("  %s: %d samples", subdir, len(vds))
    return list(itertools.chain.from_iterable(val_datasets))


def _validate_dataset(dataset: list[dict], label: str) -> None:
    """Assert required fields are present in every dataset sample.

    Args:
        dataset: List of sample dicts.
        label: Human-readable name for error messages (e.g. "train").

    Raises:
        ValueError: If any sample is missing required fields.
    """
    for idx, sample in enumerate(dataset):
        for field in ("examples", "problem", "ground_truth", "ground_truths"):
            if not sample.get(field):
                raise ValueError(f"{label} sample {idx} missing field: {field!r}")
    logger.info("Dataset validation passed: %s (%d samples)", label, len(dataset))


# ---- Validation output helpers ---- #


def _merge_remaining_validation_files(validation_output_dir: str) -> None:
    """Merge any un-merged per-worker validation output files."""
    if not os.path.isdir(validation_output_dir):
        return

    worker_files = glob.glob(
        os.path.join(validation_output_dir, "**", "validation_step*_worker*.json"),
        recursive=True,
    )
    step_pattern = re.compile(r"validation_step(\d+)_worker")
    steps: set[int] = set()
    for wf in worker_files:
        match = step_pattern.search(os.path.basename(wf))
        if match:
            steps.add(int(match.group(1)))

    for step in sorted(steps):
        merged_path = os.path.join(validation_output_dir, f"validation_global_step{step}.json")
        if os.path.exists(merged_path):
            continue
        pattern = os.path.join(validation_output_dir, "**", f"validation_step{step}_worker*.json")
        wfiles = sorted(glob.glob(pattern, recursive=True))
        all_outputs: list[dict] = []
        for wf in wfiles:
            try:
                with open(wf, encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, list):
                    all_outputs.extend(data)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", wf, exc)
        if all_outputs:
            try:
                with open(merged_path, "w", encoding="utf-8") as fh:
                    json.dump(all_outputs, fh, ensure_ascii=False, indent=2)
                logger.info("Merged %d outputs → %s", len(all_outputs), merged_path)
            except Exception as exc:
                logger.error("Merge failed for %s: %s", merged_path, exc)


def _count_validation_rows(saved_path: str) -> int:
    """Return the number of rows in a saved validation JSON list file."""
    try:
        with open(saved_path, encoding="utf-8") as fh:
            rows = json.load(fh)
        return len(rows) if isinstance(rows, list) else 0
    except Exception:
        return 0


def _summarize_validation_outputs(saved_path: str) -> None:
    """Print accuracy summary from a saved validation outputs file."""
    try:
        with open(saved_path, encoding="utf-8") as fh:
            rows = json.load(fh)
    except Exception as exc:
        logger.warning("Failed to load validation outputs for summary: %s", exc)
        return

    if not isinstance(rows, list) or not rows:
        return

    soft_scores: list[float] = []
    hard_scores: list[float] = []
    by_split_soft: dict[str, list[float]] = {}
    by_split_hard: dict[str, list[float]] = {}

    for item in rows:
        if not isinstance(item, dict):
            continue
        reward = item.get("reward", {})
        if not isinstance(reward, dict):
            continue
        task_meta = item.get("input", {}).get("task_meta", {})
        split = str(task_meta.get("validation_split", "unknown")) if isinstance(task_meta, dict) else "unknown"

        correctness = reward.get("correctness")
        if correctness is not None:
            try:
                s = float(correctness)
                soft_scores.append(s)
                by_split_soft.setdefault(split, []).append(s)
            except Exception:
                pass

        hard_correct = reward.get("hard_correct")
        if hard_correct is not None:
            try:
                h = float(hard_correct)
                hard_scores.append(h)
                by_split_hard.setdefault(split, []).append(h)
            except Exception:
                pass

    def _mean(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    logger.info("=" * 80)
    logger.info("Validation summary: %s", saved_path)
    if soft_scores:
        logger.info("Acc_soft(all): %.4f  (n=%d)", _mean(soft_scores), len(soft_scores))
    if hard_scores:
        logger.info("Acc_hard(all): %.4f  (n=%d)", _mean(hard_scores), len(hard_scores))
    for split_name in sorted(set(list(by_split_soft) + list(by_split_hard))):
        soft = by_split_soft.get(split_name, [])
        hard = by_split_hard.get(split_name, [])
        logger.info(
            "  %-20s acc_soft=%.4f  acc_hard=%.4f  n=%d",
            split_name,
            _mean(soft),
            _mean(hard),
            max(len(soft), len(hard)),
        )
    logger.info("=" * 80)


def _recover_validation_outputs_from_rollout_traces(
    *,
    rollout_traces_file: str,
    validation_output_dir: str,
    step: int = 0,
) -> Optional[str]:
    """Recover validation outputs from rollout traces when flush did not happen."""
    if not os.path.isfile(rollout_traces_file):
        return None

    recovered: list[dict] = []
    try:
        with open(rollout_traces_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if isinstance(row, dict) and str(row.get("mode", "")) != "train":
                    recovered.append(row)
    except Exception as exc:
        logger.warning("Failed to read rollout traces for recovery: %s", exc)
        return None

    if not recovered:
        return None

    os.makedirs(validation_output_dir, exist_ok=True)
    out_path = os.path.join(validation_output_dir, f"validation_global_step{step}.json")
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(recovered, fh, ensure_ascii=False, indent=2)
        logger.warning("Recovered %d validation rows from traces → %s", len(recovered), out_path)
        return out_path
    except Exception as exc:
        logger.warning("Failed to write recovered validation outputs: %s", exc)
        return None


# ---- Main train function ---- #


def train(
    *,
    data_base_path: str,
    val_data_base_path: str,
    train_subdir: str,
    val_subdir: str,
    val_subdirs: list[str] | None = None,
    model_path: str,
    fewshot_min: int,
    fewshot_max: int,
    num_train_samples: int,
    num_val_samples: int,
    val_sampling_mode: str,
    val_samples_per_subtask: int,
    val_sampling_seed: int,
    val_batch_size: int,
    min_val_trace_ratio: float,
    min_val_trace_count: int,
    min_val_first_batch_ratio: float,
    n_runners: int,
    n_gpus: int,
    lora: bool,
    lora_rank: int,
    external_store_address: str,
    debug: bool,
    wandb_project: str,
    wandb_experiment: str,
    checkpoint_dir: str,
    save_full_output: bool,
    resume_from_checkpoint: bool,
    resume_from_path: str | None,
    format_weight: float,
    scorer_weight: float,
    grounded_proxy_weight: float,
    reward_mode: str,
    grounded_proxy_k: int,
    eval_problems_per_subtask: int,
    correctness_weight: float,
    numeric_tolerance: float,
    f1_threshold: float,
    strategy_prompt_version: str,
    answer_prompt_version: str,
    reward_version: str,
    strategy_scorer_model_path: str,
    strategy_scorer_model_name: str,
    strategy_scorer_base_url: str,
    strategy_scoring_prompt_version: str,
    oc_four_dim_weights: Tuple[float, float, float, float] | None,
    strategy_scorer_timeout_sec: float,
    answer_model_path: str,
    answer_model_base_url: str,
    answer_model_name: str,
    use_strategy_for_answer: bool,
    skip_strategy_generation: bool,
    answer_temperature: float | None,
    val_answer_temperature: float | None,
    use_hard_correctness_metric: bool,
    strategy_no_think: bool,
    strategy_repetition_penalty: float | None,
    answer_no_think: bool,
    answer_max_tokens: int | None,
    answer_request_retries: int,
    answer_retry_delay_sec: float,
    answer_fallback_rollout_on_failure: bool,
    train_dataset_json: str,
    val_only: bool,
    ppo_mini_batch_size: int | None = None,
    ppo_micro_batch_size_per_gpu: int | None = None,
    baseline_cache_path: str = "",
    train_sampling_mode: str = "per_subtask_exhaustive",
    train_new_problems_per_sample: int = 1,
    beta: float = 0.5,
    eir_k: float = 10.0,
    alpha_up: float = 0.7,
    alpha_down: float = 0.3,
    ema_gamma: float = 0.9,
    train_batch_size: Optional[int] = None,
    total_epochs: Optional[int] = None,
    test_freq: Optional[int] = None,
    save_freq: Optional[int] = None,
    filter_to_baseline_cache: bool = False,
    seed: int = 42,
) -> None:
    """Train the CoDI strategy generation model.

    All hyperparameters are passed explicitly — no hardcoded defaults inside.
    """
    set_seed(seed)

    original_checkpoint_dir = os.path.abspath(checkpoint_dir)
    log_level = "DEBUG" if debug else "INFO"
    agl.setup_logging(log_level)

    logger.info("=" * 80)
    logger.info("CoDI Strategy Generation Training")
    logger.info("=" * 80)
    logger.info("Started at %s", datetime.now().isoformat())
    logger.info("Checkpoint dir: %s", original_checkpoint_dir)

    # Ray cleanup
    try:
        import ray  # type: ignore
        if ray.is_initialized():
            ray.shutdown()
        os.system("ray stop > /dev/null 2>&1")
    except Exception as exc:
        logger.debug("Ray cleanup: %s", exc)

    if not external_store_address:
        if not (os.environ.get("AGL_SERVER_PORT") or "").strip():
            os.environ["AGL_SERVER_PORT"] = "4748"
        logger.info("Lightning Store port: %s", os.environ["AGL_SERVER_PORT"])

    # Validate parameters
    if val_sampling_mode == "per_subtask_fixed" and val_samples_per_subtask <= 0:
        raise ValueError("val_samples_per_subtask must be > 0 in per_subtask_fixed mode")
    if not (0.0 <= min_val_trace_ratio <= 1.0):
        raise ValueError("min_val_trace_ratio must be in [0, 1]")

    # Data paths
    train_dir = os.path.join(data_base_path, train_subdir)
    val_root = (val_data_base_path or "").strip() or data_base_path
    validation_subdirs = val_subdirs if val_subdirs else [val_subdir]
    logger.info("Train dir: %s", train_dir)
    logger.info("Val root: %s", val_root)
    logger.info("Val sets: %s", validation_subdirs)

    # Experiment ID and file logging
    experiment_id, checkpoint_dir = _setup_experiment(
        original_checkpoint_dir, resume_from_checkpoint, resume_from_path
    )
    log_file = _setup_file_logging(checkpoint_dir, experiment_id, log_level)
    logger.info("Log file: %s", log_file)

    # Save config
    if not resume_from_checkpoint and resume_from_path is None:
        _save_training_config(
            checkpoint_dir,
            experiment_id,
            {
                "experiment_id": experiment_id,
                "timestamp": datetime.now().isoformat(),
                "model_path": model_path,
                "data_base_path": data_base_path,
                "train_subdir": train_subdir,
                "val_subdirs": validation_subdirs,
                "fewshot_min": fewshot_min,
                "fewshot_max": fewshot_max,
                "beta": beta,
                "eir_k": eir_k,
                "alpha_up": alpha_up,
                "alpha_down": alpha_down,
                "ema_gamma": ema_gamma,
                "baseline_cache_path": baseline_cache_path,
                "reward_mode": reward_mode,
                "seed": seed,
            },
        )

    # Baseline cache (required for CoDI reward)
    baseline_cache = _load_baseline_cache(baseline_cache_path)

    # Datasets
    train_dataset: list[dict]
    if val_only:
        train_dataset = []
    else:
        logger.info("Building training dataset (mode=%s)...", train_sampling_mode)
        if train_dataset_json:
            train_dataset = load_dataset_from_file(train_dataset_json)
        else:
            train_dataset = _build_train_dataset(
                train_dir=train_dir,
                train_sampling_mode=train_sampling_mode,
                fewshot_min=fewshot_min,
                fewshot_max=fewshot_max,
                num_train_samples=num_train_samples,
                train_new_problems_per_sample=train_new_problems_per_sample,
                eval_problems_per_subtask=eval_problems_per_subtask,
                baseline_cache=baseline_cache,
                filter_to_baseline_cache=filter_to_baseline_cache,
                seed=seed,
            )
        logger.info("Training dataset: %d samples", len(train_dataset))

    logger.info("Building validation datasets...")
    val_dataset = _build_val_datasets(
        val_root=val_root,
        validation_subdirs=validation_subdirs,
        val_sampling_mode=val_sampling_mode,
        fewshot_min=fewshot_min,
        fewshot_max=fewshot_max,
        val_samples_per_subtask=val_samples_per_subtask,
        num_val_samples=num_val_samples,
        val_sampling_seed=val_sampling_seed,
    )
    logger.info("Validation dataset: %d samples", len(val_dataset))

    if val_only:
        if not val_dataset:
            raise ValueError("Validation dataset is empty in val_only mode.")
        # VERL requires a non-empty train dataset; inject a minimal placeholder.
        train_dataset = [
            {
                "problem_type": "__val_only_placeholder__",
                "examples": [
                    {"input": "1 + 1 = ?", "target": ["2"]},
                    {"input": "2 + 2 = ?", "target": ["4"]},
                    {"input": "3 + 3 = ?", "target": ["6"]},
                ],
                "num_shots": 3,
                "problem": "1 + 2 = ?",
                "ground_truth": "3",
                "ground_truths": ["3"],
                "task_meta": {"problem_type": "__val_only_placeholder__"},
                "source_problem_type": "__val_only_placeholder__",
            }
        ]

    _validate_dataset(train_dataset, "train")

    train_dataset = cast(agl.Dataset[StrategyGenerationTask], train_dataset)
    val_dataset = cast(agl.Dataset[StrategyGenerationTask], val_dataset)

    # VERL configuration
    config = get_verl_config(
        model_path,
        lora=lora,
        lora_rank=lora_rank,
        resume_from_checkpoint=resume_from_checkpoint,
        resume_from_path=resume_from_path,
        checkpoint_dir=checkpoint_dir,
        n_gpus=n_gpus,
    )
    if ppo_mini_batch_size is not None:
        config["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] = ppo_mini_batch_size
    if ppo_micro_batch_size_per_gpu is not None:
        config["actor_rollout_ref"]["actor"]["ppo_micro_batch_size_per_gpu"] = ppo_micro_batch_size_per_gpu
    if train_batch_size is not None:
        config["data"]["train_batch_size"] = train_batch_size
    if total_epochs is not None:
        config["trainer"]["total_epochs"] = total_epochs
    if test_freq is not None:
        config["trainer"]["test_freq"] = test_freq
    if save_freq is not None:
        config["trainer"]["save_freq"] = save_freq
    if val_only:
        config["trainer"]["val_only"] = True
        config["data"]["train_batch_size"] = 1
        config["data"]["filter_overlong_prompts"] = False
        config["data"]["val_batch_size"] = max(1, val_batch_size)
    config["trainer"]["project_name"] = wandb_project
    config["trainer"]["experiment_name"] = wandb_experiment
    config["trainer"]["default_local_dir"] = checkpoint_dir

    algorithm = agl.VERL(config)

    store: Optional[agl.LightningStore] = None
    if external_store_address:
        logger.info("External store: %s", external_store_address)
        store = agl.LightningStoreClient(external_store_address)

    rollout_traces_dir = os.path.join(checkpoint_dir, "rollout_traces")
    validation_output_dir = os.path.join(checkpoint_dir, "validation_outputs")
    agent_test_freq = config.get("trainer", {}).get("test_freq", 50)

    agent = StrategyGenerationAgent(
        save_full_output=save_full_output,
        rollout_traces_dir=rollout_traces_dir,
        validation_output_dir=validation_output_dir,
        experiment_id=experiment_id,
        test_freq=agent_test_freq,
        format_weight=format_weight,
        scorer_weight=scorer_weight,
        proxy_weight=grounded_proxy_weight,
        reward_mode=reward_mode,
        grounded_proxy_k=grounded_proxy_k,
        eval_problems_per_subtask=eval_problems_per_subtask,
        correctness_weight=correctness_weight,
        numeric_tolerance=numeric_tolerance,
        f1_threshold=f1_threshold,
        strategy_scorer_base_url=strategy_scorer_base_url,
        strategy_scorer_model=strategy_scorer_model_name or strategy_scorer_model_path,
        strategy_scoring_prompt_version=strategy_scoring_prompt_version,
        oc_four_dim_weights=oc_four_dim_weights,
        strategy_scorer_timeout_sec=strategy_scorer_timeout_sec,
        answer_model_base_url=answer_model_base_url,
        answer_model_name=answer_model_name or answer_model_path,
        use_strategy_for_answer=use_strategy_for_answer,
        skip_strategy_generation=skip_strategy_generation,
        answer_temperature=answer_temperature,
        val_answer_temperature=val_answer_temperature,
        use_hard_correctness_metric=use_hard_correctness_metric,
        strategy_no_think=strategy_no_think,
        strategy_repetition_penalty=strategy_repetition_penalty,
        answer_no_think=answer_no_think,
        answer_max_tokens=answer_max_tokens,
        answer_request_retries=answer_request_retries,
        answer_retry_delay_sec=answer_retry_delay_sec,
        answer_fallback_rollout_on_failure=answer_fallback_rollout_on_failure,
        strategy_prompt_version=strategy_prompt_version,
        answer_prompt_version=answer_prompt_version,
        reward_version=reward_version,
        baseline_cache=baseline_cache,
        ema_gamma=ema_gamma,
        beta=beta,
        eir_k=eir_k,
        alpha_up=alpha_up,
        alpha_down=alpha_down,
    )

    trainer = agl.Trainer(algorithm=algorithm, n_runners=n_runners, store=store)

    logger.info("Starting training...")
    logger.info("=" * 80)

    try:
        trainer.fit(agent, train_dataset=train_dataset, val_dataset=val_dataset)
    except Exception as exc:
        logger.error("Training failed: %s", exc, exc_info=True)
        raise
    finally:
        # Persist EMA-updated baseline cache so subsequent runs use fresh baselines.
        if baseline_cache_path and baseline_cache:
            _persist_baseline_cache(agent._baseline_cache, baseline_cache_path)

    if val_only:
        try:
            forced_saved = agent.save_validation_outputs(0)
            if forced_saved:
                logger.info("val_only final flush: %s", forced_saved)
        except Exception as exc:
            logger.warning("val_only final flush failed (non-fatal): %s", exc)

    _merge_remaining_validation_files(validation_output_dir)
    logger.info("Training completed!")


# ---- CLI ---- #


def _parse_oc_four_dim_weights(raw: str | None) -> Tuple[float, float, float, float] | None:
    """Parse 'wA,wB,wC,wD' for OC rubric aggregation; None if empty."""
    if raw is None or not str(raw).strip():
        return None
    parts = [p.strip() for p in str(raw).split(",")]
    if len(parts) != 4:
        raise ValueError(
            "--oc-four-dim-weights requires exactly four comma-separated floats, e.g. 0.3,0.3,0.3,0.1"
        )
    return tuple(float(p) for p in parts)  # type: ignore[return-value]


def main() -> None:
    """CLI entry point for CoDI training."""
    parser = argparse.ArgumentParser(
        description="CoDI strategy generation training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- Data ---- #
    parser.add_argument("--data-base-path", type=str, default="", help="Root data directory (required)")
    parser.add_argument("--val-data-base-path", type=str, default="", help="Root for validation subdirs; defaults to --data-base-path")
    parser.add_argument("--train-subdir", type=str, default=StrategyConfig.train_subdir)
    parser.add_argument("--train-dataset-json", type=str, default="", help="Pre-built JSON/JSONL training dataset (overrides train-subdir)")
    parser.add_argument("--val-subdir", type=str, default=StrategyConfig.val_subdir)
    parser.add_argument("--val-subdirs", type=str, nargs="+", default=None)

    # ---- Model ---- #
    parser.add_argument("--model-path", type=str, default="", help="Path to strategy model (required)")

    # ---- Few-shot ---- #
    parser.add_argument("--fewshot-min", type=int, default=StrategyConfig.fewshot_min)
    parser.add_argument("--fewshot-max", type=int, default=StrategyConfig.fewshot_max)

    # ---- Dataset sizes ---- #
    parser.add_argument("--num-train-samples", type=int, default=StrategyConfig.num_train_samples)
    parser.add_argument("--num-val-samples", type=int, default=StrategyConfig.num_val_samples)
    parser.add_argument(
        "--train-sampling-mode",
        type=str,
        choices=["problem_type_balanced", "per_subtask_exhaustive"],
        default="per_subtask_exhaustive",
    )
    parser.add_argument("--train-new-problems-per-sample", type=int, default=1, help="k new problems per few-shot batch (exhaustive mode)")
    parser.add_argument("--val-sampling-mode", type=str, choices=["problem_type_balanced", "per_subtask_fixed"], default="per_subtask_fixed")
    parser.add_argument("--val-samples-per-subtask", type=int, default=20)
    parser.add_argument("--val-sampling-seed", type=int, default=42)
    parser.add_argument("--val-batch-size", type=int, default=64)
    parser.add_argument("--min-val-trace-ratio", type=float, default=0.9)
    parser.add_argument("--min-val-trace-count", type=int, default=0)
    parser.add_argument("--min-val-first-batch-ratio", type=float, default=0.0)

    # ---- Infrastructure ---- #
    parser.add_argument("--n-runners", type=int, default=StrategyConfig.n_runners)
    parser.add_argument("--n-gpus", type=int, default=4)
    parser.add_argument("--ppo-mini-batch-size", type=int, default=None)
    parser.add_argument("--ppo-micro-batch-size-per-gpu", type=int, default=None)
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=StrategyConfig.lora_rank)
    parser.add_argument("--seed", type=int, default=42, help="Global random seed (paper default: 42)")

    # ---- WandB ---- #
    parser.add_argument("--wandb-project", type=str, default="StrategyGeneration")
    parser.add_argument("--wandb-experiment", type=str, default="strategy_gen_codi")

    # ---- Checkpointing ---- #
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints_codi")
    parser.add_argument("--resume-from-checkpoint", action="store_true", default=False)
    parser.add_argument("--resume-from-path", type=str, default=None)

    # ---- Reward weights ---- #
    parser.add_argument("--format-weight", type=float, default=0.0)
    parser.add_argument("--scorer-weight", type=float, default=0.0)
    parser.add_argument("--grounded-proxy-weight", type=float, default=0.5)
    parser.add_argument(
        "--reward-mode",
        type=str,
        choices=["scorer_only", "hybrid_grounded", "raw_acc"],
        default="scorer_only",
        help=(
            "Reward routing mode. "
            "'scorer_only': OC scorer reward only. "
            "'hybrid_grounded': OC scorer + grounded proxy. "
            "'raw_acc': raw answer correctness (ablation, no EIR transformation)."
        ),
    )
    parser.add_argument("--grounded-proxy-k", type=int, default=1)
    parser.add_argument("--eval-problems-per-subtask", type=int, default=0)
    parser.add_argument("--correctness-weight", type=float, default=0.0)
    parser.add_argument("--numeric-tolerance", type=float, default=0.02)
    parser.add_argument("--f1-threshold", type=float, default=0.5)

    # ---- Strategy scorer ---- #
    parser.add_argument("--strategy-scorer-model-path", type=str, default="")
    parser.add_argument("--strategy-scorer-model-name", type=str, default="")
    parser.add_argument("--strategy-scorer-base-url", type=str, default="")
    parser.add_argument("--strategy-scoring-prompt-version", type=str, default="four_dim")
    parser.add_argument("--oc-four-dim-weights", type=str, default="")
    parser.add_argument("--strategy-scorer-timeout-sec", type=float, default=120.0)

    # ---- Answer model ---- #
    parser.add_argument("--answer-model-path", type=str, default="")
    parser.add_argument("--answer-model-base-url", type=str, default="")
    parser.add_argument("--answer-model-name", type=str, default="")

    # ---- Prompts ---- #
    parser.add_argument(
        "--strategy-prompt-version", type=str, default="semi_structured",
        help=f"Strategy-generation prompt (available: {', '.join(list_prompt_versions('strategy_generation'))})",
    )
    parser.add_argument(
        "--answer-prompt-version", type=str, default="v1",
        help=f"Answer-generation prompt (available: {', '.join(list_prompt_versions('answer_generation'))})",
    )
    parser.add_argument(
        "--reward-version", type=str, default="v3",
        help=f"Reward version key (available: {', '.join(list_reward_versions())})",
    )

    # ---- Answer generation options ---- #
    strategy_answer_group = parser.add_mutually_exclusive_group()
    strategy_answer_group.add_argument("--use-strategy-for-answer", dest="use_strategy_for_answer", action="store_true")
    strategy_answer_group.add_argument("--no-strategy-for-answer", dest="use_strategy_for_answer", action="store_false")
    parser.set_defaults(use_strategy_for_answer=True)
    parser.add_argument("--skip-strategy-generation", action="store_true")
    parser.add_argument("--answer-temperature", type=float, default=None)
    parser.add_argument("--val-answer-temperature", type=float, default=0.0)
    parser.add_argument("--use-hard-correctness-metric", action="store_true")
    parser.add_argument("--strategy-no-think", action="store_true")
    parser.add_argument("--strategy-repetition-penalty", type=float, default=1.1)
    parser.add_argument("--answer-no-think", action="store_true")
    parser.add_argument("--answer-max-tokens", type=int, default=None)
    parser.add_argument("--answer-request-retries", type=int, default=3)
    parser.add_argument("--answer-retry-delay-sec", type=float, default=1.0)
    parser.add_argument("--no-answer-fallback-rollout", action="store_true")

    # ---- Infrastructure ---- #
    parser.add_argument("--external-store-address", type=str, default="")
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--save-full-output", action="store_true", default=True)

    # ---- CoDI reward parameters ---- #
    parser.add_argument("--baseline-cache-path", type=str, default="")
    parser.add_argument("--filter-to-baseline-cache", action="store_true", default=False)
    parser.add_argument("--beta", type=float, default=0.5, help="β: ICR amplification (paper default: 0.5)")
    parser.add_argument("--eir-k", "--eir_k", type=float, default=10.0, help="k: EIR log-smoothing scale (paper default: 10.0)")
    parser.add_argument("--alpha-up", "--alpha_up", type=float, default=0.7, help="α⁺: EIR normalization when improving (paper default: 0.7)")
    parser.add_argument("--alpha-down", "--alpha_down", type=float, default=0.3, help="α⁻: EIR normalization when regressing (paper default: 0.3)")
    parser.add_argument("--ema-gamma", "--ema_gamma", type=float, default=0.9, help="γ: EMA decay for baseline update (paper default: 0.9)")

    # ---- Training schedule ---- #
    parser.add_argument("--train-batch-size", "--train_batch_size", type=int, default=None, help="Override VERL data.train_batch_size (paper default: 24)")
    parser.add_argument("--total-epochs", "--total_epochs", type=int, default=None, help="Override VERL trainer.total_epochs (paper default: 3)")
    parser.add_argument("--test-freq", "--test_freq", type=int, default=None, help="Validate every N steps (paper default: 50)")
    parser.add_argument("--save-freq", "--save_freq", type=int, default=None, help="Checkpoint every N steps (paper default: 50)")

    args = parser.parse_args()

    if not args.data_base_path:
        parser.error("--data-base-path is required")
    if not args.model_path:
        parser.error("--model-path is required")

    repetition_penalty = args.strategy_repetition_penalty
    if repetition_penalty is not None and repetition_penalty <= 0:
        repetition_penalty = None

    oc_weights = _parse_oc_four_dim_weights(getattr(args, "oc_four_dim_weights", "") or "")

    train(
        data_base_path=args.data_base_path,
        val_data_base_path=args.val_data_base_path,
        train_subdir=args.train_subdir,
        train_dataset_json=args.train_dataset_json,
        val_subdir=args.val_subdir,
        val_subdirs=args.val_subdirs,
        model_path=args.model_path,
        fewshot_min=args.fewshot_min,
        fewshot_max=args.fewshot_max,
        num_train_samples=args.num_train_samples,
        num_val_samples=args.num_val_samples,
        val_sampling_mode=args.val_sampling_mode,
        val_samples_per_subtask=args.val_samples_per_subtask,
        val_sampling_seed=args.val_sampling_seed,
        val_batch_size=args.val_batch_size,
        min_val_trace_ratio=args.min_val_trace_ratio,
        min_val_trace_count=args.min_val_trace_count,
        min_val_first_batch_ratio=args.min_val_first_batch_ratio,
        n_runners=args.n_runners,
        n_gpus=args.n_gpus,
        ppo_mini_batch_size=args.ppo_mini_batch_size,
        ppo_micro_batch_size_per_gpu=args.ppo_micro_batch_size_per_gpu,
        lora=args.lora,
        lora_rank=args.lora_rank,
        external_store_address=args.external_store_address,
        debug=args.debug,
        wandb_project=args.wandb_project,
        wandb_experiment=args.wandb_experiment,
        checkpoint_dir=args.checkpoint_dir,
        save_full_output=args.save_full_output,
        resume_from_checkpoint=args.resume_from_checkpoint,
        resume_from_path=args.resume_from_path,
        format_weight=args.format_weight,
        scorer_weight=args.scorer_weight,
        grounded_proxy_weight=args.grounded_proxy_weight,
        reward_mode=args.reward_mode,
        grounded_proxy_k=args.grounded_proxy_k,
        eval_problems_per_subtask=args.eval_problems_per_subtask,
        correctness_weight=args.correctness_weight,
        numeric_tolerance=args.numeric_tolerance,
        f1_threshold=args.f1_threshold,
        strategy_prompt_version=args.strategy_prompt_version,
        answer_prompt_version=args.answer_prompt_version,
        reward_version=args.reward_version,
        strategy_scorer_model_path=args.strategy_scorer_model_path,
        strategy_scorer_model_name=args.strategy_scorer_model_name,
        strategy_scorer_base_url=args.strategy_scorer_base_url,
        strategy_scoring_prompt_version=args.strategy_scoring_prompt_version,
        oc_four_dim_weights=oc_weights,
        strategy_scorer_timeout_sec=float(args.strategy_scorer_timeout_sec),
        answer_model_path=args.answer_model_path,
        answer_model_base_url=args.answer_model_base_url,
        answer_model_name=args.answer_model_name,
        use_strategy_for_answer=args.use_strategy_for_answer,
        skip_strategy_generation=args.skip_strategy_generation,
        answer_temperature=args.answer_temperature,
        val_answer_temperature=args.val_answer_temperature,
        use_hard_correctness_metric=args.use_hard_correctness_metric,
        strategy_no_think=args.strategy_no_think,
        strategy_repetition_penalty=repetition_penalty,
        answer_no_think=args.answer_no_think,
        answer_max_tokens=args.answer_max_tokens,
        answer_request_retries=args.answer_request_retries,
        answer_retry_delay_sec=args.answer_retry_delay_sec,
        answer_fallback_rollout_on_failure=not args.no_answer_fallback_rollout,
        val_only=args.val_only,
        baseline_cache_path=args.baseline_cache_path,
        train_sampling_mode=args.train_sampling_mode,
        train_new_problems_per_sample=args.train_new_problems_per_sample,
        beta=args.beta,
        eir_k=args.eir_k,
        alpha_up=args.alpha_up,
        alpha_down=args.alpha_down,
        ema_gamma=args.ema_gamma,
        train_batch_size=args.train_batch_size,
        total_epochs=args.total_epochs,
        test_freq=args.test_freq,
        save_freq=args.save_freq,
        filter_to_baseline_cache=args.filter_to_baseline_cache,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
