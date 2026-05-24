"""Dataset building utilities for CoDI training.

Provides three dataset builders:
- ``build_train_dataset_balanced`` — legacy balanced random sampling.
- ``build_train_dataset_exhaustive`` — per-subtask exhaustive batching (paper default).
- ``build_val_dataset`` — per-subtask fixed-quota validation.

Also exposes ``load_dataset_from_file`` for pre-built JSON/JSONL datasets,
and ``load_problem_types`` / ``sample_fewshot_examples`` as lower-level helpers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---- Key helpers ---- #


def problem_key(text: str) -> str:
    """Return a stable 16-character cache key derived from problem text (MD5 prefix).

    Args:
        text: Problem text string.

    Returns:
        Hex MD5 digest truncated to 16 characters.
    """
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


# ---- Low-level loaders ---- #


def load_problem_types(data_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    """Load all problem types from a data directory.

    Scans subdirectories as problem types and loads all ``*.json`` files
    within each.  Only examples with non-empty ``input`` and ``target``
    fields are included.

    Args:
        data_dir: Path to the directory containing problem-type subdirectories.

    Returns:
        Dict mapping problem-type name to list of example dicts.

    Raises:
        FileNotFoundError: If data_dir does not exist.
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    problem_types: Dict[str, List[Dict[str, Any]]] = {}

    for type_dir in data_path.iterdir():
        if not type_dir.is_dir():
            continue
        examples: List[Dict[str, Any]] = []
        for json_file in type_dir.glob("*.json"):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                if "examples" in data:
                    examples.extend(data["examples"])
            except (json.JSONDecodeError, KeyError) as exc:
                logger.warning("Failed to load %s: %s", json_file, exc)
        if examples:
            problem_types[type_dir.name] = examples
            logger.debug("Loaded %d examples for type: %s", len(examples), type_dir.name)

    logger.info("Loaded %d problem types from %s", len(problem_types), data_dir)
    return problem_types


def sample_fewshot_examples(
    pool: List[Dict[str, Any]],
    n: int,
    exclude_indices: Set[int],
) -> Tuple[List[Dict[str, Any]], Set[int]]:
    """Sample n examples from pool without reusing already-used indices.

    Resets the exclusion set when too few examples remain.

    Args:
        pool: Full list of examples for this problem type.
        n: Number of examples to sample.
        exclude_indices: Indices already used in prior samples.

    Returns:
        (sampled_examples, updated_exclude_indices)

    Raises:
        ValueError: If n exceeds the total pool size.
    """
    total = len(pool)
    if n > total:
        raise ValueError(f"Requested {n} examples but only {total} available")

    available = set(range(total)) - exclude_indices
    if len(available) < n:
        logger.debug(
            "Resetting exclude_indices (available=%d, needed=%d)",
            len(available),
            n,
        )
        exclude_indices = set()
        available = set(range(total))

    sampled_indices = random.sample(list(available), n)
    sampled = [pool[idx] for idx in sampled_indices]
    return sampled, exclude_indices | set(sampled_indices)


def _is_valid_example(ex: Any) -> bool:
    """Return True if example has non-empty input and non-empty target."""
    if not isinstance(ex, dict):
        return False
    ex_input = ex.get("input", "")
    ex_target = ex.get("target", [])
    if not ex_input or not str(ex_input).strip():
        return False
    if isinstance(ex_target, list):
        return bool(ex_target and str(ex_target[0]).strip())
    return bool(str(ex_target).strip())


def _ground_truth_str(target: Any) -> str:
    """Extract ground truth string from a target field."""
    if isinstance(target, list):
        return str(target[0]) if target else ""
    return str(target)


# ---- Training dataset builders ---- #


def build_train_dataset_balanced(
    data_dir: str,
    fewshot_min: int,
    fewshot_max: int,
    num_samples: int,
    seed: int = 42,
    eval_problems_per_subtask: int = 0,
) -> List[Dict[str, Any]]:
    """Create a balanced training dataset by round-robin across problem types.

    Legacy sampling mode: cycles through problem types keeping counts equal.

    Args:
        data_dir: Path to data directory.
        fewshot_min: Minimum few-shot examples per sample.
        fewshot_max: Maximum few-shot examples per sample.
        num_samples: Target total number of samples.
        seed: Random seed for reproducibility.
        eval_problems_per_subtask: Number of sibling eval problems per sample.

    Returns:
        List of dataset samples.

    Raises:
        ValueError: If no valid problem types are found.
    """
    rng = random.Random(seed)
    problem_types_data = load_problem_types(data_dir)
    if not problem_types_data:
        raise ValueError(f"No problem types found in {data_dir}")

    type_names = list(problem_types_data.keys())
    exclude_indices: Dict[str, Set[int]] = {pt: set() for pt in type_names}
    sample_counts: Dict[str, int] = {pt: 0 for pt in type_names}
    dataset: List[Dict[str, Any]] = []
    consecutive_failures = 0
    max_consecutive_failures = 1000

    logger.info(
        "Building balanced training dataset: %d samples, few-shot [%d, %d]",
        num_samples,
        fewshot_min,
        fewshot_max,
    )

    while len(dataset) < num_samples:
        # Choose least-sampled problem type to maintain balance.
        min_count = min(sample_counts.values())
        candidates = [pt for pt, cnt in sample_counts.items() if cnt == min_count]
        problem_type = rng.choice(candidates)

        n_shots = rng.randint(fewshot_min, fewshot_max)
        pool = problem_types_data[problem_type]
        if n_shots > len(pool):
            continue

        try:
            fewshot, updated = sample_fewshot_examples(pool, n_shots, exclude_indices[problem_type])
            exclude_indices[problem_type] = updated

            valid_fewshot = [ex for ex in fewshot if _is_valid_example(ex)]
            if not valid_fewshot:
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    break
                continue

            remaining = [ex for idx, ex in enumerate(pool) if idx not in exclude_indices[problem_type]]
            if not remaining:
                exclude_indices[problem_type] = set()
                remaining = pool

            problem_ex = rng.choice(remaining)
            problem_text = str(problem_ex.get("input", "") or "")
            ground_truth = _ground_truth_str(problem_ex.get("target", []))

            if not problem_text.strip() or not ground_truth.strip():
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    break
                continue

            eval_problems: List[Dict[str, Any]] = []
            if eval_problems_per_subtask > 0:
                eval_pool = [ex for ex in remaining if ex is not problem_ex]
                for ep in rng.sample(eval_pool, min(eval_problems_per_subtask, len(eval_pool))):
                    ep_input = str(ep.get("input", "") or "")
                    ep_gt = _ground_truth_str(ep.get("target", []))
                    if ep_input.strip() and ep_gt.strip():
                        eval_problems.append(
                            {"problem": ep_input, "ground_truth": ep_gt, "ground_truths": [ep_gt]}
                        )

            dataset.append(
                {
                    "problem_type": problem_type,
                    "examples": valid_fewshot,
                    "num_shots": len(valid_fewshot),
                    "problem": problem_text,
                    "ground_truth": ground_truth,
                    "ground_truths": [ground_truth],
                    "eval_problems": eval_problems,
                    "task_meta": {
                        "problem_type": problem_type,
                        "expected_answer_format": "",
                    },
                    "source_problem_type": None,
                }
            )
            sample_counts[problem_type] += 1
            consecutive_failures = 0

        except ValueError as exc:
            logger.error("Sampling error for %s: %s", problem_type, exc)

    logger.info(
        "Balanced training dataset: %d samples, distribution: %s",
        len(dataset),
        sample_counts,
    )
    return dataset


def build_train_dataset_exhaustive(
    data_dir: str,
    fewshot_n: int,
    new_problems_per_sample: int,
    seed: int = 42,
    baseline_cache: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Create training dataset by exhaustively batching each subtask file.

    Sampling rules:
    - Each ``<problem_type>/<subtask>.json`` is treated as one task unit.
    - Each example pool is shuffled once (by seed), then sliced into
      non-overlapping batches of ``fewshot_n``.  Tail examples are discarded.
    - Each batch draws ``new_problems_per_sample`` new problems without
      replacement from the remainder of the pool.
    - Subtasks where pool_size - fewshot_n < new_problems_per_sample are skipped.
    - When ``baseline_cache`` is provided, examples missing from the cache are
      filtered out before batching (eliminates cache-miss rollouts during RL).

    Args:
        data_dir: Path to the training data directory.
        fewshot_n: Fixed few-shot context size per batch.
        new_problems_per_sample: k new problems per few-shot batch.
        seed: Random seed for pool shuffling.
        baseline_cache: Optional dict mapping problem_key -> baseline accuracy.

    Returns:
        List of training samples.
    """
    rng = random.Random(seed)
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Training directory not found: {data_dir}")

    dataset: List[Dict[str, Any]] = []
    skipped = 0
    included = 0

    for type_dir in sorted([p for p in data_path.iterdir() if p.is_dir()], key=lambda p: p.name):
        problem_type = type_dir.name
        for subtask_file in sorted(type_dir.glob("*.json"), key=lambda p: p.name):
            try:
                raw = json.loads(subtask_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Skip invalid json %s: %s", subtask_file, exc)
                continue

            examples_raw = raw.get("examples", [])
            if not isinstance(examples_raw, list):
                logger.warning("Skip malformed examples in %s", subtask_file)
                continue

            pool = [ex for ex in examples_raw if _is_valid_example(ex)]

            # Filter pool to baseline cache entries when provided.
            # This guarantees every training sample has a valid baseline.
            if baseline_cache:
                pre_filter = len(pool)
                pool = [
                    ex for ex in pool
                    if problem_key(str(ex.get("input", "") or "")) in baseline_cache
                ]
                if len(pool) < pre_filter:
                    logger.debug(
                        "Subtask %s: cache filter %d → %d examples",
                        subtask_file,
                        pre_filter,
                        len(pool),
                    )

            if len(pool) - fewshot_n < new_problems_per_sample:
                skipped += 1
                continue

            subtask_name = subtask_file.stem
            subtask_id = f"{problem_type}/{subtask_name}"
            file_fmt = ""
            if isinstance(raw.get("expected_answer_format"), str):
                file_fmt = raw["expected_answer_format"].strip()

            pool_shuffled = list(pool)
            rng.shuffle(pool_shuffled)

            n_batches = len(pool_shuffled) // fewshot_n
            for batch_idx in range(n_batches):
                fewshot_batch = pool_shuffled[batch_idx * fewshot_n : (batch_idx + 1) * fewshot_n]
                fewshot_ids = {id(ex) for ex in fewshot_batch}
                remainder = [ex for ex in pool_shuffled if id(ex) not in fewshot_ids]

                new_problem_exs = rng.sample(remainder, new_problems_per_sample)

                eval_problems: List[Dict[str, Any]] = []
                for ep in new_problem_exs:
                    ep_input = str(ep.get("input", "") or "")
                    ep_gt = _ground_truth_str(ep.get("target", []))
                    if ep_input.strip() and ep_gt.strip():
                        eval_problems.append(
                            {"problem": ep_input, "ground_truth": ep_gt, "ground_truths": [ep_gt]}
                        )

                if not eval_problems:
                    continue
                primary = eval_problems[0]

                dataset.append(
                    {
                        "problem_type": problem_type,
                        "examples": fewshot_batch,
                        "num_shots": len(fewshot_batch),
                        "problem": primary["problem"],
                        "ground_truth": primary["ground_truth"],
                        "ground_truths": primary["ground_truths"],
                        "eval_problems": eval_problems,
                        "task_meta": {
                            "problem_type": problem_type,
                            "subtask": subtask_name,
                            "subtask_id": subtask_id,
                            "expected_answer_format": file_fmt,
                        },
                        "source_problem_type": subtask_id,
                    }
                )
            included += 1

    logger.info(
        "Exhaustive training dataset: %d samples from %d subtasks (%d skipped, fewshot_n=%d, k=%d)",
        len(dataset),
        included,
        skipped,
        fewshot_n,
        new_problems_per_sample,
    )
    return dataset


def build_val_dataset(
    data_dir: str,
    fewshot_min: int,
    fewshot_max: int,
    samples_per_subtask: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Create a validation dataset with fixed quota per subtask JSON file.

    When ``samples_per_subtask == 0``, all examples are enumerated exactly once.

    Args:
        data_dir: Path to the validation data directory.
        fewshot_min: Minimum few-shot examples per sample.
        fewshot_max: Maximum few-shot examples per sample.
        samples_per_subtask: Samples to draw per subtask file; 0 = full enumeration.
        seed: Random seed for reproducibility.

    Returns:
        List of validation samples.

    Raises:
        FileNotFoundError: If data_dir does not exist.
    """
    rng = random.Random(seed)
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Validation directory not found: {data_dir}")

    dataset: List[Dict[str, Any]] = []
    subtask_count = 0
    split_name = data_path.name
    full_mode = samples_per_subtask == 0

    for type_dir in sorted([p for p in data_path.iterdir() if p.is_dir()], key=lambda p: p.name):
        problem_type = type_dir.name
        for subtask_file in sorted(type_dir.glob("*.json"), key=lambda p: p.name):
            try:
                raw = json.loads(subtask_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Skip invalid json %s: %s", subtask_file, exc)
                continue

            examples_raw = raw.get("examples", [])
            if not isinstance(examples_raw, list):
                continue

            pool = [ex for ex in examples_raw if _is_valid_example(ex)]
            if len(pool) < 2:
                logger.warning("Skip tiny subtask (<2 valid examples): %s", subtask_file)
                continue

            subtask_name = subtask_file.stem
            subtask_id = f"{problem_type}/{subtask_name}"
            file_fmt = ""
            if isinstance(raw.get("expected_answer_format"), str):
                file_fmt = raw["expected_answer_format"].strip()

            if full_mode:
                problem_indices = list(range(len(pool)))
                rng.shuffle(problem_indices)
                n_iters = len(problem_indices)
            else:
                problem_indices = []
                n_iters = samples_per_subtask

            for it_idx in range(n_iters):
                if full_mode:
                    prob_idx = problem_indices[it_idx]
                    problem_ex = pool[prob_idx]
                    remaining_pool = [ex for j, ex in enumerate(pool) if j != prob_idx]
                    effective_max = min(fewshot_max, len(remaining_pool))
                    n_shots = (
                        max(1, effective_max)
                        if effective_max < fewshot_min
                        else rng.randint(fewshot_min, effective_max)
                    )
                    fewshot = rng.sample(remaining_pool, min(n_shots, len(remaining_pool)))
                else:
                    effective_max = min(fewshot_max, len(pool) - 1)
                    n_shots = (
                        max(1, effective_max)
                        if effective_max < fewshot_min
                        else rng.randint(fewshot_min, effective_max)
                    )
                    picked = rng.sample(pool, n_shots + 1)
                    fewshot = picked[:-1]
                    problem_ex = picked[-1]

                problem_text = str(problem_ex.get("input", "") or "")
                ground_truth = _ground_truth_str(problem_ex.get("target", []))
                if not problem_text.strip() or not ground_truth.strip():
                    continue

                dataset.append(
                    {
                        "problem_type": problem_type,
                        "examples": fewshot,
                        "num_shots": len(fewshot),
                        "problem": problem_text,
                        "ground_truth": ground_truth,
                        "ground_truths": [ground_truth],
                        "data_source": split_name,
                        "task_meta": {
                            "problem_type": problem_type,
                            "subtask": subtask_name,
                            "subtask_id": subtask_id,
                            "validation_split": split_name,
                            "expected_answer_format": file_fmt,
                        },
                        "source_problem_type": subtask_id,
                    }
                )
            subtask_count += 1

    logger.info(
        "Validation dataset: %d samples from %d subtasks, %s per subtask",
        len(dataset),
        subtask_count,
        "all" if full_mode else str(samples_per_subtask),
    )
    return dataset


def load_dataset_from_file(path: str) -> List[Dict[str, Any]]:
    """Load a pre-built dataset from a JSON or JSONL file.

    Normalizes each record to ensure ``ground_truths``, ``task_meta``,
    and ``expected_answer_format`` fields are present.

    Args:
        path: Path to the JSON (list) or JSONL file.

    Returns:
        List of normalized sample dicts.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a JSON file does not contain a list.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    records: List[Dict[str, Any]] = []
    if file_path.suffix.lower() == ".jsonl":
        with open(file_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if isinstance(item, dict):
                    records.append(item)
    else:
        loaded = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"JSON dataset must be a list: {file_path}")
        records = [item for item in loaded if isinstance(item, dict)]

    for item in records:
        ground_truth = str(item.get("ground_truth", "") or "")
        if "ground_truths" not in item:
            item["ground_truths"] = [ground_truth] if ground_truth else []
        if "task_meta" not in item:
            item["task_meta"] = {"problem_type": item.get("problem_type", "unknown")}
        task_meta = item["task_meta"]
        if isinstance(task_meta, dict) and "expected_answer_format" not in task_meta:
            top_fmt = item.get("expected_answer_format")
            item["task_meta"] = {
                **task_meta,
                "expected_answer_format": top_fmt.strip() if isinstance(top_fmt, str) else "",
            }

    return records
