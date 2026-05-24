"""Hybrid grounded reward helpers for CoDI Phase-2 training.

Three signals are combined:
- grounded_proxy: exact success ratio over K answer samples
- soft_correctness_mean: mean soft correctness score over K samples
- oc_scorer: outcome-conditioned strategy scorer score
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


AsyncAnswerFn = Callable[[str], Awaitable[str]]
ExtractAnswerFn = Callable[[str], str | None]
CorrectnessFn = Callable[[str, str], float]

# Score caps applied by flag name when scorer returns cap_flags.
_CAP_FLAG_MAP: Dict[str, float] = {
    "correct_but_unrelated": 55.0,
    "wrong_but_strategy_ok": 75.0,
    "core_wrong_step": 35.0,
    "generic_template": 50.0,
    "leaked_answer": 60.0,
    "weak_entity_anchor": 45.0,
    "reasoning_no_intermediate": 45.0,
    "output_contract_missing": 48.0,
    "task_invariant_missing": 45.0,
    "insufficient_verification_when_wrong": 52.0,
}

# Point deductions applied by penalty name.
_PENALTY_MAP: Dict[str, float] = {
    "generic_not_operational": 15.0,
    "memorization_leakage": 15.0,
    "contradiction": 20.0,
    "missing_check": 10.0,
    "no_uniqueness_or_disambiguation": 12.0,
    "no_option_or_gt_shape_crosscheck": 12.0,
}

_DIMENSION_KEYS = [
    "A_outcome_support",
    "B_executability",
    "C_example_grounding",
    "D_problem_coverage",
    "E_transfer_robustness",
    "F_clarity_economy",
]
_FOUR_DIM_KEYS = [
    "A_direction_relevance",
    "B_process_executability",
    "C_transfer_generality",
    "D_conciseness",
]

DEFAULT_FOUR_DIM_WEIGHTS: Tuple[float, float, float, float] = (0.30, 0.30, 0.30, 0.10)


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_four_dim_weights(
    weights: Optional[Sequence[float]],
) -> Tuple[float, float, float, float]:
    """Return weights normalized to sum to 1; fall back to defaults if invalid.

    Args:
        weights: Sequence of four floats, or None.

    Returns:
        Normalized (wA, wB, wC, wD) tuple.
    """
    if weights is None or len(weights) != 4:
        return DEFAULT_FOUR_DIM_WEIGHTS
    w = tuple(max(0.0, _to_float(x, 0.0)) for x in weights)
    total = sum(w)
    if total <= 1e-12:
        return DEFAULT_FOUR_DIM_WEIGHTS
    if abs(total - 1.0) > 1e-3:
        logger.warning("oc_four_dim_weights sum is %s; normalizing to 1.0", total)
    return tuple(x / total for x in w)  # type: ignore[return-value]


async def evaluate_strategy_k_samples(
    strategy: str,
    targets: Sequence[str],
    task_meta: Dict[str, Any],
    answer_fn: AsyncAnswerFn,
    extract_answer_fn: ExtractAnswerFn,
    correctness_fn: CorrectnessFn,
    k: int = 4,
) -> Dict[str, Any]:
    """Evaluate strategy quality by sampling K answers and computing accuracy.

    Args:
        strategy: Strategy text to evaluate.
        targets: Candidate reference answers; first non-empty one is used.
        task_meta: Reserved for future router-specific branching.
        answer_fn: Async callable: strategy -> raw answer text.
        extract_answer_fn: Extracts final span from raw answer.
        correctness_fn: Returns soft score in [0, 1] for (pred, target).
        k: Number of answer samples.

    Returns:
        Dict with answer_raw_list, answer_extracted_list, grounded_proxy,
        soft_correctness_mean, single_sample_correctness, router_scores.
    """
    del task_meta  # reserved for future use
    k = max(1, k)

    ground_truth = next((t for t in targets if isinstance(t, str) and t.strip()), "")

    raw_answers = await asyncio.gather(*[answer_fn(strategy) for _ in range(k)])
    extracted_answers: List[str] = []
    router_scores: List[float] = []
    exact_success = 0

    for raw in raw_answers:
        extracted = extract_answer_fn(raw) or ""
        extracted_answers.append(extracted)
        score = correctness_fn(extracted, ground_truth) if ground_truth else 0.0
        router_scores.append(score)
        if score == 1.0:
            exact_success += 1

    grounded_proxy = exact_success / k
    soft_mean = sum(router_scores) / len(router_scores) if router_scores else 0.0

    return {
        "answer_raw_list": list(raw_answers),
        "answer_extracted_list": extracted_answers,
        "grounded_proxy": grounded_proxy,
        "soft_correctness_mean": soft_mean,
        "single_sample_correctness": router_scores[0] if router_scores else 0.0,
        "router_scores": router_scores,
    }


def select_representative_answer(
    answer_raw_list: Sequence[str],
    router_scores: Sequence[float],
) -> Dict[str, Any]:
    """Select the best answer for OC scorer prompting.

    Prefers the first correct answer; falls back to highest-scored.

    Args:
        answer_raw_list: Raw model outputs.
        router_scores: Corresponding soft scores.

    Returns:
        Dict with representative_answer_raw, representative_index,
        representative_label.
    """
    if not answer_raw_list:
        return {
            "representative_answer_raw": "",
            "representative_index": -1,
            "representative_label": "incorrect",
        }

    best_idx = 0
    if router_scores:
        best_idx = max(
            range(len(answer_raw_list)),
            key=lambda idx: router_scores[idx] if idx < len(router_scores) else -1,
        )
        for idx, score in enumerate(router_scores):
            if idx < len(answer_raw_list) and score == 1.0:
                best_idx = idx
                break

    label = (
        "correct"
        if best_idx < len(router_scores) and router_scores[best_idx] == 1.0
        else "incorrect"
    )
    return {
        "representative_answer_raw": answer_raw_list[best_idx],
        "representative_index": best_idx,
        "representative_label": label,
    }


def _extract_json_obj(raw: str) -> Dict[str, Any]:
    if not raw:
        return {}
    text = raw.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass

    block = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", text, re.IGNORECASE)
    if block:
        try:
            parsed = json.loads(block.group(1))
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            pass

    loose = re.search(r"(\{[\s\S]*\})", text)
    if loose:
        try:
            parsed = json.loads(loose.group(1))
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            pass
    return {}


def _compute_cap_ceiling(cap_flags: Sequence[str]) -> float:
    ceilings = [_CAP_FLAG_MAP[flag] for flag in cap_flags if flag in _CAP_FLAG_MAP]
    return min(ceilings) if ceilings else 100.0


def _compute_penalty_total(penalties: Sequence[str]) -> float:
    return sum(_PENALTY_MAP.get(p, 0.0) for p in penalties if isinstance(p, str))


def parse_oc_scorer_response(
    raw_json: str,
    *,
    four_dim_weights: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Parse OC-scorer JSON output and compute a deterministic final score.

    Args:
        raw_json: Scorer model output (JSON or markdown-wrapped JSON).
        four_dim_weights: Optional (wA, wB, wC, wD) for four-dim rubrics.

    Returns:
        Dict with final_score_01, final_score_100, dimension_scores,
        cap_flags, penalties, raw_obj.
    """
    obj = _extract_json_obj(raw_json)
    dims = obj.get("dimension_scores", {}) if isinstance(obj, dict) else {}
    if not isinstance(dims, dict):
        dims = {}

    if any(key in dims for key in _FOUR_DIM_KEYS):
        score_values = {key: _to_float(dims.get(key), 0.0) for key in _FOUR_DIM_KEYS}
        wa, wb, wc, wd = normalize_four_dim_weights(four_dim_weights)
        weighted_raw_100 = 20.0 * (
            wa * score_values["A_direction_relevance"]
            + wb * score_values["B_process_executability"]
            + wc * score_values["C_transfer_generality"]
            + wd * score_values["D_conciseness"]
        )
    else:
        score_values = {key: _to_float(dims.get(key), 0.0) for key in _DIMENSION_KEYS}
        weighted_raw_100 = 20.0 * (
            0.30 * score_values["A_outcome_support"]
            + 0.20 * score_values["B_executability"]
            + 0.15 * score_values["C_example_grounding"]
            + 0.15 * score_values["D_problem_coverage"]
            + 0.15 * score_values["E_transfer_robustness"]
            + 0.05 * score_values["F_clarity_economy"]
        )

    cap_flags = obj.get("cap_flags", []) if isinstance(obj.get("cap_flags"), list) else []
    penalties = obj.get("penalties", []) if isinstance(obj.get("penalties"), list) else []
    cap_ceiling = _compute_cap_ceiling(cap_flags)
    penalty_total = _compute_penalty_total(penalties)
    final_100 = min(max(weighted_raw_100 - penalty_total, 0.0), cap_ceiling)
    final_01 = round(final_100 / 100.0, 4)

    return {
        "final_score_01": final_01,
        "final_score_100": round(final_100, 4),
        "dimension_scores": score_values,
        "cap_flags": cap_flags,
        "penalties": penalties,
        "raw_obj": obj,
    }


def compute_hybrid_reward(
    format_r: float,
    oc_scorer_r: float,
    grounded_proxy: float,
    format_weight: float = 0.1,
    scorer_weight: float = 0.4,
    proxy_weight: float = 0.5,
) -> float:
    """Compute final hybrid reward as a weighted sum of three signals.

    Args:
        format_r: Format reward in [0, 1].
        oc_scorer_r: OC-scorer reward in [0, 1].
        grounded_proxy: Grounded proxy reward in [0, 1].
        format_weight: Weight for format signal.
        scorer_weight: Weight for scorer signal.
        proxy_weight: Weight for grounded proxy signal.

    Returns:
        Weighted sum rounded to 4 decimal places.

    Raises:
        ValueError: If weights do not sum to 1.0.
    """
    total = format_weight + scorer_weight + proxy_weight
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Reward weights must sum to 1.0, got {total}")
    return round(format_weight * format_r + scorer_weight * oc_scorer_r + proxy_weight * grounded_proxy, 4)


def select_effective_proxy(
    grounded_proxy: float,
    soft_correctness_mean: float,
    group_gp_values: Sequence[float],
    soft_fallback_scale: float = 0.3,
) -> float:
    """Fall back to scaled soft correctness when all group proxies are zero.

    This prevents zero-gradient steps when K random samples all fail.

    Args:
        grounded_proxy: Grounded proxy for this rollout.
        soft_correctness_mean: Mean soft correctness for this rollout.
        group_gp_values: Grounded proxy values across the rollout group.
        soft_fallback_scale: Scale factor applied to the soft fallback.

    Returns:
        Effective proxy value.
    """
    if group_gp_values and max(group_gp_values) == 0.0:
        return round(soft_correctness_mean * soft_fallback_scale, 4)
    return grounded_proxy
