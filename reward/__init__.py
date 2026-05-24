"""Reward utilities and version registry for CoDI training.

This package provides:
1. Format reward helpers: ``compute_format_reward``, ``extract_strategy``
2. Generation reward version registry: ``RewardConfig``, ``register``,
   ``get_reward_config``, ``list_reward_versions``

Only ``judge.py`` (v3) is registered automatically.  Earlier versions
(v1, v2) are not included in this release.
"""

from __future__ import annotations

import importlib
import logging
import re
from dataclasses import dataclass
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)


# ---- Format reward helpers ---- #


def compute_format_reward(output: str) -> float:
    """Return 1.0 if output contains exactly one non-empty <strategy> block.

    Args:
        output: Raw model output string.

    Returns:
        1.0 if format is valid, 0.0 otherwise.
    """
    if not output:
        return 0.0

    if "<strategy>" not in output or "</strategy>" not in output:
        return 0.0

    matches = re.findall(r"<strategy>(.*?)</strategy>", output, re.DOTALL)
    if len(matches) != 1:
        return 0.0

    return 1.0 if matches[0].strip() else 0.0


def extract_strategy(output: str) -> Optional[str]:
    """Extract strategy content from <strategy>...</strategy> tags.

    Args:
        output: Raw model output string.

    Returns:
        Stripped strategy content if found and non-empty, else None.
    """
    if not output:
        return None

    matches = re.findall(r"<strategy>(.*?)</strategy>", output, re.DOTALL)
    if not matches:
        return None

    content = matches[0].strip()
    return content if content else None


# ---- Reward version registry ---- #


@dataclass(frozen=True)
class RewardConfig:
    """Immutable reward configuration for one training version.

    Attributes:
        name: Human-readable version identifier.
        extract_answer: ``(model_output) -> answer_str | None``.
        compute_answer_correctness:
            ``(answer, ground_truth, numeric_tolerance, f1_threshold) -> float``.
        compute_final_reward: Flexible positional signature — 4-arg or 6-arg.
        extract_score: Optional scorer output parser (unused in v3).
    """

    name: str
    extract_answer: Callable[[str], Optional[str]]
    compute_answer_correctness: Callable[[str, str, float, float], float]
    compute_final_reward: Callable[..., float]
    extract_score: Optional[Callable[[str], float]] = None


REWARD_REGISTRY: Dict[str, RewardConfig] = {}


def register(version: str, config: RewardConfig) -> None:
    """Register a reward config under the given version key."""
    REWARD_REGISTRY[version] = config


def get_reward_config(version: str = "v3") -> RewardConfig:
    """Return a registered reward config by version key.

    Args:
        version: Version key (e.g. "v3").

    Raises:
        KeyError: If the version is not registered.
    """
    if version not in REWARD_REGISTRY:
        available = ", ".join(sorted(REWARD_REGISTRY.keys()))
        raise KeyError(f"Unknown reward version '{version}'. Available: {available}")
    return REWARD_REGISTRY[version]


def list_reward_versions() -> list[str]:
    """Return all registered reward version keys in sorted order."""
    return sorted(REWARD_REGISTRY.keys())


# Auto-register judge.py (v3) at import time.
importlib.import_module(f"{__name__}.judge")
