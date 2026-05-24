"""CoDI reward computation: EIR and ICR.

Both components combine multiplicatively:
    R = R_EIR × (1 + β · R_ICR)

where:
  R_EIR: Execution Incremental Reward — difficulty-adaptive accuracy gain
  R_ICR: Internal Confidence Reward — geometric mean of AS token probabilities
"""

import math
from typing import List

# Strategy text truncated to this length before being passed to the Answer Solver.
# Prevents excessively long strategies from saturating the AS context window.
MAX_STRATEGY_CHARS: int = 8000

# Default EMA decay for per-task baseline updates (see agent.py).
EMA_GAMMA: float = 0.9


def compute_eir(
    a_curr: float,
    a_base: float,
    k: float,
    alpha_up: float = 0.7,
    alpha_down: float = 0.3,
) -> float:
    """Compute Execution Incremental Reward with asymmetric normalization.

    The raw gain g_raw = (a_curr - a_base) / denom is log-smoothed to
    prevent extreme rewards on easy tasks.  The denominator uses
    alpha_up when the model improves (a_curr >= a_base) and alpha_down
    when it regresses, implementing the asymmetric design from the paper.

    Args:
        a_curr: Current rollout accuracy (mean soft score).
        a_base: Cached SFT-strategy baseline accuracy for this task.
        k: Log-smoothing scale (paper default: 10.0).
        alpha_up: Normalization exponent when improving (paper default: 0.7).
        alpha_down: Normalization exponent when regressing (paper default: 0.3).

    Returns:
        EIR value: sign(g_raw) · ln(1 + k·|g_raw|).
    """
    alpha = alpha_up if a_curr >= a_base else alpha_down
    # Clamp denominator to 0.05 to avoid division instability near 0 or 1.
    denom = max(a_base**alpha * (1.0 - a_base) ** (1.0 - alpha), 0.05)
    g_raw = (a_curr - a_base) / denom
    return math.copysign(math.log(1.0 + k * abs(g_raw)), g_raw)


def compute_icr(token_logprobs: List[float]) -> float:
    """Compute Internal Confidence Reward from AS token log-probabilities.

    ICR = exp(mean(log P)) = geometric mean of token probabilities.
    Returns a value in (0, 1].  Returns 0.0 when logprobs are unavailable
    so the caller can degrade gracefully.

    Args:
        token_logprobs: Per-token log-probabilities from the Answer Solver.

    Returns:
        Geometric mean probability in (0, 1], or 0.0 if list is empty.
    """
    if not token_logprobs:
        return 0.0
    return math.exp(sum(token_logprobs) / len(token_logprobs))
