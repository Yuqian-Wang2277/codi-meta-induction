"""Structured strategy parser and three-section format reward.

This module implements the CoDI semi-structured strategy schema:

    [INDUCTIVE_RULE]  — core task-family rule
    [TASK_PROCEDURE]  — numbered executable steps (3–6)
    [TRANSFER_SCOPE]  — applicability conditions

A strategy passes format gating if all three sections are present and
the procedure section contains at least 3 numbered steps.

Public API:
- ``extract_strategy_block(output)`` — extract raw <strategy> content.
- ``parse_strategy_ir(text)``        — parse into StrategyIR; None if invalid.
- ``compute_format_reward_structured(strategy_output)`` — three-level reward.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class StrategyIR:
    """Typed intermediate representation of a parsed strategy.

    Attributes:
        type: Content of the INDUCTIVE_RULE section.
        steps: Numbered steps from TASK_PROCEDURE.
        checks: Bullet items from TRANSFER_SCOPE (used as check items).
        fallback: Any items listed under FALLBACK (optional section).
        fmt: Format tag, always "semi_structured".
    """

    type: str
    steps: list[str]
    checks: list[str]
    fallback: list[str]
    fmt: str = "semi_structured"


# Section regexes matching [SECTION_HEADER] style from semi_structured.toml.
_INDUCTIVE_RULE_RE = re.compile(
    r"\[INDUCTIVE_RULE\](.*?)(?=\[TASK_PROCEDURE\]|\[TRANSFER_SCOPE\]|</strategy>|$)",
    re.DOTALL | re.IGNORECASE,
)
_TASK_PROCEDURE_RE = re.compile(
    r"\[TASK_PROCEDURE\](.*?)(?=\[TRANSFER_SCOPE\]|\[INDUCTIVE_RULE\]|</strategy>|$)",
    re.DOTALL | re.IGNORECASE,
)
_TRANSFER_SCOPE_RE = re.compile(
    r"\[TRANSFER_SCOPE\](.*?)(?=\[INDUCTIVE_RULE\]|\[TASK_PROCEDURE\]|</strategy>|$)",
    re.DOTALL | re.IGNORECASE,
)
_NUMBERED_STEP = re.compile(r"^\s*\d+[.)]\s+(.+)", re.MULTILINE)
_BULLET_ITEM = re.compile(r"^\s*[-*]\s+(.+)", re.MULTILINE)


def extract_strategy_block(output: str) -> Optional[str]:
    """Extract raw content inside ``<strategy>...</strategy>`` tags.

    Args:
        output: Full model output string.

    Returns:
        Stripped content between strategy tags, or None if absent.
    """
    if not output:
        return None
    match = re.search(r"<strategy>(.*?)</strategy>", output, re.DOTALL | re.IGNORECASE)
    if not match:
        return None
    raw = match.group(1).strip()
    return raw or None


def parse_strategy_ir(text: str) -> Optional[StrategyIR]:
    """Parse a semi-structured strategy into StrategyIR.

    A valid strategy must contain:
    - [INDUCTIVE_RULE] section with non-empty content
    - [TASK_PROCEDURE] section with at least 3 numbered steps
    - [TRANSFER_SCOPE] section (content used as checks/conditions)

    Args:
        text: Strategy text (content inside <strategy> tags).

    Returns:
        Populated StrategyIR if all requirements are met, else None.
    """
    if not text or not text.strip():
        return None

    rule_match = _INDUCTIVE_RULE_RE.search(text)
    proc_match = _TASK_PROCEDURE_RE.search(text)
    scope_match = _TRANSFER_SCOPE_RE.search(text)

    if not rule_match or not proc_match or not scope_match:
        return None

    rule_text = rule_match.group(1).strip()
    if not rule_text:
        return None

    steps = [s.strip() for s in _NUMBERED_STEP.findall(proc_match.group(1)) if s.strip()]
    if len(steps) < 3:
        return None

    # Use bullet items from TRANSFER_SCOPE as the checks list.
    checks = [c.strip() for c in _BULLET_ITEM.findall(scope_match.group(1)) if c.strip()]
    # Fallback section is optional; try to find it anywhere in the text.
    fallback_match = re.search(
        r"\[FALLBACK\](.*?)(?=\[|</strategy>|$)", text, re.DOTALL | re.IGNORECASE
    )
    fallback = (
        [f.strip() for f in _BULLET_ITEM.findall(fallback_match.group(1)) if f.strip()]
        if fallback_match
        else []
    )

    return StrategyIR(
        type=rule_text,
        steps=steps,
        checks=checks,
        fallback=fallback,
    )


def compute_format_reward_structured(strategy_output: str) -> float:
    """Compute three-level format reward for semi-structured strategy outputs.

    Returns:
        1.0 — fully valid (all three sections + ≥3 steps)
        0.3 — has <strategy> tags but fails structural validation
        0.0 — no strategy block found
    """
    raw = extract_strategy_block(strategy_output)
    if not raw:
        return 0.0
    return 1.0 if parse_strategy_ir(raw) is not None else 0.3
