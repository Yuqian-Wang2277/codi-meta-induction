"""Prompt management for CoDI training.

Prompts are stored as TOML files under category subdirectories:

    prompt/
    ├── strategy_generation/
    │   └── semi_structured.toml   ← CoDI paper default
    └── answer_generation/
        └── v1.toml

To add a new prompt version:
1. Copy an existing TOML file and modify the system/user strings.
2. Select it at training time via ``--strategy-prompt-version <name>``.

TOML files must define at least ``system`` and ``user`` string keys.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Dict, List

_PROMPT_DIR = Path(__file__).parent.absolute()


def load_prompt(category: str, version: str) -> Dict[str, str]:
    """Load a TOML prompt file and return it as a dict.

    Args:
        category: Subdirectory name (e.g. "strategy_generation").
        version: TOML file stem (e.g. "semi_structured").

    Returns:
        Dict with at least ``system`` and ``user`` keys.

    Raises:
        FileNotFoundError: If the TOML file does not exist.
    """
    path = _PROMPT_DIR / category / f"{version}.toml"
    if not path.exists():
        available = list_versions(category)
        raise FileNotFoundError(
            f"Prompt '{category}/{version}' not found at {path}. "
            f"Available versions: {available}"
        )
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def list_versions(category: str) -> list[str]:
    """Return sorted list of available prompt version names for a category.

    Args:
        category: Subdirectory name.

    Returns:
        Sorted list of TOML file stems.
    """
    cat_dir = _PROMPT_DIR / category
    if not cat_dir.is_dir():
        return []
    return sorted(p.stem for p in cat_dir.glob("*.toml"))


def format_examples(examples: List[Dict[str, Any]]) -> str:
    """Serialize few-shot examples into a plain-text block.

    Each example is rendered as:

        Example N:
        Problem: <input>
        Solution: <target>

    The result is substituted into the ``{examples_text}`` placeholder
    of a strategy-generation user prompt.

    Args:
        examples: List of example dicts with 'input' and 'target' keys.

    Returns:
        Multi-line string.
    """
    parts: list[str] = []
    for idx, ex in enumerate(examples, 1):
        input_text = ex.get("input", "")
        target = ex.get("target", [])
        target_text = target[0] if isinstance(target, list) and target else str(target)
        parts.extend([f"Example {idx}:", f"Problem: {input_text}", f"Solution: {target_text}", ""])
    return "\n".join(parts)
