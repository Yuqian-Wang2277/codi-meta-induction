"""Answer judge (v3) — type-routed correctness scoring with soft and hard signals.

Design goals:
1. High precision on dominant short-label samples.
2. Reduced misjudgment on yes/no and numeric answers.
3. Continuous soft score in [0, 1] for use as a reward signal.

Public API:
- ``extract_answer(output)`` — extract final answer span from model output.
- ``compute_answer_judgement(answer, ground_truth, ...)`` — detailed judgement.
- ``compute_answer_correctness(answer, ground_truth, ...)`` — soft score only.
"""

from __future__ import annotations

import ast
import math
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import RewardConfig, register


@dataclass(frozen=True)
class JudgeConfig:
    """Numeric and matching thresholds for the answer judge."""

    numeric_abs_tol: float = 1e-3
    numeric_rel_tol: float = 0.02
    numeric_rel_eps: float = 0.1
    numeric_parse_fail_soft_cap: float = 0.25
    numeric_exact_eps: float = 1e-12
    numeric_percent_pp_tol: float = 0.5

    short_soft_edit_cap: float = 0.5

    enable_candidate_split: bool = True
    split_on_comma_for_short_candidates: bool = False

    set_mode: str = "multiset"


CFG = JudgeConfig()

ANSWER_TAG_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
BOXED_PATTERN = re.compile(
    r"\\boxed\{((?:[^{}]|(?:\{[^{}]*\}))*)\}",
    re.DOTALL,
)
FINAL_CUE_PATTERN = re.compile(
    r"(?:final\s*answer|answer\s*is|答案是|最终答案)\s*[:：]\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
FENCE_PATTERN = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$")


# ---- Normalization ---- #


def _normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    s = s.strip().strip("`\"'""''")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"^[\s\.,;:!?\-_=+~|/\\]+", "", s)
    s = re.sub(r"[\s\.,;:!?\-_=+~|/\\]+$", "", s)
    return s.lower().strip()


def _normalize_for_exact(text: str) -> str:
    s = _normalize_text(text)
    return re.sub(r"\s+", " ", s)


def _tokenize(text: str) -> List[str]:
    s = _normalize_for_exact(text)
    return re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", s)


def _char_f1(pred: str, gt: str) -> float:
    p = _normalize_for_exact(pred).replace(" ", "")
    g = _normalize_for_exact(gt).replace(" ", "")
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    return SequenceMatcher(None, p, g).ratio()


def _token_f1(pred: str, gt: str) -> float:
    p_toks = _tokenize(pred)
    g_toks = _tokenize(gt)
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    p_count: Dict[str, int] = {}
    g_count: Dict[str, int] = {}
    for tok in p_toks:
        p_count[tok] = p_count.get(tok, 0) + 1
    for tok in g_toks:
        g_count[tok] = g_count.get(tok, 0) + 1
    inter = sum(min(cnt, g_count.get(tok, 0)) for tok, cnt in p_count.items())
    if inter == 0:
        return 0.0
    precision = inter / len(p_toks)
    recall = inter / len(g_toks)
    return (2 * precision * recall) / (precision + recall)


def _exact_match(a: str, b: str) -> bool:
    return _normalize_for_exact(a) == _normalize_for_exact(b)


# ---- Parsing ---- #


def _parse_ground_truths(ground_truth: str) -> List[str]:
    gt = (ground_truth or "").strip()
    if not gt:
        return []
    try:
        obj = ast.literal_eval(gt)
        if isinstance(obj, tuple) and len(obj) > 0:
            if all(isinstance(x, (int, float)) for x in obj):
                return [gt]
        if isinstance(obj, (list, tuple)):
            vals = [str(x).strip() for x in obj if str(x).strip()]
            if vals:
                return vals
    except Exception:
        pass
    return [gt]


def _strip_code_fence(text: str) -> str:
    return FENCE_PATTERN.sub("", (text or "").strip()).strip()


def _extract_final_span(output: str) -> str:
    text = (output or "").strip()
    if not text:
        return ""

    tag_matches = ANSWER_TAG_PATTERN.findall(text)
    if tag_matches:
        candidate = (tag_matches[-1] or "").strip()
        if candidate:
            return candidate

    cue_matches = list(FINAL_CUE_PATTERN.finditer(text))
    if cue_matches:
        candidate = (cue_matches[-1].group(1) or "").strip()
        if candidate:
            return _strip_code_fence(candidate)

    boxed_matches = BOXED_PATTERN.findall(text)
    if boxed_matches:
        candidate = (boxed_matches[-1] or "").strip()
        if candidate:
            return candidate

    lines = [ln.strip() for ln in _strip_code_fence(text).splitlines() if ln.strip()]
    if lines:
        return lines[-1]
    return text


def extract_answer(output: str) -> Optional[str]:
    """Extract final answer span with robust fallback extraction.

    Args:
        output: Raw model output.

    Returns:
        Extracted answer string, or None if output is empty.
    """
    span = _extract_final_span(output).strip()
    return span if span else None


# ---- Type routing ---- #


YES_TOKENS = {
    "yes", "y", "true", "t", "correct", "right",
    "是", "对", "正确", "有",
}
NO_TOKENS = {
    "no", "n", "false", "f", "incorrect", "wrong",
    "否", "不", "不是", "错误", "无",
}


def _extract_numbers(text: str) -> List[float]:
    nums = re.findall(r"[+-]?\d+(?:\.\d+)?", unicodedata.normalize("NFKC", text or ""))
    result: List[float] = []
    for num_str in nums:
        try:
            result.append(float(num_str))
        except Exception:
            continue
    return result


def _parse_numeric(text: str) -> Optional[float]:
    s = _normalize_text(text)
    if not s:
        return None
    s = s.replace(",", "")
    if s.endswith("%"):
        try:
            return float(s[:-1].strip()) / 100.0
        except Exception:
            return None
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?/[+-]?\d+(?:\.\d+)?", s):
        try:
            num_str, den_str = s.split("/")
            den = float(den_str)
            if abs(den) < 1e-12:
                return None
            return float(num_str) / den
        except Exception:
            return None
    try:
        return float(s)
    except Exception:
        return None


def _is_integer_literal(text: str) -> bool:
    s = unicodedata.normalize("NFKC", (text or "").strip()).replace(",", "")
    return bool(re.fullmatch(r"[+-]?\d+", s))


def _decimal_places(text: str) -> int:
    s = unicodedata.normalize("NFKC", (text or "").strip()).replace(",", "")
    match = re.fullmatch(r"[+-]?\d+\.(\d+)", s)
    return len(match.group(1)) if match else 0


def _is_percent_literal(text: str) -> bool:
    s = unicodedata.normalize("NFKC", text or "").lower()
    return "%" in s or "percent" in s or "percentage" in s or "百分点" in s


def _is_continuous_numeric_task(task_meta: Optional[Dict[str, Any]]) -> bool:
    """Return True only for tasks explicitly marked as approximate/continuous."""
    if not isinstance(task_meta, dict):
        return False
    mode = str(task_meta.get("numeric_mode", "")).lower()
    if mode in {"continuous", "approx", "approximate", "measurement"}:
        return True
    return bool(task_meta.get("allow_relative_tolerance", False))


def _numeric_subtype(gt_raw: str, task_meta: Optional[Dict[str, Any]]) -> str:
    if _is_continuous_numeric_task(task_meta):
        return "continuous_measurement"
    if _is_percent_literal(gt_raw):
        return "percent_probability"
    if _is_integer_literal(gt_raw):
        return "discrete_exact"
    if _decimal_places(gt_raw) > 0:
        return "fixed_decimal"
    return "discrete_exact"


def _normalize_yes_no_label(text: str) -> str:
    s = _normalize_for_exact(text)
    if re.search(r"\bnot\s+(false|wrong|incorrect)\b", s):
        return "yes"
    if re.search(r"\bnot\s+(true|correct|right)\b", s):
        return "no"
    toks = set(_tokenize(s))
    if toks & YES_TOKENS and not (toks & NO_TOKENS):
        return "yes"
    if toks & NO_TOKENS and not (toks & YES_TOKENS):
        return "no"
    if s in YES_TOKENS:
        return "yes"
    if s in NO_TOKENS:
        return "no"
    return "unknown"


def _route_type(gt_list: Sequence[str]) -> str:
    if not gt_list:
        return "short_phrase"
    if len(gt_list) > 1:
        nums = [_parse_numeric(x) for x in gt_list]
        if all(v is not None for v in nums):
            return "multi_numeric_set"
        return "multi_text_set"

    gt = gt_list[0]
    if _normalize_yes_no_label(gt) != "unknown":
        return "yes_no"

    gt_norm = _normalize_for_exact(gt)
    if re.fullmatch(r"[a-h]", gt_norm):
        return "option_letter"
    if re.fullmatch(r"\(\s*[a-z]\s*\)", gt_norm):
        return "option_letter"
    if _parse_numeric(gt) is not None:
        return "numeric"

    tok_n = len(_tokenize(gt_norm))
    char_n = len(gt_norm)
    if char_n <= 12 and tok_n <= 3:
        return "short_phrase"
    if char_n <= 40:
        return "medium_phrase"
    return "long_sentence"


# ---- Scorers ---- #


def _score_yes_no(pred: str, gt: str) -> Tuple[float, int]:
    p_label = _normalize_yes_no_label(pred)
    g_label = _normalize_yes_no_label(gt)
    ok = int(p_label != "unknown" and g_label != "unknown" and p_label == g_label)
    return float(ok), ok


def _score_option_letter(pred: str, gt: str) -> Tuple[float, int]:
    pred_norm = _normalize_for_exact(pred)
    gt_norm = _normalize_for_exact(gt)

    if _exact_match(pred, gt):
        return 1.0, 1

    gt_paren_match = re.fullmatch(r"\(\s*([a-z])\s*\)", gt_norm)
    if gt_paren_match:
        inner = gt_paren_match.group(1)
        if re.fullmatch(r"[a-z]", pred_norm) and pred_norm == inner:
            return 0.5, 0

    pred_clean = re.sub(r"^[\(\[]?([a-z])[\)\]\.\s]*$", r"\1", pred_norm)
    gt_clean = re.sub(r"^[\(\[]?([a-z])[\)\]\.\s]*$", r"\1", gt_norm)
    if pred_clean == gt_clean:
        return 1.0, 1

    match = re.match(r"^[\(\[]?([a-z])[\)\]\.\s:]+(.+)$", pred_norm)
    if match and match.group(1) == gt_clean:
        return 1.0, 1

    return 0.0, 0


def _score_numeric(
    pred: str,
    gt: str,
    cfg: JudgeConfig,
    *,
    task_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[float, int]:
    p_val = _parse_numeric(pred)
    g_val = _parse_numeric(gt)
    if p_val is None or g_val is None:
        soft = min(cfg.numeric_parse_fail_soft_cap, _char_f1(pred, gt))
        return soft, 0

    subtype = _numeric_subtype(gt, task_meta)
    abs_err = abs(p_val - g_val)
    rel_err = abs_err / max(abs(g_val), cfg.numeric_rel_eps)

    if subtype == "discrete_exact":
        hard = int(abs_err <= cfg.numeric_exact_eps)
        return float(hard), hard

    if subtype == "fixed_decimal":
        dec = _decimal_places(gt)
        abs_tol = 0.5 * (10 ** (-dec)) if dec > 0 else cfg.numeric_exact_eps
        hard = int(abs_err <= abs_tol)
        soft = max(0.0, min(1.0, 1.0 - (abs_err / max(abs_tol, 1e-12))))
        return soft, hard

    if subtype == "percent_probability":
        pp_err = abs_err * 100.0
        pp_tol = max(1e-9, cfg.numeric_percent_pp_tol)
        hard = int(pp_err <= pp_tol)
        soft = max(0.0, min(1.0, 1.0 - (pp_err / pp_tol)))
        return soft, hard

    # continuous_measurement
    hard = int(abs_err <= cfg.numeric_abs_tol or rel_err <= cfg.numeric_rel_tol)
    decay = min(abs_err / max(cfg.numeric_abs_tol, 1e-12), rel_err / max(cfg.numeric_rel_tol, 1e-12))
    soft = max(0.0, min(1.0, 1.0 - decay))
    return soft, hard


def _is_symbol_only_span(text: str) -> bool:
    n = _normalize_for_exact(text or "")
    return bool(n) and len(_tokenize(n)) == 0


def _ws_stripped_equal(pred: str, gt: str) -> bool:
    p = _normalize_for_exact(pred)
    g = _normalize_for_exact(gt)
    if not p or not g:
        return False
    return re.sub(r"\s+", "", p) == re.sub(r"\s+", "", g)


def _score_short_phrase(pred: str, gt: str, cfg: JudgeConfig) -> Tuple[float, int]:
    if _exact_match(pred, gt):
        return 1.0, 1
    if _is_symbol_only_span(pred) and _is_symbol_only_span(gt) and _ws_stripped_equal(pred, gt):
        return 0.5, 0
    sim = SequenceMatcher(None, _normalize_for_exact(pred), _normalize_for_exact(gt)).ratio()
    if sim >= 0.92:
        return min(cfg.short_soft_edit_cap, 0.5), 0
    if sim >= 0.85:
        return min(cfg.short_soft_edit_cap, 0.35), 0
    return 0.0, 0


def _negation_conflict(pred: str, gt: str) -> bool:
    p = _normalize_for_exact(pred)
    g = _normalize_for_exact(gt)
    neg_pat = r"\b(no|not|never|none|n't)\b|不|没|无|非|不是"
    return bool(re.search(neg_pat, p)) != bool(re.search(neg_pat, g))


def _numeric_conflict_penalty(pred: str, gt: str) -> float:
    p_nums = _extract_numbers(pred)
    g_nums = _extract_numbers(gt)
    if not g_nums:
        return 0.0
    matched = sum(
        1 for gn in g_nums
        if any(abs(gn - pn) <= max(1e-6, 0.01 * max(abs(gn), 1.0)) for pn in p_nums)
    )
    mismatches = max(0, len(g_nums) - matched)
    return min(0.3, 0.15 * mismatches)


def _score_medium_long(pred: str, gt: str) -> Tuple[float, int]:
    if _exact_match(pred, gt):
        return 1.0, 1
    if _is_symbol_only_span(pred) and _is_symbol_only_span(gt) and _ws_stripped_equal(pred, gt):
        return 0.5, 0
    base = 0.7 * _char_f1(pred, gt) + 0.3 * _token_f1(pred, gt)
    penalty = (0.25 if _negation_conflict(pred, gt) else 0.0) + _numeric_conflict_penalty(pred, gt)
    return max(0.0, min(1.0, base - penalty)), 0


def _norm_list(vals: Sequence[str]) -> List[str]:
    return [_normalize_for_exact(v) for v in vals if _normalize_for_exact(v)]


def _multiset_f1(pred_items: Sequence[str], gt_items: Sequence[str]) -> float:
    p_count: Dict[str, int] = {}
    g_count: Dict[str, int] = {}
    for item in pred_items:
        p_count[item] = p_count.get(item, 0) + 1
    for item in gt_items:
        g_count[item] = g_count.get(item, 0) + 1
    inter = sum(min(cnt, g_count.get(tok, 0)) for tok, cnt in p_count.items())
    if not pred_items and not gt_items:
        return 1.0
    if not pred_items or not gt_items:
        return 0.0
    prec = inter / len(pred_items)
    rec = inter / len(gt_items)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def _score_multi_set(
    pred_items: Sequence[str],
    gt_items: Sequence[str],
    cfg: JudgeConfig,
    numeric: bool = False,
) -> Tuple[float, int]:
    if numeric:
        p_nums = [x for x in (_parse_numeric(v) for v in pred_items) if x is not None]
        g_nums = [x for x in (_parse_numeric(v) for v in gt_items) if x is not None]
        pred_norm = [f"{x:.12g}" for x in p_nums]
        gt_norm_list = [f"{x:.12g}" for x in g_nums]
    else:
        pred_norm = _norm_list(pred_items)
        gt_norm_list = _norm_list(gt_items)

    if cfg.set_mode == "set":
        pred_set = sorted(set(pred_norm))
        gt_set = sorted(set(gt_norm_list))
        hard = int(pred_set == gt_set)
        return _multiset_f1(pred_set, gt_set), hard

    hard = int(sorted(pred_norm) == sorted(gt_norm_list))
    return _multiset_f1(pred_norm, gt_norm_list), hard


def _is_short_candidate_piece(piece: str) -> bool:
    s = _normalize_for_exact(piece)
    if not s:
        return False
    return len(_tokenize(s)) <= 6 and len(s) <= 40


def _split_candidates(final_span: str, cfg: JudgeConfig) -> List[str]:
    if not final_span:
        return []
    base = final_span.strip()
    if not cfg.enable_candidate_split:
        return [base]

    pieces = [base]
    for sep_pat in [r"\|", r";", r"；", r"\bor\b", r"或者"]:
        new_pieces: List[str] = []
        for piece in pieces:
            split_parts = [x.strip() for x in re.split(sep_pat, piece, flags=re.IGNORECASE) if x.strip()]
            new_pieces.extend(split_parts if split_parts else [piece])
        pieces = new_pieces

    if cfg.split_on_comma_for_short_candidates and len(pieces) == 1:
        maybe = [x.strip() for x in re.split(r",|，", pieces[0]) if x.strip()]
        if len(maybe) > 1 and all(_is_short_candidate_piece(x) for x in maybe):
            pieces = maybe

    dedup: List[str] = []
    seen: set[str] = set()
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        key = _normalize_for_exact(piece)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(piece)
    return dedup or [base]


def _clip01(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return 0.0
    return max(0.0, min(1.0, x))


# ---- Public API ---- #


def compute_answer_judgement(
    answer: str,
    ground_truth: str,
    *,
    numeric_tolerance: float = 0.02,
    f1_threshold: float = 0.5,
    task_meta: Optional[Dict[str, Any]] = None,
    cfg: JudgeConfig = CFG,
) -> Dict[str, Any]:
    """Return detailed judgement with both soft and hard correctness signals.

    Args:
        answer: Extracted answer string.
        ground_truth: Reference answer string (may be a Python-literal list).
        numeric_tolerance: Relative tolerance for numeric answers.
        f1_threshold: Kept for API compatibility; not used directly.
        task_meta: Optional task metadata (e.g. numeric_mode).
        cfg: Judge configuration overrides.

    Returns:
        Dict with keys: soft_score, hard_correct, answer_type,
        extracted_answer, candidates.
    """
    _ = f1_threshold  # kept for API compat

    cfg_run = JudgeConfig(
        numeric_abs_tol=cfg.numeric_abs_tol,
        numeric_rel_tol=max(1e-9, numeric_tolerance),
        numeric_rel_eps=cfg.numeric_rel_eps,
        numeric_parse_fail_soft_cap=cfg.numeric_parse_fail_soft_cap,
        numeric_exact_eps=cfg.numeric_exact_eps,
        numeric_percent_pp_tol=cfg.numeric_percent_pp_tol,
        short_soft_edit_cap=cfg.short_soft_edit_cap,
        enable_candidate_split=cfg.enable_candidate_split,
        split_on_comma_for_short_candidates=cfg.split_on_comma_for_short_candidates,
        set_mode=cfg.set_mode,
    )

    gt_list = _parse_ground_truths(ground_truth)
    ans_span = answer or ""
    pred_candidates = _split_candidates(ans_span, cfg_run) or [ans_span]
    ans_type = _route_type(gt_list)

    if not gt_list:
        return {
            "soft_score": 0.0,
            "hard_correct": 0,
            "answer_type": ans_type,
            "extracted_answer": ans_span,
            "candidates": pred_candidates,
        }

    soft_best = 0.0
    hard_best = 0

    if ans_type in {"multi_text_set", "multi_numeric_set"}:
        soft_best, hard_best = _score_multi_set(
            pred_candidates, gt_list, cfg_run, numeric=(ans_type == "multi_numeric_set")
        )
    else:
        gt_ref = gt_list[0]
        for cand in pred_candidates:
            if ans_type == "yes_no":
                soft, hard = _score_yes_no(cand, gt_ref)
            elif ans_type == "option_letter":
                soft, hard = _score_option_letter(cand, gt_ref)
            elif ans_type == "numeric":
                soft, hard = _score_numeric(cand, gt_ref, cfg_run, task_meta=task_meta)
            elif ans_type == "short_phrase":
                soft, hard = _score_short_phrase(cand, gt_ref, cfg_run)
            else:
                soft, hard = _score_medium_long(cand, gt_ref)
            if soft > soft_best:
                soft_best = soft
            if hard > hard_best:
                hard_best = hard

        # Penalize ambiguous multi-candidate predictions.
        n = max(1, len(pred_candidates))
        soft_best = soft_best / float(n)
        hard_best = int(hard_best == 1 and n == 1)

    return {
        "soft_score": _clip01(soft_best),
        "hard_correct": int(hard_best),
        "answer_type": ans_type,
        "extracted_answer": ans_span,
        "candidates": pred_candidates,
    }


def compute_answer_correctness(
    answer: str,
    ground_truth: str,
    numeric_tolerance: float = 0.02,
    f1_threshold: float = 0.5,
) -> float:
    """Return soft correctness score in [0, 1].

    Wraps ``compute_answer_judgement`` for use in RewardConfig.

    Args:
        answer: Extracted answer string.
        ground_truth: Reference answer string.
        numeric_tolerance: Relative tolerance for numeric answers.
        f1_threshold: Kept for API compatibility.

    Returns:
        Soft score in [0, 1].
    """
    detail = compute_answer_judgement(
        answer=answer,
        ground_truth=ground_truth,
        numeric_tolerance=numeric_tolerance,
        f1_threshold=f1_threshold,
    )
    return float(detail["soft_score"])


def compute_final_reward(*args: float) -> float:
    """Compute final reward from component scores.

    Accepts either:
    - 4 args: (format, correctness, fw, cw)
    - 6 args: (format, scorer, correctness, fw, sw, cw)

    Args:
        *args: Component scores and weights (see above).

    Returns:
        Weighted sum of components.

    Raises:
        TypeError: If the number of arguments is not 4 or 6.
    """
    if len(args) == 4:
        format_r, correctness, fw, cw = args
        return fw * format_r + cw * correctness
    if len(args) == 6:
        format_r, scorer_r, correctness, fw, sw, cw = args
        return fw * format_r + sw * scorer_r + cw * correctness
    raise TypeError(f"compute_final_reward expected 4 or 6 args, got {len(args)}")


REWARD = RewardConfig(
    name="v3",
    extract_answer=extract_answer,
    compute_answer_correctness=compute_answer_correctness,
    compute_final_reward=compute_final_reward,
)

register("v3", REWARD)
