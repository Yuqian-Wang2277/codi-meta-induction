"""CoDI strategy generation agent.

Trains ONLY strategy-generation tokens using answer quality as a reward signal.
All non-strategy LLM calls use raw httpx to bypass OpenAI SDK tracing.

Reward modes
------------
codi (default):
    Decoupled architecture. A frozen Answer Solver evaluates answer quality.
    Reward = R_EIR × (1 + β · R_ICR)

codi_e2e (ablation):
    The strategy model itself is reused as the answer evaluator.
    Reward formula identical to codi mode.

hybrid_grounded:
    OC-scorer + grounded proxy + format, combined by compute_hybrid_reward.

scorer_only:
    OC-scorer reward only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, TypedDict, cast

import httpx
from openai import AsyncOpenAI

import agentlightning as agl

from .dataset import problem_key as _problem_key_fn
from .prompt import format_examples, load_prompt, list_versions as list_prompt_versions
from .reward import RewardConfig, compute_format_reward, extract_strategy, get_reward_config
from .reward.codi import MAX_STRATEGY_CHARS, compute_eir, compute_icr
from .reward.format_reward import parse_strategy_ir
from .reward.hybrid import (
    compute_hybrid_reward,
    evaluate_strategy_k_samples,
    normalize_four_dim_weights,
    parse_oc_scorer_response,
    select_effective_proxy,
    select_representative_answer,
)
from .reward.judge import compute_answer_judgement

logger = logging.getLogger(__name__)


class StrategyGenerationTask(TypedDict):
    """Task schema for CoDI strategy generation training.

    Attributes:
        problem_type: Category of the task (e.g. subtask name).
        examples: Few-shot examples with 'input' and 'target' fields.
        num_shots: Number of few-shot examples included.
        problem: Target problem for reward evaluation.
        ground_truth: Reference answer.
        ground_truths: All valid reference answers.
        source_problem_type: Source subtask identifier.
        task_meta: Extra metadata (subtask, expected_answer_format, etc.).
    """

    problem_type: str
    examples: List[Dict[str, Any]]
    num_shots: int
    problem: str
    ground_truth: str
    ground_truths: List[str]
    source_problem_type: Optional[str]
    task_meta: Dict[str, Any]


class _SafeFormatDict(dict):
    """dict subclass that returns '' for missing str.format keys."""

    def __missing__(self, key: str) -> str:
        return ""


class StrategyGenerationAgent(agl.LitAgent["StrategyGenerationTask"]):
    """Agent that trains strategy generation using answer quality as reward.

    Rollout flow (CoDI mode):
        1. Generate strategy via traced LLM call (trained by VERL).
        2. Apply three-section format gate using parse_strategy_ir.
        3. Call frozen Answer Solver with logprobs=True for ICR.
        4. Compute R = R_EIR × (1 + β · R_ICR); update EMA baseline.
    """

    def __init__(
        self,
        save_full_output: bool = True,
        rollout_traces_dir: Optional[str] = None,
        validation_output_dir: Optional[str] = None,
        experiment_id: Optional[str] = None,
        test_freq: int = 50,
        # Reward weights
        format_weight: float = 0.0,
        correctness_weight: float = 0.0,
        scorer_weight: float = 0.9,
        proxy_weight: float = 0.5,
        reward_mode: str = "scorer_only",
        grounded_proxy_k: int = 4,
        eval_problems_per_subtask: int = 0,
        numeric_tolerance: float = 0.02,
        f1_threshold: float = 0.5,
        # Strategy scorer (optional)
        strategy_scorer_base_url: str = "",
        strategy_scorer_model: str = "",
        strategy_scoring_prompt_version: str = "four_dim",
        oc_four_dim_weights: Optional[Tuple[float, float, float, float]] = None,
        strategy_scorer_timeout_sec: float = 120.0,
        # Frozen Answer Solver
        answer_model_base_url: str = "",
        answer_model_name: str = "",
        use_strategy_for_answer: bool = True,
        skip_strategy_generation: bool = False,
        answer_temperature: Optional[float] = None,
        val_answer_temperature: Optional[float] = None,
        use_hard_correctness_metric: bool = False,
        strategy_no_think: bool = False,
        strategy_repetition_penalty: Optional[float] = 1.1,
        answer_no_think: bool = False,
        answer_max_tokens: Optional[int] = None,
        answer_request_retries: int = 3,
        answer_retry_delay_sec: float = 1.0,
        answer_fallback_rollout_on_failure: bool = True,
        # Prompt and reward versions
        strategy_prompt_version: str = "semi_structured",
        answer_prompt_version: str = "v1",
        reward_version: str = "v3",
        # CoDI reward: R_EIR × (1 + β·R_ICR)
        baseline_cache: Optional[Dict[str, float]] = None,
        ema_gamma: float = 0.9,
        beta: float = 0.5,
        eir_k: float = 10.0,
        alpha_up: float = 0.7,
        alpha_down: float = 0.3,
        compute_eval_icr: bool = False,
    ) -> None:
        super().__init__()
        self.save_full_output = save_full_output
        self.experiment_id = experiment_id
        self.test_freq = test_freq

        # Reward
        self.format_weight = format_weight
        self.correctness_weight = correctness_weight
        self.scorer_weight = scorer_weight
        self.proxy_weight = proxy_weight
        self.reward_mode = reward_mode
        if self.reward_mode not in {"scorer_only", "hybrid_grounded"}:
            raise ValueError(f"Unsupported reward_mode: {self.reward_mode!r}")
        self.grounded_proxy_k = max(1, grounded_proxy_k)
        self.eval_problems_per_subtask = max(0, eval_problems_per_subtask)
        self.numeric_tolerance = numeric_tolerance
        self.f1_threshold = f1_threshold

        # Strategy scorer
        self.strategy_scorer_base_url = strategy_scorer_base_url
        self.strategy_scorer_model = strategy_scorer_model
        self.oc_four_dim_weights = oc_four_dim_weights
        self.strategy_scorer_timeout_sec = max(1.0, float(strategy_scorer_timeout_sec))

        # Answer Solver
        self.answer_model_base_url = answer_model_base_url
        self.answer_model_name = answer_model_name
        self.use_strategy_for_answer = use_strategy_for_answer
        self.skip_strategy_generation = skip_strategy_generation
        self.answer_temperature = answer_temperature
        self.val_answer_temperature = val_answer_temperature
        self.use_hard_correctness_metric = use_hard_correctness_metric
        self.strategy_no_think = strategy_no_think
        self.strategy_repetition_penalty = strategy_repetition_penalty
        self.answer_no_think = answer_no_think
        self.answer_max_tokens = answer_max_tokens
        self.answer_request_retries = max(1, int(answer_request_retries))
        self.answer_retry_delay_sec = max(0.0, float(answer_retry_delay_sec))
        self.answer_fallback_rollout_on_failure = answer_fallback_rollout_on_failure

        # Prompts and reward config
        self.strategy_prompt = load_prompt("strategy_generation", strategy_prompt_version)
        self.answer_prompt = load_prompt("answer_generation", answer_prompt_version)
        self.reward_config: RewardConfig = get_reward_config(reward_version)
        self._strategy_prompt_version = strategy_prompt_version
        # semi_structured uses the three-section parse gate
        self._use_structured_gate = strategy_prompt_version == "semi_structured"

        # Scorer prompt (loaded only when a scorer URL is set)
        self.scoring_prompt: Optional[Dict[str, str]] = None
        if self.strategy_scorer_base_url:
            self.scoring_prompt = load_prompt("strategy_scoring", strategy_scoring_prompt_version)

        # CoDI reward parameters
        self._baseline_cache: Dict[str, float] = dict(baseline_cache) if baseline_cache else {}
        self._ema_gamma = float(ema_gamma)
        self._beta = float(beta)
        self._eir_k = float(eir_k)
        self._alpha_up = float(alpha_up)
        self._alpha_down = float(alpha_down)
        self._compute_eval_icr = compute_eval_icr

        # Trace and validation state
        self.rollout_traces_dir = rollout_traces_dir
        self.validation_output_dir = validation_output_dir
        self.traces_file: Optional[str] = None
        self.validation_outputs: List[Dict[str, Any]] = []
        self.last_rollout_mode: Optional[str] = None
        self.validation_step_counter: int = 0
        self._worker_id: Optional[int] = None
        self._pending_merge_step: Optional[int] = None

        if rollout_traces_dir:
            trace_dir = os.path.join(rollout_traces_dir, experiment_id) if experiment_id else rollout_traces_dir
            os.makedirs(trace_dir, exist_ok=True)
            self.traces_file = os.path.join(trace_dir, "rollout_traces.jsonl")

        if validation_output_dir:
            val_dir = os.path.join(validation_output_dir, experiment_id) if experiment_id else validation_output_dir
            os.makedirs(val_dir, exist_ok=True)
            self.validation_output_dir = val_dir

        logger.info(
            "StrategyGenerationAgent initialized: mode=%s, beta=%.2f, ema_gamma=%.2f, "
            "baseline_entries=%d, answer_url=%s",
            reward_mode,
            self._beta,
            self._ema_gamma,
            len(self._baseline_cache),
            "SET" if answer_model_base_url else "training-model",
        )

    # ---- Worker / validation helpers ---- #

    @property
    def worker_id(self) -> int:
        if self._worker_id is None:
            self._worker_id = os.getpid()
        return self._worker_id

    @worker_id.setter
    def worker_id(self, value: int) -> None:
        self._worker_id = value

    def save_validation_outputs(self, step: int) -> Optional[str]:
        """Flush buffered validation outputs to a per-worker JSON file.

        Args:
            step: Training step number (used in file name).

        Returns:
            Path to saved file, or None on failure.
        """
        if not self.validation_output_dir or not self.validation_outputs:
            return None

        if self._pending_merge_step is not None:
            self._merge_worker_validation_files(self._pending_merge_step)

        out_path = os.path.join(
            self.validation_output_dir,
            f"validation_step{step}_worker{self.worker_id}.json",
        )
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(self.validation_outputs, fh, ensure_ascii=False, indent=2)
            logger.info(
                "[Worker %s] Saved %d validation outputs to: %s",
                self.worker_id,
                len(self.validation_outputs),
                out_path,
            )
            self.validation_outputs = []
        except Exception as exc:
            logger.error("[Worker %s] Failed to save validation outputs: %s", self.worker_id, exc)
            return None

        self._pending_merge_step = step
        return out_path

    def _append_validation_entry_to_worker_file(
        self, step: int, entry: Dict[str, Any]
    ) -> Optional[str]:
        """Append one validation entry to the worker shard file on disk."""
        if not self.validation_output_dir:
            return None
        worker_file = os.path.join(
            self.validation_output_dir,
            f"validation_step{step}_worker{self.worker_id}.json",
        )
        try:
            existing: List[Dict[str, Any]] = []
            if os.path.exists(worker_file):
                with open(worker_file, encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, list):
                    existing = [row for row in loaded if isinstance(row, dict)]
            existing.append(entry)
            with open(worker_file, "w", encoding="utf-8") as fh:
                json.dump(existing, fh, ensure_ascii=False, indent=2)
            return worker_file
        except Exception as exc:
            logger.warning(
                "[Worker %s] Failed to append validation entry to %s: %s",
                self.worker_id,
                worker_file,
                exc,
            )
            return None

    def _merge_worker_validation_files(self, step: int) -> Optional[str]:
        """Merge all worker shard files for a given step into one global file."""
        import glob as _glob

        if not self.validation_output_dir:
            return None
        pattern = os.path.join(self.validation_output_dir, f"validation_step{step}_worker*.json")
        worker_files = _glob.glob(pattern)
        if not worker_files:
            return None

        all_outputs: List[Dict[str, Any]] = []
        for wf in sorted(worker_files):
            try:
                with open(wf, encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, list):
                    all_outputs.extend(data)
            except Exception as exc:
                logger.warning("Failed to load worker file %s: %s", wf, exc)

        if not all_outputs:
            return None

        merged_path = os.path.join(self.validation_output_dir, f"validation_global_step{step}.json")
        try:
            with open(merged_path, "w", encoding="utf-8") as fh:
                json.dump(all_outputs, fh, ensure_ascii=False, indent=2)
            return merged_path
        except Exception as exc:
            logger.error("Failed to write merged validation file: %s", exc)
            return None

    # ---- Utility ---- #

    @staticmethod
    def _normalize_base_url(url: str) -> str:
        return (url or "").rstrip("/")

    def _answer_max_tokens_for_llm(self, llm: Any) -> int:
        if self.answer_max_tokens is not None:
            return int(self.answer_max_tokens)
        return int(llm.sampling_parameters.get("max_tokens", 16384))

    def _format_answer_user_prompt(self, strategy: str, problem: str, examples_text: str = "") -> str:
        return self.answer_prompt["user"].format(
            strategy=strategy,
            examples_text=examples_text,
            problem=problem,
        )

    # ---- Answer Solver calls (un-traced) ---- #

    async def _post_answer_with_logprobs(
        self,
        base_url: str,
        api_key: str,
        model: str,
        strategy: str,
        problem: str,
        temperature: float,
        max_tokens: int,
        seed: Optional[int] = None,
        examples_text: str = "",
    ) -> Tuple[str, List[float]]:
        """Single Answer Solver call requesting per-token logprobs for ICR.

        Returns:
            (content, token_logprobs) — both empty/[] on any failure.
        """
        url = f"{self._normalize_base_url(base_url)}/chat/completions"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": self.answer_prompt["system"]},
                {"role": "user", "content": self._format_answer_user_prompt(strategy, problem, examples_text)},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "logprobs": True,
        }
        if seed is not None:
            payload["seed"] = seed
        if self.answer_no_think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Answer Solver call failed (url=%s): %s", url, exc)
            return "", []

        choices = data.get("choices", [])
        if not choices:
            return "", []

        content: str = choices[0].get("message", {}).get("content", "") or ""
        token_logprobs: List[float] = []
        try:
            lp_data = choices[0].get("logprobs") or {}
            token_logprobs = [float(tok["logprob"]) for tok in (lp_data.get("content") or []) if "logprob" in tok]
        except Exception as exc:
            logger.warning("Failed to parse logprobs (ICR=0.0): %s", exc)

        return content, token_logprobs

    async def _post_answer_once(
        self,
        base_url: str,
        api_key: str,
        model: str,
        strategy: str,
        problem: str,
        temperature: float,
        max_tokens: int,
        seed: Optional[int] = None,
        examples_text: str = "",
    ) -> str:
        """Single Answer Solver call without logprobs. Returns "" on any failure."""
        url = f"{self._normalize_base_url(base_url)}/chat/completions"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": self.answer_prompt["system"]},
                {"role": "user", "content": self._format_answer_user_prompt(strategy, problem, examples_text)},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if self.answer_no_think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            logger.warning("Answer HTTP error %s (url=%s): %s", exc.response.status_code, url, exc.response.text[:200])
            return ""
        except (httpx.TimeoutException, httpx.RequestError, json.JSONDecodeError) as exc:
            logger.warning("Answer request error (url=%s): %s", url, exc)
            return ""

        choices = data.get("choices", [])
        return choices[0].get("message", {}).get("content", "") or "" if choices else ""

    async def _generate_answer_untraced(
        self,
        base_url: str,
        api_key: str,
        model: str,
        strategy: str,
        problem: str,
        temperature: float,
        max_tokens: int,
        seed: Optional[int] = None,
        *,
        examples_text: str = "",
        rollout_fallback_base_url: Optional[str] = None,
        rollout_fallback_model: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Generate an answer using raw httpx — NOT captured by AGL tracing.

        Retries on the primary endpoint, then optionally falls back to the
        rollout/training model when the dedicated Answer Solver fails.

        Returns:
            (content, source_tag) where source_tag is one of
            "primary", "rollout_fallback", or "none".
        """
        primary_url = self._normalize_base_url(base_url)
        fallback_url = self._normalize_base_url(rollout_fallback_base_url or "")
        fallback_model = rollout_fallback_model or ""
        has_distinct_fallback = bool(
            fallback_url
            and fallback_model
            and (fallback_url != primary_url or fallback_model != model)
        )

        async def _attempt(bu: str, md: str, label: str) -> str:
            for attempt_idx in range(self.answer_request_retries):
                out = await self._post_answer_once(bu, api_key, md, strategy, problem, temperature, max_tokens, seed, examples_text)
                if out:
                    return out
                if attempt_idx + 1 < self.answer_request_retries and self.answer_retry_delay_sec > 0:
                    await asyncio.sleep(self.answer_retry_delay_sec)
            logger.warning("Answer exhausted %d retries for %s url=%s", self.answer_request_retries, label, bu)
            return ""

        text = await _attempt(base_url, model, "primary")
        if text:
            return text, "primary"
        if self.answer_fallback_rollout_on_failure and has_distinct_fallback:
            fallback_text = await _attempt(fallback_url, fallback_model, "rollout_fallback")
            if fallback_text:
                logger.info("Answer recovered via rollout-model fallback (primary failed: %s)", primary_url)
                return fallback_text, "rollout_fallback"
        return "", "none"

    # ---- Strategy scorer (un-traced) ---- #

    def _oc_weight_pct_strings(self) -> Tuple[str, str, str, str]:
        wa, wb, wc, wd = normalize_four_dim_weights(self.oc_four_dim_weights)
        return (f"{100.0 * wa:.1f}%", f"{100.0 * wb:.1f}%", f"{100.0 * wc:.1f}%", f"{100.0 * wd:.1f}%")

    async def _score_strategy_raw_untraced(
        self,
        strategy: str,
        examples_text: str,
        problem_type: str = "",
        problem: str = "",
        answer: str = "",
        correctness_label: str = "unknown",
        ground_truth: str = "",
        expected_answer_format: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        """Call scorer model and return raw response text; "" on failure."""
        if not self.strategy_scorer_base_url or not self.scoring_prompt:
            return ""

        w_a, w_b, w_c, w_d = self._oc_weight_pct_strings()
        format_values = _SafeFormatDict(
            strategy=strategy,
            examples_text=examples_text,
            task=problem_type,
            problem=problem,
            answer=answer,
            correctness_label=correctness_label,
            ground_truth=(ground_truth or "").strip() or "N/A",
            expected_answer_format=(expected_answer_format or "").strip() or "N/A",
            weight_a_pct=w_a,
            weight_b_pct=w_b,
            weight_c_pct=w_c,
            weight_d_pct=w_d,
        )

        payload = {
            "model": self.strategy_scorer_model,
            "messages": [
                {"role": "system", "content": self.scoring_prompt["system"]},
                {"role": "user", "content": self.scoring_prompt["user"].format_map(format_values)},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            async with httpx.AsyncClient(timeout=self.strategy_scorer_timeout_sec) as client:
                resp = await client.post(
                    f"{self.strategy_scorer_base_url}/chat/completions",
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
                resp.raise_for_status()
                data = resp.json()
            choices = data.get("choices", [])
            return choices[0].get("message", {}).get("content", "") or "" if choices else ""
        except Exception as exc:
            logger.warning("Strategy scoring failed (non-fatal): %s", exc)
            return ""

    # ---- CoDI reward branch ---- #

    async def _run_codi_rollout(
        self,
        task: "StrategyGenerationTask",
        strategy: str,
        rollout_id: str,
        llm: Any,
        base_url: str,
        examples_text: str,
        llm_seed: Optional[int],
    ) -> None:
        """Execute the CoDI reward branch: answer call + EIR×ICR + EMA update.

        Emits reward via ``agl.emit_reward`` and returns None.

        Format gate is enforced before calling this method.
        """
        task_key = _problem_key_fn(task["problem"])
        a_base = self._baseline_cache.get(task_key)
        if a_base is None:
            logger.warning(
                "[Rollout %s] CoDI: baseline not found (key=%s), emitting zero reward",
                rollout_id,
                task_key,
            )
            agl.emit_reward(
                {"final": 0.0, "format_ok": 1.0, "r_eir": 0.0, "r_icr": 0.0, "answer_soft": 0.0, "baseline_soft": -1.0},
                primary_key="final",
            )
            return

        ans_base_url = self.answer_model_base_url or base_url
        ans_api_key = llm.api_key or "dummy-key"
        ans_model = self.answer_model_name or llm.model
        ans_temp = (
            self.answer_temperature
            if self.answer_temperature is not None
            else float(llm.sampling_parameters.get("temperature", 0.7))
        )

        # Truncate strategy to prevent AS context overflow.
        strategy_for_as = strategy[:MAX_STRATEGY_CHARS]

        ans_content, token_logprobs = await self._post_answer_with_logprobs(
            base_url=ans_base_url,
            api_key=ans_api_key,
            model=ans_model,
            strategy=strategy_for_as,
            problem=task["problem"],
            temperature=ans_temp,
            max_tokens=self._answer_max_tokens_for_llm(llm),
            seed=llm_seed,
            examples_text=examples_text,
        )
        if not token_logprobs:
            logger.warning("[Rollout %s] CoDI: empty logprobs, ICR=0.0", rollout_id)

        extracted = self.reward_config.extract_answer(ans_content)
        if extracted:
            judgement = compute_answer_judgement(
                answer=extracted,
                ground_truth=task["ground_truth"],
                numeric_tolerance=self.numeric_tolerance,
                f1_threshold=self.f1_threshold,
                task_meta=task.get("task_meta", {}),
            )
            a_curr = float(judgement.get("soft_score", 0.0))
        else:
            a_curr = 0.0

        r_icr = compute_icr(token_logprobs)
        r_eir = compute_eir(a_curr, a_base, self._eir_k, self._alpha_up, self._alpha_down)
        final_reward = r_eir * (1.0 + self._beta * r_icr)

        logger.info(
            "[Rollout %s] CoDI: a_curr=%.3f, a_base=%.3f, r_eir=%.4f, r_icr=%.4f, final=%.4f",
            rollout_id,
            a_curr,
            a_base,
            r_eir,
            r_icr,
            final_reward,
        )

        # EMA update: b_τ ← γ·b_τ + (1−γ)·a_curr
        # Keeps the baseline tracking current model quality without leaking
        # within-group signals (update happens after reward is computed).
        new_baseline = self._ema_gamma * a_base + (1.0 - self._ema_gamma) * a_curr
        self._baseline_cache[task_key] = new_baseline

        agl.emit_reward(
            {
                "final": float(final_reward),
                "format_ok": 1.0,
                "r_eir": float(r_eir),
                "r_icr": float(r_icr),
                "answer_soft": float(a_curr),
                "baseline_soft": float(a_base),
            },
            primary_key="final",
        )

    # ---- Hybrid reward branch ---- #

    async def _run_hybrid_branch(
        self,
        task: "StrategyGenerationTask",
        strategy: str,
        format_reward: float,
        rollout_id: str,
        llm: Any,
        base_url: str,
        examples_text: str,
        llm_seed: Optional[int],
        is_validation: bool,
    ) -> Dict[str, Any]:
        """Execute the hybrid grounded + OC-scorer reward branch.

        Returns a dict of reward components for trace logging.
        """
        use_scorer = bool(self.strategy_scorer_base_url and self.scoring_prompt)
        ans_base_url = self.answer_model_base_url or base_url
        ans_api_key = llm.api_key or "dummy-key"
        ans_model = self.answer_model_name or llm.model
        hybrid_vias: List[str] = []

        async def _answer_once(bound_strategy: str) -> str:
            answer_strategy = bound_strategy if self.use_strategy_for_answer else ""
            ans_temp = (
                self.val_answer_temperature
                if (is_validation and self.val_answer_temperature is not None)
                else float(llm.sampling_parameters.get("temperature", 0.7))
            )
            text, via = await self._generate_answer_untraced(
                base_url=ans_base_url,
                api_key=ans_api_key,
                model=ans_model,
                strategy=answer_strategy,
                problem=task["problem"],
                temperature=ans_temp,
                max_tokens=self._answer_max_tokens_for_llm(llm),
                seed=llm_seed,
                examples_text=examples_text,
                rollout_fallback_base_url=base_url,
                rollout_fallback_model=llm.model,
            )
            hybrid_vias.append(via)
            return text

        eval_result = await evaluate_strategy_k_samples(
            strategy=strategy,
            targets=task.get("ground_truths", [task["ground_truth"]]),
            task_meta=task.get("task_meta", {}),
            answer_fn=_answer_once,
            extract_answer_fn=lambda text: self.reward_config.extract_answer(text),
            correctness_fn=lambda pred, target: self.reward_config.compute_answer_correctness(
                pred, target, self.numeric_tolerance, self.f1_threshold
            ),
            k=self.grounded_proxy_k,
        )

        answer_raw_list = list(eval_result["answer_raw_list"])
        router_scores = list(eval_result["router_scores"])
        grounded_proxy = float(eval_result["grounded_proxy"])
        soft_mean = float(eval_result["soft_correctness_mean"])
        answer_used_fallback = any(v == "rollout_fallback" for v in hybrid_vias)

        representative = select_representative_answer(answer_raw_list, router_scores)
        answer_output = representative.get("representative_answer_raw", "")
        rep_label = str(representative.get("representative_label", "incorrect"))
        rep_idx = int(representative.get("representative_index", -1))
        answer_extracted_list = list(eval_result["answer_extracted_list"])
        extracted_answer = (
            answer_extracted_list[rep_idx]
            if 0 <= rep_idx < len(answer_extracted_list)
            else self.reward_config.extract_answer(answer_output)
        )

        hard_correct = 0
        if extracted_answer:
            hard_detail = compute_answer_judgement(
                answer=extracted_answer,
                ground_truth=task["ground_truth"],
                numeric_tolerance=self.numeric_tolerance,
                f1_threshold=self.f1_threshold,
                task_meta=task.get("task_meta", {}),
            )
            hard_correct = int(hard_detail.get("hard_correct", 0))

        oc_dimension_scores: Dict[str, float] = {}
        oc_cap_flags: List[str] = []
        oc_penalties: List[str] = []
        oc_final_score_100 = 0.0
        scorer_reward = 0.0

        if use_scorer:
            task_meta_dict = task.get("task_meta") or {}
            exp_fmt = str(task_meta_dict.get("expected_answer_format", "") or "") if isinstance(task_meta_dict, dict) else ""
            raw_scorer = await self._score_strategy_raw_untraced(
                strategy=strategy,
                examples_text=examples_text,
                problem_type=task["problem_type"],
                problem=task["problem"],
                answer=answer_output,
                correctness_label=rep_label,
                ground_truth=str(task.get("ground_truth") or ""),
                expected_answer_format=exp_fmt,
            )
            oc_parsed = parse_oc_scorer_response(raw_scorer, four_dim_weights=self.oc_four_dim_weights)
            scorer_reward = float(oc_parsed["final_score_01"])
            oc_final_score_100 = float(oc_parsed["final_score_100"])
            oc_dimension_scores = dict(oc_parsed["dimension_scores"])
            oc_cap_flags = list(oc_parsed["cap_flags"])
            oc_penalties = list(oc_parsed["penalties"])

        effective_proxy = select_effective_proxy(
            grounded_proxy=grounded_proxy,
            soft_correctness_mean=soft_mean,
            group_gp_values=router_scores,
        )
        final_reward = compute_hybrid_reward(
            format_r=format_reward,
            oc_scorer_r=scorer_reward,
            grounded_proxy=effective_proxy,
            format_weight=self.format_weight,
            scorer_weight=self.scorer_weight,
            proxy_weight=self.proxy_weight,
        )

        return {
            "final": final_reward,
            "scorer": scorer_reward,
            "grounded_proxy": grounded_proxy,
            "effective_proxy": effective_proxy,
            "soft_correctness_mean": soft_mean,
            "hard_correct": hard_correct,
            "answer_output": answer_output,
            "extracted_answer": extracted_answer,
            "answer_raw_list": answer_raw_list,
            "answer_extracted_list": answer_extracted_list,
            "router_scores": router_scores,
            "oc_dimension_scores": oc_dimension_scores,
            "oc_cap_flags": oc_cap_flags,
            "oc_penalties": oc_penalties,
            "oc_final_score_100": oc_final_score_100,
            "answer_used_rollout_fallback": answer_used_fallback,
            "used_soft_fallback": effective_proxy != grounded_proxy,
        }

    async def _collect_k_answers(
        self,
        task: "StrategyGenerationTask",
        strategy: str,
        llm: Any,
        base_url: str,
        examples_text: str,
        llm_seed: Optional[int],
        is_validation: bool,
    ) -> Dict[str, Any]:
        """Collect grounded_proxy_k answer samples for scorer_only mode.

        Returns a dict of aggregated answer metrics.
        """
        ans_base_url = self.answer_model_base_url or base_url
        ans_api_key = llm.api_key or "dummy-key"
        ans_model = self.answer_model_name or llm.model
        ans_temp = (
            self.val_answer_temperature
            if (is_validation and self.val_answer_temperature is not None)
            else (
                self.answer_temperature
                if self.answer_temperature is not None
                else float(llm.sampling_parameters.get("temperature", 0.7))
            )
        )

        answer_raw_list: List[str] = []
        answer_extracted_list: List[str] = []
        router_scores: List[float] = []
        hard_correct_list: List[int] = []
        answer_used_fallback = False

        for _ in range(self.grounded_proxy_k):
            raw, via = await self._generate_answer_untraced(
                base_url=ans_base_url,
                api_key=ans_api_key,
                model=ans_model,
                strategy=strategy if self.use_strategy_for_answer else "",
                problem=task["problem"],
                temperature=ans_temp,
                max_tokens=self._answer_max_tokens_for_llm(llm),
                seed=llm_seed,
                examples_text=examples_text,
                rollout_fallback_base_url=base_url,
                rollout_fallback_model=llm.model,
            )
            if via == "rollout_fallback":
                answer_used_fallback = True
            answer_raw_list.append(raw)
            extracted = self.reward_config.extract_answer(raw) or ""
            answer_extracted_list.append(extracted)

            soft_score = (
                self.reward_config.compute_answer_correctness(
                    extracted, task["ground_truth"], self.numeric_tolerance, self.f1_threshold
                )
                if extracted
                else 0.0
            )
            hard_detail = (
                compute_answer_judgement(
                    answer=extracted,
                    ground_truth=task["ground_truth"],
                    numeric_tolerance=self.numeric_tolerance,
                    f1_threshold=self.f1_threshold,
                    task_meta=task.get("task_meta", {}),
                )
                if extracted
                else {"hard_correct": 0}
            )
            hard_correct_list.append(int(hard_detail.get("hard_correct", 0)))
            router_scores.append(float(hard_correct_list[-1]) if self.use_hard_correctness_metric else soft_score)

        soft_mean = sum(router_scores) / len(router_scores) if router_scores else 0.0
        hard_mean = sum(hard_correct_list) / len(hard_correct_list) if hard_correct_list else 0.0

        representative = select_representative_answer(answer_raw_list, router_scores)
        rep_idx = int(representative.get("representative_index", 0))
        if not (0 <= rep_idx < len(answer_raw_list)):
            rep_idx = 0

        return {
            "answer_output": answer_raw_list[rep_idx],
            "extracted_answer": answer_extracted_list[rep_idx] if rep_idx < len(answer_extracted_list) else "",
            "answer_raw_list": answer_raw_list,
            "answer_extracted_list": answer_extracted_list,
            "router_scores": router_scores,
            "hard_correct_list": hard_correct_list,
            "hard_correct": hard_correct_list[rep_idx] if rep_idx < len(hard_correct_list) else 0,
            "soft_correctness_mean": soft_mean,
            "hard_correct_mean": hard_mean,
            "correctness": soft_mean,
            "answer_used_rollout_fallback": answer_used_fallback,
        }

    def _save_trace(
        self,
        rollout_id: str,
        mode: str,
        task: "StrategyGenerationTask",
        system_prompt: str,
        user_prompt: str,
        strategy_output: str,
        strategy: str,
        answer_output: str,
        extracted_answer: Optional[str],
        answer_raw_list: List[str],
        answer_extracted_list: List[str],
        router_scores: List[float],
        reward_details: Dict[str, Any],
    ) -> None:
        """Append one rollout trace line to the JSONL trace file."""
        if not self.traces_file:
            return
        trace = {
            "rollout_id": rollout_id,
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "problem_type": task["problem_type"],
            "source_problem_type": task.get("source_problem_type"),
            "input": {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "problem": task["problem"],
                "ground_truth": task["ground_truth"],
                "ground_truths": task.get("ground_truths", [task["ground_truth"]]),
                "task_meta": task.get("task_meta", {}),
                "examples": task["examples"],
            },
            "output": {
                "strategy_raw": strategy_output,
                "strategy_extracted": strategy or "",
                "answer_raw": answer_output,
                "answer_extracted": extracted_answer or "",
                "answer_raw_list": answer_raw_list,
                "answer_extracted_list": answer_extracted_list,
                "router_scores": router_scores,
            },
            "reward": reward_details,
        }
        try:
            with open(self.traces_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.warning("Failed to save rollout trace: %s", exc)

    def _record_validation_output(
        self,
        step: int,
        rollout_id: str,
        mode: str,
        task: "StrategyGenerationTask",
        system_prompt: str,
        user_prompt: str,
        strategy_output: str,
        strategy: str,
        answer_output: str,
        extracted_answer: Optional[str],
        answer_raw_list: List[str],
        answer_extracted_list: List[str],
        router_scores: List[float],
        reward_details: Dict[str, Any],
        llm: Any,
    ) -> None:
        """Buffer and persist a validation output entry."""
        entry = {
            "rollout_id": rollout_id,
            "timestamp": datetime.now().isoformat(),
            "problem_type": task["problem_type"],
            "source_problem_type": task.get("source_problem_type"),
            "input": {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "examples": task["examples"],
                "problem": task["problem"],
                "ground_truth": task["ground_truth"],
                "ground_truths": task.get("ground_truths", [task["ground_truth"]]),
                "task_meta": task.get("task_meta", {}),
            },
            "output": {
                "strategy_raw": strategy_output,
                "strategy_extracted": strategy or "",
                "answer_raw": answer_output,
                "answer_extracted": extracted_answer or "",
                "answer_raw_list": answer_raw_list,
                "answer_extracted_list": answer_extracted_list,
                "router_scores": router_scores,
            },
            "reward": reward_details,
            "metadata": {
                "model": llm.model,
                "temperature": llm.sampling_parameters.get("temperature", 0.7),
                "max_tokens": llm.sampling_parameters.get("max_tokens", 16384),
                "rollout_mode": mode,
            },
        }
        self.validation_outputs.append(entry)
        self._append_validation_entry_to_worker_file(step, entry)

    # ---- Main rollout ---- #

    async def rollout_async(
        self,
        task: "StrategyGenerationTask",
        resources: agl.NamedResources,
        rollout: agl.Rollout,
    ) -> Optional[float]:
        """Execute one rollout: generate strategy → evaluate → emit reward.

        Returns None after emitting a multi-dimensional reward span so the
        runner does not append a duplicate scalar reward span.
        """
        try:
            llm = cast(agl.LLM, resources["main_llm"])
            attempted_rollout = cast(agl.AttemptedRollout, rollout)
            rollout_id = attempted_rollout.rollout_id
            base_url = llm.get_base_url(rollout_id, attempted_rollout.attempt.attempt_id)

            seed_raw = llm.sampling_parameters.get("seed")
            llm_seed: Optional[int] = None
            try:
                llm_seed = int(seed_raw) if seed_raw is not None else None
            except (TypeError, ValueError):
                pass

            current_mode = str(getattr(rollout, "mode", "unknown"))
            is_validation = current_mode != "train"
            examples_text = format_examples(task["examples"])

            logger.info(
                "[Rollout %s] START type=%s mode=%s",
                rollout_id,
                task["problem_type"],
                current_mode,
            )

            # ---- Step 1: Generate strategy (TRACED — trained by VERL) ---- #
            system_prompt = ""
            user_prompt = ""
            strategy_output = ""
            strategy: Optional[str] = None
            format_reward = 0.0

            if self.skip_strategy_generation:
                logger.info("[Rollout %s] Strategy generation skipped (baseline mode)", rollout_id)
            else:
                system_prompt = self.strategy_prompt["system"]
                user_prompt = self.strategy_prompt["user"].format(
                    examples_text=examples_text,
                    problem=task["problem"],
                )

                client = AsyncOpenAI(base_url=base_url, api_key=llm.api_key or "dummy-key")
                strategy_kwargs: Dict[str, Any] = {
                    "model": llm.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": llm.sampling_parameters.get("temperature", 0.7),
                    "max_tokens": llm.sampling_parameters.get("max_tokens", 16384),
                }
                if llm_seed is not None:
                    strategy_kwargs["seed"] = llm_seed
                extra_body: Dict[str, Any] = {}
                if self.strategy_no_think:
                    extra_body["chat_template_kwargs"] = {"enable_thinking": False}
                if self.strategy_repetition_penalty is not None and self.strategy_repetition_penalty > 0:
                    extra_body["repetition_penalty"] = float(self.strategy_repetition_penalty)
                if extra_body:
                    strategy_kwargs["extra_body"] = extra_body

                response = await client.chat.completions.create(**strategy_kwargs)
                strategy_output = response.choices[0].message.content or ""

                # Three-section format gate (semi_structured prompt).
                strategy_content = extract_strategy(strategy_output)
                if self._use_structured_gate and strategy_content is not None:
                    if parse_strategy_ir(strategy_content) is None:
                        strategy_content = None  # fails structural check
                format_reward = 1.0 if strategy_content is not None else 0.0
                strategy = strategy_content

                logger.info(
                    "[Rollout %s] Strategy: format=%.1f, length=%d",
                    rollout_id,
                    format_reward,
                    len(strategy) if strategy else 0,
                )

            # ---- CoDI reward branch (training only) ---- #
            if self._baseline_cache and not is_validation:
                if strategy is None:
                    # Format gate failed; reward = 0, excluded from GRPO.
                    agl.emit_reward(
                        {"final": 0.0, "format_ok": 0.0, "r_eir": 0.0, "r_icr": 0.0, "answer_soft": 0.0, "baseline_soft": -1.0},
                        primary_key="final",
                    )
                    return None
                await self._run_codi_rollout(
                    task=task,
                    strategy=strategy,
                    rollout_id=rollout_id,
                    llm=llm,
                    base_url=base_url,
                    examples_text=examples_text,
                    llm_seed=llm_seed,
                )
                return None

            # ---- Hybrid / scorer reward branch ---- #
            use_scorer = bool(self.strategy_scorer_base_url and self.scoring_prompt)
            final_reward = 0.0
            answer_output = ""
            extracted_answer: Optional[str] = None
            answer_raw_list: List[str] = []
            answer_extracted_list: List[str] = []
            router_scores: List[float] = []
            scorer_reward = 0.0
            grounded_proxy = 0.0
            effective_proxy = 0.0
            soft_mean = 0.0
            hard_correct = 0
            hard_correct_mean = 0.0
            hard_correct_list: List[int] = []
            oc_dimension_scores: Dict[str, float] = {}
            oc_cap_flags: List[str] = []
            oc_penalties: List[str] = []
            oc_final_score_100 = 0.0
            used_soft_fallback = False
            answer_used_fallback = False

            if strategy and self.reward_mode == "hybrid_grounded":
                try:
                    hybrid = await self._run_hybrid_branch(
                        task=task,
                        strategy=strategy,
                        format_reward=format_reward,
                        rollout_id=rollout_id,
                        llm=llm,
                        base_url=base_url,
                        examples_text=examples_text,
                        llm_seed=llm_seed,
                        is_validation=is_validation,
                    )
                    final_reward = hybrid["final"]
                    scorer_reward = hybrid["scorer"]
                    grounded_proxy = hybrid["grounded_proxy"]
                    effective_proxy = hybrid["effective_proxy"]
                    soft_mean = hybrid["soft_correctness_mean"]
                    hard_correct = hybrid["hard_correct"]
                    answer_output = hybrid["answer_output"]
                    extracted_answer = hybrid["extracted_answer"]
                    answer_raw_list = hybrid["answer_raw_list"]
                    answer_extracted_list = hybrid["answer_extracted_list"]
                    router_scores = hybrid["router_scores"]
                    oc_dimension_scores = hybrid["oc_dimension_scores"]
                    oc_cap_flags = hybrid["oc_cap_flags"]
                    oc_penalties = hybrid["oc_penalties"]
                    oc_final_score_100 = hybrid["oc_final_score_100"]
                    used_soft_fallback = hybrid["used_soft_fallback"]
                    answer_used_fallback = hybrid["answer_used_rollout_fallback"]
                    hard_correct_list = [hard_correct]
                    hard_correct_mean = float(hard_correct)
                    logger.info(
                        "[Rollout %s] Hybrid: scorer=%.3f, gp=%.3f, final=%.3f",
                        rollout_id,
                        scorer_reward,
                        grounded_proxy,
                        final_reward,
                    )
                except Exception as exc:
                    logger.warning("[Rollout %s] Hybrid reward failed: %s", rollout_id, exc)
                    final_reward = 0.0

            else:
                answer_attempted = bool(
                    (self.skip_strategy_generation or strategy)
                    and (self.correctness_weight > 0 or not use_scorer or self.answer_model_base_url)
                )
                if answer_attempted:
                    try:
                        result = await self._collect_k_answers(
                            task=task,
                            strategy=strategy or "",
                            llm=llm,
                            base_url=base_url,
                            examples_text=examples_text,
                            llm_seed=llm_seed,
                            is_validation=is_validation,
                        )
                        answer_output = result["answer_output"]
                        extracted_answer = result["extracted_answer"]
                        answer_raw_list = result["answer_raw_list"]
                        answer_extracted_list = result["answer_extracted_list"]
                        router_scores = result["router_scores"]
                        hard_correct_list = result["hard_correct_list"]
                        hard_correct = result["hard_correct"]
                        soft_mean = result["soft_correctness_mean"]
                        hard_correct_mean = result["hard_correct_mean"]
                        answer_used_fallback = result["answer_used_rollout_fallback"]
                    except Exception as exc:
                        logger.warning("[Rollout %s] Answer generation failed: %s", rollout_id, exc)

                correctness = soft_mean

                if use_scorer and strategy:
                    task_meta_dict = task.get("task_meta") or {}
                    exp_fmt = str(task_meta_dict.get("expected_answer_format", "") or "") if isinstance(task_meta_dict, dict) else ""
                    raw_oc = await self._score_strategy_raw_untraced(
                        strategy=strategy,
                        examples_text=examples_text,
                        problem_type=task["problem_type"],
                        problem=task["problem"],
                        answer=answer_output or "",
                        correctness_label="correct" if hard_correct else "incorrect",
                        ground_truth=str(task.get("ground_truth") or ""),
                        expected_answer_format=exp_fmt,
                    )
                    oc_parsed = parse_oc_scorer_response(raw_oc, four_dim_weights=self.oc_four_dim_weights)
                    scorer_reward = float(oc_parsed["final_score_01"])
                    oc_final_score_100 = float(oc_parsed["final_score_100"])
                    oc_dimension_scores = dict(oc_parsed["dimension_scores"])
                    oc_cap_flags = list(oc_parsed["cap_flags"])
                    oc_penalties = list(oc_parsed["penalties"])

                if use_scorer:
                    final_reward = self.reward_config.compute_final_reward(
                        format_reward, scorer_reward, correctness,
                        self.format_weight, self.scorer_weight, self.correctness_weight,
                    )
                else:
                    final_reward = self.reward_config.compute_final_reward(
                        format_reward, correctness, self.format_weight, self.correctness_weight
                    )

            # Compute v3 soft/hard for WandB logging (independent of training metric).
            answer_soft_metric = 0.0
            hard_correct_log = 0
            if extracted_answer:
                jd_log = compute_answer_judgement(
                    answer=extracted_answer,
                    ground_truth=task["ground_truth"],
                    numeric_tolerance=self.numeric_tolerance,
                    f1_threshold=self.f1_threshold,
                    task_meta=task.get("task_meta", {}),
                )
                answer_soft_metric = float(jd_log.get("soft_score", 0.0))
                hard_correct_log = int(jd_log.get("hard_correct", 0))

            reward_details: Dict[str, Any] = {
                "format": format_reward,
                "scorer": scorer_reward,
                "correctness": soft_mean,
                "answer_soft": answer_soft_metric,
                "answer_hard": float(hard_correct_log),
                "hard_correct": hard_correct,
                "hard_correct_mean": hard_correct_mean,
                "hard_correct_list": hard_correct_list,
                "grounded_proxy": grounded_proxy,
                "soft_correctness_mean": soft_mean,
                "multi_sample_k": self.grounded_proxy_k,
                "reward_mode": self.reward_mode,
                "oc_dimension_scores": oc_dimension_scores,
                "oc_cap_flags": oc_cap_flags,
                "oc_penalties": oc_penalties,
                "oc_final_score_100": oc_final_score_100,
                "answer_model_version": self.answer_model_name or llm.model,
                "used_soft_fallback": used_soft_fallback,
                "answer_used_rollout_fallback": answer_used_fallback,
                "final": final_reward,
            }

            # ---- Validation mode tracking ---- #
            if (
                self.last_rollout_mode is not None
                and self.last_rollout_mode != "train"
                and current_mode == "train"
                and self.validation_outputs
                and self.validation_output_dir
            ):
                actual_step = (
                    0 if self.validation_step_counter == 0
                    else self.test_freq * self.validation_step_counter
                )
                self.save_validation_outputs(actual_step)
                self.validation_step_counter += 1

            if is_validation and self.validation_output_dir:
                actual_step = (
                    0 if self.validation_step_counter == 0
                    else self.test_freq * self.validation_step_counter
                )
                self._record_validation_output(
                    step=actual_step,
                    rollout_id=rollout_id,
                    mode=current_mode,
                    task=task,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    strategy_output=strategy_output,
                    strategy=strategy or "",
                    answer_output=answer_output,
                    extracted_answer=extracted_answer,
                    answer_raw_list=answer_raw_list,
                    answer_extracted_list=answer_extracted_list,
                    router_scores=router_scores,
                    reward_details=reward_details,
                    llm=llm,
                )

            self.last_rollout_mode = current_mode

            self._save_trace(
                rollout_id=rollout_id,
                mode=current_mode,
                task=task,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                strategy_output=strategy_output,
                strategy=strategy or "",
                answer_output=answer_output,
                extracted_answer=extracted_answer,
                answer_raw_list=answer_raw_list,
                answer_extracted_list=answer_extracted_list,
                router_scores=router_scores,
                reward_details=reward_details,
            )

            if self.save_full_output:
                logger.info(
                    "[Rollout %s] DONE mode=%s strategy_len=%d answer_len=%d reward=%s",
                    rollout_id,
                    current_mode,
                    len(strategy) if strategy else 0,
                    len(answer_output),
                    reward_details,
                )

            try:
                agl.emit_reward(
                    {
                        "final": float(final_reward),
                        "format": float(format_reward),
                        "scorer": float(scorer_reward),
                        "grounded_proxy": float(effective_proxy),
                        "answer_soft": float(answer_soft_metric),
                        "answer_hard": float(hard_correct_log),
                    },
                    primary_key="final",
                )
            except RuntimeError:
                pass  # no VERL tracer in val-only mode; validation_outputs already written

            return None

        except Exception as exc:
            logger.error("[Rollout %s] ERROR: %s", attempted_rollout.rollout_id, exc, exc_info=True)
            try:
                agl.emit_reward(
                    {"final": 0.0, "format": 0.0, "scorer": 0.0, "grounded_proxy": 0.0, "answer_soft": 0.0, "answer_hard": 0.0},
                    primary_key="final",
                )
            except Exception as reward_exc:
                logger.warning("Failed to emit fallback reward: %s", reward_exc)
            return 0.0
