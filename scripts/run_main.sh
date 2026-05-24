#!/usr/bin/env bash
# Reproduce the CoDI main experiment (Table 1, Qwen3-4B CoDI row).
#
# Before running:
#   1. Set TRAIN_DATA_ROOT, VAL_DATA_ROOT, STRATEGY_MODEL_PATH, ANSWER_MODEL_PATH
#      (see comments below for the expected directory structure).
#   2. Launch the Answer Solver in Terminal 1 (see below).
#   3. Run this script in Terminal 2.
#
# ── Step 1: Launch Answer Solver (Terminal 1) ──────────────────────────────
#
#   CUDA_VISIBLE_DEVICES=4,5,6,7 python -m vllm.entrypoints.openai.api_server \
#       --model "${ANSWER_MODEL_PATH}" \
#       --served-model-name Qwen3-8B \
#       --port 8200 \
#       --gpu-memory-utilization 0.90 \
#       --max-model-len 32768
#
# ── Step 2: Run training (Terminal 2) ──────────────────────────────────────
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_main.sh
#
# Data directory structure expected:
#   <TRAIN_DATA_ROOT>/
#     <TRAIN_SUBDIR>/
#       <task_type>/
#         <subtask>.json     ← {"examples": [{"input": ..., "target": ...}]}
#
#   <VAL_DATA_ROOT>/
#     test-id-subtask/
#     test-ood-task/
#     test-bbh/
#
# Baseline cache:
#   Generate with: python scripts/build_baseline_cache.py --data-dir ...
#   Or provide a pre-built baseline_cache.json mapping MD5(problem)[:16] → accuracy.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

# ── Paths (REPLACE with your actual paths) ──────────────────────────────────
TRAIN_DATA_ROOT="${TRAIN_DATA_ROOT:-/path/to/data}"
TRAIN_SUBDIR="${TRAIN_SUBDIR:-train_all_project_suitable}"
VAL_DATA_ROOT="${VAL_DATA_ROOT:-/path/to/data}"
STRATEGY_MODEL_PATH="${STRATEGY_MODEL_PATH:-/path/to/Qwen3-4B-sft}"
ANSWER_MODEL_PATH="${ANSWER_MODEL_PATH:-/path/to/Qwen3-8B}"
BASELINE_CACHE_PATH="${BASELINE_CACHE_PATH:-./baseline_cache.json}"

# ── Verify required paths are set ───────────────────────────────────────────
for VAR in TRAIN_DATA_ROOT VAL_DATA_ROOT STRATEGY_MODEL_PATH ANSWER_MODEL_PATH BASELINE_CACHE_PATH; do
    VAL="${!VAR}"
    if [ "${VAL}" = "/path/to/data" ] || [ "${VAL}" = "/path/to/Qwen3-4B-sft" ] || [ "${VAL}" = "/path/to/Qwen3-8B" ]; then
        echo "ERROR: Please set ${VAR} to your actual path." >&2
        exit 1
    fi
done

if [ ! -f "${BASELINE_CACHE_PATH}" ]; then
    echo "ERROR: baseline cache not found at ${BASELINE_CACHE_PATH}." >&2
    echo "Generate it with: python scripts/build_baseline_cache.py --help" >&2
    exit 1
fi

echo "============================================================"
echo " CoDI Main Experiment — Table 1 (Qwen3-4B CoDI)"
echo " All hyperparameters match the paper's Table 2."
echo "============================================================"
echo " Strategy model : ${STRATEGY_MODEL_PATH}"
echo " Answer model   : ${ANSWER_MODEL_PATH}"
echo " Train data     : ${TRAIN_DATA_ROOT}/${TRAIN_SUBDIR}"
echo " Val data       : ${VAL_DATA_ROOT}"
echo " Baseline cache : ${BASELINE_CACHE_PATH}"
echo "============================================================"
echo ""

python -m train \
    \
    `# ── Data paths ──` \
    --data-base-path "${TRAIN_DATA_ROOT}" \
    --train-subdir "${TRAIN_SUBDIR}" \
    --val-data-base-path "${VAL_DATA_ROOT}" \
    --val-subdirs test-id-subtask test-ood-task test-bbh \
    \
    `# ── Model ──` \
    --model-path "${STRATEGY_MODEL_PATH}" \
    \
    `# ── Few-shot (paper: K=3) ──` \
    --fewshot-min 3 \
    --fewshot-max 3 \
    \
    `# ── Dataset sampling ──` \
    --train-sampling-mode per_subtask_exhaustive \
    --train-new-problems-per-sample 1 \
    --val-sampling-mode per_subtask_fixed \
    --val-samples-per-subtask 20 \
    --val-sampling-seed 42 \
    \
    `# ── CoDI reward (paper Table 2 hyperparams) ──` \
    --baseline-cache-path "${BASELINE_CACHE_PATH}" \
    --filter-to-baseline-cache \
    --reward-version v3 \
    --reward-mode scorer_only \
    --beta 0.5 \
    --eir-k 10.0 \
    --alpha-up 0.7 \
    --alpha-down 0.3 \
    --ema-gamma 0.9 \
    --format-weight 0.0 \
    --scorer-weight 0.0 \
    --correctness-weight 0.0 \
    --grounded-proxy-k 1 \
    \
    `# ── Answer Solver (frozen Qwen3-8B) ──` \
    --answer-model-path "${ANSWER_MODEL_PATH}" \
    --answer-model-base-url "http://localhost:8200/v1" \
    --answer-model-name "Qwen3-8B" \
    --answer-no-think \
    --answer-request-retries 3 \
    --answer-retry-delay-sec 1.0 \
    --val-answer-temperature 0.0 \
    \
    `# ── Prompts ──` \
    --strategy-prompt-version semi_structured \
    --answer-prompt-version v1 \
    --strategy-repetition-penalty 1.1 \
    \
    `# ── Training schedule (paper: batch=24, 3 epochs) ──` \
    --train-batch-size 24 \
    --total-epochs 3 \
    --test-freq 50 \
    --save-freq 50 \
    --n-runners 10 \
    --n-gpus 4 \
    \
    `# ── WandB ──` \
    --wandb-project StrategyGeneration \
    --wandb-experiment strategy_gen_codi_main \
    \
    `# ── Reproducibility ──` \
    --seed 42
