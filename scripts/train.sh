#!/usr/bin/env bash
# CoDI (EIR × (1 + β·ICR)) reward training script.
#
# Supports two training modes via TRAINING_MODE env var:
#
#   codi (default)  — Decoupled architecture: a separate, frozen Answer Solver
#     evaluates answer quality. Reward signal is stable because the Answer
#     Solver weights do not change during training.
#     Requires a running Answer Solver vLLM server (Terminal 1 below).
#
#   codi_e2e        — End-to-end / coupled architecture (ablation):
#     the strategy model itself is reused as the Answer Solver.
#     No separate answer-model server needed — only Terminal 2.
#
# GPU layout (typical 4 training GPUs + 4 answer-model GPUs on 8-GPU node):
#   GPU 0-3 : VERL training (FSDP + vLLM rollout)
#   GPU 4-7 : Frozen Answer Solver vLLM (Qwen3-8B, port 8200) — codi mode only
#
# === codi (decoupled) mode ===
# Terminal 1 — Answer Solver (required for codi mode):
#   CUDA_VISIBLE_DEVICES=4,5,6,7 python -m vllm.entrypoints.openai.api_server \
#       --model /path/to/Qwen3-8B \
#       --served-model-name Qwen3-8B \
#       --port 8200 \
#       --gpu-memory-utilization 0.90 \
#       --max-model-len 32768
#
# Terminal 2 — training:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train.sh
#
# === codi_e2e (coupled, ablation) mode ===
# Terminal 2 only — no Answer Solver server needed:
#   TRAINING_MODE=codi_e2e BASELINE_CACHE_PATH=./baseline_cache.json \
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train.sh
#
# Quick-test example (small batch, 1 epoch):
#   TRAIN_BATCH_SIZE=8 TOTAL_EPOCHS=1 TEST_FREQ=10 SAVE_FREQ=10 \
#   BETA=0.5 EIR_K=10.0 \
#   BASELINE_CACHE_PATH=./baseline_cache.json \
#   FILTER_TO_BASELINE_CACHE=1 \
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train.sh
#
set -euo pipefail

# --- Training mode ---
TRAINING_MODE="${TRAINING_MODE:-codi}"
if [ "${TRAINING_MODE}" != "codi" ] && [ "${TRAINING_MODE}" != "codi_e2e" ]; then
    echo "ERROR: TRAINING_MODE must be 'codi' or 'codi_e2e', got '${TRAINING_MODE}'" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

# --- Data / model paths (MUST be set via env vars) ---
TRAIN_DATA_ROOT="${TRAIN_DATA_ROOT:-}"
TRAIN_SUBDIR="${TRAIN_SUBDIR:-train_all_project_suitable}"
VAL_DATA_ROOT="${VAL_DATA_ROOT:-}"
STRATEGY_MODEL_PATH="${STRATEGY_MODEL_PATH:-}"

if [ -z "${TRAIN_DATA_ROOT}" ]; then
    echo "ERROR: TRAIN_DATA_ROOT is not set. Example:" >&2
    echo "  TRAIN_DATA_ROOT=/path/to/data bash scripts/train.sh" >&2
    exit 1
fi
if [ -z "${STRATEGY_MODEL_PATH}" ]; then
    echo "ERROR: STRATEGY_MODEL_PATH is not set." >&2
    exit 1
fi
VAL_DATA_ROOT="${VAL_DATA_ROOT:-${TRAIN_DATA_ROOT}}"

# --- Answer Solver: mode-dependent ---
if [ "${TRAINING_MODE}" = "codi_e2e" ]; then
    ANSWER_MODEL_PATH=""
    ANSWER_MODEL_BASE_URL=""
    ANSWER_MODEL_NAME=""
    WANDB_EXPERIMENT="${WANDB_EXPERIMENT:-strategy_gen_codi_e2e}"
else
    ANSWER_MODEL_PATH="${ANSWER_MODEL_PATH:-}"
    ANSWER_MODEL_BASE_URL="${ANSWER_MODEL_BASE_URL:-http://localhost:8200/v1}"
    ANSWER_MODEL_NAME="${ANSWER_MODEL_NAME:-Qwen3-8B}"
    WANDB_EXPERIMENT="${WANDB_EXPERIMENT:-strategy_gen_codi}"
fi

# --- CoDI reward parameters (paper defaults) ---
BETA="${BETA:-0.5}"                         # β: ICR amplification
EIR_K="${EIR_K:-10.0}"                     # k: EIR log-smoothing scale
ALPHA_UP="${ALPHA_UP:-0.7}"                 # α⁺: normalization when improving
ALPHA_DOWN="${ALPHA_DOWN:-0.3}"             # α⁻: normalization when regressing
EMA_GAMMA="${EMA_GAMMA:-0.9}"              # γ: EMA decay for baseline update
BASELINE_CACHE_PATH="${BASELINE_CACHE_PATH:-}"
FILTER_TO_BASELINE_CACHE="${FILTER_TO_BASELINE_CACHE:-1}"

# --- Training schedule (paper defaults) ---
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
TEST_FREQ="${TEST_FREQ:-50}"
SAVE_FREQ="${SAVE_FREQ:-50}"

# --- Fixed parameters ---
GROUNDED_PROXY_K=1
FORMAT_WEIGHT="${FORMAT_WEIGHT:-0.0}"
N_RUNNERS="${N_RUNNERS:-10}"
N_GPUS="${N_GPUS:-4}"
SEED="${SEED:-42}"

echo "========================================="
if [ "${TRAINING_MODE}" = "codi_e2e" ]; then
    echo " CoDI E2E Ablation (coupled architecture)"
else
    echo " CoDI Training (R = R_EIR × (1 + β·R_ICR))"
    echo " Decoupled: separate frozen Answer Solver"
fi
echo "========================================="
echo " Mode        : ${TRAINING_MODE}"
echo " Train data  : ${TRAIN_DATA_ROOT}/${TRAIN_SUBDIR}"
echo " Val root    : ${VAL_DATA_ROOT}"
echo " β (beta)    : ${BETA}"
echo " k (eir_k)   : ${EIR_K}"
echo " α⁺ / α⁻     : ${ALPHA_UP} / ${ALPHA_DOWN}"
echo " γ (ema)     : ${EMA_GAMMA}"
echo " Baseline    : ${BASELINE_CACHE_PATH:-<not set>}"
echo " Filter      : ${FILTER_TO_BASELINE_CACHE} (1=filter to cache)"
echo " Schedule    : batch=${TRAIN_BATCH_SIZE}, epochs=${TOTAL_EPOCHS}, test=${TEST_FREQ}, save=${SAVE_FREQ}"
if [ "${TRAINING_MODE}" != "codi_e2e" ]; then
    echo " Answer URL  : ${ANSWER_MODEL_BASE_URL} (${ANSWER_MODEL_NAME})"
fi
echo " WandB exp   : ${WANDB_EXPERIMENT}"
echo " Seed        : ${SEED}"
echo "========================================="
echo ""

python -m train \
    --data-base-path "${TRAIN_DATA_ROOT}" \
    --train-subdir "${TRAIN_SUBDIR}" \
    --val-data-base-path "${VAL_DATA_ROOT}" \
    --val-subdirs test-id-subtask test-ood-task test-bbh \
    --val-sampling-mode per_subtask_fixed \
    --val-samples-per-subtask 20 \
    --val-sampling-seed 42 \
    --model-path "${STRATEGY_MODEL_PATH}" \
    --fewshot-min 3 \
    --fewshot-max 3 \
    --train-sampling-mode per_subtask_exhaustive \
    --train-new-problems-per-sample 1 \
    --num-val-samples 500 \
    --n-runners "${N_RUNNERS}" \
    --n-gpus "${N_GPUS}" \
    --reward-version v3 \
    --reward-mode scorer_only \
    --format-weight "${FORMAT_WEIGHT}" \
    --scorer-weight 0.0 \
    --correctness-weight 0.0 \
    --grounded-proxy-k "${GROUNDED_PROXY_K}" \
    --eval-problems-per-subtask 0 \
    ${ANSWER_MODEL_PATH:+--answer-model-path "${ANSWER_MODEL_PATH}"} \
    ${ANSWER_MODEL_BASE_URL:+--answer-model-base-url "${ANSWER_MODEL_BASE_URL}"} \
    ${ANSWER_MODEL_NAME:+--answer-model-name "${ANSWER_MODEL_NAME}"} \
    --answer-no-think \
    --strategy-prompt-version semi_structured \
    --answer-prompt-version v1 \
    --val-answer-temperature 0.0 \
    --wandb-project StrategyGeneration \
    --wandb-experiment "${WANDB_EXPERIMENT}" \
    --strategy-repetition-penalty 1.1 \
    --answer-request-retries 3 \
    --answer-retry-delay-sec 1.0 \
    --beta "${BETA}" \
    --eir-k "${EIR_K}" \
    --alpha-up "${ALPHA_UP}" \
    --alpha-down "${ALPHA_DOWN}" \
    --ema-gamma "${EMA_GAMMA}" \
    --train-batch-size "${TRAIN_BATCH_SIZE}" \
    --total-epochs "${TOTAL_EPOCHS}" \
    --test-freq "${TEST_FREQ}" \
    --save-freq "${SAVE_FREQ}" \
    --seed "${SEED}" \
    ${BASELINE_CACHE_PATH:+--baseline-cache-path "${BASELINE_CACHE_PATH}"} \
    $([ "${FILTER_TO_BASELINE_CACHE:-0}" = "1" ] && echo --filter-to-baseline-cache) \
    "$@"
