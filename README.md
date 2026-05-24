# CoDI

**CoDI** (**Co**gnitively **D**ecoupled meta-**I**nduction) learns task-level inductive representations (TIR) for cross-task generalization via decoupled reinforcement learning.

## Method

CoDI separates **induction** from **execution**:

- **Strategy Generator (SG, trainable):** induces a TIR card from the support set only (query-blind).
- **Answer Solver (AS, frozen):** applies the TIR card to answer a new query.

The TIR card is the only interface between the two stages. It uses a semi-structured format with three sections: `[INDUCTIVE_RULE]`, `[TASK_PROCEDURE]`, and `[TRANSFER_SCOPE]`.

Training follows a dual-loop design: the inner loop applies sampled TIR candidates with the frozen AS; the outer loop updates SG via cross-task GRPO. The reward combines **EIR** (difficulty-adaptive accuracy gain over a cached baseline) and **ICR** (AS decoding confidence), without requiring strategy annotations. Format-invalid strategies receive zero reward.

---

## Requirements

- Python 3.10+
- CUDA-capable GPU(s) (paper: 4× for training + 4× for Answer Solver)

Install dependencies:

```bash
pip install -r requirements.txt
```

Key packages:

| Package | Purpose |
|---------|---------|
| `agentlightning` | RL training framework (GRPO via VERL) |
| `torch` | Deep learning |
| `vllm` | LLM inference server |
| `openai` | Traced strategy generation calls |
| `httpx` | Un-traced Answer Solver calls |
| `black`, `flake8` | Code quality (dev) |

---

## Data Preparation

### Dataset format

Each task type lives in a subdirectory, with one JSON file per subtask:

```
<data_root>/
  <split>/               # e.g. train_all_project_suitable, test-bbh
    <task_type>/
      <subtask>.json     # {"examples": [{"input": "...", "target": ["..."]}]}
```

### Baseline cache

The baseline cache maps `MD5(problem)[:16] → avg_answer_soft` for the SFT-strategy baseline.  Generate it before training:

```bash
# Run the SFT strategy model on all training problems in val-only mode,
# then aggregate per-problem soft scores into a JSON file.
python train.py \
    --val-only \
    --data-base-path /path/to/data \
    --model-path /path/to/Qwen3-4B-sft \
    --val-subdirs train_all_project_suitable \
    --val-sampling-mode per_subtask_fixed \
    --val-samples-per-subtask 0 \
    --strategy-prompt-version semi_structured \
    --answer-no-think \
    --answer-model-base-url http://localhost:8200/v1 \
    --answer-model-name Qwen3-8B \
    --checkpoint-dir ./baseline_eval
# Then build the cache from the saved validation_outputs/*.json files.
```

---

## Quick Start

**Terminal 1** — Launch frozen Answer Solver (Qwen3-8B):

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python -m vllm.entrypoints.openai.api_server \
    --model /path/to/Qwen3-8B \
    --served-model-name Qwen3-8B \
    --port 8200 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 32768
```

**Terminal 2** — Minimal training run (small batch, 1 epoch, quick sanity check):

```bash
TRAIN_DATA_ROOT=/path/to/data \
STRATEGY_MODEL_PATH=/path/to/Qwen3-4B-sft \
ANSWER_MODEL_PATH=/path/to/Qwen3-8B \
BASELINE_CACHE_PATH=/path/to/baseline_cache.json \
TRAIN_BATCH_SIZE=8 TOTAL_EPOCHS=1 TEST_FREQ=10 SAVE_FREQ=10 \
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train.sh
```

---

## Reproducing Paper Results

### Table 1 — CoDI main result (Qwen3-4B)

Set paths in `scripts/run_main.sh`, then:

```bash
# Terminal 1: launch Answer Solver (see Quick Start above)
# Terminal 2:
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_main.sh
```

This uses all hyperparameters from the paper (β=0.5, k=10, α⁺=0.7, α⁻=0.3, γ=0.9, seed=42).

### Table 2 — Ablation study

All ablation variants are switchable via CLI flags:

| Ablation row | Command |
|---|---|
| CoDI (full, EIR+ICR) | `bash scripts/run_main.sh` (default) |
| w/o ICR (β=0) | `... --beta 0.0` |
| w/o EIR (EIR=0, pure Acc) | `... --eir-k 0.0 --beta 0.0 --correctness-weight 1.0` |
| w/ raw Acc reward | `... --reward-mode raw_acc --correctness-weight 1.0` |
| w/ LLM-Judge reward | `... --reward-mode scorer_only --strategy-scorer-base-url http://localhost:8100/v1 --scorer-weight 1.0` |
| w/o SFT (RL only) | Load base model instead of SFT checkpoint: `--model-path /path/to/Qwen3-4B-base` |
| w/o RL (SFT only) | Not a training script change; evaluate the SFT checkpoint directly |
| w/o decoupled arch (e2e) | `TRAINING_MODE=codi_e2e bash scripts/train.sh` |

