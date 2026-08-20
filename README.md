# CoDI

Official implementation of **CoDI** for the EMNLP 2026 paper:

> **Cognitively Decoupled Meta-Induction for Out-of-Distribution Generalization**

CoDI (**Co**gnitively **D**ecoupled meta-**I**nduction) trains language models to induce reusable **task-level inductive representations** (TIRs) from support examples before answering new queries. Instead of relying on neighbor-style demonstration matching, CoDI explicitly learns a query-blind induction step and optimizes it across tasks with execution feedback.

## Overview

In-context learning often entangles two operations: inferring a task rule from demonstrations and applying that rule to a query. This coupling can work in-distribution, but it is brittle under distribution shifts where surface similarity between support examples and test queries weakens.

CoDI separates these operations:

- **Strategy Generator (SG):** a trainable, query-blind inducer that reads only the support set and produces a TIR.
- **Answer Solver (AS):** a frozen executor that receives the induced TIR plus the query and returns the final answer.
- **TIR schema:** a semi-structured strategy card with `[INDUCTIVE_RULE]`, `[TASK_PROCEDURE]`, and `[TRANSFER_SCOPE]`.

![ICL vs. TIR-based reasoning](assets/codi_overview.jpg)

## Method

CoDI contains two complementary components.

**Cognitive-Decoupling Framework.** The SG induces a task-level rule before seeing the query, and the AS applies the induced rule to each query. The TIR card is the only interface between the two models, making induction explicit, reusable, and inspectable.

**Dual-Loop Meta-Inductive Learning.** Training optimizes the SG with cross-task GRPO without requiring ground-truth strategy annotations. The inner loop evaluates sampled TIRs by executing them with the frozen AS. The outer loop updates the SG using a reward that combines:

- **EIR:** execution improvement reward, a difficulty-adaptive gain over a cached baseline.
- **ICR:** induction confidence reward, estimated from the AS decoding confidence under the induced strategy.

The resulting reward follows the paper default `R = R_EIR * (1 + beta * R_ICR)`. Format-invalid strategies receive zero reward, encouraging faithful use of the TIR schema.

![CoDI framework](assets/codi_architecture.jpg)

## Main Results

On Qwen3-4B, CoDI substantially improves exact-match accuracy over few-shot ICL across ID and OOD evaluations. In the main paper setting, CoDI reaches **82.22** on BBH, **64.67** on BIG-Bench ID, **63.00** on BIG-Bench OOD, and **75.01** average accuracy across BBH, BIG-Bench, MATH-500, StrategyQA, and ReClor.

Compared with the same-backbone few-shot baseline, CoDI improves BIG-Bench ID by **+120%** and OOD by **+18%**. Ablations show that both EIR and ICR contribute to generalization, and that the semi-structured TIR schema is essential: removing `[TASK_PROCEDURE]` collapses OOD accuracy, while removing `[INDUCTIVE_RULE]` or `[TRANSFER_SCOPE]` reduces OOD performance by more than 20 percentage points.

## Repository Structure

```text
CoDI/
  agent.py                         # SG rollout, AS execution, and reward plumbing
  train.py                         # Training and validation entry point
  config.py                        # VERL/GRPO and runtime configuration
  dataset.py                       # Episode construction and sampling utilities
  reward/
    codi.py                        # EIR and ICR reward computation
    format_reward.py               # Semi-structured TIR format checks
  prompt/
    strategy_generation/
      semi_structured.toml         # Paper-default SG prompt
    answer_generation/
      v1.toml                      # AS execution prompt
  scripts/
    train.sh                       # Configurable CoDI training launcher
    run_main.sh                    # Qwen3-4B main experiment launcher
```

## Installation

CoDI requires Python 3.10+ and CUDA-capable GPUs. The paper experiments use a typical 8-GPU layout: 4 GPUs for SG training and 4 GPUs for the frozen AS server.

```bash
git clone <repo-url>
cd CoDI
pip install -r requirements.txt
```

Core dependencies include `agentlightning` for GRPO/VERL training, `torch` and `transformers` for model execution, `vllm` for the frozen AS server, and `openai`/`httpx` for OpenAI-compatible generation calls.

## Data Format

Each split is organized by task type and subtask:

```text
<data_root>/
  <split>/                         # e.g., train_all_project_suitable, test-bbh
    <task_type>/
      <subtask>.json               # {"examples": [{"input": "...", "target": ["..."]}]}
```

The CoDI reward uses a baseline cache mapping `MD5(problem)[:16]` to the baseline answer score. Generate this cache before Phase-2 training by running the SFT strategy model in validation-only mode and aggregating the saved `validation_outputs/*.json` files.

```bash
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
```

## Quick Start

Start the frozen Answer Solver in one terminal:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python -m vllm.entrypoints.openai.api_server \
    --model /path/to/Qwen3-8B \
    --served-model-name Qwen3-8B \
    --port 8200 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 32768
```

Then launch a small sanity-check run:

```bash
TRAIN_DATA_ROOT=/path/to/data \
STRATEGY_MODEL_PATH=/path/to/Qwen3-4B-sft \
ANSWER_MODEL_PATH=/path/to/Qwen3-8B \
BASELINE_CACHE_PATH=/path/to/baseline_cache.json \
TRAIN_BATCH_SIZE=8 TOTAL_EPOCHS=1 TEST_FREQ=10 SAVE_FREQ=10 \
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train.sh
```

## Reproducing Paper Experiments

For the Qwen3-4B main experiment, set the data/model paths and launch:

```bash
# Terminal 1: start the frozen Answer Solver as above.

# Terminal 2:
TRAIN_DATA_ROOT=/path/to/data \
VAL_DATA_ROOT=/path/to/data \
STRATEGY_MODEL_PATH=/path/to/Qwen3-4B-sft \
ANSWER_MODEL_PATH=/path/to/Qwen3-8B \
BASELINE_CACHE_PATH=/path/to/baseline_cache.json \
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_main.sh
```

This script uses the paper-default hyperparameters: `G=8`, `K=3`, `beta=0.5`, `k=10`, `alpha_up=0.7`, `alpha_down=0.3`, `ema_gamma=0.9`, and `seed=42`.

Ablation settings can be reproduced through the same launcher:

```bash
# w/o ICR
bash scripts/run_main.sh --beta 0.0

# w/o decoupled architecture
TRAINING_MODE=codi_e2e bash scripts/train.sh

# w/o SFT
STRATEGY_MODEL_PATH=/path/to/Qwen3-4B-base bash scripts/run_main.sh
```

For other reward ablations, use `train.py`/`scripts/train.sh` with the corresponding `--reward-mode`, `--correctness-weight`, `--scorer-weight`, and reward-parameter flags.

## Citation

If you use this repository, please cite:

```bibtex
@inproceedings{wang2026codi,
  title     = {Cognitively Decoupled Meta-Induction for Out-of-Distribution Generalization},
  author    = {Wang, Yuqian and Wang, Yuanzheng and Xiao, Chaojun and Xu, Ke and He, Bingxiang and Tan, Jinghan and Chen, Zijun and Chen, Lu and Huo, Yi-Xin and Sun, Maosong},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026}
}
```

## License

This project is released under the MIT License. See `LICENSE` for details.

