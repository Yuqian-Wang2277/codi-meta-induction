"""Configuration for CoDI strategy extraction training.

All path and hyperparameter defaults here are overridden at runtime via
CLI arguments (see train.py).  Paths default to empty string and MUST be
provided through the command line.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class StrategyConfig:
    """Default configuration values for CoDI training.

    All path fields default to "" and must be set via CLI arguments.
    Hyperparameter defaults match the paper's Table 1 main experiment.
    """

    # Paths — must be set via CLI; empty defaults prevent accidental runs
    data_base_path: str = ""  # must be set via CLI
    train_subdir: str = "train_all_project_suitable"
    val_subdir: str = "test-bbh"
    val_subdirs: List[str] = field(
        default_factory=lambda: ["test-id-subtask", "test-ood-task", "test-bbh"]
    )
    model_path: str = ""  # must be set via CLI

    # Few-shot
    fewshot_min: int = 3
    fewshot_max: int = 3

    # Dataset sizes
    num_train_samples: int = 20000
    num_val_samples: int = 500

    # Infrastructure
    n_runners: int = 10
    lora: bool = False
    lora_rank: int = 32

    # WandB
    wandb_project: str = "StrategyGeneration"
    wandb_experiment: str = "strategy_gen_codi"

    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_freq: int = 50
    test_freq: int = 50
    resume_from_checkpoint: bool = False

    # Output
    save_full_output: bool = True

    # Prompt and reward versions
    strategy_prompt_version: str = "semi_structured"
    answer_prompt_version: str = "v1"
    reward_version: str = "v3"

    # Strategy scorer (optional; leave empty to disable)
    strategy_scorer_model_path: str = ""
    strategy_scorer_base_url: str = ""
    strategy_scoring_prompt_version: str = "four_dim"
    scorer_weight: float = 1.0
    reward_mode: str = "scorer_only"
    grounded_proxy_weight: float = 0.5
    grounded_proxy_k: int = 4

    # Fixed answer model (frozen, not trained)
    answer_model_path: str = ""
    answer_model_base_url: str = ""


# Maps model architecture names to FSDP transformer layer class names.
_ARCHITECTURE_TO_DECODER_LAYER: Dict[str, str] = {
    "Qwen3ForCausalLM": "Qwen3DecoderLayer",
    "Qwen2ForCausalLM": "Qwen2DecoderLayer",
    "LlamaForCausalLM": "LlamaDecoderLayer",
    "Gemma3ForCausalLM": "Gemma3DecoderLayer",
    "Gemma3ForConditionalGeneration": "Gemma3DecoderLayer",
    "MistralForCausalLM": "MistralDecoderLayer",
    "HunYuanDenseV1ForCausalLM": "HunYuanDenseV1DecoderLayer",
}


def _get_transformer_layer_cls(model_path: str) -> str:
    """Infer the FSDP transformer layer class name from model config.json.

    Args:
        model_path: Local path to a HuggingFace model directory.

    Returns:
        Transformer decoder layer class name for FSDP wrap policy.

    Raises:
        FileNotFoundError: If config.json is missing from model_path.
        ValueError: If the architecture is not in the known mapping.
    """
    config_path = os.path.join(model_path, "config.json")
    try:
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
        architectures = cfg.get("architectures", [])
        for arch in architectures:
            if arch in _ARCHITECTURE_TO_DECODER_LAYER:
                return _ARCHITECTURE_TO_DECODER_LAYER[arch]
        raise ValueError(
            f"Unknown model architecture {architectures}. "
            "Add it to _ARCHITECTURE_TO_DECODER_LAYER in config.py."
        )
    except FileNotFoundError:
        raise FileNotFoundError(f"Model config.json not found at {config_path}")


def get_verl_config(
    model_path: str,
    lora: bool = False,
    lora_rank: int = 32,
    resume_from_checkpoint: bool = False,
    resume_from_path: str | None = None,
    checkpoint_dir: str = "./checkpoints",
    n_gpus: int = 8,
) -> Dict[str, Any]:
    """Build the VERL algorithm configuration dict.

    Args:
        model_path: Path to the strategy-generator model.
        lora: Enable LoRA fine-tuning.
        lora_rank: LoRA rank when lora=True.
        resume_from_checkpoint: Auto-resume from latest checkpoint.
        resume_from_path: Resume from a specific checkpoint path.
        checkpoint_dir: Directory for saving checkpoints.
        n_gpus: Number of GPUs for FSDP training.

    Returns:
        Nested dict consumed by agentlightning.VERL().
    """
    transformer_layer_cls = _get_transformer_layer_cls(model_path)

    config: Dict[str, Any] = {
        "algorithm": {
            "adv_estimator": "grpo",
            "use_kl_in_reward": False,
        },
        "data": {
            "train_batch_size": 24,
            # Prompts exceeding max_prompt_length are dropped; responses exceeding
            # max_response_length are truncated but kept in training.
            # Constraint: max_prompt_length + max_response_length < max_model_len.
            "max_prompt_length": 16384,
            "max_response_length": 16384,
            "filter_overlong_prompts": True,
        },
        "actor_rollout_ref": {
            "model": {
                "path": model_path,
                "use_remove_padding": True,
                "enable_gradient_checkpointing": True,
            },
            "rollout": {
                "tensor_model_parallel_size": 1,
                "n": 8,
                "log_prob_micro_batch_size_per_gpu": 2,
                "name": "vllm",
                # Keep below 0.85 to leave headroom for FSDP weight sync.
                "gpu_memory_utilization": 0.65,
                "max_model_len": 16384,
                "enable_chunked_prefill": True,
            },
            "actor": {
                "ppo_mini_batch_size": 8,
                "ppo_micro_batch_size_per_gpu": 1,
                "optim": {"lr": 1e-6},
                "use_kl_loss": False,
                "kl_loss_coef": 0.0,
                "entropy_coeff": 0,
                "clip_ratio_low": 0.2,
                "clip_ratio_high": 0.3,
                "fsdp_config": {
                    "param_offload": True,
                    "optimizer_offload": True,
                    "wrap_policy": {
                        "transformer_layer_cls_to_wrap": [transformer_layer_cls],
                    },
                },
            },
            "ref": {
                "log_prob_micro_batch_size_per_gpu": 2,
                "fsdp_config": {
                    "param_offload": True,
                    "wrap_policy": {
                        "transformer_layer_cls_to_wrap": [transformer_layer_cls],
                    },
                },
            },
        },
        "trainer": {
            "n_gpus_per_node": n_gpus,
            "val_before_train": False,
            "critic_warmup": 0,
            "logger": ["console", "wandb"],
            "project_name": "StrategyGeneration",
            "experiment_name": "strategy_gen_codi",
            "nnodes": 1,
            "save_freq": 50,
            "test_freq": 50,
            "total_epochs": 3,
            "default_hdfs_dir": None,
            "default_local_dir": checkpoint_dir,
            "resume_mode": (
                "auto"
                if (resume_from_path is not None or resume_from_checkpoint)
                else "never"
            ),
            "resume_from_path": (
                resume_from_path
                if resume_from_path is not None
                else (None if resume_from_checkpoint else "")
            ),
        },
    }

    if lora:
        config["actor_rollout_ref"]["model"]["lora_rank"] = lora_rank

    return config
