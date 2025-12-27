from dataclasses import dataclass, field
from typing import Literal, Optional
from pathlib import Path


@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen2.5-3B"
    trust_remote_code: bool = True
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"


@dataclass
class DataConfig:
    dataset_name: str = "bkai-foundation-models/vi-alpaca-input-output-format"
    max_seq_length: int = 512
    train_split: str = "train"
    eval_split: Optional[str] = None
    num_eval_samples: int = 100


@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    lora_dropout: float = 0.05
    bias: str = "none"
    use_dora: bool = False
    use_rslora: bool = False


@dataclass
class QuantizationConfig:
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class TrainingArguments:
    output_dir: str = "checkpoints"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    max_grad_norm: float = 0.3
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 2
    bf16: bool = True
    optim: str = "paged_adamw_32bit"
    gradient_checkpointing: bool = True
    report_to: str = "none"

    lora_plus_lr_ratio: float = 16.0
