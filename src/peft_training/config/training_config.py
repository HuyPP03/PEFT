from dataclasses import dataclass, field
from typing import Literal
from pathlib import Path

from .base_config import (
    ModelConfig,
    DataConfig,
    LoRAConfig,
    QuantizationConfig,
    TrainingArguments,
)


@dataclass
class TrainingConfig:
    # Method selection
    method: Literal["lora", "qlora", "dora", "lora+"] = "lora"
    experiment_name: str | None = None

    # Sub-configs
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    training: TrainingArguments = field(default_factory=TrainingArguments)

    # Additional settings
    seed: int = 42
    use_wandb: bool = False
    wandb_project: str = "peft-vietnamese"

    def __post_init__(self):
        if self.experiment_name is None:
            self.experiment_name = self.method

        # QLoRA specific
        if self.method == "qlora":
            self.quantization.load_in_4bit = True
        else:
            self.quantization.load_in_4bit = False

        # DoRA specific
        if self.method == "dora":
            self.lora.use_dora = True

        # Update output dir
        self.training.output_dir = str(
            Path(self.training.output_dir) / self.experiment_name
        )

    @classmethod
    def from_method(
        cls, method: Literal["lora", "qlora", "dora", "lora+"]
    ) -> "TrainingConfig":
        return cls(method=method)
