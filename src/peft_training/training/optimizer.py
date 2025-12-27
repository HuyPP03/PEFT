import torch
from torch.optim import AdamW
from typing import Any


class LoRAPlusOptimizer:
    """
    LoRA+ Optimizer with differential learning rates
    η_B = λ * η_A (default λ = 16)
    """

    @staticmethod
    def create_optimizer(
        model,
        base_lr: float,
        lora_lr_ratio: float = 16.0,
        weight_decay: float = 0.0,
        **kwargs
    ) -> AdamW:
        """
        Create optimizer with differential learning rates for LoRA+

        Args:
            model: PEFT model
            base_lr: Base learning rate for lora_A
            lora_lr_ratio: Ratio η_B / η_A
            weight_decay: Weight decay
            **kwargs: Additional optimizer kwargs

        Returns:
            AdamW optimizer with parameter groups
        """

        param_groups = []
        lora_a_params = []
        lora_b_params = []
        other_params = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            if "lora_B" in name:
                lora_b_params.append(param)
            elif "lora_A" in name:
                lora_a_params.append(param)
            else:
                other_params.append(param)

        # LoRA B parameters (higher learning rate)
        if lora_b_params:
            param_groups.append(
                {
                    "params": lora_b_params,
                    "lr": base_lr * lora_lr_ratio,
                    "weight_decay": weight_decay,
                    "name": "lora_B",
                }
            )

        # LoRA A parameters (base learning rate)
        if lora_a_params:
            param_groups.append(
                {
                    "params": lora_a_params,
                    "lr": base_lr,
                    "weight_decay": weight_decay,
                    "name": "lora_A",
                }
            )

        # Other parameters (if any)
        if other_params:
            param_groups.append(
                {
                    "params": other_params,
                    "lr": base_lr,
                    "weight_decay": weight_decay,
                    "name": "other",
                }
            )

        optimizer = AdamW(param_groups, **kwargs)

        return optimizer
