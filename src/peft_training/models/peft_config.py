from peft import LoraConfig, TaskType

from ..config import TrainingConfig


class PEFTConfigBuilder:
    
    @staticmethod
    def build_lora_config(config: TrainingConfig) -> LoraConfig:
        lora_config = LoraConfig(
            r=config.lora.r,
            lora_alpha=config.lora.lora_alpha,
            target_modules=config.lora.target_modules,
            lora_dropout=config.lora.lora_dropout,
            bias=config.lora.bias,
            task_type=TaskType.CAUSAL_LM,
        )
        
        # Method-specific adjustments
        if config.method == "dora":
            lora_config.use_dora = True
        
        if config.method == "lora+" and hasattr(lora_config, "use_rslora"):
            lora_config.use_rslora = config.lora.use_rslora
        
        return lora_config