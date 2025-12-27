import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import prepare_model_for_kbit_training

from ..config import TrainingConfig


class ModelLoader:
    
    @staticmethod
    def load_tokenizer(config: TrainingConfig):
        tokenizer = AutoTokenizer.from_pretrained(
            config.model.model_name,
            trust_remote_code=config.model.trust_remote_code,
            padding_side="right"
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        return tokenizer
    
    @staticmethod
    def load_model(config: TrainingConfig):
        
        # Prepare kwargs
        model_kwargs = {
            "trust_remote_code": config.model.trust_remote_code,
            "torch_dtype": getattr(torch, config.model.torch_dtype),
            "device_map": config.model.device_map,
        }
        
        # Add quantization config for QLoRA
        if config.method == "qlora":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=config.quantization.load_in_4bit,
                bnb_4bit_quant_type=config.quantization.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=getattr(
                    torch, config.quantization.bnb_4bit_compute_dtype
                ),
                bnb_4bit_use_double_quant=config.quantization.bnb_4bit_use_double_quant,
            )
            model_kwargs["quantization_config"] = bnb_config
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            config.model.model_name,
            **model_kwargs
        )
        
        # Prepare for k-bit training if needed
        if config.method in ["qlora", "dora"]:
            model = prepare_model_for_kbit_training(model)
        
        # Model configurations
        model.config.use_cache = False
        model.config.pretraining_tp = 1
        
        return model
    
    @staticmethod
    def get_model_info(model) -> dict:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        
        return {
            "total": total_params,
            "trainable": trainable_params,
            "trainable_percent": 100 * trainable_params / total_params
        }