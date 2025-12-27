import os
from pathlib import Path
import torch
from transformers import Trainer, TrainingArguments as HFTrainingArguments
from peft import get_peft_model

from ..config import TrainingConfig
from ..models import ModelLoader, PEFTConfigBuilder
from ..data import VietnameseDataset, get_data_collator
from .optimizer import LoRAPlusOptimizer
from ...utils import setup_logging, get_logger

logger = get_logger(__name__)


class PEFTTrainer:
    """PEFT training pipeline"""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.trainer = None

        setup_logging()

    def setup(self):
        """Setup model, tokenizer, and dataset"""

        logger.info(
            f"Setting up PEFT training with method: {self.config.method.upper()}"
        )

        # Load tokenizer
        logger.info("Loading tokenizer...")
        self.tokenizer = ModelLoader.load_tokenizer(self.config)

        # Load model
        logger.info("Loading model...")
        model = ModelLoader.load_model(self.config)

        # Apply PEFT
        logger.info("Applying PEFT configuration...")
        peft_config = PEFTConfigBuilder.build_lora_config(self.config)
        self.model = get_peft_model(model, peft_config)

        # Log model info
        model_info = ModelLoader.get_model_info(self.model)
        logger.info(
            f"Model prepared: "
            f"{model_info['trainable']:,} / {model_info['total']:,} "
            f"({model_info['trainable_percent']:.2f}%) trainable parameters"
        )

        # Load dataset
        logger.info("Loading dataset...")
        dataset_handler = VietnameseDataset(self.config, self.tokenizer)
        self.train_dataset = dataset_handler.load_train_dataset()

        logger.info(f"Training samples: {len(self.train_dataset):,}")

    def create_trainer(self):
        """Create HuggingFace Trainer"""

        # Training arguments
        training_args = HFTrainingArguments(
            output_dir=self.config.training.output_dir,
            num_train_epochs=self.config.training.num_train_epochs,
            per_device_train_batch_size=self.config.training.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.training.gradient_accumulation_steps,
            learning_rate=self.config.training.learning_rate,
            max_grad_norm=self.config.training.max_grad_norm,
            warmup_ratio=self.config.training.warmup_ratio,
            lr_scheduler_type=self.config.training.lr_scheduler_type,
            logging_steps=self.config.training.logging_steps,
            save_steps=self.config.training.save_steps,
            save_total_limit=self.config.training.save_total_limit,
            bf16=self.config.training.bf16,
            optim=self.config.training.optim,
            gradient_checkpointing=self.config.training.gradient_checkpointing,
            report_to=self.config.training.report_to,
        )

        # Data collator
        data_collator = get_data_collator(self.tokenizer)

        # Create trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            data_collator=data_collator,
        )

        # LoRA+ custom optimizer
        if self.config.method == "lora+":
            logger.info("Configuring LoRA+ optimizer with differential learning rates")
            self.trainer.optimizer = LoRAPlusOptimizer.create_optimizer(
                model=self.model,
                base_lr=self.config.training.learning_rate,
                lora_lr_ratio=self.config.training.lora_plus_lr_ratio,
            )

    def train(self):
        """Start training"""

        if self.trainer is None:
            self.create_trainer()

        logger.info("=" * 70)
        logger.info("STARTING TRAINING")
        logger.info("=" * 70)

        # Train
        self.trainer.train()

        # Save final model
        final_model_path = Path(self.config.training.output_dir) / "final_model"
        self.trainer.save_model(str(final_model_path))

        logger.info(f"Training completed! Model saved to: {final_model_path}")

        return self.model, self.tokenizer

    def run(self):
        """Run complete training pipeline"""
        self.setup()
        return self.train()
