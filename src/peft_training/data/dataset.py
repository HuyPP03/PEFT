from datasets import load_dataset
from transformers import PreTrainedTokenizer

from ..config import TrainingConfig


class VietnameseDataset:
    ALPACA_PROMPT_TEMPLATE = """Dưới đây là một hướng dẫn mô tả một nhiệm vụ. Hãy viết phản hồi hoàn thành yêu cầu một cách thích hợp.

### Hướng dẫn:
{input}

### Phản hồi:
{output}"""

    INFERENCE_PROMPT_TEMPLATE = """Dưới đây là một hướng dẫn mô tả một nhiệm vụ. Hãy viết phản hồi hoàn thành yêu cầu một cách thích hợp.

### Hướng dẫn:
{input}

### Phản hồi:
"""

    def __init__(self, config: TrainingConfig, tokenizer: PreTrainedTokenizer):
        self.config = config
        self.tokenizer = tokenizer

    def format_sample(self, sample: dict) -> dict:
        """Format a single sample to Alpaca format"""
        formatted_text = self.ALPACA_PROMPT_TEMPLATE.format(
            input=sample["input"], output=sample["output"]
        )
        return {"text": formatted_text}

    def tokenize_function(self, examples: dict) -> dict:
        return self.tokenizer(
            examples["text"],
            truncation=True,
            max_length=self.config.data.max_seq_length,
            padding=False,
        )

    def load_train_dataset(self):
        dataset = load_dataset(
            self.config.data.dataset_name, split=self.config.data.train_split
        )

        dataset = dataset.map(
            self.format_sample,
            remove_columns=dataset.column_names,
            desc="Formatting dataset",
        )

        tokenized_dataset = dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=["text"],
            desc="Tokenizing dataset",
        )

        return tokenized_dataset

    def load_eval_dataset(self):
        if self.config.data.eval_split is None:
            full_dataset = load_dataset(
                self.config.data.dataset_name, split=self.config.data.train_split
            )

            start_idx = max(0, len(full_dataset) - self.config.data.num_eval_samples)
            eval_dataset = full_dataset.select(range(start_idx, len(full_dataset)))
        else:
            eval_dataset = load_dataset(
                self.config.data.dataset_name, split=self.config.data.eval_split
            )

        return eval_dataset

    @staticmethod
    def format_for_inference(input_text: str) -> str:
        """Format input for inference"""
        return VietnameseDataset.INFERENCE_PROMPT_TEMPLATE.format(input=input_text)
