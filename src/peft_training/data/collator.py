from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizer


def get_data_collator(tokenizer: PreTrainedTokenizer):
    """Get data collator for causal language modeling"""
    return DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
