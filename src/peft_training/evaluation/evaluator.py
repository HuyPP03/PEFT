"""
Evaluation script để đánh giá chất lượng model sau training
Metrics: BLEU, ROUGE, perplexity, human-like quality
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
from collections import defaultdict
import json

# ==============================================================================
# CONFIGURATION
# ==============================================================================

DATASET_NAME = "bkai-foundation-models/vi-alpaca-input-output-format"
EVAL_SAMPLES = 100  # Số samples để evaluate

# ==============================================================================
# METRICS CALCULATION
# ==============================================================================


def calculate_bleu(reference, hypothesis):
    """
    Tính BLEU score đơn giản (unigram)
    Cho Vietnamese text, phù hợp hơn BLEU phức tạp
    """
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()

    if not hyp_words:
        return 0.0

    # Count matches
    matches = sum(1 for word in hyp_words if word in ref_words)
    precision = matches / len(hyp_words)

    # Brevity penalty
    bp = (
        1.0
        if len(hyp_words) >= len(ref_words)
        else np.exp(1 - len(ref_words) / len(hyp_words))
    )

    return bp * precision


def calculate_rouge_l(reference, hypothesis):
    """
    Tính ROUGE-L (Longest Common Subsequence)
    """
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()

    if not ref_words or not hyp_words:
        return 0.0

    # LCS using dynamic programming
    m, n = len(ref_words), len(hyp_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_length = dp[m][n]

    # F1 score
    precision = lcs_length / len(hyp_words) if hyp_words else 0
    recall = lcs_length / len(ref_words) if ref_words else 0

    if precision + recall == 0:
        return 0.0

    f1 = 2 * precision * recall / (precision + recall)
    return f1


def calculate_perplexity(model, tokenizer, texts, max_length=512):
    """
    Tính perplexity của model trên texts
    Perplexity thấp = model tự tin hơn
    """
    model.eval()
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(
                text, return_tensors="pt", max_length=max_length, truncation=True
            ).to(model.device)

            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss

            total_loss += loss.item() * inputs["input_ids"].size(1)
            total_tokens += inputs["input_ids"].size(1)

    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)

    return perplexity


def calculate_length_stats(predictions, references):
    """
    So sánh length của predictions vs references
    """
    pred_lengths = [len(p.split()) for p in predictions]
    ref_lengths = [len(r.split()) for r in references]

    return {
        "avg_pred_length": np.mean(pred_lengths),
        "avg_ref_length": np.mean(ref_lengths),
        "length_ratio": np.mean(pred_lengths) / np.mean(ref_lengths),
        "length_std": np.std(pred_lengths),
    }


# ==============================================================================
# GENERATION QUALITY ASSESSMENT
# ==============================================================================


def assess_generation_quality(text):
    """
    Đánh giá chất lượng generation
    Metrics: repetition, coherence markers, length
    """
    words = text.split()

    # Check repetition
    word_counts = defaultdict(int)
    for word in words:
        word_counts[word.lower()] += 1

    max_repetition = max(word_counts.values()) if word_counts else 0
    repetition_ratio = max_repetition / len(words) if words else 0

    # Check Vietnamese coherence markers
    markers = [
        "và",
        "nhưng",
        "tuy nhiên",
        "do đó",
        "vì vậy",
        "ngoài ra",
        "đầu tiên",
        "thứ hai",
        "cuối cùng",
    ]
    marker_count = sum(1 for word in words if word.lower() in markers)
    marker_density = marker_count / len(words) if words else 0

    # Length appropriateness (50-500 words is good)
    length_score = 1.0
    if len(words) < 20:
        length_score = 0.5
    elif len(words) > 500:
        length_score = 0.7

    quality_score = (
        (1 - repetition_ratio) * 0.4  # Penalize repetition
        + min(marker_density * 10, 1.0) * 0.3  # Reward markers
        + length_score * 0.3
    )

    return {
        "quality_score": quality_score,
        "repetition_ratio": repetition_ratio,
        "marker_density": marker_density,
        "length": len(words),
    }


# ==============================================================================
# MODEL EVALUATION
# ==============================================================================


def evaluate_model(model_path, base_model_name, tokenizer, eval_dataset=None):
    """
    Evaluate trained model

    Args:
        model_path: Path to trained LoRA model
        base_model_name: Base model name
        tokenizer: Tokenizer
        eval_dataset: Optional evaluation dataset

    Returns:
        dict: Evaluation metrics
    """

    print(f"\n{'='*70}")
    print(f"EVALUATING MODEL: {model_path}")
    print(f"{'='*70}\n")

    # Load model
    print("Loading model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(base_model, model_path)
    model.eval()

    # Load dataset if not provided
    if eval_dataset is None:
        print("Loading evaluation dataset...")
        full_dataset = load_dataset(DATASET_NAME, split="train")
        # Use last EVAL_SAMPLES for testing
        eval_dataset = full_dataset.select(
            range(max(0, len(full_dataset) - EVAL_SAMPLES), len(full_dataset))
        )

    # Generate predictions
    print(f"Generating predictions for {len(eval_dataset)} samples...")
    predictions = []
    references = []
    input_texts = []

    for sample in tqdm(eval_dataset):
        input_text = sample["input"]
        reference = sample["output"]

        # Generate
        prompt = f"""Dưới đây là một hướng dẫn mô tả một nhiệm vụ. Hãy viết phản hồi hoàn thành yêu cầu một cách thích hợp.

### Hướng dẫn:
{input_text}

### Phản hồi:
"""

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.split("### Phản hồi:")[-1].strip()

        predictions.append(response)
        references.append(reference)
        input_texts.append(input_text)

    # Calculate metrics
    print("\nCalculating metrics...")

    # BLEU scores
    bleu_scores = [
        calculate_bleu(ref, pred) for ref, pred in zip(references, predictions)
    ]
    avg_bleu = np.mean(bleu_scores)

    # ROUGE-L scores
    rouge_scores = [
        calculate_rouge_l(ref, pred) for ref, pred in zip(references, predictions)
    ]
    avg_rouge = np.mean(rouge_scores)

    # Perplexity
    perplexity = calculate_perplexity(
        model, tokenizer, predictions[:20]
    )  # Sample 20 for speed

    # Length statistics
    length_stats = calculate_length_stats(predictions, references)

    # Quality assessment
    quality_scores = [assess_generation_quality(pred) for pred in predictions]
    avg_quality = np.mean([q["quality_score"] for q in quality_scores])
    avg_repetition = np.mean([q["repetition_ratio"] for q in quality_scores])

    # Compile results
    results = {
        "num_samples": len(eval_dataset),
        "bleu": {
            "average": round(avg_bleu, 4),
            "std": round(np.std(bleu_scores), 4),
            "min": round(min(bleu_scores), 4),
            "max": round(max(bleu_scores), 4),
        },
        "rouge_l": {
            "average": round(avg_rouge, 4),
            "std": round(np.std(rouge_scores), 4),
            "min": round(min(rouge_scores), 4),
            "max": round(max(rouge_scores), 4),
        },
        "perplexity": round(perplexity, 2),
        "length_stats": {k: round(v, 2) for k, v in length_stats.items()},
        "quality": {
            "average_score": round(avg_quality, 4),
            "average_repetition": round(avg_repetition, 4),
        },
    }

    # Print results
    print(f"\n{'='*70}")
    print("EVALUATION RESULTS")
    print(f"{'='*70}")

    print(f"\n📊 Automatic Metrics:")
    print(
        f"  BLEU Score: {results['bleu']['average']:.4f} (±{results['bleu']['std']:.4f})"
    )
    print(
        f"  ROUGE-L: {results['rouge_l']['average']:.4f} (±{results['rouge_l']['std']:.4f})"
    )
    print(f"  Perplexity: {results['perplexity']:.2f}")

    print(f"\n📏 Length Statistics:")
    print(
        f"  Avg Prediction Length: {results['length_stats']['avg_pred_length']:.1f} words"
    )
    print(
        f"  Avg Reference Length: {results['length_stats']['avg_ref_length']:.1f} words"
    )
    print(f"  Length Ratio: {results['length_stats']['length_ratio']:.2f}")

    print(f"\n✨ Quality Assessment:")
    print(f"  Overall Quality: {results['quality']['average_score']:.4f}")
    print(f"  Repetition Ratio: {results['quality']['average_repetition']:.4f}")

    # Show sample predictions
    print(f"\n{'='*70}")
    print("SAMPLE PREDICTIONS")
    print(f"{'='*70}")

    num_samples = min(3, len(predictions))
    for i in range(num_samples):
        print(f"\n{'─'*70}")
        print(f"Sample {i+1}")
        print(f"{'─'*70}")
        print(f"\n📝 INPUT:\n{input_texts[i]}")
        print(f"\n✅ REFERENCE:\n{references[i][:200]}...")
        print(f"\n🤖 PREDICTION:\n{predictions[i][:200]}...")
        print(f"\n📊 Scores: BLEU={bleu_scores[i]:.3f}, ROUGE-L={rouge_scores[i]:.3f}")

    # Cleanup
    del model
    torch.cuda.empty_cache()

    return results


# ==============================================================================
# COMPARE MULTIPLE MODELS
# ==============================================================================


def compare_models(
    model_paths, base_model_name, output_file="evaluation_comparison.json"
):
    """
    So sánh nhiều models

    Args:
        model_paths: Dict of {name: path}
        base_model_name: Base model name
        output_file: Output JSON file
    """

    print(f"\n{'#'*70}")
    print("# COMPARING MULTIPLE MODELS")
    print(f"{'#'*70}\n")

    # Load tokenizer once
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Load eval dataset once
    full_dataset = load_dataset(DATASET_NAME, split="train")
    eval_dataset = full_dataset.select(
        range(max(0, len(full_dataset) - EVAL_SAMPLES), len(full_dataset))
    )

    # Evaluate each model
    all_results = {}
    for name, path in model_paths.items():
        try:
            results = evaluate_model(path, base_model_name, tokenizer, eval_dataset)
            all_results[name] = results
        except Exception as e:
            print(f"\n❌ Error evaluating {name}: {e}")
            all_results[name] = {"error": str(e)}

    # Print comparison
    print(f"\n{'='*70}")
    print("COMPARISON TABLE")
    print(f"{'='*70}")

    print(
        f"\n{'Method':<12} {'BLEU':<10} {'ROUGE-L':<10} {'Perplexity':<12} {'Quality':<10}"
    )
    print("-" * 70)

    for name, results in all_results.items():
        if "error" not in results:
            print(
                f"{name:<12} "
                f"{results['bleu']['average']:<10.4f} "
                f"{results['rouge_l']['average']:<10.4f} "
                f"{results['perplexity']:<12.2f} "
                f"{results['quality']['average_score']:<10.4f}"
            )

    # Save results
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Results saved to: {output_file}")

    return all_results


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":

    # Example usage:
    # 1. Evaluate single model
    MODEL_PATH = "./checkpoints/lora+/final_model"
    BASE_MODEL = "Qwen/Qwen2.5-3B"

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    results = evaluate_model(MODEL_PATH, BASE_MODEL, tokenizer)

    # 2. Compare multiple models
    # model_paths = {
    #     "lora": "./checkpoints/lora/final_model",
    #     "qlora": "./checkpoints/qlora/final_model",
    #     "dora": "./checkpoints/dora/final_model",
    #     "lora+": "./checkpoints/lora+/final_model",
    # }
    #
    # compare_models(model_paths, BASE_MODEL)
