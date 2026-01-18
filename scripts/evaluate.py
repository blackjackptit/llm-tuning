#!/usr/bin/env python3
"""Evaluation script for fine-tuned models."""

import argparse
import json
from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm


def load_test_data(test_path: str) -> list[dict]:
    """Load test data from JSONL file.

    Args:
        test_path: Path to test JSONL file

    Returns:
        List of test samples
    """
    with open(test_path, "r") as f:
        return [json.loads(line) for line in f]


def calculate_perplexity(
    model,
    tokenizer,
    texts: list[str],
    max_length: int = 2048,
) -> float:
    """Calculate perplexity on a list of texts.

    Args:
        model: The model to evaluate
        tokenizer: Tokenizer for the model
        texts: List of texts to evaluate
        max_length: Maximum sequence length

    Returns:
        Average perplexity
    """
    model.eval()
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for text in tqdm(texts, desc="Calculating perplexity"):
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(model.device)

            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item() * inputs["input_ids"].size(1)
            total_tokens += inputs["input_ids"].size(1)

    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss)).item()

    return perplexity


def evaluate_generation(
    model,
    tokenizer,
    test_samples: list[dict],
    max_new_tokens: int = 256,
) -> list[dict]:
    """Generate responses and collect for evaluation.

    Args:
        model: The model to evaluate
        tokenizer: Tokenizer for the model
        test_samples: List of test samples
        max_new_tokens: Maximum tokens to generate

    Returns:
        List of results with predictions
    """
    from src.inference import InferenceEngine

    engine = InferenceEngine(model, tokenizer)
    results = []

    for sample in tqdm(test_samples, desc="Generating responses"):
        instruction = sample.get("instruction", "")
        input_text = sample.get("input", "")
        expected = sample.get("output", "")

        prediction = engine.format_and_generate(
            instruction=instruction,
            input_text=input_text,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=False,
        )

        results.append({
            "instruction": instruction,
            "input": input_text,
            "expected": expected,
            "prediction": prediction,
        })

    return results


def calculate_rouge_scores(results: list[dict]) -> dict:
    """Calculate ROUGE scores for generated responses.

    Args:
        results: List of results with expected and prediction

    Returns:
        Dictionary of ROUGE scores
    """
    from evaluate import load

    rouge = load("rouge")

    predictions = [r["prediction"] for r in results]
    references = [r["expected"] for r in results]

    scores = rouge.compute(predictions=predictions, references=references)

    return {
        "rouge1": scores["rouge1"],
        "rouge2": scores["rouge2"],
        "rougeL": scores["rougeL"],
    }


def calculate_exact_match(results: list[dict]) -> float:
    """Calculate exact match accuracy.

    Args:
        results: List of results with expected and prediction

    Returns:
        Exact match percentage
    """
    matches = sum(
        1 for r in results
        if r["prediction"].strip().lower() == r["expected"].strip().lower()
    )
    return 100 * matches / len(results) if results else 0


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned models")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the fine-tuned model checkpoint",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        required=True,
        help="Path to test data (JSONL)",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        help="Base model name (if not in checkpoint)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save evaluation results",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        help="Maximum samples to evaluate",
    )
    parser.add_argument(
        "--perplexity_only",
        action="store_true",
        help="Only calculate perplexity",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Model Evaluation")
    print("=" * 60)

    print(f"\nLoading model from: {args.model}")
    from src.inference import load_model

    model, tokenizer = load_model(
        args.model,
        base_model_name=args.base_model,
        merge_weights=True,
    )

    print(f"Loading test data from: {args.test_data}")
    test_samples = load_test_data(args.test_data)

    if args.max_samples:
        test_samples = test_samples[:args.max_samples]

    print(f"Test samples: {len(test_samples)}")

    results = {"model": args.model, "test_data": args.test_data}

    print("\nCalculating perplexity...")
    from src.data_loader import format_instruction

    texts = [format_instruction(s, tokenizer) for s in test_samples]
    perplexity = calculate_perplexity(model, tokenizer, texts)
    results["perplexity"] = perplexity
    print(f"  Perplexity: {perplexity:.2f}")

    if not args.perplexity_only:
        print("\nGenerating responses...")
        generation_results = evaluate_generation(model, tokenizer, test_samples)

        print("\nCalculating ROUGE scores...")
        rouge_scores = calculate_rouge_scores(generation_results)
        results["rouge"] = rouge_scores
        print(f"  ROUGE-1: {rouge_scores['rouge1']:.4f}")
        print(f"  ROUGE-2: {rouge_scores['rouge2']:.4f}")
        print(f"  ROUGE-L: {rouge_scores['rougeL']:.4f}")

        exact_match = calculate_exact_match(generation_results)
        results["exact_match"] = exact_match
        print(f"  Exact Match: {exact_match:.2f}%")

        results["samples"] = generation_results[:10]

    print("\n" + "=" * 60)
    print("Evaluation Summary")
    print("=" * 60)
    print(f"  Perplexity: {results['perplexity']:.2f}")
    if "rouge" in results:
        print(f"  ROUGE-L: {results['rouge']['rougeL']:.4f}")
        print(f"  Exact Match: {results['exact_match']:.2f}%")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
