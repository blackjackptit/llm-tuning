#!/usr/bin/env python3
"""Fine-tune LLMs using API providers (OpenAI, Together AI, etc.)."""

import argparse
import json
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api_providers import get_provider, OpenAIProvider, TogetherProvider


def prepare_data(input_path: str, output_path: str, provider: str):
    """Prepare training data for the specified provider."""
    from scripts.convert_to_openai import convert_to_openai_format, validate_openai_format

    print(f"Converting data for {provider}...")
    convert_to_openai_format(input_path, output_path)

    result = validate_openai_format(output_path)
    if not result["valid"]:
        print("Validation failed!")
        for err in result["errors"]:
            print(f"  Error: {err}")
        sys.exit(1)

    print(f"Data prepared: {result['total_samples']} samples")
    return output_path


def finetune_openai(args):
    """Fine-tune using OpenAI."""
    provider = OpenAIProvider(api_key=args.api_key, model=args.model)

    # Prepare data
    prepared_file = args.data.replace(".jsonl", "_openai.jsonl")
    prepare_data(args.data, prepared_file, "openai")

    print(f"\nStarting OpenAI fine-tuning...")
    print(f"  Base model: {args.model}")
    print(f"  Training data: {prepared_file}")
    print(f"  Epochs: {args.epochs}")

    result = provider.fine_tune(
        training_file=prepared_file,
        model=args.model,
        suffix=args.suffix or "hotel",
        epochs=args.epochs,
    )

    print(f"\nFine-tuning job created!")
    print(f"  Job ID: {result['job_id']}")
    print(f"  Status: {result['status']}")

    if args.wait:
        print("\nWaiting for fine-tuning to complete...")
        while True:
            status = provider.get_fine_tune_status(result["job_id"])
            print(f"  Status: {status['status']}")

            if status["status"] == "succeeded":
                print(f"\nFine-tuning complete!")
                print(f"  Fine-tuned model: {status['fine_tuned_model']}")
                print(f"\nTo use your model:")
                print(f'  provider = OpenAIProvider(model="{status["fine_tuned_model"]}")')
                print(f'  response = provider.hotel_assistant("Do you have rooms available?")')
                break
            elif status["status"] == "failed":
                print("\nFine-tuning failed!")
                break

            time.sleep(60)

    return result


def finetune_together(args):
    """Fine-tune using Together AI."""
    provider = TogetherProvider(api_key=args.api_key, model=args.model)

    # Prepare data
    prepared_file = args.data.replace(".jsonl", "_together.jsonl")
    prepare_data(args.data, prepared_file, "together")

    print(f"\nStarting Together AI fine-tuning...")
    print(f"  Base model: {args.model}")
    print(f"  Training data: {prepared_file}")
    print(f"  Epochs: {args.epochs}")

    result = provider.fine_tune(
        training_file=prepared_file,
        model=args.model,
        suffix=args.suffix or "hotel",
        epochs=args.epochs,
    )

    print(f"\nFine-tuning job created!")
    print(f"  Job ID: {result['job_id']}")
    print(f"  Status: {result['status']}")

    return result


def test_model(args):
    """Test a fine-tuned or base model."""
    provider = get_provider(args.provider, api_key=args.api_key, model=args.model)

    test_queries = [
        "Do you have any rooms available for tonight?",
        "What time is checkout?",
        "Can I order room service?",
        "I need extra towels please.",
        "Is there a gym in the hotel?",
    ]

    print(f"\nTesting model: {args.model}")
    print("=" * 60)

    for query in test_queries:
        print(f"\nGuest: {query}")
        response = provider.hotel_assistant(query, max_tokens=200)
        print(f"Receptionist: {response}")


def estimate_cost(args):
    """Estimate fine-tuning cost."""
    with open(args.data, "r") as f:
        samples = [json.loads(line) for line in f]

    # Rough token estimation (4 chars = 1 token)
    total_chars = 0
    for sample in samples:
        total_chars += len(sample.get("instruction", ""))
        total_chars += len(sample.get("input", ""))
        total_chars += len(sample.get("output", ""))

    total_tokens = total_chars // 4
    epochs = args.epochs

    print(f"\nCost Estimate for Fine-Tuning")
    print("=" * 40)
    print(f"Training samples: {len(samples)}")
    print(f"Estimated tokens: {total_tokens:,}")
    print(f"Epochs: {epochs}")
    print(f"Total training tokens: {total_tokens * epochs:,}")

    # OpenAI pricing
    openai_cost = (total_tokens * epochs / 1_000_000) * 8  # $8 per 1M tokens
    print(f"\nOpenAI GPT-4o-mini fine-tuning: ${openai_cost:.2f}")

    # Together AI pricing
    together_cost = (total_tokens * epochs / 1_000_000) * 5  # ~$5 per 1M tokens
    print(f"Together AI Llama fine-tuning: ${together_cost:.2f}")

    # Inference cost estimate (1000 requests/day)
    print(f"\nMonthly inference cost (1k requests/day):")
    print(f"  OpenAI fine-tuned: ~$20-40/month")
    print(f"  Together AI fine-tuned: ~$10-20/month")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune LLMs using API providers")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Fine-tune command
    ft_parser = subparsers.add_parser("finetune", help="Start fine-tuning")
    ft_parser.add_argument("--provider", required=True, choices=["openai", "together"], help="API provider")
    ft_parser.add_argument("--data", required=True, help="Training data JSONL file")
    ft_parser.add_argument("--model", help="Base model to fine-tune")
    ft_parser.add_argument("--api_key", help="API key (or use env var)")
    ft_parser.add_argument("--suffix", help="Model name suffix")
    ft_parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    ft_parser.add_argument("--wait", action="store_true", help="Wait for completion")

    # Test command
    test_parser = subparsers.add_parser("test", help="Test a model")
    test_parser.add_argument("--provider", required=True, choices=["openai", "groq", "together", "anthropic", "google"])
    test_parser.add_argument("--model", required=True, help="Model name")
    test_parser.add_argument("--api_key", help="API key (or use env var)")

    # Cost estimate command
    cost_parser = subparsers.add_parser("estimate", help="Estimate fine-tuning cost")
    cost_parser.add_argument("--data", required=True, help="Training data file")
    cost_parser.add_argument("--epochs", type=int, default=3, help="Training epochs")

    args = parser.parse_args()

    if args.command == "finetune":
        if args.provider == "openai":
            args.model = args.model or "gpt-4o-mini-2024-07-18"
            finetune_openai(args)
        elif args.provider == "together":
            args.model = args.model or "meta-llama/Llama-3.2-1B-Instruct"
            finetune_together(args)

    elif args.command == "test":
        test_model(args)

    elif args.command == "estimate":
        estimate_cost(args)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
