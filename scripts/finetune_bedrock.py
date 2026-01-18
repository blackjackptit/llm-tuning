#!/usr/bin/env python3
"""Fine-tune LLMs using AWS Bedrock."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import boto3

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.bedrock_provider import BedrockProvider, convert_to_bedrock_format


def estimate_cost(args):
    """Estimate Bedrock fine-tuning cost."""
    with open(args.data, "r") as f:
        samples = [json.loads(line) for line in f]

    # Estimate tokens (4 chars ≈ 1 token)
    total_chars = sum(
        len(s.get("instruction", "")) + len(s.get("input", "")) + len(s.get("output", ""))
        for s in samples
    )
    total_tokens = total_chars // 4
    epochs = args.epochs

    print("\n" + "=" * 50)
    print("Bedrock Fine-Tuning Cost Estimate")
    print("=" * 50)
    print(f"Training samples: {len(samples)}")
    print(f"Estimated tokens: {total_tokens:,}")
    print(f"Epochs: {epochs}")
    print(f"Total training tokens: {total_tokens * epochs:,}")

    # Bedrock pricing (per 1000 tokens trained)
    pricing = {
        "amazon.titan-text-lite-v1": 0.0004,
        "amazon.titan-text-express-v1": 0.0008,
        "meta.llama3-8b-instruct-v1:0": 0.0008,
        "meta.llama3-70b-instruct-v1:0": 0.00195,
        "cohere.command-light-text-v14": 0.0003,
        "cohere.command-text-v14": 0.0008,
    }

    print("\nEstimated training costs:")
    for model, price in pricing.items():
        cost = (total_tokens * epochs / 1000) * price
        print(f"  {model}: ${cost:.2f}")

    # Inference pricing (provisioned throughput)
    print("\nProvisioned Throughput costs (for inference):")
    print("  Titan Lite: ~$1.50/hour per model unit")
    print("  Titan Express: ~$3.00/hour per model unit")
    print("  Llama 3 8B: ~$6.00/hour per model unit")
    print("\n  Note: You must create provisioned throughput to use fine-tuned models")


def prepare_data(args):
    """Prepare training data for Bedrock."""
    output_path = args.output or args.data.replace(".jsonl", f"_bedrock_{args.model_type}.jsonl")

    count = convert_to_bedrock_format(args.data, output_path, args.model_type)

    print(f"\nData prepared for Bedrock ({args.model_type})")
    print(f"  Input: {args.data}")
    print(f"  Output: {output_path}")
    print(f"  Samples: {count}")

    # Validate
    print("\nSample entry:")
    with open(output_path, "r") as f:
        sample = json.loads(f.readline())
        print(json.dumps(sample, indent=2)[:500] + "...")


def finetune(args):
    """Start Bedrock fine-tuning job."""
    provider = BedrockProvider(region=args.region)

    # Prepare data
    model_type = "titan"
    if "llama" in args.model.lower():
        model_type = "llama"
    elif "cohere" in args.model.lower():
        model_type = "cohere"

    prepared_file = args.data.replace(".jsonl", f"_bedrock_{model_type}.jsonl")
    convert_to_bedrock_format(args.data, prepared_file, model_type)

    # Upload to S3
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_name = args.job_name or f"hotel-llm-{timestamp}"
    s3_key = f"bedrock-training/{job_name}/train.jsonl"

    print(f"\nUploading training data to S3...")
    training_uri = provider.upload_training_data(prepared_file, args.bucket, s3_key)
    print(f"  Training data: {training_uri}")

    # Start fine-tuning
    print(f"\nStarting Bedrock fine-tuning job...")
    print(f"  Job name: {job_name}")
    print(f"  Base model: {args.model}")
    print(f"  Epochs: {args.epochs}")

    hyperparameters = {
        "epochCount": args.epochs,
        "batchSize": args.batch_size,
        "learningRate": args.learning_rate,
    }

    result = provider.create_fine_tuning_job(
        job_name=job_name,
        base_model_id=args.model,
        training_data_uri=training_uri,
        output_bucket=args.bucket,
        role_arn=args.role,
        hyperparameters=hyperparameters,
    )

    print(f"\nFine-tuning job created!")
    print(f"  Job ARN: {result['job_arn']}")
    print(f"  Status: {result['status']}")

    print(f"\nMonitor progress:")
    print(f"  aws bedrock get-model-customization-job --job-identifier {job_name}")

    if args.wait:
        result = provider.wait_for_fine_tuning(job_name)

        if result["status"] in ["Completed", "COMPLETED"]:
            print(f"\n" + "=" * 50)
            print("Next steps:")
            print("=" * 50)
            print(f"1. Create provisioned throughput:")
            print(f"   aws bedrock create-provisioned-model-throughput \\")
            print(f"     --provisioned-model-name {job_name}-throughput \\")
            print(f"     --model-id {result['custom_model_arn']} \\")
            print(f"     --model-units 1")
            print(f"\n2. Use for inference:")
            print(f'   provider = BedrockProvider(model_id="{result["custom_model_arn"]}")')
            print(f'   response = provider.hotel_assistant("Do you have rooms?")')

    return result


def test_model(args):
    """Test a Bedrock model."""
    provider = BedrockProvider(region=args.region, model_id=args.model)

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
        try:
            response = provider.hotel_assistant(query, max_tokens=200)
            print(f"Receptionist: {response}")
        except Exception as e:
            print(f"Error: {e}")


def list_models(args):
    """List available and custom models."""
    provider = BedrockProvider(region=args.region)

    print("\nModels available for fine-tuning:")
    print("-" * 50)
    for model_id, name in provider.FINETUNE_MODELS.items():
        print(f"  {model_id}")
        print(f"    {name}")

    print("\nYour custom fine-tuned models:")
    print("-" * 50)
    try:
        custom_models = provider.list_custom_models()
        if custom_models:
            for model in custom_models:
                print(f"  {model['model_name']}")
                print(f"    ARN: {model['model_arn']}")
                print(f"    Base: {model.get('base_model', 'N/A')}")
        else:
            print("  No custom models found")
    except Exception as e:
        print(f"  Error listing models: {e}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune LLMs using AWS Bedrock")
    parser.add_argument("--region", default="us-east-1", help="AWS region")

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Estimate cost
    est_parser = subparsers.add_parser("estimate", help="Estimate fine-tuning cost")
    est_parser.add_argument("--data", required=True, help="Training data file")
    est_parser.add_argument("--epochs", type=int, default=3, help="Training epochs")

    # Prepare data
    prep_parser = subparsers.add_parser("prepare", help="Prepare training data")
    prep_parser.add_argument("--data", required=True, help="Input JSONL file")
    prep_parser.add_argument("--output", help="Output file path")
    prep_parser.add_argument("--model_type", default="titan", choices=["titan", "llama", "cohere"])

    # Fine-tune
    ft_parser = subparsers.add_parser("finetune", help="Start fine-tuning job")
    ft_parser.add_argument("--data", required=True, help="Training data file")
    ft_parser.add_argument("--bucket", required=True, help="S3 bucket for data")
    ft_parser.add_argument("--role", required=True, help="IAM role ARN")
    ft_parser.add_argument("--model", default="amazon.titan-text-express-v1", help="Base model ID")
    ft_parser.add_argument("--job_name", help="Custom job name")
    ft_parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    ft_parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    ft_parser.add_argument("--learning_rate", type=float, default=0.00001, help="Learning rate")
    ft_parser.add_argument("--wait", action="store_true", help="Wait for completion")

    # Test model
    test_parser = subparsers.add_parser("test", help="Test a model")
    test_parser.add_argument("--model", required=True, help="Model ID or ARN")

    # List models
    list_parser = subparsers.add_parser("list", help="List available models")

    args = parser.parse_args()

    if args.command == "estimate":
        estimate_cost(args)
    elif args.command == "prepare":
        prepare_data(args)
    elif args.command == "finetune":
        finetune(args)
    elif args.command == "test":
        test_model(args)
    elif args.command == "list":
        list_models(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
