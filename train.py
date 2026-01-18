#!/usr/bin/env python3
"""Main training script for LLM fine-tuning."""

import argparse
import sys
from pathlib import Path

from src.data_loader import DataLoader
from src.model import ModelManager
from src.trainer import FineTuner, setup_wandb
from src.utils import load_config, set_seed, print_gpu_memory, save_config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune small Llama models for domain adaptation"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/training_config.yaml",
        help="Path to training configuration file",
    )
    parser.add_argument(
        "--data",
        type=str,
        help="Path to training data (overrides config)",
    )
    parser.add_argument(
        "--eval_data",
        type=str,
        help="Path to evaluation data (overrides config)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Output directory (overrides config)",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Model name or path (overrides config)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Number of training epochs (overrides config)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        help="Batch size per device (overrides config)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        help="Learning rate (overrides config)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        help="Maximum samples to use (for testing)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed (overrides config)",
    )

    return parser.parse_args()


def apply_cli_overrides(config: dict, args) -> dict:
    """Apply command line overrides to configuration.

    Args:
        config: Base configuration
        args: Parsed command line arguments

    Returns:
        Updated configuration
    """
    if args.data:
        config.setdefault("data", {})["train_file"] = args.data
    if args.eval_data:
        config.setdefault("data", {})["eval_file"] = args.eval_data
    if args.output_dir:
        config.setdefault("training", {})["output_dir"] = args.output_dir
    if args.model:
        config.setdefault("model", {})["name"] = args.model
    if args.epochs:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.learning_rate:
        config.setdefault("training", {})["learning_rate"] = args.learning_rate
    if args.max_samples:
        config.setdefault("data", {})["max_samples"] = args.max_samples
    if args.seed:
        config.setdefault("training", {})["seed"] = args.seed

    return config


def main():
    """Main training function."""
    args = parse_args()

    print("=" * 60)
    print("LLM Fine-Tuning for Domain Adaptation")
    print("=" * 60)

    config = load_config(args.config)
    config = apply_cli_overrides(config, args)

    seed = config.get("training", {}).get("seed", 42)
    set_seed(seed)

    setup_wandb(config)

    data_config = config.get("data", {})
    train_file = data_config.get("train_file")
    eval_file = data_config.get("eval_file")
    max_samples = data_config.get("max_samples")

    if not train_file:
        print("Error: No training data specified!")
        print("Use --data flag or set data.train_file in config")
        sys.exit(1)

    if not Path(train_file).exists():
        print(f"Error: Training file not found: {train_file}")
        sys.exit(1)

    print(f"\nConfiguration:")
    print(f"  Model: {config.get('model', {}).get('name', 'meta-llama/Llama-3.2-1B')}")
    print(f"  Quantization: {config.get('model', {}).get('quantization', 'none')}")
    print(f"  Training data: {train_file}")
    print(f"  Evaluation data: {eval_file or 'None'}")
    print(f"  Output directory: {config.get('training', {}).get('output_dir', 'outputs')}")

    print("\nLoading model and tokenizer...")
    model_manager = ModelManager(config)
    tokenizer = model_manager.load_tokenizer()
    print_gpu_memory()

    model = model_manager.load_model(for_training=True)
    print_gpu_memory()

    print("\nLoading and preprocessing data...")
    data_loader = DataLoader(
        tokenizer=tokenizer,
        max_seq_length=config.get("training", {}).get("max_seq_length", 2048),
    )

    train_dataset, eval_dataset = data_loader.prepare_for_training(
        train_path=train_file,
        eval_path=eval_file,
        max_samples=max_samples,
    )

    print(f"  Training samples: {len(train_dataset)}")
    if eval_dataset:
        print(f"  Evaluation samples: {len(eval_dataset)}")

    output_dir = config.get("training", {}).get("output_dir", "outputs")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    save_config(config, f"{output_dir}/training_config.yaml")

    print("\nStarting training...")
    fine_tuner = FineTuner(model, tokenizer, config)
    checkpoint_path = fine_tuner.train(train_dataset, eval_dataset)

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Model saved to: {checkpoint_path}")
    print("\nTo use the model for inference:")
    print(f'  from src.inference import load_model, generate')
    print(f'  model, tokenizer = load_model("{checkpoint_path}")')
    print(f'  response = generate(model, tokenizer, "Your prompt here")')


if __name__ == "__main__":
    main()
