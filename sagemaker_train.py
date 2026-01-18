#!/usr/bin/env python3
"""SageMaker training script for LLM fine-tuning.

This script is designed to run inside a SageMaker training job.
It reads hyperparameters and data paths from SageMaker environment variables.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# SageMaker paths
SM_MODEL_DIR = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
SM_CHANNEL_TRAINING = os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")
SM_CHANNEL_EVAL = os.environ.get("SM_CHANNEL_EVAL", "/opt/ml/input/data/eval")
SM_OUTPUT_DATA_DIR = os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data")
SM_HP_FILE = "/opt/ml/input/config/hyperparameters.json"


def get_hyperparameters() -> dict:
    """Load hyperparameters from SageMaker or command line."""
    if os.path.exists(SM_HP_FILE):
        with open(SM_HP_FILE, "r") as f:
            return json.load(f)
    return {}


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="SageMaker LLM Fine-tuning")

    # Model parameters
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--quantization", type=str, default="4bit", choices=["4bit", "8bit", "none"])
    parser.add_argument("--use_flash_attention", type=str, default="false")

    # LoRA parameters
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # Training parameters
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)

    # Data parameters
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--eval_file", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)

    # SageMaker specific
    parser.add_argument("--model_dir", type=str, default=SM_MODEL_DIR)
    parser.add_argument("--output_data_dir", type=str, default=SM_OUTPUT_DATA_DIR)

    args, _ = parser.parse_known_args()

    # Override with SageMaker hyperparameters
    hp = get_hyperparameters()
    for key, value in hp.items():
        if hasattr(args, key):
            # Convert string values to appropriate types
            current_value = getattr(args, key)
            if isinstance(current_value, bool):
                setattr(args, key, value.lower() == "true")
            elif isinstance(current_value, int):
                setattr(args, key, int(value))
            elif isinstance(current_value, float):
                setattr(args, key, float(value))
            else:
                setattr(args, key, value)

    return args


def build_config(args) -> dict:
    """Build training configuration from arguments."""
    return {
        "model": {
            "name": args.model_name,
            "quantization": args.quantization,
            "use_flash_attention": args.use_flash_attention.lower() == "true",
            "trust_remote_code": False,
        },
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "bias": "none",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        },
        "training": {
            "output_dir": args.model_dir,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "learning_rate": args.learning_rate,
            "max_seq_length": args.max_seq_length,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "logging_steps": 10,
            "save_steps": 100,
            "eval_steps": 100,
            "save_total_limit": 2,
            "fp16": False,
            "bf16": True,
            "gradient_checkpointing": True,
            "optim": "paged_adamw_32bit",
            "lr_scheduler_type": "cosine",
        },
        "data": {
            "max_samples": args.max_samples,
        },
        "wandb": {
            "enabled": False,
        },
    }


def find_data_file(channel_path: str, filename: str = None) -> str:
    """Find data file in SageMaker channel directory.

    Args:
        channel_path: Path to the SageMaker channel
        filename: Optional specific filename to look for

    Returns:
        Path to the data file
    """
    channel = Path(channel_path)

    if not channel.exists():
        return None

    if filename and (channel / filename).exists():
        return str(channel / filename)

    # Look for common data file patterns
    for pattern in ["*.jsonl", "*.json", "*.csv"]:
        files = list(channel.glob(pattern))
        if files:
            return str(files[0])

    return None


def main():
    """Main training function for SageMaker."""
    print("=" * 60)
    print("SageMaker LLM Fine-Tuning")
    print("=" * 60)

    args = parse_args()
    config = build_config(args)

    # Import here to avoid issues with SageMaker container setup
    from src.data_loader import DataLoader
    from src.model import ModelManager
    from src.trainer import FineTuner
    from src.utils import set_seed, print_gpu_memory, save_config

    set_seed(args.seed)

    # Find training data
    train_file = args.train_file or find_data_file(SM_CHANNEL_TRAINING)
    eval_file = args.eval_file or find_data_file(SM_CHANNEL_EVAL)

    if not train_file:
        print(f"Error: No training data found in {SM_CHANNEL_TRAINING}")
        sys.exit(1)

    print(f"\nConfiguration:")
    print(f"  Model: {args.model_name}")
    print(f"  Quantization: {args.quantization}")
    print(f"  Training data: {train_file}")
    print(f"  Evaluation data: {eval_file or 'None'}")
    print(f"  Output directory: {args.model_dir}")

    # Load model and tokenizer
    print("\nLoading model and tokenizer...")
    model_manager = ModelManager(config)
    tokenizer = model_manager.load_tokenizer()
    print_gpu_memory()

    model = model_manager.load_model(for_training=True)
    print_gpu_memory()

    # Load raw data (SFTTrainer will handle formatting)
    print("\nLoading data...")
    data_loader = DataLoader(
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
    )

    # Load raw datasets without tokenization - SFTTrainer will format them
    train_dataset = data_loader.load_dataset(train_file, args.max_samples)
    eval_dataset = None
    if eval_file:
        eval_dataset = data_loader.load_dataset(eval_file, args.max_samples)

    print(f"  Training samples: {len(train_dataset)}")
    if eval_dataset:
        print(f"  Evaluation samples: {len(eval_dataset)}")

    # Save config
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    save_config(config, f"{args.model_dir}/training_config.yaml")

    # Train
    print("\nStarting training...")
    fine_tuner = FineTuner(model, tokenizer, config)
    checkpoint_path = fine_tuner.train(train_dataset, eval_dataset)

    # Merge LoRA weights with base model and save
    print("\nMerging LoRA weights and saving full model...")
    from peft import PeftModel

    # The trained model already has LoRA adapters attached
    # Merge and unload to get a standalone model
    merged_model = model.merge_and_unload()

    # Save the merged model
    merged_model.save_pretrained(args.model_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.model_dir)

    # Save model config for inference
    inference_config = {
        "model_name": args.model_name,
        "quantization": args.quantization,
        "max_seq_length": args.max_seq_length,
    }
    with open(f"{args.model_dir}/inference_config.json", "w") as f:
        json.dump(inference_config, f, indent=2)

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Merged model saved to: {args.model_dir}")


if __name__ == "__main__":
    main()
