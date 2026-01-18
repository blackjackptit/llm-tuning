#!/usr/bin/env python3
"""Data preparation script for LLM fine-tuning."""

import argparse
import json
import random
from pathlib import Path
from typing import Optional


def convert_csv_to_jsonl(
    input_path: str,
    output_path: str,
    instruction_col: str = "instruction",
    input_col: Optional[str] = "input",
    output_col: str = "output",
) -> int:
    """Convert CSV file to JSONL format.

    Args:
        input_path: Path to input CSV file
        output_path: Path to output JSONL file
        instruction_col: Column name for instruction
        input_col: Column name for input (optional)
        output_col: Column name for output

    Returns:
        Number of samples converted
    """
    import pandas as pd

    df = pd.read_csv(input_path)

    samples = []
    for _, row in df.iterrows():
        sample = {
            "instruction": str(row[instruction_col]),
            "output": str(row[output_col]),
        }
        if input_col and input_col in df.columns:
            sample["input"] = str(row[input_col]) if pd.notna(row[input_col]) else ""
        else:
            sample["input"] = ""
        samples.append(sample)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for sample in samples:
            f.write(json.dumps(sample) + "\n")

    return len(samples)


def split_dataset(
    input_path: str,
    train_output: str,
    eval_output: str,
    eval_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[int, int]:
    """Split dataset into train and evaluation sets.

    Args:
        input_path: Path to input JSONL file
        train_output: Path to training output file
        eval_output: Path to evaluation output file
        eval_ratio: Ratio of data for evaluation
        seed: Random seed

    Returns:
        Tuple of (train_count, eval_count)
    """
    random.seed(seed)

    with open(input_path, "r") as f:
        samples = [json.loads(line) for line in f]

    random.shuffle(samples)

    split_idx = int(len(samples) * (1 - eval_ratio))
    train_samples = samples[:split_idx]
    eval_samples = samples[split_idx:]

    Path(train_output).parent.mkdir(parents=True, exist_ok=True)
    Path(eval_output).parent.mkdir(parents=True, exist_ok=True)

    with open(train_output, "w") as f:
        for sample in train_samples:
            f.write(json.dumps(sample) + "\n")

    with open(eval_output, "w") as f:
        for sample in eval_samples:
            f.write(json.dumps(sample) + "\n")

    return len(train_samples), len(eval_samples)


def convert_to_chat_format(
    input_path: str,
    output_path: str,
    system_prompt: Optional[str] = None,
) -> int:
    """Convert instruction format to chat/messages format.

    Args:
        input_path: Path to input JSONL file
        output_path: Path to output JSONL file
        system_prompt: Optional system prompt to add

    Returns:
        Number of samples converted
    """
    with open(input_path, "r") as f:
        samples = [json.loads(line) for line in f]

    chat_samples = []
    for sample in samples:
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_content = sample.get("instruction", "")
        if sample.get("input"):
            user_content += f"\n\n{sample['input']}"

        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": sample.get("output", "")})

        chat_samples.append({"messages": messages})

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for sample in chat_samples:
            f.write(json.dumps(sample) + "\n")

    return len(chat_samples)


def validate_dataset(input_path: str) -> dict:
    """Validate a dataset file and report statistics.

    Args:
        input_path: Path to the JSONL file

    Returns:
        Dictionary with validation results
    """
    with open(input_path, "r") as f:
        samples = [json.loads(line) for line in f]

    stats = {
        "total_samples": len(samples),
        "format": "unknown",
        "has_instruction": 0,
        "has_input": 0,
        "has_output": 0,
        "has_messages": 0,
        "has_text": 0,
        "avg_instruction_len": 0,
        "avg_output_len": 0,
        "errors": [],
    }

    instruction_lens = []
    output_lens = []

    for i, sample in enumerate(samples):
        if "messages" in sample:
            stats["has_messages"] += 1
            stats["format"] = "chat"
        elif "instruction" in sample:
            stats["has_instruction"] += 1
            stats["format"] = "instruction"
            instruction_lens.append(len(sample["instruction"]))
        elif "text" in sample:
            stats["has_text"] += 1
            stats["format"] = "text"
        else:
            stats["errors"].append(f"Sample {i}: No recognized format")

        if "input" in sample and sample["input"]:
            stats["has_input"] += 1
        if "output" in sample:
            stats["has_output"] += 1
            output_lens.append(len(sample["output"]))

    if instruction_lens:
        stats["avg_instruction_len"] = sum(instruction_lens) / len(instruction_lens)
    if output_lens:
        stats["avg_output_len"] = sum(output_lens) / len(output_lens)

    return stats


def main():
    """Main function for data preparation."""
    parser = argparse.ArgumentParser(description="Prepare data for LLM fine-tuning")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    convert_parser = subparsers.add_parser("convert", help="Convert CSV to JSONL")
    convert_parser.add_argument("--input", required=True, help="Input CSV file")
    convert_parser.add_argument("--output", required=True, help="Output JSONL file")
    convert_parser.add_argument("--instruction_col", default="instruction")
    convert_parser.add_argument("--input_col", default="input")
    convert_parser.add_argument("--output_col", default="output")

    split_parser = subparsers.add_parser("split", help="Split dataset")
    split_parser.add_argument("--input", required=True, help="Input JSONL file")
    split_parser.add_argument("--train_output", required=True, help="Training output")
    split_parser.add_argument("--eval_output", required=True, help="Evaluation output")
    split_parser.add_argument("--eval_ratio", type=float, default=0.1)
    split_parser.add_argument("--seed", type=int, default=42)

    chat_parser = subparsers.add_parser("to_chat", help="Convert to chat format")
    chat_parser.add_argument("--input", required=True, help="Input JSONL file")
    chat_parser.add_argument("--output", required=True, help="Output JSONL file")
    chat_parser.add_argument("--system_prompt", help="System prompt to add")

    validate_parser = subparsers.add_parser("validate", help="Validate dataset")
    validate_parser.add_argument("--input", required=True, help="Input JSONL file")

    args = parser.parse_args()

    if args.command == "convert":
        count = convert_csv_to_jsonl(
            args.input,
            args.output,
            args.instruction_col,
            args.input_col,
            args.output_col,
        )
        print(f"Converted {count} samples to {args.output}")

    elif args.command == "split":
        train_count, eval_count = split_dataset(
            args.input,
            args.train_output,
            args.eval_output,
            args.eval_ratio,
            args.seed,
        )
        print(f"Split complete: {train_count} train, {eval_count} eval")

    elif args.command == "to_chat":
        count = convert_to_chat_format(args.input, args.output, args.system_prompt)
        print(f"Converted {count} samples to chat format")

    elif args.command == "validate":
        stats = validate_dataset(args.input)
        print("\nDataset Validation Results:")
        print(f"  Total samples: {stats['total_samples']}")
        print(f"  Format: {stats['format']}")
        print(f"  Has instruction: {stats['has_instruction']}")
        print(f"  Has input: {stats['has_input']}")
        print(f"  Has output: {stats['has_output']}")
        print(f"  Has messages: {stats['has_messages']}")
        print(f"  Avg instruction length: {stats['avg_instruction_len']:.0f}")
        print(f"  Avg output length: {stats['avg_output_len']:.0f}")
        if stats["errors"]:
            print(f"\nErrors found: {len(stats['errors'])}")
            for error in stats["errors"][:5]:
                print(f"  - {error}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
