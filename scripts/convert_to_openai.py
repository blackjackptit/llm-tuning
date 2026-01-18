#!/usr/bin/env python3
"""Convert training data to OpenAI fine-tuning format."""

import json
import argparse
from pathlib import Path


def convert_to_openai_format(input_path: str, output_path: str, system_prompt: str = None):
    """Convert instruction format to OpenAI chat format.

    Args:
        input_path: Path to input JSONL file
        output_path: Path to output JSONL file
        system_prompt: Optional system prompt override
    """
    with open(input_path, "r") as f:
        samples = [json.loads(line) for line in f]

    converted = []
    for sample in samples:
        # Get system prompt from instruction or use default
        system = system_prompt or sample.get("instruction", "You are a helpful hotel receptionist.")
        user_input = sample.get("input", "")
        assistant_output = sample.get("output", "")

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": assistant_output}
        ]

        converted.append({"messages": messages})

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for item in converted:
            f.write(json.dumps(item) + "\n")

    print(f"Converted {len(converted)} samples to {output_path}")
    return len(converted)


def validate_openai_format(file_path: str) -> dict:
    """Validate OpenAI fine-tuning format."""
    errors = []
    warnings = []

    with open(file_path, "r") as f:
        samples = [json.loads(line) for line in f]

    for i, sample in enumerate(samples):
        if "messages" not in sample:
            errors.append(f"Sample {i}: Missing 'messages' field")
            continue

        messages = sample["messages"]
        if not isinstance(messages, list):
            errors.append(f"Sample {i}: 'messages' must be a list")
            continue

        roles = [m.get("role") for m in messages]

        # Check for required roles
        if "assistant" not in roles:
            errors.append(f"Sample {i}: Missing 'assistant' message")

        if "user" not in roles:
            warnings.append(f"Sample {i}: Missing 'user' message")

        # Check message content
        for j, msg in enumerate(messages):
            if "role" not in msg:
                errors.append(f"Sample {i}, Message {j}: Missing 'role'")
            if "content" not in msg:
                errors.append(f"Sample {i}, Message {j}: Missing 'content'")

    return {
        "total_samples": len(samples),
        "errors": errors,
        "warnings": warnings,
        "valid": len(errors) == 0
    }


def main():
    parser = argparse.ArgumentParser(description="Convert data to OpenAI format")
    parser.add_argument("--input", required=True, help="Input JSONL file")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--system_prompt", help="System prompt to use")
    parser.add_argument("--validate", action="store_true", help="Validate output file")

    args = parser.parse_args()

    convert_to_openai_format(args.input, args.output, args.system_prompt)

    if args.validate:
        print("\nValidating output file...")
        result = validate_openai_format(args.output)
        print(f"Total samples: {result['total_samples']}")
        print(f"Valid: {result['valid']}")
        if result['errors']:
            print(f"Errors: {len(result['errors'])}")
            for err in result['errors'][:5]:
                print(f"  - {err}")
        if result['warnings']:
            print(f"Warnings: {len(result['warnings'])}")


if __name__ == "__main__":
    main()
