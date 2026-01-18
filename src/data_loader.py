"""Data loading and preprocessing for LLM fine-tuning."""

import json
from pathlib import Path
from typing import Optional

from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizer


def format_instruction(sample: dict, tokenizer: PreTrainedTokenizer) -> str:
    """Format a sample into instruction format for training.

    Supports multiple formats:
    - instruction/input/output format
    - messages format (chat)
    - text format (raw text)
    """
    if "messages" in sample:
        return tokenizer.apply_chat_template(
            sample["messages"],
            tokenize=False,
            add_generation_prompt=False
        )

    if "instruction" in sample:
        instruction = sample["instruction"]
        input_text = sample.get("input", "")
        output = sample.get("output", "")

        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
        return prompt

    if "text" in sample:
        return sample["text"]

    if "prompt" in sample and "completion" in sample:
        return f"{sample['prompt']}{sample['completion']}"

    raise ValueError(
        "Dataset must contain one of: 'messages', 'instruction', 'text', or 'prompt'/'completion' fields"
    )


class DataLoader:
    """Handles dataset loading and preprocessing for fine-tuning."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_seq_length: int = 2048,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def load_dataset(
        self,
        data_path: str,
        max_samples: Optional[int] = None,
    ) -> Dataset:
        """Load dataset from file or Hugging Face hub.

        Args:
            data_path: Path to local file (JSONL, JSON, CSV) or HF dataset name
            max_samples: Maximum number of samples to load (for testing)

        Returns:
            Hugging Face Dataset object
        """
        path = Path(data_path)

        if path.exists():
            if path.suffix == ".jsonl":
                dataset = load_dataset("json", data_files=str(path), split="train")
            elif path.suffix == ".json":
                dataset = load_dataset("json", data_files=str(path), split="train")
            elif path.suffix == ".csv":
                dataset = load_dataset("csv", data_files=str(path), split="train")
            else:
                raise ValueError(f"Unsupported file format: {path.suffix}")
        else:
            dataset = load_dataset(data_path, split="train")

        if max_samples is not None:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        return dataset

    def preprocess_dataset(
        self,
        dataset: Dataset,
        add_eos_token: bool = True,
    ) -> Dataset:
        """Preprocess dataset for training.

        Args:
            dataset: Raw dataset
            add_eos_token: Whether to add EOS token to each sample

        Returns:
            Preprocessed dataset with tokenized inputs
        """
        def tokenize_function(examples):
            texts = []
            for i in range(len(examples[list(examples.keys())[0]])):
                sample = {k: v[i] for k, v in examples.items()}
                text = format_instruction(sample, self.tokenizer)
                if add_eos_token:
                    text = text + self.tokenizer.eos_token
                texts.append(text)

            tokenized = self.tokenizer(
                texts,
                truncation=True,
                max_length=self.max_seq_length,
                padding=False,
                return_tensors=None,
            )

            tokenized["labels"] = tokenized["input_ids"].copy()
            return tokenized

        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
            desc="Tokenizing dataset",
        )

        return tokenized_dataset

    def prepare_for_training(
        self,
        train_path: str,
        eval_path: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> tuple[Dataset, Optional[Dataset]]:
        """Load and preprocess datasets for training.

        Args:
            train_path: Path to training data
            eval_path: Optional path to evaluation data
            max_samples: Maximum samples to use (for testing)

        Returns:
            Tuple of (train_dataset, eval_dataset)
        """
        train_dataset = self.load_dataset(train_path, max_samples)
        train_dataset = self.preprocess_dataset(train_dataset)

        eval_dataset = None
        if eval_path:
            eval_dataset = self.load_dataset(eval_path, max_samples)
            eval_dataset = self.preprocess_dataset(eval_dataset)

        return train_dataset, eval_dataset


def create_dataset_from_list(
    samples: list[dict],
    output_path: str,
) -> None:
    """Create a JSONL dataset file from a list of samples.

    Args:
        samples: List of sample dictionaries
        output_path: Path to save the JSONL file
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        for sample in samples:
            f.write(json.dumps(sample) + "\n")
