"""Training loop implementation for LLM fine-tuning."""

import os
from pathlib import Path
from typing import Optional, Callable

from datasets import Dataset
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from trl import SFTTrainer
try:
    from trl import SFTConfig
except ImportError:
    SFTConfig = None


def create_formatting_func(tokenizer: PreTrainedTokenizer) -> Callable:
    """Create a formatting function for SFTTrainer.

    Args:
        tokenizer: Tokenizer for the model

    Returns:
        Formatting function that converts samples to text
    """
    def formatting_func(examples):
        texts = []
        for i in range(len(examples[list(examples.keys())[0]])):
            sample = {k: v[i] for k, v in examples.items()}

            if "messages" in sample:
                text = tokenizer.apply_chat_template(
                    sample["messages"],
                    tokenize=False,
                    add_generation_prompt=False
                )
            elif "instruction" in sample:
                instruction = sample["instruction"]
                input_text = sample.get("input", "")
                output = sample.get("output", "")

                if input_text:
                    text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
                else:
                    text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
            elif "text" in sample:
                text = sample["text"]
            elif "prompt" in sample and "completion" in sample:
                text = f"{sample['prompt']}{sample['completion']}"
            else:
                raise ValueError(
                    "Dataset must contain one of: 'messages', 'instruction', 'text', or 'prompt'/'completion' fields"
                )

            texts.append(text)
        return texts

    return formatting_func


class FineTuner:
    """Handles the fine-tuning process for LLM models."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: dict,
    ):
        """Initialize the fine-tuner.

        Args:
            model: The model to fine-tune (with LoRA applied)
            tokenizer: Tokenizer for the model
            config: Training configuration dictionary
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.training_config = config.get("training", {})

    def get_training_arguments(self) -> TrainingArguments:
        """Create TrainingArguments from config.

        Returns:
            TrainingArguments object
        """
        output_dir = self.training_config.get("output_dir", "outputs")

        return TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.training_config.get("epochs", 3),
            per_device_train_batch_size=self.training_config.get("batch_size", 4),
            per_device_eval_batch_size=self.training_config.get("batch_size", 4),
            gradient_accumulation_steps=self.training_config.get("gradient_accumulation_steps", 4),
            learning_rate=self.training_config.get("learning_rate", 2e-4),
            weight_decay=self.training_config.get("weight_decay", 0.01),
            warmup_ratio=self.training_config.get("warmup_ratio", 0.03),
            logging_steps=self.training_config.get("logging_steps", 10),
            save_steps=self.training_config.get("save_steps", 100),
            eval_steps=self.training_config.get("eval_steps", 100),
            evaluation_strategy="steps" if self.training_config.get("eval_steps") else "no",
            save_total_limit=self.training_config.get("save_total_limit", 3),
            fp16=self.training_config.get("fp16", False),
            bf16=self.training_config.get("bf16", True),
            gradient_checkpointing=False,
            optim=self.training_config.get("optim", "paged_adamw_32bit"),
            lr_scheduler_type=self.training_config.get("lr_scheduler_type", "cosine"),
            seed=self.training_config.get("seed", 42),
            logging_dir=os.path.join(output_dir, "logs"),
            report_to="wandb" if self.config.get("wandb", {}).get("enabled", False) else "none",
            run_name=self.config.get("wandb", {}).get("run_name"),
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_strategy="steps",
            remove_unused_columns=False,
        )

    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        raw_dataset: bool = False,
    ) -> str:
        """Run the fine-tuning process.

        Args:
            train_dataset: Training dataset (raw or tokenized)
            eval_dataset: Optional evaluation dataset
            raw_dataset: If True, dataset is raw and needs formatting

        Returns:
            Path to the final checkpoint
        """
        output_dir = self.training_config.get("output_dir", "outputs")
        training_args = self.get_training_arguments()
        formatting_func = create_formatting_func(self.tokenizer)
        max_seq_length = self.training_config.get("max_seq_length", 2048)

        # Build trainer kwargs - works with both old and new trl versions
        trainer_kwargs = {
            "model": self.model,
            "args": training_args,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "formatting_func": formatting_func,
            "tokenizer": self.tokenizer,
            "max_seq_length": max_seq_length,
            "packing": False,
        }

        trainer = SFTTrainer(**trainer_kwargs)

        print(f"Starting training...")
        print(f"  Training samples: {len(train_dataset)}")
        if eval_dataset:
            print(f"  Evaluation samples: {len(eval_dataset)}")
        print(f"  Epochs: {training_args.num_train_epochs}")
        print(f"  Batch size: {training_args.per_device_train_batch_size}")
        print(f"  Gradient accumulation: {training_args.gradient_accumulation_steps}")
        print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")

        trainer.train()

        final_path = os.path.join(output_dir, "checkpoint-final")
        trainer.save_model(final_path)
        self.tokenizer.save_pretrained(final_path)

        print(f"Training complete! Model saved to: {final_path}")

        return final_path

    def evaluate(
        self,
        eval_dataset: Dataset,
    ) -> dict:
        """Evaluate the model on a dataset.

        Args:
            eval_dataset: Tokenized evaluation dataset

        Returns:
            Dictionary of evaluation metrics
        """
        training_args = self.get_training_arguments()
        training_args.eval_steps = 1

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model,
            padding=True,
        )

        trainer = SFTTrainer(
            model=self.model,
            args=training_args,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )

        results = trainer.evaluate()
        return results


def setup_wandb(config: dict) -> None:
    """Initialize Weights & Biases logging if enabled.

    Args:
        config: Configuration dictionary
    """
    wandb_config = config.get("wandb", {})

    if not wandb_config.get("enabled", False):
        os.environ["WANDB_DISABLED"] = "true"
        return

    import wandb

    wandb.init(
        project=wandb_config.get("project", "llm-tuning"),
        name=wandb_config.get("run_name"),
        config=config,
    )
