"""Inference utilities for fine-tuned models."""

from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    GenerationConfig,
)
from peft import PeftModel


class InferenceEngine:
    """Handles inference with fine-tuned models."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        device: Optional[str] = None,
    ):
        """Initialize inference engine.

        Args:
            model: The fine-tuned model
            tokenizer: Tokenizer for the model
            device: Device to run inference on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
        repetition_penalty: float = 1.1,
        **kwargs,
    ) -> str:
        """Generate text from a prompt.

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling probability
            top_k: Top-k sampling parameter
            do_sample: Whether to use sampling
            repetition_penalty: Penalty for repeating tokens
            **kwargs: Additional generation parameters

        Returns:
            Generated text
        """
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)

        generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=do_sample,
            repetition_penalty=repetition_penalty,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **kwargs,
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config,
            )

        generated_text = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        return generated_text

    def generate_batch(
        self,
        prompts: list[str],
        **kwargs,
    ) -> list[str]:
        """Generate text for multiple prompts.

        Args:
            prompts: List of input prompts
            **kwargs: Generation parameters

        Returns:
            List of generated texts
        """
        return [self.generate(prompt, **kwargs) for prompt in prompts]

    def format_and_generate(
        self,
        instruction: str,
        input_text: str = "",
        **kwargs,
    ) -> str:
        """Format instruction and generate response.

        Args:
            instruction: The instruction/task
            input_text: Optional input context
            **kwargs: Generation parameters

        Returns:
            Generated response
        """
        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

        return self.generate(prompt, **kwargs)


def load_model(
    checkpoint_path: str,
    base_model_name: Optional[str] = None,
    merge_weights: bool = True,
    quantization: Optional[str] = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a fine-tuned model for inference.

    Args:
        checkpoint_path: Path to the LoRA checkpoint
        base_model_name: Base model name (if not stored in checkpoint)
        merge_weights: Whether to merge LoRA weights with base model
        quantization: Quantization type ("4bit", "8bit", or None)

    Returns:
        Tuple of (model, tokenizer)
    """
    from peft import PeftConfig
    from transformers import BitsAndBytesConfig

    peft_config = PeftConfig.from_pretrained(checkpoint_path)
    base_model_name = base_model_name or peft_config.base_model_name_or_path

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
    }

    if quantization == "4bit":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif quantization == "8bit":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        **model_kwargs,
    )

    model = PeftModel.from_pretrained(base_model, checkpoint_path)

    if merge_weights and quantization is None:
        model = model.merge_and_unload()

    model.eval()

    return model, tokenizer


def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt: str,
    **kwargs,
) -> str:
    """Convenience function for single generation.

    Args:
        model: The model to use
        tokenizer: Tokenizer for the model
        prompt: Input prompt
        **kwargs: Generation parameters

    Returns:
        Generated text
    """
    engine = InferenceEngine(model, tokenizer)
    return engine.generate(prompt, **kwargs)
