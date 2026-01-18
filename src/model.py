"""Model loading and LoRA configuration for fine-tuning."""

from typing import Optional

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)


class ModelManager:
    """Manages model loading and LoRA configuration."""

    def __init__(self, config: dict):
        """Initialize ModelManager with configuration.

        Args:
            config: Configuration dictionary with model and lora settings
        """
        self.config = config
        self.model_config = config.get("model", {})
        self.lora_config = config.get("lora", {})

    def get_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """Get quantization configuration based on settings.

        Returns:
            BitsAndBytesConfig or None if no quantization
        """
        quantization = self.model_config.get("quantization", "none")

        if quantization == "4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        elif quantization == "8bit":
            return BitsAndBytesConfig(
                load_in_8bit=True,
            )

        return None

    def get_lora_config(self) -> LoraConfig:
        """Get LoRA configuration.

        Returns:
            LoraConfig object
        """
        return LoraConfig(
            r=self.lora_config.get("r", 16),
            lora_alpha=self.lora_config.get("alpha", 32),
            lora_dropout=self.lora_config.get("dropout", 0.05),
            bias=self.lora_config.get("bias", "none"),
            target_modules=self.lora_config.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj"]
            ),
            task_type=TaskType.CAUSAL_LM,
        )

    def load_tokenizer(self) -> PreTrainedTokenizer:
        """Load tokenizer for the model.

        Returns:
            Tokenizer instance
        """
        model_name = self.model_config.get("name", "meta-llama/Llama-3.2-1B")

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=self.model_config.get("trust_remote_code", False),
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        return tokenizer

    def load_model(
        self,
        for_training: bool = True,
    ) -> PreTrainedModel:
        """Load model with optional quantization and LoRA.

        Args:
            for_training: Whether to prepare model for training

        Returns:
            Model instance (with LoRA if for_training=True)
        """
        model_name = self.model_config.get("name", "meta-llama/Llama-3.2-1B")
        quantization_config = self.get_quantization_config()

        model_kwargs = {
            "trust_remote_code": self.model_config.get("trust_remote_code", False),
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
        }

        if quantization_config:
            model_kwargs["quantization_config"] = quantization_config

        if self.model_config.get("use_flash_attention", False):
            model_kwargs["attn_implementation"] = "flash_attention_2"

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs,
        )

        if for_training:
            if quantization_config:
                model = prepare_model_for_kbit_training(
                    model,
                    use_gradient_checkpointing=False,
                )

            lora_config = self.get_lora_config()
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

        return model

    def load_for_inference(
        self,
        checkpoint_path: str,
    ) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
        """Load a fine-tuned model for inference.

        Args:
            checkpoint_path: Path to the saved checkpoint

        Returns:
            Tuple of (model, tokenizer)
        """
        from peft import PeftModel

        tokenizer = self.load_tokenizer()

        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_config.get("name", "meta-llama/Llama-3.2-1B"),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=self.model_config.get("trust_remote_code", False),
        )

        model = PeftModel.from_pretrained(base_model, checkpoint_path)
        model = model.merge_and_unload()
        model.eval()

        return model, tokenizer


def get_trainable_parameters(model: PreTrainedModel) -> dict:
    """Get information about trainable parameters.

    Args:
        model: The model to analyze

    Returns:
        Dictionary with parameter counts
    """
    trainable_params = 0
    total_params = 0

    for _, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_percent": 100 * trainable_params / total_params,
    }
