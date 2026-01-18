"""SageMaker inference handler for fine-tuned LLM models.

This module implements the SageMaker inference interface:
- model_fn: Load the model
- input_fn: Deserialize input data
- predict_fn: Run inference
- output_fn: Serialize output data
"""

import json
import os
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from peft import PeftModel, PeftConfig


def model_fn(model_dir: str) -> dict:
    """Load model and tokenizer from the model directory.

    Args:
        model_dir: Path to the model artifacts

    Returns:
        Dictionary containing model and tokenizer
    """
    print(f"Loading model from {model_dir}")

    # Load inference config
    config_path = os.path.join(model_dir, "inference_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            inference_config = json.load(f)
    else:
        inference_config = {}

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Determine base model
    peft_config = PeftConfig.from_pretrained(model_dir)
    base_model_name = inference_config.get("model_name") or peft_config.base_model_name_or_path

    # Load base model
    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": False,
    }

    # Apply quantization if specified
    quantization = inference_config.get("quantization", "none")
    if quantization == "4bit":
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif quantization == "8bit":
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    print(f"Loading base model: {base_model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)

    # Load LoRA weights
    print("Loading LoRA weights...")
    model = PeftModel.from_pretrained(base_model, model_dir)

    # Merge weights if not quantized for faster inference
    if quantization == "none":
        print("Merging LoRA weights...")
        model = model.merge_and_unload()

    model.eval()

    print("Model loaded successfully!")

    return {
        "model": model,
        "tokenizer": tokenizer,
        "config": inference_config,
    }


def input_fn(request_body: str, request_content_type: str) -> dict:
    """Deserialize input data.

    Args:
        request_body: Raw request body
        request_content_type: Content type of the request

    Returns:
        Deserialized input data
    """
    if request_content_type == "application/json":
        data = json.loads(request_body)

        # Support various input formats
        if isinstance(data, str):
            return {"prompt": data}
        elif isinstance(data, dict):
            return data
        elif isinstance(data, list):
            return {"prompts": data}

    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data: dict, model_dict: dict) -> dict:
    """Run inference on the input data.

    Args:
        input_data: Deserialized input data
        model_dict: Dictionary containing model and tokenizer

    Returns:
        Model predictions
    """
    model = model_dict["model"]
    tokenizer = model_dict["tokenizer"]
    config = model_dict.get("config", {})

    # Extract generation parameters
    max_new_tokens = input_data.get("max_new_tokens", 512)
    temperature = input_data.get("temperature", 0.7)
    top_p = input_data.get("top_p", 0.9)
    top_k = input_data.get("top_k", 50)
    do_sample = input_data.get("do_sample", True)
    repetition_penalty = input_data.get("repetition_penalty", 1.1)

    # Handle single prompt or batch
    if "prompt" in input_data:
        prompts = [input_data["prompt"]]
    elif "prompts" in input_data:
        prompts = input_data["prompts"]
    elif "instruction" in input_data:
        # Format instruction-style input
        instruction = input_data["instruction"]
        input_text = input_data.get("input", "")
        if input_text:
            prompts = [f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"]
        else:
            prompts = [f"### Instruction:\n{instruction}\n\n### Response:\n"]
    else:
        raise ValueError("Input must contain 'prompt', 'prompts', or 'instruction'")

    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        do_sample=do_sample,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    results = []
    for prompt in prompts:
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.get("max_seq_length", 2048),
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                generation_config=generation_config,
            )

        generated_text = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        results.append(generated_text)

    return {
        "generated_texts": results,
        "generated_text": results[0] if len(results) == 1 else None,
    }


def output_fn(prediction: dict, response_content_type: str) -> str:
    """Serialize output data.

    Args:
        prediction: Model predictions
        response_content_type: Desired content type

    Returns:
        Serialized output
    """
    if response_content_type == "application/json":
        return json.dumps(prediction)

    raise ValueError(f"Unsupported content type: {response_content_type}")
