# LLM Fine-Tuning with Small Llama Models

A lightweight framework for fine-tuning small Llama models to adapt to specific data domains using parameter-efficient techniques.

## Overview

This project enables domain adaptation of small Llama models (1B-8B parameters) for specialized use cases. It leverages modern fine-tuning techniques like LoRA (Low-Rank Adaptation) and QLoRA to efficiently train models on custom datasets with minimal computational resources.

## Features

- **Parameter-Efficient Fine-Tuning**: Uses LoRA/QLoRA to reduce memory footprint and training time
- **Domain Adaptation**: Train models on domain-specific data (legal, medical, technical, etc.)
- **Quantization Support**: 4-bit and 8-bit quantization for efficient inference
- **Multiple Model Support**: Compatible with Llama 3.2 (1B, 3B), Llama 3.1 (8B), and similar architectures
- **Custom Dataset Integration**: Easy integration with your own datasets in various formats
- **Evaluation Pipeline**: Built-in evaluation metrics for domain-specific performance
- **AWS SageMaker Integration**: Train on cloud GPUs and deploy to scalable endpoints

## Requirements

- Python 3.10+
- CUDA 11.8+ (for GPU training)
- 16GB+ RAM (32GB recommended)
- 8GB+ VRAM for 1B-3B models, 16GB+ for 8B models

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/llm-tuning.git
cd llm-tuning

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare Your Dataset

Create a JSONL file with your domain-specific data:

```json
{"instruction": "Summarize this legal document", "input": "...", "output": "..."}
{"instruction": "Extract key terms from this contract", "input": "...", "output": "..."}
```

### 2. Configure Training

Edit `config/training_config.yaml`:

```yaml
model:
  name: "meta-llama/Llama-3.2-1B"
  quantization: "4bit"

lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: ["q_proj", "v_proj", "k_proj", "o_proj"]

training:
  epochs: 3
  batch_size: 4
  learning_rate: 2e-4
  max_seq_length: 2048
```

### 3. Run Training

```bash
python train.py --config config/training_config.yaml --data data/your_dataset.jsonl
```

### 4. Inference

```python
from src.inference import load_model, generate

model, tokenizer = load_model("outputs/checkpoint-final")
response = generate(model, tokenizer, "Your domain-specific prompt here")
print(response)
```

## Project Structure

```
llm-tuning/
├── config/
│   └── training_config.yaml    # Training configuration
├── data/
│   └── example_dataset.jsonl   # Sample dataset
├── src/
│   ├── data_loader.py          # Dataset loading and preprocessing
│   ├── model.py                # Model initialization and LoRA setup
│   ├── trainer.py              # Training loop implementation
│   ├── inference.py            # Inference utilities
│   └── utils.py                # Helper functions
├── scripts/
│   ├── prepare_data.py         # Data preparation scripts
│   ├── evaluate.py             # Model evaluation
│   └── deploy_sagemaker.py     # SageMaker deployment CLI
├── sagemaker/
│   └── inference.py            # SageMaker endpoint handler
├── outputs/                    # Training outputs and checkpoints
├── train.py                    # Main training script
├── sagemaker_train.py          # SageMaker training entry point
├── requirements.txt            # Python dependencies
└── README.md
```

## Supported Models

| Model | Parameters | Min VRAM (QLoRA) | Recommended Use |
|-------|------------|------------------|-----------------|
| Llama 3.2 1B | 1B | 4GB | Edge devices, quick experiments |
| Llama 3.2 3B | 3B | 6GB | Balanced performance/efficiency |
| Llama 3.1 8B | 8B | 12GB | Higher quality outputs |

## Configuration Options

### LoRA Parameters

- `r`: Rank of the low-rank matrices (default: 16)
- `alpha`: Scaling factor (default: 32)
- `dropout`: Dropout probability (default: 0.05)
- `target_modules`: Modules to apply LoRA (default: attention layers)

### Training Parameters

- `epochs`: Number of training epochs
- `batch_size`: Batch size per device
- `learning_rate`: Initial learning rate
- `max_seq_length`: Maximum sequence length for tokenization
- `gradient_accumulation_steps`: Steps before gradient update

## Evaluation

Run evaluation on your test set:

```bash
python scripts/evaluate.py --model outputs/checkpoint-final --test_data data/test.jsonl
```

Metrics include:
- Perplexity
- BLEU/ROUGE scores
- Domain-specific accuracy metrics

## Tips for Domain Adaptation

1. **Data Quality**: Ensure your training data is clean and representative of your domain
2. **Data Size**: 1,000-10,000 high-quality examples typically sufficient for domain adaptation
3. **Learning Rate**: Start with 2e-4 for LoRA, reduce if training is unstable
4. **Epochs**: 2-5 epochs usually optimal; watch for overfitting
5. **Validation**: Always hold out a validation set to monitor training progress

## AWS SageMaker Deployment

This project supports training and deploying models on AWS SageMaker for scalable cloud-based workflows.

### Prerequisites

1. AWS account with SageMaker access
2. IAM role with SageMaker permissions
3. S3 bucket for data and model artifacts
4. AWS CLI configured (`aws configure`)

### Training on SageMaker

```bash
# Start a training job
python scripts/deploy_sagemaker.py train \
  --role arn:aws:iam::YOUR_ACCOUNT:role/SageMakerRole \
  --bucket your-bucket-name \
  --train_data data/train.jsonl \
  --model_name meta-llama/Llama-3.2-1B \
  --instance_type ml.g5.2xlarge \
  --epochs 3 \
  --wait
```

**Training Parameters:**
- `--instance_type`: GPU instance (ml.g5.xlarge, ml.g5.2xlarge, ml.p4d.24xlarge)
- `--quantization`: 4bit, 8bit, or none
- `--batch_size`: Batch size per device
- `--lora_r`: LoRA rank
- `--wait`: Wait for job completion

### Deploying to Endpoint

After training completes, deploy the model to a real-time endpoint:

```bash
# Deploy model to endpoint
python scripts/deploy_sagemaker.py deploy \
  --role arn:aws:iam::YOUR_ACCOUNT:role/SageMakerRole \
  --model_data s3://your-bucket/output/llm-finetune-TIMESTAMP/output/model.tar.gz \
  --instance_type ml.g5.xlarge \
  --wait
```

### Invoking the Endpoint

```bash
# Test the deployed endpoint
python scripts/deploy_sagemaker.py invoke \
  --role arn:aws:iam::YOUR_ACCOUNT:role/SageMakerRole \
  --endpoint llm-endpoint-TIMESTAMP \
  --prompt "Explain machine learning in simple terms"

# Or use instruction format
python scripts/deploy_sagemaker.py invoke \
  --role arn:aws:iam::YOUR_ACCOUNT:role/SageMakerRole \
  --endpoint llm-endpoint-TIMESTAMP \
  --instruction "Summarize this text" \
  --input_text "Your long text here..."
```

**Python SDK Usage:**

```python
from src.sagemaker_utils import SageMakerManager

manager = SageMakerManager(
    role="arn:aws:iam::YOUR_ACCOUNT:role/SageMakerRole",
    region="us-west-2"
)

# Invoke endpoint
response = manager.invoke_endpoint(
    endpoint_name="llm-endpoint-TIMESTAMP",
    payload={
        "prompt": "What is deep learning?",
        "max_new_tokens": 256,
        "temperature": 0.7
    }
)
print(response["generated_text"])
```

### Cleanup

```bash
# Delete endpoint (stops billing)
python scripts/deploy_sagemaker.py delete \
  --role arn:aws:iam::YOUR_ACCOUNT:role/SageMakerRole \
  --endpoint llm-endpoint-TIMESTAMP
```

### SageMaker Instance Recommendations

| Model Size | Training Instance | Inference Instance | Estimated Cost/hr |
|------------|-------------------|-------------------|-------------------|
| 1B-3B | ml.g5.xlarge | ml.g5.xlarge | ~$1.00 |
| 3B-8B | ml.g5.2xlarge | ml.g5.xlarge | ~$1.20 |
| 8B+ | ml.g5.4xlarge | ml.g5.2xlarge | ~$2.00 |

## Troubleshooting

**Out of Memory (OOM)**
- Reduce batch size
- Enable gradient checkpointing
- Use 4-bit quantization

**Poor Performance**
- Increase LoRA rank (r)
- Add more training data
- Adjust learning rate

**Slow Training**
- Enable Flash Attention 2
- Use mixed precision training (bf16/fp16)

**SageMaker Issues**
- Verify IAM role has SageMaker and S3 permissions
- Check CloudWatch logs for training job errors
- Ensure S3 bucket is in the same region as SageMaker

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PEFT Library](https://github.com/huggingface/peft)
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes)
- [Meta Llama](https://llama.meta.com/)
