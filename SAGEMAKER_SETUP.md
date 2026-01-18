# AWS SageMaker Setup Guide

This guide walks you through deploying the Hotel Service LLM on AWS SageMaker.

## Prerequisites

1. **AWS Account** with SageMaker access
2. **AWS CLI** installed and configured
3. **Python 3.10+** with boto3 and sagemaker packages
4. **Hugging Face account** (for accessing Llama models)

## Quick Start

### Option 1: One-Command Deployment

```bash
# Install dependencies
pip install boto3 sagemaker

# Run the build script
python scripts/build_sagemaker.py \
  --role arn:aws:iam::YOUR_ACCOUNT_ID:role/SageMakerRole \
  --bucket your-s3-bucket-name
```

This will:
1. Package and upload source code to S3
2. Upload training data to S3
3. Start a training job
4. Deploy the model to an endpoint
5. Test the endpoint

### Option 2: Step-by-Step Deployment

#### Step 1: Create IAM Role

1. Go to **IAM Console** → **Roles** → **Create Role**
2. Select **SageMaker** as the trusted entity
3. Attach the policy from `sagemaker/iam_policy.json` (update `YOUR_BUCKET_NAME`)
4. Name the role: `SageMakerLLMRole`

Or use AWS CLI:
```bash
# Create role
aws iam create-role \
  --role-name SageMakerLLMRole \
  --assume-role-policy-document file://sagemaker/trust_policy.json

# Attach policy (edit iam_policy.json first to set your bucket)
aws iam put-role-policy \
  --role-name SageMakerLLMRole \
  --policy-name SageMakerLLMPolicy \
  --policy-document file://sagemaker/iam_policy.json
```

#### Step 2: Create S3 Bucket

```bash
aws s3 mb s3://your-llm-training-bucket --region us-west-2
```

#### Step 3: Set Hugging Face Token (for Llama access)

```bash
# Get token from https://huggingface.co/settings/tokens
export HF_TOKEN="your_huggingface_token"
```

#### Step 4: Start Training

```bash
python scripts/build_sagemaker.py \
  --role arn:aws:iam::123456789012:role/SageMakerLLMRole \
  --bucket your-llm-training-bucket \
  --model-name meta-llama/Llama-3.2-1B \
  --instance-type ml.g5.2xlarge \
  --epochs 3 \
  --skip-deploy  # Train only, deploy later
```

#### Step 5: Deploy Model

After training completes:
```bash
python scripts/build_sagemaker.py \
  --role arn:aws:iam::123456789012:role/SageMakerLLMRole \
  --bucket your-llm-training-bucket \
  --skip-training \
  --model-artifact s3://your-bucket/output/hotel-llm-TIMESTAMP/output/model.tar.gz
```

## Configuration Options

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model-name` | meta-llama/Llama-3.2-1B | Base model from HuggingFace |
| `--instance-type` | ml.g5.2xlarge | Training instance |
| `--epochs` | 3 | Training epochs |
| `--batch-size` | 4 | Batch size per device |
| `--learning-rate` | 2e-4 | Learning rate |
| `--quantization` | 4bit | 4bit, 8bit, or none |

### Instance Recommendations

| Model Size | Training Instance | VRAM | Cost/hr |
|------------|------------------|------|---------|
| 1B | ml.g5.xlarge | 24GB | ~$1.00 |
| 1B-3B | ml.g5.2xlarge | 24GB | ~$1.20 |
| 8B | ml.g5.4xlarge | 24GB | ~$2.00 |
| 8B (full) | ml.g5.12xlarge | 96GB | ~$5.70 |

## Using the Deployed Endpoint

### Python SDK

```python
import boto3
import json

runtime = boto3.client('sagemaker-runtime', region_name='us-west-2')

def ask_hotel_assistant(query: str) -> str:
    response = runtime.invoke_endpoint(
        EndpointName='hotel-llm-endpoint-TIMESTAMP',
        ContentType='application/json',
        Body=json.dumps({
            "instruction": "You are a hotel receptionist. Help the guest with their request.",
            "input": query,
            "max_new_tokens": 256,
            "temperature": 0.7
        })
    )
    result = json.loads(response['Body'].read().decode())
    return result['generated_text']

# Usage
response = ask_hotel_assistant("Do you have any rooms available for tonight?")
print(response)
```

### CLI

```bash
python scripts/deploy_sagemaker.py invoke \
  --role arn:aws:iam::YOUR_ACCOUNT:role/SageMakerRole \
  --endpoint hotel-llm-endpoint-TIMESTAMP \
  --instruction "You are a hotel receptionist. Help the guest with their request." \
  --input_text "I'd like to book a room"
```

## Monitoring

### Training Job Logs

```bash
# View training logs
aws logs tail /aws/sagemaker/TrainingJobs --log-stream-name-prefix hotel-llm

# Or in console
# https://console.aws.amazon.com/sagemaker/home#/jobs
```

### Endpoint Metrics

```bash
# Check endpoint status
aws sagemaker describe-endpoint --endpoint-name hotel-llm-endpoint-TIMESTAMP
```

## Cleanup (Important!)

**Delete resources to stop billing:**

```bash
# Delete endpoint
aws sagemaker delete-endpoint --endpoint-name hotel-llm-endpoint-TIMESTAMP

# Delete endpoint config
aws sagemaker delete-endpoint-config --endpoint-config-name hotel-llm-model-TIMESTAMP-config

# Delete model
aws sagemaker delete-model --model-name hotel-llm-model-TIMESTAMP

# Optional: Delete S3 data
aws s3 rm s3://your-bucket/hotel-llm --recursive
```

## Troubleshooting

### "ResourceLimitExceeded" Error
- Request a quota increase for ml.g5 instances in your region
- Go to Service Quotas → SageMaker → Request increase

### Training Job Failed
- Check CloudWatch logs for detailed error messages
- Common issues: OOM (reduce batch size), missing permissions, invalid model name

### Endpoint InService but Errors on Invoke
- Check endpoint logs in CloudWatch
- Verify the inference.py handler matches the expected input format

### Slow Training
- Enable Flash Attention 2 if supported
- Use larger instance with more GPU memory
- Reduce max_seq_length if your data is shorter

## Cost Optimization Tips

1. **Use Spot Instances** for training (up to 70% savings)
2. **Delete endpoints** when not in use
3. **Use 4-bit quantization** to use smaller instances
4. **Monitor usage** in AWS Cost Explorer

## Support

- **AWS SageMaker Docs**: https://docs.aws.amazon.com/sagemaker/
- **HuggingFace on SageMaker**: https://huggingface.co/docs/sagemaker/
- **Project Issues**: Open an issue in the repository
