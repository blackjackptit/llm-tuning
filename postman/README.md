# Postman Collection for Hotel LLM Endpoint

This folder contains Postman collection and environment files for testing the Hotel LLM SageMaker endpoint.

## Files

- `Hotel_LLM_Endpoint.postman_collection.json` - Collection with pre-configured requests
- `Hotel_LLM_Environment.postman_environment.json` - Environment variables

## Setup

### 1. Import Files into Postman

1. Open Postman
2. Click **Import** button
3. Select both JSON files from this folder
4. Click **Import**

### 2. Configure AWS Credentials

The endpoint requires AWS SigV4 authentication. Get your temporary credentials:

```bash
# For SAML authentication
AWS_PROFILE=saml aws configure export-credentials --format env
```

Copy the output values into the Postman environment:
- `aws_access_key` → AWS_ACCESS_KEY_ID
- `aws_secret_key` → AWS_SECRET_ACCESS_KEY
- `aws_session_token` → AWS_SESSION_TOKEN

### 3. Select Environment

1. In Postman, click the environment dropdown (top right)
2. Select **Hotel LLM - EU Central 1**

## Usage

### Pre-configured Requests

The collection includes these test requests:
- **Invoke Hotel Assistant** - Custom query (set `query` variable)
- **Room Availability** - Ask about available rooms
- **Breakfast Time** - Ask about breakfast hours
- **Room Service** - Request room service
- **Spa Booking** - Book spa treatment
- **Airport Transfer** - Arrange airport transfer

### Custom Query

To test a custom query:
1. Set the `query` environment variable to your question
2. Run the **Invoke Hotel Assistant** request

### Request Format

```json
{
  "inputs": "### Instruction:\nYou are a hotel receptionist. Help the guest with their request.\n\n### Input:\n<your question>\n\n### Response:\n",
  "parameters": {
    "max_new_tokens": 200,
    "temperature": 0.7,
    "do_sample": true
  }
}
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `max_new_tokens` | Maximum tokens to generate | 200 |
| `temperature` | Randomness (0.0-1.0) | 0.7 |
| `do_sample` | Enable sampling | true |
| `top_p` | Nucleus sampling threshold | 0.9 |
| `top_k` | Top-k sampling | 50 |

## Testing with cURL

If you prefer cURL, here's an example:

```bash
# Get AWS credentials
export $(AWS_PROFILE=saml aws configure export-credentials --format env)

# Invoke endpoint
curl -X POST \
  "https://runtime.sagemaker.eu-central-1.amazonaws.com/endpoints/hotel-llm-endpoint-20260117-142933/invocations" \
  -H "Content-Type: application/json" \
  --aws-sigv4 "aws:amz:eu-central-1:sagemaker" \
  --user "$AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY" \
  -H "X-Amz-Security-Token: $AWS_SESSION_TOKEN" \
  -d '{
    "inputs": "### Instruction:\nYou are a hotel receptionist.\n\n### Input:\nWhat services do you offer?\n\n### Response:\n",
    "parameters": {"max_new_tokens": 200, "temperature": 0.7}
  }'
```

## Endpoint Details

- **Endpoint Name:** `hotel-llm-endpoint-20260117-142933`
- **Region:** `eu-central-1`
- **Model:** TinyLlama-1.1B-Chat fine-tuned for hotel services
- **Instance:** ml.g5.xlarge

## Troubleshooting

### 403 Forbidden
- Check AWS credentials are valid and not expired
- Verify IAM role has `sagemaker:InvokeEndpoint` permission

### 502 Bad Gateway / Model Error
- Check endpoint is in "InService" status
- Review CloudWatch logs for model errors

### Slow Response
- First request after idle period has cold start latency
- Subsequent requests should be faster (~3-7 seconds)
