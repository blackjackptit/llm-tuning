#!/usr/bin/env python3
"""Deploy fine-tuned models to AWS SageMaker Serverless Inference.

Serverless inference is ideal for:
- Low/intermittent traffic (<1000 requests/day)
- Cost optimization (pay per request, no idle costs)
- Development and testing

Limitations:
- Max 6GB memory (may not fit larger models)
- Cold start latency (30-60 seconds on first request)
- Max 60 second response time
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


def get_huggingface_inference_image(region: str, use_cpu: bool = True) -> str:
    """Get HuggingFace inference container image URI.

    Args:
        region: AWS region
        use_cpu: If True, use CPU image (for serverless). If False, use GPU image.
    """
    account_map = {
        "us-east-1": "763104351884",
        "us-east-2": "763104351884",
        "us-west-1": "763104351884",
        "us-west-2": "763104351884",
        "eu-west-1": "763104351884",
        "eu-central-1": "763104351884",
        "ap-northeast-1": "763104351884",
        "ap-southeast-1": "763104351884",
        "ap-southeast-2": "763104351884",
    }
    account = account_map.get(region, "763104351884")

    if use_cpu:
        # CPU image for serverless inference
        return f"{account}.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-inference:2.1.0-transformers4.37.0-cpu-py310-ubuntu22.04"
    else:
        # GPU image for real-time inference
        return f"{account}.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-inference:2.1.0-transformers4.37.0-gpu-py310-cu118-ubuntu20.04"


def create_serverless_endpoint(
    endpoint_name: str,
    model_name: str,
    model_data_uri: str,
    role_arn: str,
    region: str,
    memory_size_mb: int = 6144,
    max_concurrency: int = 5,
):
    """Create a SageMaker Serverless endpoint.

    Args:
        endpoint_name: Name for the endpoint
        model_name: Name for the model
        model_data_uri: S3 URI of model artifacts
        role_arn: IAM role ARN
        region: AWS region
        memory_size_mb: Memory size (1024-6144 MB)
        max_concurrency: Max concurrent invocations (1-200)

    Returns:
        Endpoint details
    """
    sagemaker = boto3.client("sagemaker", region_name=region)
    image_uri = get_huggingface_inference_image(region, use_cpu=True)

    # Create model
    print(f"Creating model: {model_name}")
    print(f"Using image: {image_uri}")
    try:
        sagemaker.create_model(
            ModelName=model_name,
            PrimaryContainer={
                "Image": image_uri,
                "ModelDataUrl": model_data_uri,
                "Environment": {
                    "HF_TASK": "text-generation",
                    "SAGEMAKER_PROGRAM": "inference.py",
                    "SAGEMAKER_SUBMIT_DIRECTORY": model_data_uri,
                },
            },
            ExecutionRoleArn=role_arn,
        )
    except ClientError as e:
        if "Cannot create already existing model" in str(e):
            print(f"  Model already exists, continuing...")
        else:
            raise

    # Create serverless endpoint config
    config_name = f"{endpoint_name}-config"
    print(f"Creating serverless endpoint config: {config_name}")
    print(f"  Memory: {memory_size_mb} MB")
    print(f"  Max concurrency: {max_concurrency}")

    try:
        sagemaker.create_endpoint_config(
            EndpointConfigName=config_name,
            ProductionVariants=[
                {
                    "VariantName": "primary",
                    "ModelName": model_name,
                    "ServerlessConfig": {
                        "MemorySizeInMB": memory_size_mb,
                        "MaxConcurrency": max_concurrency,
                    },
                }
            ],
        )
    except ClientError as e:
        if "Cannot create already existing" in str(e):
            print(f"  Config already exists, continuing...")
        else:
            raise

    # Create endpoint
    print(f"Creating serverless endpoint: {endpoint_name}")
    sagemaker.create_endpoint(
        EndpointName=endpoint_name,
        EndpointConfigName=config_name,
    )

    return {
        "endpoint_name": endpoint_name,
        "model_name": model_name,
        "config_name": config_name,
        "memory_mb": memory_size_mb,
        "max_concurrency": max_concurrency,
    }


def wait_for_endpoint(endpoint_name: str, region: str):
    """Wait for endpoint to be in service."""
    sagemaker = boto3.client("sagemaker", region_name=region)

    print(f"\nWaiting for endpoint '{endpoint_name}' to be ready...")
    print("This may take 2-5 minutes for serverless...")

    while True:
        response = sagemaker.describe_endpoint(EndpointName=endpoint_name)
        status = response["EndpointStatus"]
        print(f"  Status: {status}")

        if status == "InService":
            print("\nEndpoint is ready!")
            return response
        elif status == "Failed":
            print(f"\nEndpoint failed: {response.get('FailureReason')}")
            sys.exit(1)

        time.sleep(30)


def invoke_endpoint(endpoint_name: str, payload: dict, region: str) -> dict:
    """Invoke a serverless endpoint."""
    runtime = boto3.client("sagemaker-runtime", region_name=region)

    start = time.time()
    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Body=json.dumps(payload),
    )
    latency = time.time() - start

    result = json.loads(response["Body"].read().decode())
    result["_latency_seconds"] = latency

    return result


def delete_endpoint(endpoint_name: str, region: str):
    """Delete serverless endpoint and associated resources."""
    sagemaker = boto3.client("sagemaker", region_name=region)

    # Get endpoint config name
    try:
        endpoint = sagemaker.describe_endpoint(EndpointName=endpoint_name)
        config_name = endpoint["EndpointConfigName"]
    except ClientError:
        print(f"Endpoint {endpoint_name} not found")
        return

    # Get model name from config
    try:
        config = sagemaker.describe_endpoint_config(EndpointConfigName=config_name)
        model_name = config["ProductionVariants"][0]["ModelName"]
    except ClientError:
        model_name = None

    # Delete endpoint
    print(f"Deleting endpoint: {endpoint_name}")
    sagemaker.delete_endpoint(EndpointName=endpoint_name)

    # Delete endpoint config
    print(f"Deleting endpoint config: {config_name}")
    try:
        sagemaker.delete_endpoint_config(EndpointConfigName=config_name)
    except ClientError:
        pass

    # Delete model
    if model_name:
        print(f"Deleting model: {model_name}")
        try:
            sagemaker.delete_model(ModelName=model_name)
        except ClientError:
            pass

    print("Cleanup complete!")


def estimate_cost(requests_per_day: int, avg_duration_sec: float = 3.0, memory_mb: int = 6144):
    """Estimate monthly serverless costs."""
    # Pricing: $0.0001 per second per GB
    price_per_sec_per_gb = 0.0001
    gb = memory_mb / 1024

    daily_seconds = requests_per_day * avg_duration_sec
    monthly_seconds = daily_seconds * 30

    monthly_cost = monthly_seconds * price_per_sec_per_gb * gb

    print("\n" + "=" * 50)
    print("Serverless Cost Estimate")
    print("=" * 50)
    print(f"Requests per day: {requests_per_day}")
    print(f"Avg response time: {avg_duration_sec}s")
    print(f"Memory: {memory_mb} MB ({gb} GB)")
    print(f"\nMonthly compute seconds: {monthly_seconds:,.0f}")
    print(f"Monthly cost: ${monthly_cost:.2f}")

    print("\nComparison with real-time endpoint:")
    realtime_cost = 1.006 * 24 * 30  # ml.g5.xlarge 24/7
    print(f"  Serverless: ${monthly_cost:.2f}/month")
    print(f"  Real-time (ml.g5.xlarge 24/7): ${realtime_cost:.2f}/month")
    print(f"  Savings: ${realtime_cost - monthly_cost:.2f}/month ({(1 - monthly_cost/realtime_cost)*100:.0f}%)")


def main():
    parser = argparse.ArgumentParser(description="Deploy to SageMaker Serverless")
    parser.add_argument("--region", default="us-west-2", help="AWS region")

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Deploy command
    deploy_parser = subparsers.add_parser("deploy", help="Deploy serverless endpoint")
    deploy_parser.add_argument("--model_data", required=True, help="S3 URI of model artifacts")
    deploy_parser.add_argument("--role", required=True, help="IAM role ARN")
    deploy_parser.add_argument("--endpoint_name", help="Endpoint name")
    deploy_parser.add_argument("--memory_mb", type=int, default=6144, choices=[1024, 2048, 3072, 4096, 5120, 6144])
    deploy_parser.add_argument("--max_concurrency", type=int, default=5, help="Max concurrent requests (1-200)")
    deploy_parser.add_argument("--wait", action="store_true", help="Wait for endpoint to be ready")

    # Invoke command
    invoke_parser = subparsers.add_parser("invoke", help="Invoke endpoint")
    invoke_parser.add_argument("--endpoint", required=True, help="Endpoint name")
    invoke_parser.add_argument("--prompt", help="Text prompt")
    invoke_parser.add_argument("--instruction", help="Instruction (for instruction format)")
    invoke_parser.add_argument("--input_text", help="Input text (for instruction format)")

    # Delete command
    delete_parser = subparsers.add_parser("delete", help="Delete endpoint")
    delete_parser.add_argument("--endpoint", required=True, help="Endpoint name")

    # Cost estimate command
    cost_parser = subparsers.add_parser("estimate", help="Estimate costs")
    cost_parser.add_argument("--requests_per_day", type=int, default=100, help="Expected daily requests")
    cost_parser.add_argument("--avg_duration", type=float, default=3.0, help="Avg response time in seconds")
    cost_parser.add_argument("--memory_mb", type=int, default=6144, help="Memory size in MB")

    args = parser.parse_args()

    if args.command == "deploy":
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        endpoint_name = args.endpoint_name or f"hotel-llm-serverless-{timestamp}"
        model_name = f"hotel-llm-model-{timestamp}"

        result = create_serverless_endpoint(
            endpoint_name=endpoint_name,
            model_name=model_name,
            model_data_uri=args.model_data,
            role_arn=args.role,
            region=args.region,
            memory_size_mb=args.memory_mb,
            max_concurrency=args.max_concurrency,
        )

        if args.wait:
            wait_for_endpoint(endpoint_name, args.region)

        print("\n" + "=" * 50)
        print("Serverless Endpoint Created!")
        print("=" * 50)
        print(f"Endpoint: {endpoint_name}")
        print(f"Memory: {args.memory_mb} MB")
        print(f"Max Concurrency: {args.max_concurrency}")

        print(f"\nTo invoke:")
        print(f"  python scripts/deploy_serverless.py invoke --endpoint {endpoint_name} --prompt 'Your question'")

        print(f"\nTo delete (stop billing):")
        print(f"  python scripts/deploy_serverless.py delete --endpoint {endpoint_name}")

        # Cost estimate
        estimate_cost(100, 3.0, args.memory_mb)

    elif args.command == "invoke":
        if args.instruction:
            payload = {
                "instruction": "You are a hotel receptionist. Help the guest with their request.",
                "input": args.input_text or args.instruction,
                "max_new_tokens": 256,
                "temperature": 0.7,
            }
        else:
            payload = {
                "prompt": args.prompt or "Hello, do you have any rooms available?",
                "max_new_tokens": 256,
                "temperature": 0.7,
            }

        print(f"Invoking endpoint: {args.endpoint}")
        print(f"Note: First request may take 30-60s (cold start)")

        result = invoke_endpoint(args.endpoint, payload, args.region)

        print(f"\nResponse ({result.get('_latency_seconds', 0):.2f}s):")
        print(result.get("generated_text", result))

    elif args.command == "delete":
        delete_endpoint(args.endpoint, args.region)

    elif args.command == "estimate":
        estimate_cost(args.requests_per_day, args.avg_duration, args.memory_mb)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
