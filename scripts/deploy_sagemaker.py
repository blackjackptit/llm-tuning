#!/usr/bin/env python3
"""Deploy fine-tuned models to AWS SageMaker.

This script provides commands to:
1. Start a training job on SageMaker
2. Deploy a trained model to an endpoint
3. Test an endpoint
4. Delete an endpoint
"""

import argparse
import json
import sys
from pathlib import Path

import boto3


def get_sagemaker_manager(args):
    """Create SageMaker manager from arguments."""
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.sagemaker_utils import SageMakerManager

    return SageMakerManager(
        role=args.role,
        region=args.region,
    )


def cmd_train(args):
    """Start a training job on SageMaker."""
    from src.sagemaker_utils import (
        SageMakerManager,
        generate_job_name,
        get_huggingface_image_uri,
        package_source_code,
    )

    manager = get_sagemaker_manager(args)

    # Generate job name
    job_name = args.job_name or generate_job_name("llm-finetune")

    # Get image URI
    image_uri = args.image_uri or get_huggingface_image_uri(
        region=args.region or boto3.Session().region_name,
        instance_type=args.instance_type,
    )

    # Upload training data if local path provided
    train_data_uri = args.train_data
    if not train_data_uri.startswith("s3://"):
        print(f"Uploading training data to s3://{args.bucket}/data/training/")
        train_data_uri = manager.upload_to_s3(
            args.train_data,
            args.bucket,
            f"data/{job_name}/training",
        )

    eval_data_uri = None
    if args.eval_data:
        if not args.eval_data.startswith("s3://"):
            print(f"Uploading evaluation data to s3://{args.bucket}/data/eval/")
            eval_data_uri = manager.upload_to_s3(
                args.eval_data,
                args.bucket,
                f"data/{job_name}/eval",
            )
        else:
            eval_data_uri = args.eval_data

    # Package and upload source code
    print("Packaging source code...")
    source_dir = Path(__file__).parent.parent
    tarball_path = f"/tmp/{job_name}-source.tar.gz"
    package_source_code(str(source_dir), tarball_path)

    source_uri = manager.upload_to_s3(
        tarball_path,
        args.bucket,
        f"source/{job_name}",
    )

    # Hyperparameters
    hyperparameters = {
        "model_name": args.model_name,
        "quantization": args.quantization,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_seq_length": args.max_seq_length,
        "sagemaker_submit_directory": source_uri,
    }

    output_uri = f"s3://{args.bucket}/output"

    print(f"\nStarting training job: {job_name}")
    print(f"  Instance type: {args.instance_type}")
    print(f"  Model: {args.model_name}")
    print(f"  Training data: {train_data_uri}")

    job_arn = manager.create_training_job(
        job_name=job_name,
        image_uri=image_uri,
        train_data_uri=train_data_uri,
        output_uri=output_uri,
        hyperparameters=hyperparameters,
        instance_type=args.instance_type,
        instance_count=args.instance_count,
        volume_size_gb=args.volume_size,
        eval_data_uri=eval_data_uri,
    )

    print(f"\nTraining job started: {job_arn}")
    print(f"\nMonitor progress:")
    print(f"  aws sagemaker describe-training-job --training-job-name {job_name}")

    if args.wait:
        print("\nWaiting for training job to complete...")
        result = manager.wait_for_training_job(job_name)
        print(f"Training job completed with status: {result['TrainingJobStatus']}")
        print(f"Model artifacts: {result['ModelArtifacts']['S3ModelArtifacts']}")


def cmd_deploy(args):
    """Deploy a trained model to a SageMaker endpoint."""
    from src.sagemaker_utils import (
        SageMakerManager,
        generate_job_name,
        get_huggingface_image_uri,
    )

    manager = get_sagemaker_manager(args)

    # Generate names
    timestamp = generate_job_name("").split("-")[-1]
    model_name = args.model_name_sm or f"llm-model-{timestamp}"
    endpoint_config_name = f"{model_name}-config"
    endpoint_name = args.endpoint_name or f"llm-endpoint-{timestamp}"

    # Get inference image URI
    image_uri = args.image_uri or get_huggingface_image_uri(
        region=args.region or boto3.Session().region_name,
        instance_type=args.instance_type,
    ).replace("-training:", "-inference:")

    print(f"Creating model: {model_name}")
    manager.create_model(
        model_name=model_name,
        model_data_uri=args.model_data,
        image_uri=image_uri,
        environment={
            "SAGEMAKER_PROGRAM": "inference.py",
            "SAGEMAKER_SUBMIT_DIRECTORY": args.model_data,
        },
    )

    print(f"Creating endpoint config: {endpoint_config_name}")
    manager.create_endpoint_config(
        config_name=endpoint_config_name,
        model_name=model_name,
        instance_type=args.instance_type,
        instance_count=args.instance_count,
    )

    print(f"Creating endpoint: {endpoint_name}")
    manager.create_endpoint(
        endpoint_name=endpoint_name,
        config_name=endpoint_config_name,
    )

    print(f"\nEndpoint creation started!")
    print(f"  Endpoint name: {endpoint_name}")

    if args.wait:
        print("\nWaiting for endpoint to be in service...")
        result = manager.wait_for_endpoint(endpoint_name)
        print(f"Endpoint status: {result['EndpointStatus']}")

    print(f"\nTo invoke the endpoint:")
    print(f'  python scripts/deploy_sagemaker.py invoke --endpoint {endpoint_name} --prompt "Your prompt here"')


def cmd_invoke(args):
    """Invoke a deployed endpoint."""
    manager = get_sagemaker_manager(args)

    payload = {
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "do_sample": args.temperature > 0,
    }

    if args.instruction:
        payload = {
            "instruction": args.instruction,
            "input": args.input_text or "",
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
        }

    print(f"Invoking endpoint: {args.endpoint}")
    response = manager.invoke_endpoint(args.endpoint, payload)

    print("\nResponse:")
    print(response.get("generated_text", response.get("generated_texts", response)))


def cmd_delete(args):
    """Delete a SageMaker endpoint."""
    manager = get_sagemaker_manager(args)

    print(f"Deleting endpoint: {args.endpoint}")
    manager.delete_endpoint(args.endpoint)
    print("Endpoint deleted successfully!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Deploy fine-tuned LLM models to AWS SageMaker"
    )
    parser.add_argument("--role", required=True, help="IAM role ARN for SageMaker")
    parser.add_argument("--region", help="AWS region")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Start a training job")
    train_parser.add_argument("--bucket", required=True, help="S3 bucket for data and artifacts")
    train_parser.add_argument("--train_data", required=True, help="Training data path (local or S3)")
    train_parser.add_argument("--eval_data", help="Evaluation data path (local or S3)")
    train_parser.add_argument("--job_name", help="Training job name")
    train_parser.add_argument("--model_name", default="meta-llama/Llama-3.2-1B", help="Base model name")
    train_parser.add_argument("--quantization", default="4bit", choices=["4bit", "8bit", "none"])
    train_parser.add_argument("--instance_type", default="ml.g5.2xlarge", help="Training instance type")
    train_parser.add_argument("--instance_count", type=int, default=1, help="Number of instances")
    train_parser.add_argument("--volume_size", type=int, default=100, help="Storage volume size (GB)")
    train_parser.add_argument("--epochs", type=int, default=3)
    train_parser.add_argument("--batch_size", type=int, default=4)
    train_parser.add_argument("--learning_rate", type=float, default=2e-4)
    train_parser.add_argument("--lora_r", type=int, default=16)
    train_parser.add_argument("--lora_alpha", type=int, default=32)
    train_parser.add_argument("--max_seq_length", type=int, default=2048)
    train_parser.add_argument("--image_uri", help="Custom training image URI")
    train_parser.add_argument("--wait", action="store_true", help="Wait for job completion")

    # Deploy command
    deploy_parser = subparsers.add_parser("deploy", help="Deploy model to endpoint")
    deploy_parser.add_argument("--model_data", required=True, help="S3 URI of model artifacts")
    deploy_parser.add_argument("--model_name_sm", help="SageMaker model name")
    deploy_parser.add_argument("--endpoint_name", help="Endpoint name")
    deploy_parser.add_argument("--instance_type", default="ml.g5.xlarge", help="Inference instance type")
    deploy_parser.add_argument("--instance_count", type=int, default=1)
    deploy_parser.add_argument("--image_uri", help="Custom inference image URI")
    deploy_parser.add_argument("--wait", action="store_true", help="Wait for endpoint to be ready")

    # Invoke command
    invoke_parser = subparsers.add_parser("invoke", help="Invoke an endpoint")
    invoke_parser.add_argument("--endpoint", required=True, help="Endpoint name")
    invoke_parser.add_argument("--prompt", help="Input prompt")
    invoke_parser.add_argument("--instruction", help="Instruction (for instruction format)")
    invoke_parser.add_argument("--input_text", help="Input text (for instruction format)")
    invoke_parser.add_argument("--max_new_tokens", type=int, default=256)
    invoke_parser.add_argument("--temperature", type=float, default=0.7)

    # Delete command
    delete_parser = subparsers.add_parser("delete", help="Delete an endpoint")
    delete_parser.add_argument("--endpoint", required=True, help="Endpoint name to delete")

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "deploy":
        cmd_deploy(args)
    elif args.command == "invoke":
        cmd_invoke(args)
    elif args.command == "delete":
        cmd_delete(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
